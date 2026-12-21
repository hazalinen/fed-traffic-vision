"""Shared federated-learning pieces for YOLO (Ultralytics) models.

Used by both the single-machine simulation (``simulate.py``) and the Flower
server/client (``flower_server.py`` / ``flower_client.py``), so the two give
the same result for the same settings.

* ``local_train``: one client's local update. Starts from the global model,
  trains ``local_epochs`` on the client's data and returns the EMA weights
  (the weights Ultralytics saves and evaluates) as an fp32 CPU state_dict.
* ``fedavg``: sample-weighted average of client state_dicts (FedAvg).
* ``write_global_checkpoint``: puts a state_dict into a normal Ultralytics
  ``.pt`` file, so the global model can be trained, validated or used with
  ``YOLO(path)`` like any other checkpoint.
* ``evaluate``: scores a checkpoint on a data.yaml (the global val set).
* ``FedProx``: optional proximal term (``mu > 0``) that keeps local weights
  close to the global ones; ``mu = 0`` is plain FedAvg.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
import torch

# Augmentation/loss settings of the frozen centralized model (notebook 06), so local training
# sees the same recipe. Warmup is off and the LR is constant inside a round: the model is already
# trained, and the LR is lowered across rounds instead (see round_lr).
DEFAULT_TRAIN_ARGS: dict[str, Any] = {
    "optimizer": "SGD",
    "momentum": 0.937,
    "weight_decay": 0.0005,
    "warmup_epochs": 0.0,
    "lrf": 1.0,
    "cos_lr": False,
    "cls": 0.8,
    "box": 7.5,
    "mosaic": 1.0,
    "mixup": 0.15,
    "copy_paste": 0.25,
    "scale": 0.6,
    "hsv_v": 0.50,
    "close_mosaic": 0,
    "amp": True,
    "nbs": 64,
    "val": False,      # Ultralytics still validates once after the last local epoch
    "plots": False,
    "save": True,      # needed: YOLO.train() reloads best/last.pt at the end
    "exist_ok": True,
    "verbose": False,
    "patience": 0,
}


def round_lr(lr0: float, rnd: int, rounds: int, schedule: str = "cos", lr_min_ratio: float = 0.1) -> float:
    """Learning rate for round ``rnd`` (1-based): constant, or cosine from lr0 down to lr0*lr_min_ratio."""
    if schedule == "const" or rounds <= 1:
        return lr0
    t = (rnd - 1) / (rounds - 1)
    return lr0 * (lr_min_ratio + (1.0 - lr_min_ratio) * 0.5 * (1.0 + math.cos(math.pi * t)))


def load_state(weights: str | Path) -> "OrderedDict[str, torch.Tensor]":
    """fp32 CPU state_dict of an Ultralytics checkpoint."""
    from ultralytics import YOLO

    model = YOLO(str(weights)).model
    return OrderedDict((k, v.detach().float().cpu() if v.is_floating_point() else v.detach().cpu())
                       for k, v in model.state_dict().items())


def write_global_checkpoint(template_weights: str | Path, state: dict[str, torch.Tensor], out_path: str | Path) -> Path:
    """Save ``state`` as an Ultralytics checkpoint built from ``template_weights`` (same architecture)."""
    from ultralytics import YOLO

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    yolo = YOLO(str(template_weights))
    own = yolo.model.state_dict()
    missing = [k for k in own if k not in state]
    if missing:
        raise KeyError(f"Aggregated state is missing {len(missing)} key(s), e.g. {missing[:3]}")
    yolo.model.load_state_dict({k: state[k].to(own[k].dtype) for k in own}, strict=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    yolo.save(str(tmp))
    tmp.replace(out_path)  # atomic: a disconnect never leaves a half-written global model
    return out_path


def fedavg(states: list[dict[str, torch.Tensor]], weights: list[float]) -> "OrderedDict[str, torch.Tensor]":
    """Weighted average of float tensors; integer buffers (e.g. BN num_batches_tracked) take the max."""
    if not states:
        raise ValueError("fedavg needs at least one client state")
    total = float(sum(weights))
    if total <= 0:
        raise ValueError("client weights must sum to > 0")
    out: OrderedDict[str, torch.Tensor] = OrderedDict()
    for k, ref in states[0].items():
        if ref.is_floating_point():
            acc = torch.zeros_like(ref, dtype=torch.float64)
            for s, w in zip(states, weights):
                acc += s[k].to(torch.float64) * (w / total)
            out[k] = acc.to(torch.float32)
        else:
            out[k] = torch.stack([s[k] for s in states]).max(dim=0).values.clone()
    return out


def state_to_ndarrays(state: dict[str, torch.Tensor]) -> list[np.ndarray]:
    return [v.cpu().numpy() for v in state.values()]


def ndarrays_to_state(keys: list[str], arrays: list[np.ndarray],
                      template: dict[str, torch.Tensor]) -> "OrderedDict[str, torch.Tensor]":
    if len(keys) != len(arrays):
        raise ValueError(f"Got {len(arrays)} arrays for {len(keys)} keys")
    return OrderedDict((k, torch.from_numpy(np.asarray(a)).to(template[k].dtype).reshape(template[k].shape))
                       for k, a in zip(keys, arrays))


class FedProx:
    """Proximal term mu/2 * ||w - w_global||^2 (FedProx), applied at every optimizer step.

    Implemented as a decoupled step ``w -= lr * mu * (w - w_global)`` just before each Ultralytics
    optimizer step, so it is independent of AMP gradient scaling and the EMA sees its effect.
    """

    def __init__(self, global_state: dict[str, torch.Tensor], mu: float):
        self.mu = float(mu)
        self.global_state = global_state
        self.steps = 0

    def on_train_start(self, trainer) -> None:
        if self.mu <= 0:
            return
        dev = next(trainer.model.parameters()).device
        ref = {k: v.to(dev) for k, v in self.global_state.items() if v.is_floating_point()}
        params = [(p, ref[n.removeprefix("module.")]) for n, p in trainer.model.named_parameters()
                  if p.requires_grad and n.removeprefix("module.") in ref]
        original_step = trainer.optimizer_step

        def optimizer_step_with_prox():
            lr = trainer.optimizer.param_groups[0]["lr"]
            with torch.no_grad():
                for p, r in params:
                    p.add_(p - r.to(p.dtype), alpha=-lr * self.mu)
            self.steps += 1
            original_step()

        trainer.optimizer_step = optimizer_step_with_prox


def local_train(global_weights: str | Path, data_yaml: str | Path, run_dir: str | Path, name: str,
                local_epochs: int, imgsz: int, batch: int, lr0: float, device: Any = 0, workers: int = 8,
                mu: float = 0.0, seed: int = 0, extra_args: dict[str, Any] | None = None
                ) -> tuple["OrderedDict[str, torch.Tensor]", dict[str, float]]:
    """Train one client from ``global_weights``; return (fp32 EMA state_dict, local val metrics)."""
    from ultralytics import YOLO

    model = YOLO(str(global_weights))
    if mu > 0:
        if isinstance(device, str) and "," in device:
            raise ValueError("FedProx (mu > 0) needs a single GPU per client; Ultralytics multi-GPU drops callbacks.")
        prox = FedProx(load_state(global_weights), mu)
        model.add_callback("on_train_start", prox.on_train_start)
    args = dict(DEFAULT_TRAIN_ARGS)
    args.update(extra_args or {})
    args.update(data=str(data_yaml), epochs=int(local_epochs), imgsz=int(imgsz), batch=int(batch), lr0=float(lr0),
                device=device, workers=int(workers), project=str(run_dir), name=name, seed=int(seed))
    model.train(**args)

    trainer = model.trainer
    if getattr(trainer, "ema", None) is not None:  # single GPU / CPU: exact fp32 EMA weights in memory
        state = OrderedDict((k, v.detach().float().cpu() if v.is_floating_point() else v.detach().cpu())
                            for k, v in trainer.ema.ema.state_dict().items())
    else:  # multi-GPU (DDP) trains in a subprocess: read the saved EMA weights instead
        state = load_state(trainer.last)
    if not all(torch.isfinite(v).all() for v in state.values() if v.is_floating_point()):
        raise FloatingPointError(f"Client {name} produced non-finite weights")
    metrics = {}
    vm = getattr(trainer, "metrics", None) or {}
    for key, short in (("metrics/mAP50(B)", "local_mAP50"), ("metrics/mAP50-95(B)", "local_mAP50_95")):
        if key in vm:
            metrics[short] = float(vm[key])
    return state, metrics


def evaluate(weights: str | Path, data_yaml: str | Path, imgsz: int, batch: int, device: Any = 0,
             split: str = "val", workers: int = 8) -> dict[str, Any]:
    """mAP / P / R and per-class mAP50 of ``weights`` on ``data_yaml``."""
    from ultralytics import YOLO

    model = YOLO(str(weights))
    m = model.val(data=str(data_yaml), imgsz=int(imgsz), batch=int(batch), device=device, split=split,
                  workers=int(workers), plots=False, verbose=False)
    names = model.names
    per_class = {names[int(c)]: float(m.box.ap50[i]) for i, c in enumerate(m.box.ap_class_index)}
    return {
        "mAP50": float(m.box.map50),
        "mAP50_95": float(m.box.map),
        "precision": float(m.box.mp),
        "recall": float(m.box.mr),
        "per_class_mAP50": per_class,
    }
