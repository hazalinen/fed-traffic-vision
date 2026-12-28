"""Shared helpers for the Fed-Traffic-Vision Flower app.

Both the ServerApp and the ClientApp build the YOLO model (YOLO11l by default, set by
run-config `base-weights`) with exactly the same function (`build_model`). This matters: when a COCO model is adapted to our 4 classes,
Ultralytics rebuilds part of the detection head, so a model created in any other way
would not accept the aggregated weights.

Verified against flwr 1.46.0 and ultralytics 8.4.239.
"""

from __future__ import annotations

import contextlib
import copy
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from flwr.app import ArrayRecord

CLASS_NAMES = {0: "car", 1: "motorcycle", 2: "bus", 3: "truck"}
NUM_CLASSES = len(CLASS_NAMES)

_CACHE_DIR = Path(os.environ.get("FEDTRAFFIC_CACHE", Path.home() / ".cache" / "fedtraffic"))


# --------------------------------------------------------------------------- model
def build_model(base_weights: str = "yolo11l.pt") -> torch.nn.Module:
    """Return a 4-class YOLO DetectionModel (scale from the file name), initialised from COCO weights."""
    from ultralytics import YOLO
    from ultralytics.nn.tasks import DetectionModel

    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    weights_path = Path(base_weights)
    if not weights_path.is_absolute():
        weights_path = _CACHE_DIR / weights_path.name  # downloaded once, then reused
    source = YOLO(str(weights_path)).model

    cfg = Path(base_weights).with_suffix(".yaml").name  # yolo11l.pt -> yolo11l.yaml
    model = DetectionModel(cfg, nc=NUM_CLASSES, verbose=False)
    # Names must be set BEFORE load(): Ultralytics then copies the COCO classifier rows of
    # car/motorcycle/bus/truck into our 4-class head ("cls_remap"), exactly as in the
    # centralized run ("Remapped 4/4 cls head rows ... by class name").
    model.names = dict(CLASS_NAMES)
    model.load(source, verbose=False)  # transfers every shape-compatible tensor
    return model.float()


def model_to_arrays(model: torch.nn.Module) -> ArrayRecord:
    """Model weights -> Flower ArrayRecord (FP32 floats, integer buffers unchanged)."""
    state = {k: (v.detach().float() if v.is_floating_point() else v.detach()).cpu()
             for k, v in model.state_dict().items()}
    return ArrayRecord(state)


def arrays_to_model(arrays: ArrayRecord, base_weights: str) -> torch.nn.Module:
    """Flower ArrayRecord -> model with identical architecture."""
    model = build_model(base_weights)
    model.load_state_dict(arrays.to_torch_state_dict(), strict=True)  # copy_ casts dtypes back
    return model


def arrays_nbytes(arrays: ArrayRecord) -> int:
    """Size of one model transfer in bytes (used for the communication-cost log)."""
    return int(sum(np.asarray(a.numpy()).nbytes for a in arrays.values()))


# --------------------------------------------------------------------------- compression
COMPRESSION_MODES = ("none", "fp16", "int8")
_SCALE_SUFFIX = "::int8_scale"


# Selective layer transfer: which YOLO11 layers (model.<i>...) a client sends back.
# YOLO11: layers 0-10 = backbone, 11-22 = neck, 23 = Detect head. Layers that are not sent
# are also frozen during local training, so they keep the global (COCO-pretrained) values.
TRANSFER_MODES = {"all": 0, "neck-head": 11, "head": 23}


def transfer_start(mode: str) -> int:
    """Index of the first layer that is trained and sent (= Ultralytics `freeze` count)."""
    if mode not in TRANSFER_MODES:
        raise ValueError(f"unknown transfer-layers '{mode}', use one of {tuple(TRANSFER_MODES)}")
    return TRANSFER_MODES[mode]


def _layer_index(key: str) -> int:
    parts = key.split(".")
    return int(parts[1]) if len(parts) > 1 and parts[0] == "model" and parts[1].isdigit() else 0


def compress_update(global_sd: dict[str, torch.Tensor], trained_sd: dict[str, torch.Tensor],
                    mode: str, transfer: str = "all") -> ArrayRecord:
    """Client -> server update in a smaller format (communication-cost experiments).

    mode (precision of what is sent):
      none : FP32 weights (default)
      fp16 : weights in FP16 (half the bytes)
      int8 : update (trained - global) quantized to int8 per tensor, symmetric, with one FP32
             scale per tensor (about a quarter of the bytes). The server adds it back to the
             global model it sent (decompress_update).
    transfer (which layers are sent, see TRANSFER_MODES): "all" (default), "neck-head", "head".
    Integer buffers are always sent unchanged.
    """
    if mode not in COMPRESSION_MODES:
        raise ValueError(f"unknown compression '{mode}', use one of {COMPRESSION_MODES}")
    start = transfer_start(transfer)
    sent = {k: v for k, v in trained_sd.items() if _layer_index(k) >= start}
    if mode == "none":
        return ArrayRecord({k: v.detach().cpu() for k, v in sent.items()})
    out: dict[str, torch.Tensor] = {}
    for k, w in sent.items():
        w = w.detach().cpu()
        if not w.is_floating_point():
            out[k] = w
        elif mode == "fp16":
            out[k] = w.half()
        else:
            delta = w.float() - global_sd[k].detach().cpu().float()
            scale = float(delta.abs().max()) / 127.0
            if scale == 0.0:
                scale = 1.0
            out[k] = torch.clamp(torch.round(delta / scale), -127, 127).to(torch.int8)
            out[k + _SCALE_SUFFIX] = torch.tensor([scale], dtype=torch.float32)
    return ArrayRecord(out)


def decompress_update(global_sd: dict[str, torch.Tensor], received: ArrayRecord) -> ArrayRecord:
    """Server side: turn a (possibly compressed or partial) client update back into full FP32 weights.

    Layers the client did not send (selective layer transfer) keep the global values.
    """
    sd = received.to_torch_state_dict()
    if (sd.keys() == global_sd.keys() and not any(k.endswith(_SCALE_SUFFIX) for k in sd)
            and not any(v.dtype == torch.float16 for v in sd.values())):
        return received  # full, uncompressed
    out: dict[str, torch.Tensor] = {}
    for k, ref in global_sd.items():
        if k not in sd:
            out[k] = ref.detach().cpu()
            continue
        v = sd[k]
        if k + _SCALE_SUFFIX in sd:
            out[k] = ref.detach().cpu().float() + v.float() * float(sd[k + _SCALE_SUFFIX][0])
        elif v.is_floating_point():
            out[k] = v.float()
        else:
            out[k] = v
    return ArrayRecord(out)


def save_checkpoint(model: torch.nn.Module, path: Path) -> Path:
    """Write the model in the checkpoint format Ultralytics' YOLO(...) can load."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": copy.deepcopy(model).float(), "train_args": {}, "date": time.ctime()}, path)
    return path


# Client names, sent as an index in the train reply so the server can log which client Krum dropped
# (MetricRecord holds numbers only). Unknown names get -1.
CLIENT_NAMES = ("ua_detrac", "mio_tcd", "mio_tcd_a", "mio_tcd_b", "coco2017", "visdrone2019")


def client_code(name: str) -> float:
    return float(CLIENT_NAMES.index(name)) if name in CLIENT_NAMES else -1.0


def client_name(code: float) -> str:
    i = int(code)
    return CLIENT_NAMES[i] if 0 <= i < len(CLIENT_NAMES) else "unknown"


# --------------------------------------------------------------------------- GPU lock
@contextlib.contextmanager
def gpu_lock(lock_file: str | None):
    """Let only one process use a GPU at a time (several clients sharing one GPU).

    Every client and the server's evaluation use the same lock file
    (GPU_LOCK_FILE, a shared Docker named volume / a /tmp file in Colab).
    """
    if not lock_file:
        yield
        return
    Path(lock_file).parent.mkdir(parents=True, exist_ok=True)
    with open(lock_file, "a+") as handle:
        t0 = time.time()
        _lock(handle)
        print(f"[gpu-lock] acquired after {time.time() - t0:.1f}s", flush=True)
        try:
            yield
        finally:
            _unlock(handle)
            print("[gpu-lock] released", flush=True)


if os.name == "nt":  # Windows (lab machine without Docker): lock the first byte of the file
    import msvcrt

    def _lock(handle) -> None:
        while True:
            handle.seek(0)
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                return
            except OSError:
                time.sleep(1.0)

    def _unlock(handle) -> None:
        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
else:
    import fcntl

    def _lock(handle) -> None:
        fcntl.flock(handle, fcntl.LOCK_EX)

    def _unlock(handle) -> None:
        fcntl.flock(handle, fcntl.LOCK_UN)


def default_device() -> str:
    return os.environ.get("DEVICE", "0" if torch.cuda.is_available() else "cpu")


# --------------------------------------------------------------------------- training
def round_lr(server_round: int, num_rounds: int, lr0: float, lrf: float) -> float:
    """Linear decay across rounds; constant inside a round."""
    if num_rounds <= 1:
        return lr0
    frac = (server_round - 1) / (num_rounds - 1)
    return lr0 * (1.0 - frac * (1.0 - lrf))


def relative_change(base_sd: dict[str, torch.Tensor], new_sd: dict[str, torch.Tensor]) -> dict[str, float]:
    """||new - base|| / ||base|| over learnable weights and over BatchNorm running statistics (diagnostics)."""
    out = {}
    for name, pick in (("weights", lambda k: "running_" not in k and "num_batches_tracked" not in k),
                       ("bn", lambda k: "running_" in k)):
        num = den = 0.0
        for k, b in base_sd.items():
            if k in new_sd and b.is_floating_point() and pick(k):
                b = b.detach().float().cpu()
                num += float((new_sd[k].detach().float().cpu() - b).pow(2).sum())
                den += float(b.pow(2).sum())
        out[name] = (num ** 0.5) / (den ** 0.5) if den > 0 else 0.0
    return out


def poison_update(global_sd: dict[str, torch.Tensor], trained_sd: dict[str, torch.Tensor],
                  mode: str, scale: float, seed: int) -> dict[str, torch.Tensor]:
    """Turn an honest update into a malicious or faulty one (robustness experiments).

    sign-flip : send  global - scale * (trained - global)  -> pushes the model the wrong way
    noise     : send  trained + N(0, (scale * std(layer))^2) -> broken / faulty device
    Only learnable weights are changed; BatchNorm statistics and integer counters are
    sent unchanged so the aggregated model can still be evaluated (no NaN variances).
    """
    if mode not in ("sign-flip", "noise"):
        raise ValueError(f"unknown model attack '{mode}'")
    gen = torch.Generator().manual_seed(seed)
    out = {}
    for k, w in trained_sd.items():
        if not w.is_floating_point() or "running_" in k:
            out[k] = w
            continue
        g = global_sd[k].to(w.dtype)
        if mode == "sign-flip":
            out[k] = g - scale * (w - g)
        else:
            std = float(w.std()) if w.numel() > 1 else float(w.abs().mean())
            out[k] = w + torch.randn(w.shape, generator=gen, dtype=w.dtype) * (scale * std)
    return out


# run-config key -> Ultralytics train argument. Defaults in pyproject.toml follow the frozen
# centralized YOLO11l model (notebook 06), so FL and centralized training use the same recipe.
AUG_KEYS = {"cls": "cls", "box": "box", "mosaic": "mosaic", "mixup": "mixup",
            "copy-paste": "copy_paste", "scale": "scale", "hsv-v": "hsv_v"}


def train_aug_args(rc) -> dict:
    return {arg: float(rc[key]) for key, arg in AUG_KEYS.items() if key in rc}


def count_images(list_file: str | Path) -> int:
    with open(list_file, encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


AMP_INIT_SCALE = 1024.0  # first-round loss scale (Ultralytics/PyTorch default 65536 overflows for YOLO)


def train_local(
    model: torch.nn.Module,
    data_yaml: str,
    *,
    epochs: int,
    imgsz: int,
    batch: int,
    workers: int,
    lr: float,
    optimizer: str,
    momentum: float,
    device: str,
    project: str,
    name: str,
    seed: int,
    aug: dict | None = None,
    freeze: int = 0,
    carry_amp_scale: bool = False,
) -> torch.nn.Module:
    """Train `model` on one client's data with Ultralytics and return the trained FP32 model."""
    from ultralytics import YOLO

    # AMP loss scale carried over between rounds. Ultralytics builds a new GradScaler every
    # yolo.train() call, starting at 65536. YOLO gradients overflow at that scale, so the first
    # optimizer steps of every call are skipped while the scaler halves itself. With small clients
    # (500 images = 8 optimizer steps a round) that skipped *every* step: only BatchNorm statistics
    # changed and the weights never learned. Start from the scale the previous round ended with.
    scale_file = Path(project) / name / "amp_scale.txt"
    amp_log: dict = {}

    def _restore_scale(trainer):
        s = getattr(trainer, "scaler", None)
        if s is None or not s.is_enabled():
            return
        try:
            start = float(scale_file.read_text()) if scale_file.exists() else AMP_INIT_SCALE
            trainer.scaler = torch.amp.GradScaler("cuda", init_scale=start, enabled=True)
            amp_log["start"] = start
        except Exception as e:  # keep Ultralytics' scaler if anything goes wrong
            print(f"[amp] could not set loss scale: {e}", flush=True)

    def _save_scale(trainer):
        s = getattr(trainer, "scaler", None)
        if s is None or not s.is_enabled():
            return
        end = float(s.get_scale())
        scale_file.parent.mkdir(parents=True, exist_ok=True)
        scale_file.write_text(str(end))
        ema = getattr(trainer, "ema", None)
        print(f"[amp] loss scale {amp_log.get('start', 'default')} -> {end:g}, "
              f"optimizer steps {getattr(ema, 'updates', '?')}", flush=True)

    with tempfile.TemporaryDirectory() as tmp:
        ckpt = save_checkpoint(model, Path(tmp) / "global.pt")
        yolo = YOLO(str(ckpt))
        if carry_amp_scale:  # run-config `amp-carry` (on for the security runs; see above)
            yolo.add_callback("on_pretrain_routine_end", _restore_scale)
            yolo.add_callback("on_train_end", _save_scale)
        yolo.train(
            data=data_yaml,
            epochs=epochs,
            imgsz=imgsz,
            batch=batch,
            workers=workers,
            device=device,
            optimizer=optimizer,  # fixed: 'auto' could pick a different optimizer per client
            lr0=lr,
            lrf=1.0,              # constant LR inside the round; decay happens across rounds
            momentum=momentum,
            weight_decay=5e-4,
            warmup_epochs=0.0,
            close_mosaic=0,       # keep mosaic on (with epochs=1 the default would switch it off)
            val=False,
            plots=False,
            project=project,
            name=name,
            exist_ok=True,
            seed=seed,
            deterministic=False,
            verbose=False,
            **({"freeze": freeze} if freeze else {}),  # selective layer transfer: untrained, unsent layers
            **(aug or {}),        # loss gains / augmentation of the centralized recipe (train_aug_args)
        )
        trainer = yolo.trainer
        trained = trainer.ema.ema if getattr(trainer, "ema", None) else trainer.model  # FP32 in memory
        trained = copy.deepcopy(trained).float().cpu()

    # Free GPU memory before the next client takes the lock.
    del yolo
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return trained


def evaluate(model: torch.nn.Module, data_yaml: str, *, imgsz: int, batch: int,
             workers: int, device: str, project: str) -> dict[str, float]:
    """Validate `model` on the fixed global validation set (1,535 images)."""
    from ultralytics import YOLO

    with tempfile.TemporaryDirectory() as tmp:
        ckpt = save_checkpoint(model, Path(tmp) / "eval.pt")
        metrics = YOLO(str(ckpt)).val(
            data=data_yaml, imgsz=imgsz, batch=batch, workers=workers, device=device,
            plots=False, verbose=False, project=project, name="val", exist_ok=True,
        )
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    box = metrics.box
    return {
        "map50": float(box.map50),
        "map50_95": float(box.map),
        "precision": float(box.mp),
        "recall": float(box.mr),
    }
