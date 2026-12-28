"""ClientApp: one traffic-camera client trains the YOLO detector on its own data.

Each SuperNode is started with its data in --node-config, for example:
    --node-config 'client-id="ua_detrac" data-config="/data/clients/ua_detrac.yaml"'
Raw images never leave the client: only model weights go back to the server.

Robustness experiments: clients listed in run-config `attack-clients` misbehave
according to `attack`:
  label-flip / label-noise  train on a poisoned copy of their data
                            (<client>_<attack>.yaml, made by prepare_clients.py --corrupt-clients)
  sign-flip / noise         train honestly, then send a manipulated / corrupted update

Unreliable connections: clients listed in `drop-clients` ("all" = every client) miss a round
with probability `drop-prob` (the reply is an error, the server averages the others).
Selective layer transfer: `transfer-layers` = all | neck-head | head (see task.TRANSFER_MODES).
"""

from __future__ import annotations

import os
import tempfile
import random
import time
from pathlib import Path

import yaml
from flwr.app import Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp

from fedtraffic.task import (
    client_code,
    relative_change,
    arrays_nbytes,
    arrays_to_model,
    compress_update,
    count_images,
    default_device,
    gpu_lock,
    model_to_arrays,
    poison_update,
    round_lr,
    transfer_start,
    train_aug_args,
    train_local,
)

app = ClientApp()


@app.train()
def train(msg: Message, context: Context) -> Message:
    """Receive the global model, train it locally for one round, send it back."""
    rc = context.run_config
    client_id = str(context.node_config["client-id"])
    data_yaml = str(context.node_config["data-config"])
    cfg = msg.content["config"]
    # round-offset > 0 when the server resumed an interrupted run
    server_round = int(cfg["server-round"]) + int(cfg.get("round-offset", 0))

    # Number of local training images = weight of this client in FedAvg.
    with open(data_yaml, encoding="utf-8") as f:
        train_list = Path(data_yaml).parent / yaml.safe_load(f)["train"]
    num_examples = count_images(train_list)

    attackers = {c.strip() for c in str(rc.get("attack-clients", "")).split(",") if c.strip()}
    attack = str(rc.get("attack", "none")) if client_id in attackers else "none"
    train_yaml = data_yaml
    if attack in ("label-flip", "label-noise"):
        train_yaml = str(Path(data_yaml).with_name(f"{client_id}_{attack}.yaml"))
        if not Path(train_yaml).exists():
            raise FileNotFoundError(f"{train_yaml} missing: run prepare_clients.py --corrupt-clients {client_id}")
    elif attack not in ("none", "sign-flip", "noise"):
        raise ValueError(f"unknown attack '{attack}'")

    # Simulated dropout (unreliable connection): the client does not take part in this round.
    droppers = {c.strip() for c in str(rc.get("drop-clients", "")).split(",") if c.strip()}
    drop_prob = float(rc.get("drop-prob", 0.0))
    if drop_prob > 0 and (client_id in droppers or "all" in droppers):
        if random.Random(f"{rc['seed']}-{client_id}-{server_round}").random() < drop_prob:
            print(f"[{client_id}] round {server_round}: DROPPED (simulated lost connection)", flush=True)
            raise ConnectionError(f"{client_id} dropped out of round {server_round} (simulated)")

    transfer = str(rc.get("transfer-layers", "all"))
    lr = round_lr(server_round, int(rc["num-server-rounds"]), float(rc["lr0"]), float(rc["lrf"]))
    # Ultralytics writes ~1 GB of client weights (last.pt/best.pt) per run: keep them on the local
    # disk, not in out-dir (Google Drive on Colab), which they filled up. Only metrics go to out-dir.
    client_root = Path(os.environ.get("FEDTRAFFIC_CLIENT_DIR", Path(tempfile.gettempdir()) / "fedtraffic_clients"))
    out_dir = client_root / str(rc["run-name"])

    tag = f", ATTACK={attack}" if attack != "none" else ""
    print(f"[{client_id}] round {server_round}: {num_examples} images, lr={lr:.5f}{tag}", flush=True)
    with gpu_lock(os.environ.get("GPU_LOCK_FILE")):
        t0 = time.time()
        model = arrays_to_model(msg.content["arrays"], str(rc["base-weights"]))
        trained = train_local(
            model,
            train_yaml,
            epochs=int(rc["local-epochs"]),
            imgsz=int(rc["imgsz"]),
            batch=int(rc["batch"]),
            workers=int(rc["workers"]),
            lr=lr,
            optimizer=str(rc["optimizer"]),
            momentum=float(rc["momentum"]),
            device=default_device(),
            project=str(out_dir),
            name=client_id,
            seed=int(rc["seed"]) + server_round,
            aug=train_aug_args(rc),
            freeze=transfer_start(transfer),
            carry_amp_scale=bool(rc.get("amp-carry", False)),
        )
        train_seconds = time.time() - t0
    print(f"[{client_id}] round {server_round} done in {train_seconds:.0f}s", flush=True)

    global_sd = msg.content["arrays"].to_torch_state_dict()
    trained_sd = model_to_arrays(trained).to_torch_state_dict()
    honest = relative_change(global_sd, trained_sd)
    if attack in ("sign-flip", "noise"):
        trained_sd = poison_update(global_sd, trained_sd, attack, float(rc.get("attack-scale", 4.0)),
                                   seed=int(rc["seed"]) + server_round)
    sent = relative_change(global_sd, trained_sd)
    print(f"[{client_id}] round {server_round} update size (relative to global): "
          f"trained weights {honest['weights']:.2e}, bn {honest['bn']:.2e} | "
          f"sent weights {sent['weights']:.2e}, bn {sent['bn']:.2e}", flush=True)
    # Optional smaller upload (communication experiments); the server decompresses it.
    arrays = compress_update(global_sd, trained_sd, str(rc.get("compression", "none")), transfer)
    upload_bytes = arrays_nbytes(arrays)

    metrics = MetricRecord({
        "num-examples": num_examples,     # FedAvg weight
        "unit-weight": 1.0,               # equal weight for strategy=fedavg-unweighted
        "attacker": 1.0 if attack != "none" else 0.0,  # ground truth for the Krum selection log
        "train-seconds": train_seconds,
        "upload-bytes": float(upload_bytes),
        "client-code": client_code(client_id),  # which client this is (Krum selection log)
    })
    content = RecordDict({"arrays": arrays, "metrics": metrics})
    return Message(content=content, reply_to=msg)
