"""ClientApp: one traffic-camera client trains YOLO11n on its own data.

Each SuperNode is started with its data in --node-config, for example:
    --node-config 'client-id="ua_detrac" data-config="/data/clients/ua_detrac.yaml"'
Raw images never leave the client: only model weights go back to the server.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import yaml
from flwr.app import Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp

from fedtraffic.task import (
    arrays_to_model,
    count_images,
    default_device,
    gpu_lock,
    model_to_arrays,
    round_lr,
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

    lr = round_lr(server_round, int(rc["num-server-rounds"]), float(rc["lr0"]), float(rc["lrf"]))
    out_dir = Path(str(rc["out-dir"])) / str(rc["run-name"]) / "clients"

    print(f"[{client_id}] round {server_round}: {num_examples} images, lr={lr:.5f}", flush=True)
    with gpu_lock(os.environ.get("GPU_LOCK_FILE")):
        t0 = time.time()
        model = arrays_to_model(msg.content["arrays"], str(rc["base-weights"]))
        trained = train_local(
            model,
            data_yaml,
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
        )
        train_seconds = time.time() - t0
    print(f"[{client_id}] round {server_round} done in {train_seconds:.0f}s", flush=True)

    metrics = MetricRecord({"num-examples": num_examples, "train-seconds": train_seconds})
    content = RecordDict({"arrays": model_to_arrays(trained), "metrics": metrics})
    return Message(content=content, reply_to=msg)
