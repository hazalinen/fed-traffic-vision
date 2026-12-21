"""Flower client: one data source (UA-DETRAC, MIO-TCD, COCO or VisDrone) on its own GPU.

The images stay on this machine. Each round the client receives the global
weights, trains on its own folder (from ``prepare_clients.py``) and sends back
only the new weights and its number of train images.

    python -m src.federated.flower_client \
        --client ua_detrac --clients-dir /data/fl_clients \
        --init-weights best.pt --server 192.168.1.10:8080 --device 0

``--init-weights`` must be the same file the server started from (it only
supplies the model architecture; the weights come from the server).
Run one client process per GPU: two clients sharing one GPU will run out of memory.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("FLWR_TELEMETRY_ENABLED", "0")  # no usage pings to flower.ai

import flwr as fl  # noqa: E402

from src.federated.core import (  # noqa: E402
    load_state, local_train, ndarrays_to_state, state_to_ndarrays,
                                write_global_checkpoint)


class YoloClient(fl.client.NumPyClient):
    def __init__(self, args: argparse.Namespace):
        self.args = args
        summary_path = args.clients_dir / "clients_summary.json"
        with open(summary_path, "r", encoding="utf-8") as f:
            info = json.load(f)["clients"][args.client]
        self.data_yaml = info["data_yaml"]
        self.n_train = int(info["train_images"])
        self.template = load_state(args.init_weights)
        self.keys = list(self.template)
        self.work = args.work_dir / args.client
        self.work.mkdir(parents=True, exist_ok=True)

    def get_parameters(self, config):
        return state_to_ndarrays(self.template)

    def fit(self, parameters, config):
        a = self.args
        state = ndarrays_to_state(self.keys, parameters, self.template)
        global_pt = write_global_checkpoint(a.init_weights, state, self.work / "global_in.pt")
        rnd = int(config.get("round", 0))
        print(f"[{a.client}] round {rnd}: training {self.n_train:,} images, lr {float(config['lr']):.5f}")
        new_state, met = local_train(
            global_pt, self.data_yaml, self.work, "local", int(config["local_epochs"]), int(config["imgsz"]),
            int(config["batch"]), float(config["lr"]), a.device, a.workers, float(config.get("mu", 0.0)),
            seed=a.seed + rnd)
        met = {k: float(v) for k, v in met.items()}
        met["client"] = a.client
        return state_to_ndarrays(new_state), self.n_train, met


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--client", required=True, help="Client name, e.g. ua_detrac")
    ap.add_argument("--clients-dir", type=Path, required=True)
    ap.add_argument("--init-weights", type=Path, required=True)
    ap.add_argument("--server", default="127.0.0.1:8080")
    ap.add_argument("--work-dir", type=Path, default=Path("runs/fl_client"))
    ap.add_argument("--device", default="0")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)
    if args.device not in ("cpu", "mps") and "," not in str(args.device):
        args.device = int(args.device)

    fl.client.start_client(server_address=args.server, client=YoloClient(args).to_client(),
                           grpc_max_message_length=1024 * 1024 * 1024)


if __name__ == "__main__":
    main()
