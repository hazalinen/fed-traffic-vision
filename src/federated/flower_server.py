"""Flower server: FedAvg / FedProx over real network clients (one per data source).

Use this when the clients run as separate processes or on separate machines
(e.g. two lab computers). For one machine, ``simulate.py`` is simpler and runs
the same training code.

The server never sees images. Each round it sends the global weights and the
round settings to the clients, averages what comes back (weighted by each
client's number of train images), saves the new global model and, if
``--val-data`` is given, scores it on the global val set.

Start the server first, then one ``flower_client.py`` per data source:

    python -m src.federated.flower_server \
        --init-weights best.pt --val-data /data/unified_traffic_dataset_v6/data.yaml \
        --out-dir runs/fl_flower --rounds 10 --num-clients 4 --address 0.0.0.0:8080
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("FLWR_TELEMETRY_ENABLED", "0")  # no usage pings to flower.ai

import flwr as fl  # noqa: E402
from flwr.common import ndarrays_to_parameters, parameters_to_ndarrays

from src.federated.core import (  # noqa: E402
    evaluate, load_state, ndarrays_to_state, round_lr, state_to_ndarrays,
                                write_global_checkpoint)


class SavingFedAvg(fl.server.strategy.FedAvg):
    """FedAvg that also saves and scores the global model after every round."""

    def __init__(self, args: argparse.Namespace, **kwargs):
        self.args = args
        self.template = load_state(args.init_weights)
        self.keys = list(self.template)
        self.history: list[dict] = []
        self.best = -1.0
        args.out_dir.mkdir(parents=True, exist_ok=True)
        super().__init__(
            fraction_fit=1.0,
            fraction_evaluate=0.0,
            min_fit_clients=args.num_clients,
            min_available_clients=args.num_clients,
            initial_parameters=ndarrays_to_parameters(state_to_ndarrays(self.template)),
            on_fit_config_fn=self.fit_config,
            accept_failures=False,
            **kwargs,
        )

    def fit_config(self, server_round: int) -> dict:
        a = self.args
        rnd = a.start_round + server_round - 1
        return {
            "round": rnd,
            "lr": round_lr(a.lr0, rnd, a.total_rounds or (a.start_round + a.rounds - 1), a.lr_schedule,
                           a.lr_min_ratio),
            "local_epochs": a.local_epochs,
            "imgsz": a.imgsz,
            "batch": a.batch,
            "mu": a.mu,
        }

    def aggregate_fit(self, server_round, results, failures):
        params, metrics = super().aggregate_fit(server_round, results, failures)
        if params is None:
            return params, metrics
        a = self.args
        rnd = a.start_round + server_round - 1
        state = ndarrays_to_state(self.keys, parameters_to_ndarrays(params), self.template)
        out = write_global_checkpoint(a.init_weights, state, a.out_dir / f"global_round_{rnd:03d}.pt")
        (a.out_dir / "global_last.pt").write_bytes(out.read_bytes())
        entry = {"round": rnd, "clients": {}, "global": {}}
        for _, fit_res in results:
            m = dict(fit_res.metrics)
            entry["clients"][str(m.pop("client", "?"))] = {"train_images": fit_res.num_examples, **m}
        if a.val_data:
            g = evaluate(out, a.val_data, a.imgsz, a.val_batch, a.device, workers=a.workers)
            entry["global"] = g
            print(f"[server] round {rnd}: mAP50 {g['mAP50']:.4f} | mAP50-95 {g['mAP50_95']:.4f}")
            if g["mAP50_95"] > self.best:
                self.best = g["mAP50_95"]
                (a.out_dir / "global_best.pt").write_bytes(out.read_bytes())
        self.history.append(entry)
        with open(a.out_dir / "history.json", "w", encoding="utf-8") as f:
            json.dump(self.history, f, indent=2)
        return params, metrics


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--init-weights", type=Path, required=True,
                    help="Starting global model (frozen centralized model, or global_last.pt to continue)")
    ap.add_argument("--val-data", type=Path, default=None, help="Global val data.yaml (optional)")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--address", default="0.0.0.0:8080")
    ap.add_argument("--num-clients", type=int, default=4)
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--start-round", type=int, default=1, help="Round number to start at when continuing")
    ap.add_argument("--total-rounds", type=int, default=None, help="Length of the LR schedule (default: all rounds)")
    ap.add_argument("--local-epochs", type=int, default=1)
    ap.add_argument("--imgsz", type=int, default=800)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--val-batch", type=int, default=16)
    ap.add_argument("--lr0", type=float, default=0.002)
    ap.add_argument("--lr-schedule", choices=["cos", "const"], default="cos")
    ap.add_argument("--lr-min-ratio", type=float, default=0.1)
    ap.add_argument("--mu", type=float, default=0.0, help="FedProx mu (0 = FedAvg)")
    ap.add_argument("--device", default="0", help="GPU used for server-side evaluation")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args(argv)
    if args.device not in ("cpu", "mps") and "," not in str(args.device):
        args.device = int(args.device)

    strategy = SavingFedAvg(args)
    fl.server.start_server(
        server_address=args.address,
        config=fl.server.ServerConfig(num_rounds=args.rounds, round_timeout=None),
        strategy=strategy,
        grpc_max_message_length=1024 * 1024 * 1024,
    )


if __name__ == "__main__":
    main()
