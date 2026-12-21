"""Federated training on one machine: the 4 clients train one after another each round.

Every round:
  1. each client starts from the current global model and trains ``--local-epochs``
     on its own data only (``prepare_clients.py`` folders);
  2. the server averages the client weights (FedAvg, weighted by train images;
     ``--mu > 0`` adds the FedProx term during local training);
  3. the new global model is scored on the global val set (1,535 frames).

Data never leaves its client folder; only weights are exchanged, exactly as in
the Flower version (``flower_server.py`` / ``flower_client.py``), which runs the
same code on several machines.

Restart-safe: progress is written to ``--out-dir`` after every client and every
round. Running the same command again continues where it stopped (useful on
Colab, where the runtime can disconnect).

Outputs in ``--out-dir``:
    global_last.pt     latest global model (normal Ultralytics checkpoint)
    global_best.pt     best global model by val mAP50-95
    global_round_000.pt  the starting model (round 0)
    history.json / history.csv  per-round global and per-client metrics
    state.json         resume bookkeeping

Usage:
    python -m src.federated.simulate \
        --clients-dir /content/fl_clients \
        --init-weights /content/drive/MyDrive/FedTraffic_Runs/yolo11l_v6_moredata_60ep/best.pt \
        --val-data /content/unified_traffic_dataset_v6/data.yaml \
        --out-dir /content/drive/MyDrive/FedTraffic_Runs/fl_fedavg \
        --rounds 10 --local-epochs 1
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import time
from pathlib import Path
from typing import Any

import torch

from src.federated.core import evaluate, fedavg, local_train, round_lr, write_global_checkpoint


def _load_json(path: Path, default: Any) -> Any:
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return default


def _save_json(path: Path, obj: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
    tmp.replace(path)


def _write_history_csv(path: Path, history: list[dict], clients: list[str]) -> None:
    class_names = sorted({c for h in history for c in h.get("global", {}).get("per_class_mAP50", {})})
    cols = ["round", "lr", "mAP50", "mAP50_95", "precision", "recall"] + [f"mAP50_{c}" for c in class_names]
    cols += [f"{c}_local_mAP50" for c in clients] + ["minutes"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for h in history:
            g = h.get("global", {})
            row = [h["round"], h.get("lr", ""), g.get("mAP50", ""), g.get("mAP50_95", ""), g.get("precision", ""),
                   g.get("recall", "")]
            row += [g.get("per_class_mAP50", {}).get(c, "") for c in class_names]
            row += [h.get("clients", {}).get(c, {}).get("local_mAP50", "") for c in clients]
            row += [h.get("minutes", "")]
            w.writerow(row)


def discover_clients(clients_dir: Path, only: list[str] | None) -> dict[str, dict]:
    summary = _load_json(clients_dir / "clients_summary.json", None)
    if summary is None:
        raise FileNotFoundError(f"{clients_dir}/clients_summary.json not found; run prepare_clients.py first.")
    clients = summary["clients"]
    if only:
        unknown = [c for c in only if c not in clients]
        if unknown:
            raise ValueError(f"Unknown client(s) {unknown}; available: {list(clients)}")
        clients = {c: clients[c] for c in only}
    for c, info in clients.items():
        if not Path(info["data_yaml"]).exists():
            raise FileNotFoundError(f"Client {c}: {info['data_yaml']} not found (clients folder moved?).")
    return clients


def run(args: argparse.Namespace) -> list[dict]:
    out_dir: Path = args.out_dir
    work_dir: Path = args.work_dir or (out_dir / "_work")
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    pending_dir = out_dir / "round_pending"  # finished client updates of the round in progress

    clients = discover_clients(args.clients_dir, args.clients)
    names = list(clients)
    n_samples = {c: clients[c]["train_images"] for c in names}

    state_path, hist_path = out_dir / "state.json", out_dir / "history.json"
    state = _load_json(state_path, None)
    history: list[dict] = _load_json(hist_path, [])
    config = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}

    if state is None:
        r0 = out_dir / "global_round_000.pt"
        shutil.copy2(args.init_weights, r0)
        shutil.copy2(r0, out_dir / "global_last.pt")
        state = {"completed_rounds": 0, "best_mAP50_95": -1.0, "best_round": None, "config": config}
        if args.eval_round0:
            print("Evaluating the starting model (round 0) on the global val set...")
            g0 = evaluate(r0, args.val_data, args.imgsz, args.val_batch, args.device, workers=args.workers)
            history = [{"round": 0, "global": g0}]
            state.update(best_mAP50_95=g0["mAP50_95"], best_round=0)
            shutil.copy2(r0, out_dir / "global_best.pt")
            print(f"  round 0: mAP50 {g0['mAP50']:.4f} | mAP50-95 {g0['mAP50_95']:.4f}")
            _save_json(hist_path, history)
        _save_json(state_path, state)
    else:
        print(f"Resuming: {state['completed_rounds']} round(s) already done in {out_dir}")
        if state.get("config", {}).get("clients_dir") != config["clients_dir"]:
            print("  note: clients_dir differs from the first run (fine if the same split was rebuilt).")
        state["config"] = config  # allow raising --rounds on a later run

    for rnd in range(state["completed_rounds"] + 1, args.rounds + 1):
        t0 = time.time()
        lr = round_lr(args.lr0, rnd, args.rounds, args.lr_schedule, args.lr_min_ratio)
        global_pt = out_dir / "global_last.pt"
        pending_dir.mkdir(exist_ok=True)
        print(f"\n===== Round {rnd}/{args.rounds} | lr {lr:.5f} | local epochs {args.local_epochs} =====")

        client_metrics: dict[str, dict] = {}
        for c in names:
            done = pending_dir / f"{c}.pt"
            if done.exists():
                print(f"  [{c}] already trained this round (resumed)")
                client_metrics[c] = torch.load(done, map_location="cpu", weights_only=False)["metrics"]
                continue
            print(f"  [{c}] local training on {n_samples[c]:,} images...")
            tc = time.time()
            st, met = local_train(global_pt, clients[c]["data_yaml"], work_dir, c, args.local_epochs, args.imgsz,
                                  args.batch, lr, args.device, args.workers, args.mu, seed=args.seed + rnd)
            met["minutes"] = round((time.time() - tc) / 60, 2)
            torch.save({"state": st, "metrics": met}, done.with_suffix(".tmp"))
            done.with_suffix(".tmp").replace(done)
            client_metrics[c] = met
            print(f"  [{c}] done in {met['minutes']} min | local val mAP50 {met.get('local_mAP50', float('nan')):.4f}")

        states = [torch.load(pending_dir / f"{c}.pt", map_location="cpu", weights_only=False)["state"] for c in names]
        agg = fedavg(states, [n_samples[c] for c in names])
        del states
        round_pt = out_dir / f"global_round_{rnd:03d}.pt"
        write_global_checkpoint(global_pt, agg, round_pt)

        g = {}
        if args.eval_every and (rnd % args.eval_every == 0 or rnd == args.rounds):
            g = evaluate(round_pt, args.val_data, args.imgsz, args.val_batch, args.device, workers=args.workers)
            print(f"  GLOBAL round {rnd}: mAP50 {g['mAP50']:.4f} | mAP50-95 {g['mAP50_95']:.4f} | "
                  + " ".join(f"{k} {v:.3f}" for k, v in g["per_class_mAP50"].items()))

        # Commit the round: last model, best model, history, then state (in that order, so a crash
        # in between only repeats bookkeeping, never training).
        shutil.copy2(round_pt, global_pt.with_suffix(".pt.tmp"))
        global_pt.with_suffix(".pt.tmp").replace(global_pt)
        if g and g["mAP50_95"] > state["best_mAP50_95"]:
            shutil.copy2(round_pt, out_dir / "global_best.pt")
            state.update(best_mAP50_95=g["mAP50_95"], best_round=rnd)
        history = [h for h in history if h["round"] != rnd] + [{
            "round": rnd, "lr": lr, "global": g, "clients": client_metrics,
            "minutes": round((time.time() - t0) / 60, 2)}]
        _save_json(hist_path, history)
        _write_history_csv(out_dir / "history.csv", history, names)
        state["completed_rounds"] = rnd
        _save_json(state_path, state)
        shutil.rmtree(pending_dir, ignore_errors=True)
        if not args.keep_round_checkpoints and rnd > 1:
            prev = out_dir / f"global_round_{rnd - 1:03d}.pt"
            if prev.exists() and state.get("best_round") != rnd - 1:
                prev.unlink()

    print(f"\nDone. Best global model: round {state['best_round']} "
          f"(mAP50-95 {state['best_mAP50_95']:.4f}) -> {out_dir / 'global_best.pt'}")
    return history


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clients-dir", type=Path, required=True, help="Output of prepare_clients.py")
    ap.add_argument("--init-weights", type=Path, required=True, help="Frozen centralized model (starting point)")
    ap.add_argument("--val-data", type=Path, required=True, help="data.yaml of the global val set")
    ap.add_argument("--out-dir", type=Path, required=True, help="Global models + history (e.g. on Drive)")
    ap.add_argument("--work-dir", type=Path, default=None, help="Local training runs (fast local disk)")
    ap.add_argument("--clients", nargs="*", default=None, help="Subset of clients (default: all)")
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--local-epochs", type=int, default=1)
    ap.add_argument("--imgsz", type=int, default=800)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--val-batch", type=int, default=16)
    ap.add_argument("--lr0", type=float, default=0.002, help="Round-1 learning rate (SGD)")
    ap.add_argument("--lr-schedule", choices=["cos", "const"], default="cos")
    ap.add_argument("--lr-min-ratio", type=float, default=0.1, help="Last-round LR = lr0 * this (cos schedule)")
    ap.add_argument("--mu", type=float, default=0.0, help="FedProx mu (0 = FedAvg)")
    ap.add_argument("--eval-every", type=int, default=1, help="Evaluate the global model every N rounds (0 = never)")
    ap.add_argument("--no-eval-round0", dest="eval_round0", action="store_false",
                    help="Skip scoring the starting model")
    ap.add_argument("--keep-round-checkpoints", action="store_true", help="Keep every global_round_XXX.pt")
    ap.add_argument("--device", default="0", help="'0', '0,1' (multi-GPU) or 'cpu'")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    return ap


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.device not in ("cpu", "mps") and "," not in str(args.device):
        args.device = int(args.device)
    run(args)


if __name__ == "__main__":
    main()
