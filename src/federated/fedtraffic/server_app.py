"""ServerApp: FedAvg over the 4 traffic-camera clients + central evaluation.

After every round the global model is validated on the same fixed 1,535-image
validation set used by the centralized baselines, so FL and centralized results
are directly comparable. One CSV row per round is written to
<out-dir>/<run-name>/rounds.csv (mAP, round time, communication cost).
"""

from __future__ import annotations

import csv
import json
import os
import time
from pathlib import Path

from flwr.app import ArrayRecord, Context, MetricRecord
from flwr.serverapp import Grid, ServerApp
from flwr.serverapp.strategy import FedAvg

from fedtraffic.task import (
    arrays_nbytes,
    arrays_to_model,
    build_model,
    default_device,
    evaluate,
    gpu_lock,
    model_to_arrays,
    save_checkpoint,
)

app = ServerApp()

CSV_FIELDS = [
    "round", "map50", "map50_95", "precision", "recall",
    "round_seconds", "elapsed_seconds", "model_mb", "comm_mb_round", "comm_mb_total",
]


@app.main()
def main(grid: Grid, context: Context) -> None:
    rc = context.run_config
    num_rounds = int(rc["num-server-rounds"])
    min_nodes = int(rc["min-nodes"])
    base_weights = str(rc["base-weights"])
    run_dir = Path(str(rc["out-dir"])) / str(rc["run-name"])
    run_dir.mkdir(parents=True, exist_ok=True)
    val_yaml = str(Path(str(rc["data-root"])) / "clients" / "global_val.yaml")
    lock_file = os.environ.get("GPU_LOCK_FILE")
    device = default_device()

    (run_dir / "run_config.json").write_text(json.dumps(dict(rc), indent=2, default=str))

    initial = model_to_arrays(build_model(base_weights))
    model_mb = arrays_nbytes(initial) / 1e6
    print(f"[server] model size {model_mb:.2f} MB, {num_rounds} rounds, {min_nodes} clients", flush=True)

    csv_path = run_dir / "rounds.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        csv.DictWriter(f, fieldnames=CSV_FIELDS).writeheader()

    clock = {"start": time.time(), "last": time.time(), "comm_total": 0.0}

    def central_evaluate(server_round: int, arrays: ArrayRecord) -> MetricRecord:
        now = time.time()
        round_seconds = now - clock["last"] if server_round > 0 else 0.0
        # Each round: global model down to every client + trained model back up.
        comm_round = 2 * min_nodes * model_mb if server_round > 0 else 0.0
        clock["comm_total"] += comm_round

        with gpu_lock(lock_file):
            model = arrays_to_model(arrays, base_weights)
            m = evaluate(model, val_yaml, imgsz=int(rc["imgsz"]), batch=int(rc["batch"]),
                         workers=int(rc["workers"]), device=device, project=str(run_dir))

        row = {
            "round": server_round, **{k: round(v, 5) for k, v in m.items()},
            "round_seconds": round(round_seconds, 1),
            "elapsed_seconds": round(now - clock["start"], 1),
            "model_mb": round(model_mb, 2),
            "comm_mb_round": round(comm_round, 2),
            "comm_mb_total": round(clock["comm_total"], 2),
        }
        with open(csv_path, "a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=CSV_FIELDS).writerow(row)
        print(f"[server] round {server_round}: mAP50={m['map50']:.4f} "
              f"mAP50-95={m['map50_95']:.4f} ({round_seconds:.0f}s)", flush=True)
        clock["last"] = time.time()  # evaluation time is not counted as round time
        return MetricRecord(m)

    strategy = FedAvg(
        fraction_train=1.0,
        fraction_evaluate=0.0,      # evaluation is done centrally, not on clients
        min_train_nodes=min_nodes,
        min_available_nodes=min_nodes,
    )
    result = strategy.start(
        grid=grid,
        initial_arrays=initial,
        num_rounds=num_rounds,
        timeout=float(rc["round-timeout"]),
        evaluate_fn=central_evaluate,
    )

    final_path = save_checkpoint(arrays_to_model(result.arrays, base_weights), run_dir / "final_model.pt")
    print(f"[server] done. metrics: {csv_path}  model: {final_path}", flush=True)
