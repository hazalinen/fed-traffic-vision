"""ServerApp: federated training over the traffic-camera clients + central evaluation.

run-config `strategy` selects the aggregation rule:
  fedavg              weighted by number of training images (default)
  fedavg-unweighted   every client counts the same
  krum / multikrum    Byzantine-robust selection (Blanchard et al. 2017); multikrum
                      averages the n - num-malicious most central updates
  median              coordinate-wise median (Yin et al. 2018)
  trimmed-mean        coordinate-wise trimmed mean (trim-beta from each side)
For krum/multikrum, <run>/selection.csv records how many attackers were selected
each round (clients report attacker=1 in their metrics; the strategy does not use it).

After every round the global model is validated on the same fixed 1,535-image
validation set used by the centralized baselines, so FL and centralized results
are directly comparable. One CSV row per round is written to
<out-dir>/<run-name>/rounds.csv (mAP, round time, communication cost).
"""

from __future__ import annotations

import csv
import json
import torch
import os
import time
from pathlib import Path

from collections.abc import Iterable

from flwr.app import ArrayRecord, ConfigRecord, Context, Message, MetricRecord
from flwr.serverapp import Grid, ServerApp
from flwr.serverapp.strategy import FedAvg, FedMedian, FedTrimmedAvg, MultiKrum
from flwr.serverapp.strategy.strategy_utils import aggregate_arrayrecords
import numpy as np

from fedtraffic.task import (
    client_name,
    relative_change,
    arrays_nbytes,
    arrays_to_model,
    build_model,
    decompress_update,
    default_device,
    evaluate,
    gpu_lock,
    model_to_arrays,
    save_checkpoint,
)

app = ServerApp()


def select_multikrum_weights(contents: list, num_malicious: int, num_select: int, out: dict | None = None) -> list:
    """MultiKrum selection that measures distances on learnable weights only.

    Flower's select_multikrum flattens every array, BatchNorm running statistics included.
    Those statistics differ strongly between camera domains (and are large in magnitude),
    so they dominated the distances: the sign-flip attacker (whose BN statistics are honest
    and match its twin client mio_tcd_a) looked "normal" and an honest client was dropped.
    Here BN buffers and integer counters are left out of the distance; the selected
    updates are still aggregated in full.
    """
    key = list(contents[0].array_records.keys())[0]
    n_close = max(1, len(contents) - num_malicious - 2)

    def krum(keep) -> tuple:
        vecs = []
        for c in contents:
            rec = c[key]
            parts = [np.asarray(rec[k].numpy(), dtype=np.float64).ravel() for k in rec.keys()
                     if "running_" not in k and "num_batches_tracked" not in k and keep(k)]
            vecs.append(np.concatenate(parts))
        flat = np.stack(vecs)
        sq = np.square(flat).sum(axis=1)
        d = sq[:, None] + sq[None, :] - 2 * flat @ flat.T
        return [np.sort(row)[1:n_close + 1].sum() for row in d], d

    scores, dist = krum(lambda k: True)  # the selection itself (unchanged)
    if out is not None:  # analysis log only, does not change the selection
        out["scores"], out["dist"] = scores, dist
        # same score on two parts of the model: the class branch of the Detect head (cv3, where a
        # label attack should show) and the rest (backbone, neck, box branch: domain differences)
        try:
            out["score_cls"], _ = krum(lambda k: ".23.cv3." in k)
            out["score_rest"], _ = krum(lambda k: ".23.cv3." not in k)
        except ValueError:  # no cv3 tensors (other model naming): skip the split
            pass
    return [contents[i] for i in np.argsort(scores)[:num_select]]


class LoggedMultiKrum(MultiKrum):
    """MultiKrum that also writes which updates it kept (attackers selected or not)."""

    def __init__(self, *args, log_path: Path, offset: int = 0, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.log_path, self.offset = log_path, offset

    def aggregate_train(self, server_round: int, replies: Iterable[Message]):
        replies = list(replies)
        valid, _ = self._check_and_log_replies(replies, is_train=True)
        if valid:
            contents = [m.content for m in valid]
            info: dict = {}
            selected = select_multikrum_weights(contents, self.num_malicious_nodes, self.num_nodes_to_select, info)
            kept = {id(c) for c in selected}
            flags, names = [], []
            for c in contents:
                mr = next(iter(c.metric_records.values()))
                flags.append(float(mr["attacker"]) if "attacker" in mr else 0.0)
                names.append(client_name(mr["client-code"]) if "client-code" in mr else "unknown")
            row = {
                "round": server_round + self.offset,
                "replies": len(contents),
                "selected": len(kept),
                "attackers_in_replies": int(sum(flags)),
                "attackers_selected": int(sum(f for c, f in zip(contents, flags) if id(c) in kept)),
                "dropped": ";".join(sorted(n for c, n in zip(contents, names) if id(c) not in kept)),
            }
            new = not self.log_path.exists()
            if not new and "dropped" not in self.log_path.read_text(encoding="utf-8").split("\n", 1)[0]:
                row.pop("dropped")  # resumed run whose log was started without this column
            with open(self.log_path, "a", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(row))
                if new:
                    w.writeheader()
                w.writerow(row)
            self._log_scores(row["round"], names, flags, [id(c) in kept for c in contents], info)
            print(f"[server] krum round {row['round']}: kept {row['selected']}/{row['replies']}, "
                  f"attackers kept {row['attackers_selected']}/{row['attackers_in_replies']}, dropped {row.get('dropped', '?')}", flush=True)
            arrays = aggregate_arrayrecords(selected, self.weighted_by_key)
            metrics = self.train_metrics_aggr_fn(selected, self.weighted_by_key)
            return arrays, metrics
        return None, None


    def _log_scores(self, rnd: int, names: list, flags: list, kept: list, info: dict) -> None:
        """krum_scores.csv: one row per client and round (Krum score = sum of squared distances to
        its closest neighbours; the highest scores are dropped) plus its squared distance to every
        other client, so it can be checked why a client was kept or dropped."""
        if "scores" not in info:
            return
        path = self.log_path.with_name("krum_scores.csv")
        rows = []
        for i, n in enumerate(names):
            row = {"round": rnd, "client": n, "attacker": int(flags[i]), "kept": int(kept[i]),
                   "score": f"{info['scores'][i]:.6g}"}
            for part in ("score_cls", "score_rest"):
                if part in info:
                    row[part] = f"{info[part][i]:.6g}"
            for j, m in enumerate(names):
                row[f"d2_{m}"] = f"{max(float(info['dist'][i][j]), 0.0):.6g}"
            rows.append(row)
        new = not path.exists()
        with open(path, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            if new:
                w.writeheader()
            w.writerows(rows)


def make_strategy(rc, min_nodes: int, run_dir: Path, offset: int) -> FedAvg:
    name = str(rc.get("strategy", "fedavg"))
    common = dict(
        fraction_train=1.0,
        fraction_evaluate=0.0,      # evaluation is done centrally, not on clients
        min_train_nodes=min_nodes,
        min_available_nodes=min_nodes,
    )
    f = int(rc.get("num-malicious", 1))
    if name == "fedavg":
        return FedAvg(**common)
    if name == "fedavg-unweighted":
        return FedAvg(**common, weighted_by_key="unit-weight")
    if name in ("krum", "multikrum"):
        if min_nodes < 2 * f + 3:
            raise ValueError(f"{name} needs at least 2*num-malicious+3 = {2 * f + 3} clients, min-nodes={min_nodes}")
        select = 1 if name == "krum" else min_nodes - f
        if offset == 0 and (run_dir / "selection.csv").exists():
            (run_dir / "selection.csv").unlink()
        if offset == 0 and (run_dir / "krum_scores.csv").exists():
            (run_dir / "krum_scores.csv").unlink()
        return LoggedMultiKrum(**common, num_malicious_nodes=f, num_nodes_to_select=select,
                               log_path=run_dir / "selection.csv", offset=offset)
    if name == "median":
        return FedMedian(**common)
    if name == "trimmed-mean":
        return FedTrimmedAvg(**common, beta=float(rc.get("trim-beta", 0.2)))
    raise ValueError(f"unknown strategy '{name}'")

def add_decompression(strategy: FedAvg, stats: dict) -> FedAvg:
    """Make any strategy accept compressed client updates (run-config `compression`).

    Remembers the global model sent each round, turns every reply back into FP32 weights
    before the strategy (FedAvg, Krum, Median, ...) sees it, and records the real upload size.
    """
    configure_train, aggregate_train = strategy.configure_train, strategy.aggregate_train

    def configure(server_round, arrays, config, grid):
        stats["global"] = arrays.to_torch_state_dict()
        return configure_train(server_round, arrays, config, grid)

    def aggregate(server_round, replies):
        replies = list(replies)
        upload, ok = 0.0, 0
        for m in replies:
            if m.has_error():
                continue
            ok += 1
            upload += float(m.content["metrics"].get("upload-bytes", 0.0))
            m.content["arrays"] = decompress_update(stats["global"], m.content["arrays"])
        stats["upload_mb"] = upload / 1e6
        stats["clients"] = ok
        result = aggregate_train(server_round, replies)
        try:  # diagnostics: how far the aggregated model moved from the global model of this round
            agg = result[0]
            if agg is not None:
                ch = relative_change(stats["global"], agg.to_torch_state_dict())
                print(f"[server] round {server_round} aggregate change: weights {ch['weights']:.2e}, "
                      f"bn {ch['bn']:.2e}", flush=True)
        except Exception as e:  # never let a log line stop training
            print(f"[server] round {server_round} aggregate change: n/a ({e})", flush=True)
        return result

    strategy.configure_train, strategy.aggregate_train = configure, aggregate
    return strategy


CSV_FIELDS = [
    "round", "map50", "map50_95", "precision", "recall",
    "round_seconds", "elapsed_seconds", "model_mb", "comm_mb_round", "comm_mb_total", "clients",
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

    csv_path = run_dir / "rounds.csv"
    latest_path = run_dir / "latest.pt"  # global model after the last finished round
    clock = {"start": time.time(), "last": time.time(), "comm_total": 0.0, "elapsed0": 0.0}
    comp_stats: dict = {}

    # Resume after a Colab disconnect: continue from latest.pt instead of round 0.
    offset = 0
    if bool(rc.get("resume", False)) and latest_path.exists():
        ckpt = torch.load(latest_path, map_location="cpu", weights_only=False)
        offset = int(ckpt["round"])
        initial = model_to_arrays(ckpt["model"])
        with open(csv_path, newline="", encoding="utf-8") as f:
            done = [r for r in csv.DictReader(f) if int(r["round"]) <= offset]
        with open(csv_path, "w", newline="", encoding="utf-8") as f:  # drop rows after the checkpoint
            w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            w.writeheader()
            w.writerows(done)
        if done:
            clock["comm_total"] = float(done[-1]["comm_mb_total"])
            clock["elapsed0"] = float(done[-1]["elapsed_seconds"])
        print(f"[server] RESUMING after round {offset}", flush=True)
    else:
        initial = model_to_arrays(build_model(base_weights))
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=CSV_FIELDS).writeheader()

    rounds_left = num_rounds - offset
    if rounds_left <= 0:
        print(f"[server] all {num_rounds} rounds already done", flush=True)
        return
    model_mb = arrays_nbytes(initial) / 1e6
    print(f"[server] model size {model_mb:.2f} MB, rounds {offset + 1}..{num_rounds}, "
          f"{min_nodes} clients, strategy={rc.get('strategy', 'fedavg')}, "
          f"attack={rc.get('attack', 'none')} on [{rc.get('attack-clients', '')}], "
          f"compression={rc.get('compression', 'none')}, transfer={rc.get('transfer-layers', 'all')}, "
          f"dropout={rc.get('drop-prob', 0.0)} on [{rc.get('drop-clients', '')}]", flush=True)

    def central_evaluate(server_round: int, arrays: ArrayRecord) -> MetricRecord | None:
        if server_round == 0 and offset > 0:
            return None  # starting point was already evaluated before the disconnect
        server_round += offset
        now = time.time()
        round_seconds = now - clock["last"] if server_round > 0 else 0.0
        # Each round: FP32 global model down to every client + (possibly compressed) updates back up.
        upload_mb = comp_stats.pop("upload_mb") if "upload_mb" in comp_stats else min_nodes * model_mb
        clients = comp_stats.pop("clients", 0 if server_round == 0 else min_nodes)
        comm_round = min_nodes * model_mb + upload_mb if server_round > 0 else 0.0
        clock["comm_total"] += comm_round

        with gpu_lock(lock_file):
            model = arrays_to_model(arrays, base_weights)
            m = evaluate(model, val_yaml, imgsz=int(rc["imgsz"]), batch=int(rc["batch"]),
                         workers=int(rc["workers"]), device=device, project=str(run_dir))

        row = {
            "round": server_round, **{k: round(v, 5) for k, v in m.items()},
            "round_seconds": round(round_seconds, 1),
            "elapsed_seconds": round(clock["elapsed0"] + now - clock["start"], 1),
            "model_mb": round(model_mb, 2),
            "comm_mb_round": round(comm_round, 2),
            "comm_mb_total": round(clock["comm_total"], 2),
            "clients": clients,   # clients whose update was used (fewer = dropouts)
        }
        with open(csv_path, "a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=CSV_FIELDS).writerow(row)
        if server_round > 0:
            torch.save({"model": model, "round": server_round}, latest_path)
        print(f"[server] round {server_round}: mAP50={m['map50']:.4f} "
              f"mAP50-95={m['map50_95']:.4f} ({round_seconds:.0f}s)", flush=True)
        clock["last"] = time.time()  # evaluation time is not counted as round time
        return MetricRecord(m)

    strategy = add_decompression(make_strategy(rc, min_nodes, run_dir, offset), comp_stats)
    result = strategy.start(
        grid=grid,
        initial_arrays=initial,
        num_rounds=rounds_left,
        timeout=float(rc["round-timeout"]),
        train_config=ConfigRecord({"round-offset": offset}),
        evaluate_fn=central_evaluate,
    )

    final_path = save_checkpoint(arrays_to_model(result.arrays, base_weights), run_dir / "final_model.pt")
    print(f"[server] done. metrics: {csv_path}  model: {final_path}", flush=True)
