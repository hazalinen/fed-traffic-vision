"""Run one FL experiment on a single machine without Docker (Windows or Linux).

Does what notebooks/14_fl_deney.ipynb does in Colab: prepares the client split, starts one
SuperLink and one SuperNode per client as local processes, runs the experiment and stops
everything at the end. Clients share the GPU through the GPU lock (one trains at a time).

    python src/federated/run_local.py --exp fedavg/fedavg_r60_s43 --data-root C:/fed-data/unified_traffic_dataset_v6

Interrupted? Run the same command again: it continues from the last finished round.
Results: <out-dir>/<run-name>/rounds.csv and final_model.pt (default out-dir: runs/fl).
"""

from __future__ import annotations

import argparse
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import tomllib
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def tool(name: str) -> str:
    """Path of a Flower command (flower-superlink.exe etc. in the active Python environment)."""
    here = Path(sys.executable).parent
    for cand in (here / name, here / f"{name}.exe", here / "Scripts" / f"{name}.exe"):
        if cand.exists():
            return str(cand)
    found = shutil.which(name)
    if not found:
        raise SystemExit(f"'{name}' not found: run  pip install flwr==1.46.0  in this Python environment")
    return found


def wait_port(port: int, timeout: float = 60) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            socket.create_connection(("127.0.0.1", port), timeout=1).close()
            return True
        except OSError:
            time.sleep(1)
    return False


def toml_value(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    return '"' + str(v).replace("\\", "\\\\").replace('"', '\\"') + '"'


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--exp", required=True, help="experiment name under experiments/, e.g. fedavg/fedavg_r60_s43")
    p.add_argument("--data-root", required=True, help="unzipped unified_traffic_dataset_v6 folder")
    p.add_argument("--out-dir", default=str(REPO / "runs" / "fl"), help="results folder (default runs/fl)")
    p.add_argument("--batch", type=int, default=0, help="0 = from the experiment file (16)")
    p.add_argument("--workers", type=int, default=-1, help="dataloader workers, -1 = default (2)")
    p.add_argument("--max-train-per-client", type=int, default=0, help="quick test only")
    p.add_argument("--rounds", type=int, default=0, help="override num-server-rounds (quick test only)")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--quick", action="store_true",
                   help="laptop check (works on CPU): 1 round, 20 images per client, batch 2, 200-image val")
    args = p.parse_args()

    exp_name = args.exp.removesuffix(".toml").replace("\\", "/").removeprefix("experiments/")
    exp_path = REPO / "experiments" / f"{exp_name}.toml"
    if not exp_path.exists():
        raise SystemExit(f"No such experiment: {exp_path}")
    cfg = tomllib.loads(exp_path.read_text(encoding="utf-8"))
    data_root = Path(args.data_root).resolve()
    if not (data_root / "dataset_metadata.csv").exists():
        raise SystemExit(f"{data_root} has no dataset_metadata.csv (unzip unified_traffic_dataset_v6.zip there)")
    out_dir = Path(args.out_dir).resolve()

    security = exp_name.startswith("security/")
    smoke = exp_name.endswith("/smoke")
    mix = 0.5 if exp_name.startswith("noniid/mix05") else 1.0 if exp_name.startswith("noniid/mix1") else 0.0

    # 1. Client split (same arguments as notebook 14)
    prep = ["--data-root", data_root.as_posix(), "--mix", str(mix)]
    if args.quick:
        args.max_train_per_client = args.max_train_per_client or 20
        args.rounds, args.batch = args.rounds or 1, args.batch or 2
        args.workers = 0 if args.workers < 0 else args.workers
    limit = args.max_train_per_client or (200 if smoke else 500 if security else 0)
    if limit:
        prep += ["--max-train-per-client", str(limit)]
    if security:
        # poisoned copies for the clients the config names (default: mio_tcd_b)
        prep += ["--split-client", "mio_tcd", "--corrupt-clients", str(cfg.get("attack-clients") or "mio_tcd_b")]
    subprocess.run([sys.executable, str(REPO / "src" / "federated" / "prepare_clients.py"), *prep], check=True)
    if args.quick:  # validate on the 200-image val_small list instead of all 1,535 images
        gv = data_root / "clients" / "global_val.yaml"
        gv.write_text(gv.read_text(encoding="utf-8").replace("val: ../images/val", "val: val_small.txt"),
                      encoding="utf-8")
    clients = (["ua_detrac", "mio_tcd_a", "mio_tcd_b", "coco2017", "visdrone2019"] if security
               else ["ua_detrac", "mio_tcd", "coco2017", "visdrone2019"])

    # 2. Run config: experiment file + local paths, always resumable
    cfg.update({"data-root": data_root.as_posix(), "out-dir": out_dir.as_posix(), "resume": True})
    if args.batch:
        cfg["batch"] = args.batch
    if args.workers >= 0:
        cfg["workers"] = args.workers
    if args.rounds:
        cfg["num-server-rounds"] = args.rounds
    if security:
        cfg["min-nodes"] = 5
    if args.quick:
        cfg["run-name"] = cfg["run-name"] + "_quick"
    run_name = cfg["run-name"]
    work = Path(tempfile.gettempdir()) / "fedtraffic_local"
    work.mkdir(exist_ok=True)
    run_toml = work / "run.toml"
    run_toml.write_text("".join(f"{k} = {toml_value(v)}\n" for k, v in cfg.items()), encoding="utf-8")
    print(run_toml.read_text(encoding="utf-8"))

    flwr_home = Path.home() / ".flwr"
    flwr_home.mkdir(exist_ok=True)
    (flwr_home / "config.toml").write_text(
        f'[superlink]\ndefault = "fedtraffic"\n\n[superlink.fedtraffic]\n'
        f'address = "127.0.0.1:{args.port}"\ninsecure = true\n', encoding="utf-8")

    # 3. SuperLink + one SuperNode per client
    env = {**os.environ, "GPU_LOCK_FILE": str(work / "gpu.lock"), "PYTHONUNBUFFERED": "1",
           "FLWR_TELEMETRY_ENABLED": "0", "PYTHONIOENCODING": "utf-8",
           # Flower starts its helper commands (flower-superexec, ...) by name: put this Python
           # environment's script folder first, so it also works without activating the venv.
           "PATH": os.pathsep.join([str(Path(sys.executable).parent), os.environ.get("PATH", "")])}
    log_dir = out_dir / run_name / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    procs: dict[str, subprocess.Popen] = {}

    def start(name: str, cmd: list[str]) -> None:
        procs[name] = subprocess.Popen(cmd, stdout=open(log_dir / f"{name}.log", "a", encoding="utf-8"),
                                       stderr=subprocess.STDOUT, env=env, cwd=str(REPO))

    try:
        start("superlink", [tool("flower-superlink"), "--insecure", "--host", "127.0.0.1",
                            "--port", str(args.port), "--isolation", "subprocess",
                            "--disable-runtime-dependency-installation"])
        if not wait_port(args.port):
            raise SystemExit(f"SuperLink did not start, see {log_dir / 'superlink.log'}")
        for i, c in enumerate(clients):
            yaml = (data_root / "clients" / f"{c}.yaml").as_posix()
            start(c, [tool("flower-supernode"), "--insecure", "--superlink", f"127.0.0.1:{args.port}",
                      "--isolation", "subprocess", "--port", str(9094 + i),
                      "--node-config", f'client-id="{c}" data-config="{yaml}"'])
        time.sleep(10)
        for name, proc in procs.items():
            state = "running" if proc.poll() is None else f"STOPPED ({proc.returncode})"
            print(f"{name:<14} {state}")
            if proc.poll() is not None:
                raise SystemExit(f"{name} stopped, see {log_dir / (name + '.log')}")

        # 4. The experiment (blocks until the last round; progress is streamed here)
        print(f"results: {out_dir / run_name} | logs: {log_dir}", flush=True)
        subprocess.run([tool("flwr"), "run", "src/federated", "fedtraffic", "--stream",
                        "--run-config", str(run_toml)], check=True, cwd=str(REPO), env=env)
        print(f"done: {out_dir / run_name / 'rounds.csv'}, {out_dir / run_name / 'final_model.pt'}")
    finally:
        for proc in procs.values():
            if proc.poll() is None:
                proc.terminate()
        time.sleep(3)
        for proc in procs.values():
            if proc.poll() is None:
                proc.kill()


if __name__ == "__main__":
    main()
