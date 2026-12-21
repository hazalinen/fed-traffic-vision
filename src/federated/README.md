# Federated learning (Semester 2)

Cross-domain federated learning on the four traffic sources, starting from the frozen centralized
`YOLO11l` model (notebook 06: 92.59% mAP@50, 73.24% mAP@50-95 on the 1,535-frame val set).

| Client | Source |
|---|---|
| `ua_detrac` | UA-DETRAC, East Asian highway CCTV |
| `mio_tcd` | MIO-TCD, North American highway / intersection CCTV |
| `coco2017` | COCO 2017 street scenes |
| `visdrone2019` | VisDrone2019, elevated / aerial views |

Per-client image and box counts are written to `clients_summary.json` by `prepare_clients.py`.

Images never leave a client folder; only model weights are exchanged.

## Files

| File | What it does |
|---|---|
| `prepare_clients.py` | Splits the unified dataset by `source` into one YOLO dataset per client (symlinks, or `--copy`). Writes `clients_summary.json`. |
| `core.py` | Shared code: local training from the global model, FedAvg, FedProx term, saving the global model as a normal Ultralytics checkpoint, evaluation. |
| `simulate.py` | All clients on one machine, one after another. Restart-safe: rerun the same command to continue. |
| `flower_server.py` / `flower_client.py` | Same training over the network with [Flower](https://flower.ai): one server, one client process per source (one GPU each). |

Both ways run the same `core.local_train` and the same averaging, so they give the same result
for the same settings (checked on a small test set).

## One round

1. Each client loads the current global model and trains `--local-epochs` on its own data
   (SGD, constant LR inside the round, the augmentation recipe of notebook 06).
2. The server averages the client weights (EMA weights, the ones Ultralytics saves), weighted by
   each client's number of training images. With `--mu > 0` local training adds the FedProx
   proximal term `mu/2 * ||w - w_global||^2`.
3. The new global model is evaluated on the global val set (mAP50, mAP50-95, per class).

The LR falls from `--lr0` to `--lr0 * --lr-min-ratio` over `--rounds` (cosine); pass the full
number of rounds from the start.

## Single machine (Colab or one lab PC)

```bash
python -m src.federated.prepare_clients --dataset-dir DATA --out-dir CLIENTS
python -m src.federated.simulate --clients-dir CLIENTS --init-weights best.pt \
    --val-data DATA/data.yaml --out-dir runs/fl_fedavg --rounds 10 --local-epochs 1
```

Outputs: `global_best.pt` (best round by mAP50-95), `global_last.pt`, `global_round_000.pt`
(the starting model), `history.csv` / `history.json`. One round takes about as long as one
centralized epoch over all 20,696 frames, plus about a minute of evaluation.

## Several machines (Flower)

Every machine needs the repo, `pip install ultralytics flwr`, the same `best.pt`, and the client
folders it serves (`prepare_clients.py --copy` makes them portable).

```bash
# server (also evaluates the global model if --val-data is given)
python -m src.federated.flower_server --init-weights best.pt --val-data DATA/data.yaml \
    --out-dir runs/fl_flower --rounds 50 --num-clients 4 --address 0.0.0.0:8080

# one per data source, each on its own GPU
python -m src.federated.flower_client --client ua_detrac --clients-dir CLIENTS \
    --init-weights best.pt --server SERVER_IP:8080 --device 0
```

To continue a stopped Flower run, start the server with `--init-weights runs/fl_flower/global_last.pt
--start-round N --total-rounds TOTAL`.
