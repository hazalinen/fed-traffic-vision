# YOLO11l federated learning results (v6 data, 800 px, 1,535-image global val)

| Method | mAP50 | mAP50-95 | Source |
|---|---|---|---|
| Centralized (notebook 06, 60 epochs) | 0.9259 | 0.7324 | notebook 06 |
| FedAvg, 60 rounds x 1 local epoch, seed 42 (batch 4, RTX 3060 Ti) | 0.8817 | 0.6794 | `fedavg_r60_s42/rounds.csv` |
| FedAvg IID (`noniid/mix1`), 60 rounds, seed 42 (batch 16, Colab L4) | 0.9305 | 0.7313 | `noniid_mix1/rounds.csv` |
| FedAvg half IID (`noniid/mix05`), 60 rounds, seed 42 (batch 16, Colab L4); last-10 mean 0.9350 | 0.9347 | 0.7310 | `noniid_mix05/rounds.csv` |
| FedAvg + int8 upload compression (`compression/int8`), 60 rounds, seed 42 (batch 16, Colab L4); 507.5 MB/round vs 812 MB | 0.8964 | 0.6978 | `compression_int8/rounds.csv` |
| FedAvg + fp16 upload (`compression/fp16`), 60 rounds, seed 42 (batch 16, Colab L4); 609.0 MB/round vs 812 MB | 0.8981 | 0.6999 | `compression_fp16/rounds.csv` |
| FedAvg, only neck + head trained and sent (`compression/neck_head`), 60 rounds, seed 42 (batch 16, Colab L4); 606.2 MB/round vs 812 MB, ~360 s/round vs ~500 s; last-10 mean 0.9058 | 0.9078 | 0.7014 | `compression_neck_head/rounds.csv` |
| Local only, mean of 4 clients (epoch 60) | 0.5950 | 0.4391 | `local_baseline_e60/summary.csv` |

Local baseline: each client trains alone for 60 epochs, no early stopping; `last` = epoch 60 (the local
model), `best` = best validation epoch (an early epoch, mostly COCO-pretrained knowledge).
UA-DETRAC has no motorcycle labels, hence 0.0 for that class.

## Client robustness (5 clients, MIO-TCD split in two, 500 images per client, 60 rounds)

Compare runs by the mean of the last 10 rounds (single rounds swing about ±1 point with this little data).

**The runs below (v1) are not valid.** With 500 images per client a round has only ~8 optimizer steps, and
Ultralytics starts a fresh AMP GradScaler (loss scale 65536) on every `yolo.train()` call. YOLO gradients
overflow at that scale, so every step of every round was skipped: only BatchNorm statistics changed
(diagnostic run: aggregate weight change 1e-5 per round, BatchNorm 5e-2), the weights never learned, and
no attack could have an effect. Fixed with `amp-carry = true` (the loss scale is carried between rounds);
the security runs are repeated as `*_v2`.

### v2 (fixed, weights learn)

| Run | mAP50 (last 10 mean) | mAP50 (round 60) | mAP50-95 (round 60) | Source |
|---|---|---|---|---|
| FedAvg, no attack | 0.8577 | 0.8594 | 0.6577 | Colab output (rounds.csv not yet added) |
| FedAvg, sign-flip x10 on mio_tcd_b (stopped at round 20, T4 batch 8; collapsed, round-1 mAP50 0.1183, round 17 0.0000) | 0.0490 | 0.0144 (r20) | 0.0103 (r20) | `sec_fedavg_signflip_v2/rounds.csv` |
| MultiKrum (distances on learnable weights), sign-flip x10 on mio_tcd_b; attacker excluded in 60/60 rounds | 0.8286 | 0.8317 | 0.6310 | `sec_multikrum_signflip_v3/rounds.csv`, `selection.csv` |

### v1 (invalid, kept for the record)

| Run | mAP50 (last 10 mean) | mAP50 (round 60) | Source |
|---|---|---|---|
| FedAvg, no attack | 0.7452 | 0.7457 | `sec_fedavg_clean/rounds.csv` |
| FedAvg, sign-flip x10 on mio_tcd_b (no visible harm) | 0.7569 | 0.7587 | rounds.csv not yet added |
| FedAvg, label-noise on mio_tcd_b (no visible harm) | 0.7469 | 0.7450 | rounds.csv not yet added |
