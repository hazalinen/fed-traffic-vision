# YOLO11l federated learning results (v6 data, 800 px, 1,535-image global val)

## Summary (status 31 December 2026)

All numbers are mAP50 on the same global **validation** set (1,535 images, 4 classes; UA-DETRAC 635, MIO-TCD
600, COCO 300 images; **no VisDrone images**, VisDrone is measured separately on its official val set in
notebook 16) unless marked as test.
The centralized checkpoint (`best.pt`) and the training recipe were chosen on this set; federated numbers are
the round-60 model (or the last-10-round mean), not a best round. Differences of about 1 point are not
evidence that one run is better. Every finished model was also evaluated once on the held-out test split
(`images/test`, UA-DETRAC test sequences, never used by any run; notebook 15), and on each source separately
(notebook 16, [`per_source/`](per_source/README.md)).
Setup: YOLO11l (COCO-pretrained), Flower, 4 clients (one per dataset: UA-DETRAC, MIO-TCD, COCO 2017,
VisDrone2019), 60 rounds x 1 local epoch, batch 16, unless stated otherwise. Network scenarios: 5 rounds
each. Security runs: 5 clients (MIO-TCD split in two), 500 images per client, 60 rounds.

- **Federated vs. centralized vs. local (main result).** Clients training alone reach 59.50 on average,
  centralized training 92.59. FedAvg on the natural Non-IID split reaches **89.31 ± 0.46** (round 60,
  seeds 43-45, batch 16), so federation closes about 90% of the gap without sharing any image. On the
  independent test set: FedAvg 94.81 ± 2.25 (seeds 43-45), centralized 96.14; the spread between seeds
  comes almost only from the truck class (628 test boxes). The earlier seed-42 run (batch 4) reached 88.17
  on validation and 95.86 on test.
- **Per source.** Each local model is good on its own source but drops to 10-40 on COCO, MIO-TCD and
  VisDrone when trained elsewhere (UA-DETRAC is easy for all models, 77-91). FedAvg reaches 69-97 on every
  source (mean 82.7, centralized 86.1). On its own source a local model is about as good as FedAvg or
  better; the gain from FL is one model that works on all sources.
- **Data heterogeneity.** With IID data (`mix1`, 93.05) or half-IID data (`mix05`, 93.47) FedAvg matches
  the centralized model. The gap to centralized comes from Non-IID data, not from federation itself. The
  unweighted average reaches 90.80.
- **Communication.** int8 upload cuts traffic per round by 37.5% (812 to 507.5 MB) at 89.64; fp16 and
  training/sending only neck + head cut it by about 25% at 89.81 and 90.78, all at least as high as the
  uncompressed batch-16 runs on validation. On test they are 0.6-2.4 points below the 3-seed FedAvg mean,
  mostly in the truck class.
- **Network conditions (Docker + tc netem).** Delay, bandwidth limits and 2% packet loss do not change
  accuracy (84.6-85.3 after 5 rounds for all 7 scenarios); they make each round 17-56% slower. One slow
  client (straggler) doubles the round time (+99%), because FedAvg waits for the slowest client.
- **30% client dropout.** On average 2.88 of 4 clients take part per round; training still converges
  (89.16 at round 60, test 94.92). Rounds with a single client drop sharply and the next full round recovers.
- **Security, model poisoning (sign-flip x10, last-10 mean).** One attacker collapses FedAvg (near 0).
  MultiKrum excludes the attacker in 60 of 60 rounds (82.86, FedAvg without attack 85.77); median also
  stops the collapse but stays lower (69.69), and trimmed mean (beta 0.2) lower still (62.10). Without an
  attack MultiKrum costs 5.5 points (80.32), because it always drops one client, an honest one. Median has no
  such cost: without an attack it reaches 88.65, 2.9 points above FedAvg (one run; we did not test why). Trimmed mean
  without an attack reaches 88.17, also above FedAvg (one run). With **two** attackers (2 of 5) both collapse: MultiKrum
  (f = 1) drops one attacker and keeps the other (16.58), median falls to 8.82.
- **Security, data poisoning (label-flip, label-noise).** MultiKrum does not detect these attackers: it keeps
  them in 60 of 60 rounds and drops the honest coco2017 client, whose data differ most from the others,
  ending **below plain FedAvg** (label-flip 74.22 vs 80.29; label-noise 78.21 vs 83.25, repeated with seed 43:
  78.63 vs 84.05). Trimmed mean (82.67) and median (81.91) do best against label-flip. The order of FedAvg
  and MultiKrum is the same on the test set.
- **Why MultiKrum drops coco2017 (label-flip, seed 43 repeat, `krum_scores.csv`).** The repeat gives the same
  picture: attacker kept 60/60, coco2017 dropped 59/60 (ua_detrac once, round 2), last-10 mean 74.46. The
  log splits each client's Krum score into the class branch of the detection head (`model.23.cv3`, `score_cls`)
  and the rest of the model (`score_rest`). coco2017 has the largest `score_rest` in 60/60 rounds: its update is
  far from the others in the feature layers, where the image domain shows. The attacker has the largest
  absolute `score_cls` in only 26/60 rounds (coco2017 29/60), so the class branch alone would not single it
  out. Its update is, however, more concentrated in the class branch: `score_cls / score` is 8.7% for the
  attacker vs 4.0-5.1% for honest clients, highest for the attacker in 51/60 rounds, and its `score_cls` is
  1.2-3.7x that of its twin mio_tcd_a in every round. This ratio was chosen after looking at the data, from one
  run, and no aggregation was run with it, so it is a lead, not a tested defence.
- **Label-flip attacker with no twin (VisDrone as attacker).** MultiKrum still keeps the attacker (60/60) and
  drops coco2017 (60/60); last-10 mean 76.68 (not comparable with the mio_tcd_b runs: another client is
  poisoned, and there is no FedAvg run with this attacker). So the attacker does not escape only because
  mio_tcd_a looks like it: coco2017 is simply the farthest update (largest `score_rest` in 60/60 rounds), and
  a label-flip update is not far enough to stand out on the whole model. In both runs with the score log the
  class branch points at the attacker mainly early on: largest absolute `score_cls` in rounds 1-30 for the
  attacker in 24/30 (mio_tcd_b, seed 43) and 29/30 (VisDrone), in rounds 31-60 for coco2017 in 28/30 and 23/30.
  The attacker's class-branch share is the highest in 51/60 and 45/60 rounds (VisDrone 12.3% vs 2.8-4.2%
  honest). Note: in `krum_scores.csv` the `d2_*` columns follow the row order of each round, not the names
  in the header (the analysis above does not use them).

| Method | mAP50 | mAP50-95 | Source |
|---|---|---|---|
| Centralized (notebook 06, 60 epochs) | 0.9259 | 0.7324 | notebook 06 |
| FedAvg, 60 rounds x 1 local epoch, seed 42 (batch 4, RTX 3060 Ti) | 0.8817 | 0.6794 | `fedavg_r60_s42/rounds.csv` |
| FedAvg, 60 rounds x 1 local epoch, **seed 43** (batch 16, Colab L4); last-10 mean 0.8919 | 0.8981 | 0.6944 | `fedavg_r60_s43/rounds.csv` |
| FedAvg, 60 rounds x 1 local epoch, **seed 45** (batch 16, Colab; ~810 s/round); last-10 mean 0.8880 | 0.8923 | 0.6835 | `fedavg_r60_s45/rounds.csv` |
| FedAvg, 60 rounds x 1 local epoch, **seed 44** (batch 16, Colab; ~805 s/round); last-10 mean 0.8850 | 0.8889 | 0.6796 | `fedavg_r60_s44/rounds.csv` |
| **FedAvg, seeds 43-45 (batch 16), mean ± std** | **0.8931 ± 0.0046** (last-10 mean 0.8883 ± 0.0034) | **0.6858 ± 0.0077** | |
| FedAvg IID (`noniid/mix1`), 60 rounds, seed 42 (batch 16, Colab L4) | 0.9305 | 0.7313 | `noniid_mix1/rounds.csv` |
| FedAvg half IID (`noniid/mix05`), 60 rounds, seed 42 (batch 16, Colab L4); last-10 mean 0.9350 | 0.9347 | 0.7310 | `noniid_mix05/rounds.csv` |
| FedAvg non-IID, unweighted average (`noniid/mix0_unweighted`, every client counts equally), 60 rounds, seed 42 (batch 16, Colab L4); last-10 mean 0.9062 | 0.9080 | 0.7079 | `noniid_mix0_unweighted/rounds.csv` |
| FedAvg, 30% client dropout per round (`network/dropout_p30`), 60 rounds, seed 42 (batch 16, Colab L4); last-10 mean 0.8764 | 0.8916 | 0.6791 | `dropout_p30/rounds.csv` |
| FedAvg + int8 upload compression (`compression/int8`), 60 rounds, seed 42 (batch 16, Colab L4); 507.5 MB/round vs 812 MB | 0.8964 | 0.6978 | `compression_int8/rounds.csv` |
| FedAvg + fp16 upload (`compression/fp16`), 60 rounds, seed 42 (batch 16, Colab L4); 609.0 MB/round vs 812 MB | 0.8981 | 0.6999 | `compression_fp16/rounds.csv` |
| FedAvg, only neck + head trained and sent (`compression/neck_head`), 60 rounds, seed 42 (batch 16, Colab L4); 606.2 MB/round vs 812 MB, ~360 s/round vs ~500 s; last-10 mean 0.9058 | 0.9078 | 0.7014 | `compression_neck_head/rounds.csv` |
| Local only, mean of 4 clients (epoch 60) | 0.5950 | 0.4391 | `local_baseline_e60/summary.csv` |

Local baseline: each client trains alone for 60 epochs, no early stopping; `last` = epoch 60 (the local
model), `best` = best validation epoch (an early epoch, mostly COCO-pretrained knowledge).
UA-DETRAC has no motorcycle labels, hence 0.0 for that class.

## Experiment settings and limitations

**Training settings (centralized vs. federated)**

| Setting | Centralized (notebook 06) | Federated (`src/federated/pyproject.toml`) |
|---|---|---|
| Model and start | YOLO11l, COCO-pretrained `yolo11l.pt` | same `yolo11l.pt`, head re-initialised for 4 classes |
| Image size | 800 | 800 |
| Training length | 60 epochs (early stopping, patience 15) | 60 rounds x 1 local epoch per client (no early stopping) |
| Batch | 16 (8 on GPUs under 22 GB) | 16; the main run `fedavg_r60_s42` used 4 (8 GB GPU) |
| Optimizer | SGD, lr0 0.01 (chosen by Ultralytics `optimizer=auto`), cosine decay | SGD, lr0 0.01, momentum 0.937, linear decay to 0.0001 over the rounds |
| Augmentation and loss gains | mosaic 1.0, mixup 0.15, copy-paste 0.25, scale 0.6, hsv-v 0.5, cls 0.8, box 7.5 | same values |
| Data | all four sources pooled | each client trains only on its own source |
| Seed | 42 | 42; FedAvg baseline repeated with 43, 44, 45 |

Differences that remain: batch size of the first run `fedavg_r60_s42` (4 vs 16; seeds 43-45 use 16),
learning-rate schedule (cosine vs linear over rounds) and early stopping.

**How the federated system runs.** The server (Flower SuperLink) and every client (one Flower SuperNode per
data source) are separate processes that exchange model weights only over gRPC; no image leaves its
client. All processes run on one machine and the clients share its GPU in turn (a GPU lock), so this is a
federated learning experiment on one host, not a measurement on physically separate devices. The network
scenarios put each client in its own Docker container and shape its link with `tc netem` (delay,
bandwidth, loss) to emulate real connections.

**Communication cost (`comm_mb_round`).** Per round: the server sends the full FP32 model to every client
(4 x 101.5 MB) plus every client uploads its update (4 x 101.5 MB without compression), so 812 MB. Upload
compression changes only the upload: fp16 halves it (609.0 MB/round), int8 sends the update (trained minus
global weights) as int8 with one FP32 scale per tensor (507.5 MB/round). `neck_head` freezes the backbone
and sends only neck and head weights.

**MultiKrum.** f = 1 (one assumed attacker, needs at least 2f + 3 = 5 clients). Each update gets a score =
sum of squared distances to its n - f - 2 nearest other updates; the n - f = 4 updates with the lowest
scores are averaged. Distances use learnable weights only (BatchNorm running statistics are left out
because they differ strongly between camera domains). The algorithm does not know which client is the
attacker; `selection.csv` logs which clients it kept in every round. Because it always drops f = 1 update,
it drops an honest client when there is no attacker.

**Attacks (security runs, client `mio_tcd_b`).** Sign-flip: the client sends global - 10 x (its update), so it pushes the
model the wrong way (learnable weights only). Label-flip: car <-> truck and motorcycle <-> bus in its labels. Label-noise:
50% of its boxes get a random wrong class.

**Local-only baseline (59.50).** Each of the 4 clients trains alone for 60 epochs on its own data; each
final model is evaluated on the same global validation set and the 4 mAP50 values are averaged
(48.26, 67.34, 67.39, 55.03; `local_baseline_e60/summary.csv`). It is a mean of four models, not one model.

**Class mapping to the 4 classes**

| Source | car | motorcycle | bus | truck |
|---|---|---|---|---|
| UA-DETRAC | car, van | (none labelled) | bus | others |
| MIO-TCD | car, work_van, pickup_truck | motorcycle | bus | single_unit_truck, articulated_truck |
| COCO 2017 | car | motorcycle | bus | truck |
| VisDrone2019 | car, van | motor | bus | truck |

**Limitations**
- One seed per experiment (seed 42), except the FedAvg baseline (seeds 43, 44, 45) and the label-noise
  security pair (seeds 42, 43). Differences under about 1 point should not be read as real differences.
- The independent test set comes from one source (UA-DETRAC official test sequences, separate from the
  training sequences) and has no motorcycles; it does not show generalisation to the other three sources.
- Network scenarios run 5 rounds each: they measure round time, not long-term accuracy.
- Security runs use one attacker (two in the `2att` runs) and 500 images per client, so their absolute mAP50 is lower than the
  full-data runs and should only be compared with each other.

## Independent test set (UA-DETRAC test sequences)

`images/test`: 2,397 images, all from the official UA-DETRAC test sequences (car 20,812 boxes, bus 2,199,
truck 628, motorcycle 0). No run used it for training, validation or model selection; each model is
evaluated once (imgsz 800, conf 0.001, IoU 0.7, Ultralytics 8.4.239). Metadata count = file count, test-set
SHA-256 `3a914c723f27aa77548db23e0bf557849c1c9a9af8e79b1e850574d83ea92170` (checked: identical in the
CSVs of all three team members who ran the evaluation). Because the set comes
from one source and has no motorcycles, it measures generalisation to unseen UA-DETRAC scenes, not to all
four sources. mAP is the mean over the three classes present.

| Model | mAP50 | mAP50-95 | AP50 car | AP50 bus | AP50 truck |
|---|---|---|---|---|---|
| Centralized `best.pt` (best validation epoch) | 0.9614 | 0.7948 | 0.9638 | 0.9757 | 0.9445 |
| Centralized `last.pt` (epoch 60) | 0.9625 | 0.7944 | 0.9635 | 0.9756 | 0.9486 |
| **FedAvg, 4 clients, full data, round 60 (`fedavg_r60_s42`, batch 4)** | **0.9586** | **0.7792** | 0.9675 | 0.9815 | 0.9267 |
| FedAvg, 4 clients, full data, round 60, **seed 43** (`fedavg_r60_s43`, batch 16) | 0.9224 | 0.7603 | 0.9611 | 0.9764 | 0.8297 |
| FedAvg, 4 clients, full data, round 60, **seed 44** (`fedavg_r60_s44`, batch 16) | 0.9641 | 0.7831 | 0.9638 | 0.9795 | 0.9489 |
| FedAvg, 4 clients, full data, round 60, **seed 45** (`fedavg_r60_s45`, batch 16) | 0.9579 | 0.7840 | 0.9630 | 0.9768 | 0.9339 |
| **FedAvg, seeds 43-45 (batch 16), mean ± std** | **0.9481 ± 0.0225** | **0.7758 ± 0.0134** | – | – | – |
| FedAvg, 30% client dropout (`dropout_p30`), batch 16 | 0.9492 | 0.7750 | 0.9618 | 0.9808 | 0.9049 |
| FedAvg half IID (`noniid_mix05`), batch 16 | 0.9599 | 0.7990 | – | – | – |
| FedAvg + int8 upload (`comp_int8`), batch 16 | 0.9384 | 0.7788 | 0.9630 | 0.9770 | 0.8751 |
| FedAvg + fp16 upload (`comp_fp16`), batch 16 | 0.9419 | 0.7778 | 0.9631 | 0.9795 | 0.8830 |
| FedAvg, only neck + head sent (`transfer_neck_head`), batch 16 | 0.9240 | 0.7624 | 0.9609 | 0.9710 | 0.8401 |
| FedAvg non-IID, unweighted average (`noniid_mix0_unweighted`), batch 16 | 0.9534 | 0.7856 | – | – | – |
| Security, FedAvg no attack (5 clients, 500 img/client) | 0.9179 | 0.7575 | 0.9591 | 0.9797 | 0.8150 |
| Security, MultiKrum no attack | 0.9093 | 0.7489 | 0.9596 | 0.9799 | 0.7883 |
| Security, MultiKrum vs sign-flip x10 | 0.9255 | 0.7620 | 0.9601 | 0.9721 | 0.8442 |
| Security, FedAvg vs label-noise (50% wrong classes on one client) | 0.9197 | 0.7550 | – | – | – |
| Security, FedAvg vs label-flip (car <-> truck, motorcycle <-> bus on one client) | 0.9310 | 0.7636 | – | – | – |
| Security, MultiKrum vs label-flip | 0.9180 | 0.7510 | – | – | – |
| Security, trimmed mean (beta 0.2) vs label-flip | 0.9086 | 0.7333 | 0.9596 | 0.9758 | 0.7905 |
| Security, median vs label-flip | 0.9206 | 0.7444 | 0.9576 | 0.9729 | 0.8311 |
| Security, MultiKrum vs label-noise | 0.9046 | 0.7408 | – | – | – |
| Security, coordinate-wise median vs sign-flip x10 | 0.8498 | 0.6795 | – | – | – |
| Security, FedAvg vs label-noise, **seed 43** | 0.9260 | 0.7619 | 0.9609 | 0.9772 | 0.8400 |
| Security, MultiKrum vs label-noise, **seed 43** | 0.8946 | 0.7343 | 0.9606 | 0.9802 | 0.7430 |
| Security, median vs sign-flip x10 on **two** clients (2 of 5) | 0.4076 | 0.3100 | 0.4829 | 0.6137 | 0.1264 |

- `best.pt` and `last.pt` are within 0.1 point, so choosing the checkpoint on the validation set did not
  inflate the centralized result.
- Label-flip on test: FedAvg 93.10, MultiKrum 91.80. The order matches validation (80.29 vs 74.22):
  MultiKrum is worse than no defence against this attack, on unseen data too.
  Label-noise: FedAvg 91.97, MultiKrum 90.46, same order; seed 43 repeats it (92.60 vs 89.46, gap 3.1). Against sign-flip, median (84.98) is clearly
  below MultiKrum (92.55), as on validation (69.69 vs 82.86).
- The security runs are within 1.6 points of each other on test (on validation: 85.77 / 80.32 / 82.86).
  MultiKrum without an attack is again the lowest. Almost all of the differences come from the truck
  class; car and bus are equal. On this single-source test set the 5.5-point MultiKrum cost seen on
  validation shrinks to 0.9 points, so most of that cost is on the other sources.
- **Main result:** FedAvg (data never leaves the clients) reaches 94.81 ± 2.25 mAP50 on the independent
  test set (seeds 43-45, batch 16: 92.24 / 96.41 / 95.79), against 96.14 for the centralized model; car
  and bus are at 96-98 in every seed, the spread comes from truck (83.0-94.9). The first run (seed 42,
  batch 4) reached 95.86, 0.3 points below centralized; a single run, so the 3-seed mean is the reference.
  On validation the gap is about 3 points (89.31 ± 0.46 vs 92.59).
- Half-IID data (`noniid_mix05`) reaches 95.99, the same as centralized `best.pt` within 0.2 points
  (mAP50-95 79.90 vs 79.48). The unweighted non-IID average is 0.5 points below the weighted FedAvg.
- Compression models (evaluated with batch 8 on a T4; same test SHA-256): int8 93.84, fp16 94.19, neck + head
  92.40. Car and bus stay at 96-98; the loss is in truck (84-88 vs 92.7 for the main FedAvg model). On
  validation these runs are at least as high as the 3-seed FedAvg mean (89.6-90.8 vs 89.3); on test they
  are 0.6-2.4 points below it (94.8).
- Label-noise on one client has no visible effect on test (91.97 vs 91.79 without attack).
- The security runs train on a 500-image subset per client, so they are not comparable to the centralized
  model.

## Network scenarios (Docker + tc netem, 4 clients, 5 rounds, batch 4, RTX 3060 Ti)

Each client container gets a `tc netem` rule on its network interface (applied rules are logged in the
`qdisc-active-*` files of each run). Round time is the mean of rounds 2-5 (round 1 includes start-up).
101.5 MB model, 812 MB traffic per round for all scenarios. Accuracy after 5 rounds is the same within
noise (0.846-0.853): the network changes only how long a round takes, not what the model learns.

| Scenario | Network condition | Round time (s) | vs baseline | mAP50 (r5) | mAP50-95 (r5) |
|---|---|---|---|---|---|
| `baseline` | none | 795 | +0% | 0.8502 | 0.6431 |
| `delay100` | 100 ms ±20 ms delay, all clients | 1011 | +27% | 0.8528 | 0.6444 |
| `delay300` | 300 ms delay, all clients | 1228 | +54% | 0.8513 | 0.6437 |
| `rate20` | 20 Mbit/s bandwidth, all clients | 932 | +17% | 0.8523 | 0.6452 |
| `rate5` | 5 Mbit/s bandwidth, all clients | 940 | +18% | 0.8459 | 0.6404 |
| `lossy` | 100 ms delay + 2% packet loss, all clients | 1242 | +56% | 0.8517 | 0.6423 |
| `straggler` | 500 ms delay + 2 Mbit/s, visdrone2019 only | 1585 | +99% | 0.8521 | 0.6446 |

**Why 5 rounds and not 60.** These runs measure how the network changes the time of a round; the
learning itself is the same as in the 60-round FedAvg run. Flower sends the model over gRPC/TCP, and TCP
retransmits lost or delayed packets, so every client receives the same model bytes in every scenario:
delay, bandwidth and loss change only *when* the update arrives, not *what* arrives. This is visible in
the table (mAP50 after 5 rounds within 0.846-0.853 for all scenarios, the same curve as the baseline). The
round time is stable from round 2 on (for example baseline 793-803 s, straggler 1581-1590 s), so 4
measured rounds give the mean. 60 rounds for all 7 scenarios would take about 135 hours on the one local
GPU (RTX 3060 Ti) for no new information; the 5-round set took 11.3 hours. Losing clients (which does
change what the model learns) is tested separately with 60 rounds in `network/dropout_p30` (30% of
clients drop out of a round at random).

Source: `network/<scenario>/rounds.csv`, `summary.txt`. The straggler scenario is the slowest: FedAvg waits
for the slowest client every round, so one slow client slows everyone (+99%).
netem limits only the client's outgoing traffic (the upload). Expected extra upload time for 101.5 MB is
~41 s at 20 Mbit/s and ~162 s at 5 Mbit/s; `rate5` matches (+145 s). `rate20` rounds 2-3 were slow for another
reason (1122 s, 920 s); rounds 4-5 (834 s, 851 s, +6%) fit the expectation.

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
| FedAvg, no attack | 0.8577 | 0.8594 | 0.6577 | `sec_fedavg_clean_v2/rounds.csv` |
| FedAvg, sign-flip x10 on mio_tcd_b (stopped at round 20, T4 batch 8; collapsed, round-1 mAP50 0.1183, round 17 0.0000) | 0.0490 | 0.0144 (r20) | 0.0103 (r20) | `sec_fedavg_signflip_v2/rounds.csv` |
| MultiKrum (distances on learnable weights), sign-flip x10 on mio_tcd_b; attacker excluded in 60/60 rounds | 0.8286 | 0.8317 | 0.6310 | `sec_multikrum_signflip_v3/rounds.csv`, `selection.csv` |
| MultiKrum (f = 1), sign-flip x10 on **two** clients (mio_tcd_b + coco2017); drops coco2017 in 60/60 rounds but keeps mio_tcd_b in 60/60 | 0.1658 | 0.1863 | 0.1398 | `sec_multikrum_signflip_2att_v3/rounds.csv`, `selection.csv` |
| Coordinate-wise median, sign-flip x10 on mio_tcd_b | 0.6969 | 0.6981 | 0.5188 | `sec_median_signflip_v2/rounds.csv` |
| Trimmed mean (beta 0.2), sign-flip x10 on mio_tcd_b | 0.6210 | 0.6194 | 0.4730 | `sec_trimmedmean_signflip_v2/rounds.csv` |
| Coordinate-wise median, sign-flip x10 on **two** clients (mio_tcd_b + coco2017, 2 of 5) | 0.0882 | 0.0659 | 0.0540 | `sec_median_signflip_2att_v2/rounds.csv` |
| Coordinate-wise median, no attack | 0.8865 | 0.8874 | 0.6738 | `sec_median_clean_v2/rounds.csv` |
| Trimmed mean (beta 0.2), no attack | 0.8817 | 0.8840 | 0.6725 | `sec_trimmedmean_clean_v2/rounds.csv` |
| MultiKrum (distances on learnable weights), no attack; keeps 4 of 5 honest clients every round | 0.8032 | 0.8036 | 0.6113 | `sec_multikrum_clean_v3/rounds.csv`, `selection.csv` |
| FedAvg, label-noise on mio_tcd_b (50% of its boxes get a random wrong class) | 0.8325 | 0.8326 | 0.6377 | `sec_fedavg_labelnoise_v2/rounds.csv` |
| FedAvg, label-flip on mio_tcd_b (car <-> truck, motorcycle <-> bus) | 0.8029 | 0.8071 | 0.6133 | `sec_fedavg_labelflip_v2/rounds.csv` |
| MultiKrum, label-flip on mio_tcd_b (car <-> truck, motorcycle <-> bus); attacker kept in 60/60 rounds, honest coco2017 dropped in 60/60 | 0.7422 | 0.7459 | 0.5646 | `sec_multikrum_labelflip_v3/rounds.csv`, `selection.csv` |
| MultiKrum, label-flip on mio_tcd_b, seed 43 repeat; attacker kept 60/60, coco2017 dropped 59/60 (ua_detrac once) | 0.7446 | 0.7449 | 0.5663 | `sec_multikrum_labelflip_s43_v3/rounds.csv`, `selection.csv`, `krum_scores.csv` |
| MultiKrum, label-flip on **visdrone2019** (attacker with no twin); attacker kept 60/60, coco2017 dropped 60/60 | 0.7668 | 0.7661 | 0.5814 | `sec_multikrum_labelflip_visdrone_v3/rounds.csv`, `selection.csv`, `krum_scores.csv` |
| Trimmed mean (beta 0.2), label-flip on mio_tcd_b | 0.8267 | 0.8275 | 0.6281 | `sec_trimmedmean_labelflip_v2/rounds.csv` |
| Coordinate-wise median, label-flip on mio_tcd_b | 0.8191 | 0.8212 | 0.6224 | `sec_median_labelflip_v2/rounds.csv` |
| MultiKrum, label-noise on mio_tcd_b (50% of its boxes get a random wrong class); attacker kept in 60/60 rounds, honest coco2017 dropped in 60/60 | 0.7821 | 0.7793 | 0.5916 | `sec_multikrum_labelnoise_v3/rounds.csv`, `selection.csv` |
| FedAvg, label-noise on mio_tcd_b, **seed 43** (repeat) | 0.8405 | 0.8425 | 0.6417 | `sec_fedavg_labelnoise_s43_v2/rounds.csv` |
| MultiKrum, label-noise on mio_tcd_b, **seed 43** (repeat); attacker kept in 60/60 rounds, honest coco2017 dropped in 59/60 (ua_detrac in round 2) | 0.7863 | 0.7876 | 0.5997 | `sec_multikrum_labelnoise_s43_v3/rounds.csv`, `selection.csv` |

### v1 (invalid, kept for the record)

| Run | mAP50 (last 10 mean) | mAP50 (round 60) | Source |
|---|---|---|---|
| FedAvg, no attack | 0.7452 | 0.7457 | `sec_fedavg_clean/rounds.csv` |
| FedAvg, sign-flip x10 on mio_tcd_b (no visible harm) | 0.7569 | 0.7587 | rounds.csv not yet added |
| FedAvg, label-noise on mio_tcd_b (no visible harm) | 0.7469 | 0.7450 | rounds.csv not yet added |
