# Per-source evaluation (notebook 16)

mAP50 of each model on each source separately (val split by source; VisDrone = official val, 513 images).
`per_source_fl.csv`: federated models only (centralized and local models still to be added).

| Model | COCO 2017 | MIO-TCD | UA-DETRAC | VisDrone |
|---|---|---|---|---|
| FedAvg s43 | 0.6702 | 0.9484 | 0.9669 | 0.6294 |
| FedAvg s44 | 0.7770 | 0.8782 | 0.9719 | 0.7164 |
| FedAvg s45 | 0.7870 | 0.8852 | 0.9744 | 0.7197 |
| **FedAvg s43-45 mean ± std** | **0.7447 ± 0.0648** | **0.9040 ± 0.0387** | **0.9711 ± 0.0038** | **0.6885 ± 0.0512** |
| Half IID (`noniid_mix05`) | 0.7908 | 0.9414 | 0.9801 | 0.7462 |
| Non-IID unweighted | 0.7713 | 0.9213 | 0.9773 | 0.7167 |

The three seeds use the same settings (batch 16, 4 clients, same start model, 812 MB/round); s43 ran on a
faster GPU (~500 s/round vs ~805 s). Their overall validation mAP50 is close (0.898 / 0.889 / 0.892), but
the balance between sources differs: s43 is higher on MIO-TCD and lower on COCO and VisDrone. Seed-to-seed
variation is therefore largest on the sources that differ most from the others.
