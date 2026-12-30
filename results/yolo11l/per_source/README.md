# Per-source evaluation (notebook 16)

mAP50 of each model on each source separately (val split by source; VisDrone = official val, 513 images).
`per_source_fl.csv`: federated models (Nida's run); centralized, local and seed-42 rows below come from Hazal's run (`per_source_central_local.csv`, same notebook, same split).

| Model | COCO 2017 | MIO-TCD | UA-DETRAC | VisDrone |
|---|---|---|---|---|
| FedAvg s43 | 0.6702 | 0.9484 | 0.9669 | 0.6294 |
| FedAvg s44 | 0.7770 | 0.8782 | 0.9719 | 0.7164 |
| FedAvg s45 | 0.7870 | 0.8852 | 0.9744 | 0.7197 |
| **FedAvg s43-45 mean ± std** | **0.7447 ± 0.0648** | **0.9040 ± 0.0387** | **0.9711 ± 0.0038** | **0.6885 ± 0.0512** |
| FedAvg s42 (batch 4) | 0.7885 | 0.8645 | 0.9701 | 0.7217 |
| Centralized `best.pt` | 0.7716 | 0.9490 | 0.9726 | 0.7523 |
| Centralized `last.pt` | 0.7704 | 0.9462 | 0.9675 | 0.7504 |
| Local COCO 2017 | **0.7737** | 0.2464 | 0.8931 | 0.3966 |
| Local MIO-TCD | 0.1077 | **0.9329** | 0.7747 | 0.2451 |
| Local UA-DETRAC | 0.0964 | 0.2960 | **0.8827** | 0.2422 |
| Local VisDrone2019 | 0.1826 | 0.3361 | 0.9128 | **0.7470** |
| Half IID (`noniid_mix05`) | 0.7908 | 0.9414 | 0.9801 | 0.7462 |
| Non-IID unweighted | 0.7713 | 0.9213 | 0.9773 | 0.7167 |

The three seeds use the same settings (batch 16, 4 clients, same start model, 812 MB/round); s43 ran on a
faster GPU (~500 s/round vs ~805 s). Their overall validation mAP50 is close (0.898 / 0.889 / 0.892), but
the balance between sources differs: s43 is higher on MIO-TCD and lower on COCO and VisDrone. Seed-to-seed
variation is therefore largest on the sources that differ most from the others.

Bold local values = each local model on its own source. Simple mean over the 4 sources (each source counts
equally, VisDrone included; the 1,535-image global validation set has no VisDrone and is weighted by image
count, so its numbers are higher): centralized 0.861,
FedAvg s43-45 0.827, local models 0.379-0.578. Each local model is good only on its own source (and on
UA-DETRAC, the easiest); on the other sources it drops to 10-40. On its own source a local model is about
as good as or better than FedAvg (COCO 77.4 vs 74.5, MIO-TCD 93.3 vs 90.4, VisDrone 74.7 vs 68.9); only
UA-DETRAC gains from federation (88.3 to 97.1). The benefit of FL is one model that works on every source.
