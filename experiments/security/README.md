# Güvenlik (istemci güvenilirliği) deneyleri

5 istemci: `ua_detrac`, `mio_tcd_a`, `mio_tcd_b`, `coco2017`, `visdrone2019`.
`mio_tcd_b` saldırgan / hatalı istemcidir (MIO-TCD verisi ikiye bölünür). Krum için en az
2f + 3 = 5 istemci gerekir (f = 1 saldırgan).

## 1. Veri (bir kez, /data yazılabilir olmalı)

```
python src/federated/prepare_clients.py --data-root /data --max-train-per-client 500 \
    --split-client mio_tcd --corrupt-clients mio_tcd_b
```

`mio_tcd_b_label-flip.yaml` (car<->truck, motorcycle<->bus) ve `mio_tcd_b_label-noise.yaml`
(kutuların %50'sine rastgele yanlış sınıf) da yazılır. 4 istemcili dosyalar değişmez.

## 2. Çalıştırma

Her deney bir TOML dosyası; PowerShell tırnak sorunu olmaz:

```
flwr run src/federated fedtraffic --stream --run-config experiments/security/<deney>.toml
```

Sonuç: `/runs/fl/sec_<deney>/rounds.csv`; Krum deneylerinde ayrıca `selection.csv`
(her turda saldırganın seçilip seçilmediği).

| Deney | Toplama | Saldırı | Soru |
|---|---|---|---|
| fedavg_clean | FedAvg | yok | 5 istemcili referans |
| fedavg_signflip | FedAvg | sign-flip ×10 | Saldırı ne kadar zarar veriyor? |
| multikrum_signflip | Multi-Krum | sign-flip ×10 | Savunma işe yarıyor mu? |
| median_signflip | Median | sign-flip ×10 | Alternatif savunma |
| multikrum_clean | Multi-Krum | yok | Saldırı yokken savunmanın maliyeti |
| fedavg_labelflip | FedAvg | label-flip | Veri zehirleme (gizli saldırı) |
| multikrum_labelflip | Multi-Krum | label-flip | Gizli saldırıya karşı savunma |
| fedavg_labelnoise | FedAvg | label-noise | Hatalı / düşük kaliteli istemci |
| multikrum_labelnoise | Multi-Krum | label-noise | Hatalı istemciye karşı savunma |

Önce ilk 5 deney (ana sonuç), sonra label-flip / label-noise.

Saldırı türleri (`attack`):
- `sign-flip`: dürüst eğitir, sonra `global - 10 × (eğitilmiş - global)` gönderir (model zehirleme)
- `noise`: eğitilmiş ağırlıklara katman std'si × `attack-scale` kadar Gauss gürültüsü ekler (bozuk cihaz)
- `label-flip` / `label-noise`: zehirli veri kopyasıyla eğitir

Toplama (`strategy`): `fedavg`, `fedavg-unweighted`, `krum` (tek güncelleme seçer),
`multikrum` (en merkezi n - f güncellemenin ortalaması), `median`, `trimmed-mean`.
