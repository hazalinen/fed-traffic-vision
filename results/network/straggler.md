# Straggler deneyi

Kural yalnızca `visdrone2019` istemcisinin `eth0` arayüzüne uygulandı: `delay 500ms rate 2Mbit`. Bu, istemciden sunucuya giden trafiği etkiler.

| Tur | GPU kilidi bekleme süresi | İstemci bitiş sırası |
|---|---|---|
| 1 | ua_detrac 0.0s; coco2017 19.0s; mio_tcd 39.2s; visdrone2019 0.0s | ua_detrac → coco2017 → mio_tcd → visdrone2019 |
| 2 | coco2017 0.0s; mio_tcd 22.5s; ua_detrac 41.4s; visdrone2019 0.0s | coco2017 → mio_tcd → ua_detrac → visdrone2019 |

Tur süreleri `straggler_rounds.csv` içinde tur 1 için 530.2s, tur 2 için 516.6s olarak kaydedildi. Flower run 20 dakika içinde `finished:completed` oldu.

Kaynak log: `runs/fl/net_straggler/compose-training-logs.txt`.
