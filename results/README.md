# Sonuçlar (ön deneme, YOLO11n)

Bu klasördeki sonuçlar FL altyapısını doğrulamak için küçük `YOLO11n` modeliyle yapılan ön denemelerdir. Asıl deneyler `YOLO11l @ 800px` ile tekrarlanacaktır.

## FedAvg, 4 istemci, tam veri, 50 tur (`fedavg_full_r50/`)

- Notebook: `notebooks/10_federated_fedavg_flower_yolo11n.ipynb` (Colab, Tesla T4)
- Model: YOLO11n, 640 px, COCO ön eğitimli (car/motorcycle/bus/truck başlık satırları COCO'dan kopyalanır)
- İstemciler: ua_detrac, mio_tcd, coco2017, visdrone2019 (kaynak bazlı Non-IID bölme)
- Her tur: istemci başına 1 yerel epoch, AdamW lr0 0.00125, lr turlar boyunca doğrusal azalır (lrf 0.01)
- Toplulaştırma: FedAvg, görüntü sayısına göre ağırlıklı
- Değerlendirme: sunucu, global modeli her turdan sonra doğrulama setinde (1535 görüntü) ölçer
- `rounds.csv`: tur başına mAP50, mAP50-95, precision, recall, tur süresi, iletişim maliyeti

| | mAP50 | mAP50-95 |
|---|---|---|
| Tur 0 (sadece COCO ağırlıkları) | 0.6075 | 0.4198 |
| Tur 1–2 (en düşük nokta, client drift) | 0.3924 | 0.2675 |
| Tur 50 | 0.7733 | 0.5701 |
| Merkezi YOLO11n, 50 epoch (`02b` notebook) | 0.8614 | 0.6464 |

Toplam süre 19 708 sn (5.5 saat), tur başına yaklaşık 380 sn. Toplam iletişim 4.2 GB (tur başına 83.9 MB = 2 × 4 istemci × 10.49 MB).

## Test seti karşılaştırması (`test_eval/`)

Test seti: 2397 görüntü, 23 639 nesne. **Test setinde motosiklet örneği yoktur**; `all` satırı car, bus ve truck ortalamasıdır.

| Sınıf | FedAvg r50 mAP50 | Merkezi mAP50 | FedAvg mAP50-95 | Merkezi mAP50-95 |
|---|---|---|---|---|
| car | 0.935 | 0.949 | 0.701 | 0.711 |
| bus | 0.944 | 0.959 | 0.746 | 0.777 |
| truck | 0.521 | 0.701 | 0.423 | 0.555 |
| **all** | **0.800** | **0.870** | **0.623** | **0.681** |

FedAvg / merkezi oranı: mAP50 %91.9, mAP50-95 %91.5.

Karışıklık matrisleri (normalize, sütun = gerçek sınıf):

- `confusion_matrix_normalized_fedavg_r50.png`
- `confusion_matrix_normalized_central.png`

| Gerçek truck → tahmin | FedAvg | Merkezi |
|---|---|---|
| truck | 0.35 | 0.58 |
| car | 0.55 | 0.31 |
| bus | 0.10 | 0.10 |

| Arka plan → yanlış tahmin | FedAvg | Merkezi |
|---|---|---|
| truck | 0.19 | 0.13 |

Gözlem: FedAvg ile merkezi model arasındaki farkın büyük kısmı truck sınıfından gelir. FedAvg modeli gerçek kamyonların yarısından fazlasını car olarak sınıflandırır ve arka planda daha çok yanlış truck tespiti üretir. Car ve bus sınıflarında fark 1.5 puanın altındadır.

Model ağırlıkları (`final_model.pt`, `latest.pt`) ve veri seti boyut nedeniyle repoda değil, Drive'da `FedTraffic_Runs/` altında durur.
