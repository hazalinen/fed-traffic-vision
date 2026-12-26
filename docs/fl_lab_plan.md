# Federated learning deney planı (lab bilgisayarları, YOLO11l)

Bütün deneyler aynı kodla yapılır (`src/federated/`). Her deney ayrı bir çalıştırmadır ve kendi klasörüne
(`runs/fl/<run-name>/rounds.csv`) yazar. Model ve eğitim ayarları `src/federated/pyproject.toml` içinde:
YOLO11l, 800 px, notebook 06'nın eğitim tarifi. Değerlendirme her turda aynı 1.535 karelik val setinde yapılır.

Merkezi referans (yeniden eğitilmez): YOLO11l 06, mAP50 %92,59, mAP50-95 %73,24.

Komutlar Linux kabuğu (bash) içindir. Windows'ta aynı komutlar PowerShell'de çalışır (bkz. `docker/README.md`).

## Colab ve görev dağılımı

Docker gerektirmeyen bütün deneyler Colab'da tek notebook ile çalışır: `notebooks/14_fl_deney.ipynb`
(`DENEY = "noniid/mix1"` gibi deney adını yazıp bütün hücreleri çalıştırmak yeterli; veri bölme, 5 istemci,
devam etme otomatik). Her yeni hesapta önce `fedavg/smoke` (güvenilirlik için `security/smoke`) çalıştırılır.

| Kişi | Başlık | Deneyler (`DENEY`) |
|---|---|---|
| Hazal | Temel karşılaştırma + istemci güvenilirliği | yerel baseline (`notebooks/13_local_baseline_yolo11l.ipynb`), `security/*` (9 çalıştırma) |
| Nida | Veri (Non-IID) | `noniid/mix1`, `noniid/mix05`, `noniid/mix0_unweighted` |
| Aydın | İletişimi azaltma | `compression/int8`, `compression/fp16`, `compression/neck_head` |
| Deniz | Ağ koşulları | ağ senaryoları (Docker, güçlü GPU, gerçek ayarlar, 3–5 tur), `network/dropout_p30` |
| Arkadaş / lab | Ana sonuç | `fedavg/fedavg_r60_s42`; lab: `_s43`, `_s44` |

## 0. Hazırlık (bir kez)

1. Repo: `git clone -b experiments https://github.com/hazalinen/fed-traffic-vision.git && cd fed-traffic-vision`
2. Veri: Drive'daki `Datasets/unified_traffic_dataset_v6.zip` dosyasını OneDrive/senkron klasörü dışında bir yere açın,
   ör. `/veri/unified_traffic_dataset_v6`.
3. `.env` (proje kökünde). GPU sayısına göre doldurun; 4 GPU örneği:

   ```dotenv
   DATA_DIR=/veri/unified_traffic_dataset_v6
   SERVER_GPU=0
   UA_DETRAC_GPU=0
   MIO_TCD_GPU=1
   COCO2017_GPU=2
   VISDRONE2019_GPU=3
   CLIENT_MEM_LIMIT=16g
   CLIENT_SHM=8gb
   SERVER_MEM_LIMIT=16g
   ```

   Tek GPU varsa GPU satırlarını yazmayın (istemciler sırayla eğitir). GPU belleği 20 GB'tan azsa her komuta `batch=8` ekleyin.
4. İmaj ve istemci dosyaları:

   ```bash
   docker compose build
   docker run --rm --entrypoint python -v "$DATA_DIR:/data" fed-traffic-vision-ua_detrac \
       src/federated/prepare_clients.py --data-root /data
   docker compose up -d && docker compose ps
   docker compose exec -T server sh -c 'mkdir -p /root/.flwr && printf "[superlink]\ndefault = \"fedtraffic\"\n\n[superlink.fedtraffic]\naddress = \"127.0.0.1:8000\"\ninsecure = true\n" > /root/.flwr/config.toml'
   ```

5. Önce 2 turluk deneme (hata var mı): `FL experiments/fedavg/smoke.toml`.

Aşağıda `FL` kısaltması şu komut demektir:

```bash
FL() { docker compose exec server flwr run src/federated fedtraffic --stream --run-config "$1"; }
```

Bir çalıştırma yarıda kalırsa aynı komutu `resume=true` ekleyerek tekrar verin, kaldığı turdan devam eder.
60 tur bittiğinde grafik hâlâ yükseliyorsa `num-server-rounds=80 resume=true` ile uzatılabilir.

## 1. Ana sonuç: FedAvg, 4 istemci, 60 tur, 3 tekrar

60 tur × 1 yerel epoch = notebook 06'nın 60 epoch'u. Ayarlar `experiments/fedavg/` altındaki TOML dosyalarında:

```bash
FL experiments/fedavg/fedavg_r60_s42.toml
FL experiments/fedavg/fedavg_r60_s43.toml
FL experiments/fedavg/fedavg_r60_s44.toml
```

Yarıda kalırsa ilgili dosyada `resume = true` yapıp aynı komutu tekrar verin.
Raporda ortalama ± standart sapma verilir. Diğer bütün deneyler `fedavg_r60_s42` ile karşılaştırılır.

## 2. Yerel baseline (FL yok, her istemci tek başına)

Docker gerekmez, tek GPU yeter (`--epochs` = FL tur sayısı). Colab'da: `notebooks/13_local_baseline_yolo11l.ipynb`.

```bash
python src/federated/local_baseline.py --data-root "$DATA_DIR" --out-dir runs/local --epochs 60 --device 0
```

## 3. İstemci güvenilirliği (5 istemci, 1 saldırgan, 60 tur)

MIO-TCD ikiye bölünür, `mio_tcd_b` saldırgan/hatalı istemcidir. Ayrıntılar: `experiments/security/README.md`.

```bash
docker compose down
docker run --rm --entrypoint python -v "$DATA_DIR:/data" fed-traffic-vision-ua_detrac \
    src/federated/prepare_clients.py --data-root /data --max-train-per-client 500 \
    --split-client mio_tcd --corrupt-clients mio_tcd_b
docker compose -f docker-compose.yml -f docker-compose.security.yml up -d
```

Önce ilk 5 (ana sonuç), sonra label-flip / label-noise:

```bash
for e in fedavg_clean fedavg_signflip multikrum_signflip median_signflip multikrum_clean \
         fedavg_labelflip multikrum_labelflip fedavg_labelnoise multikrum_labelnoise; do
  docker compose exec server flwr run src/federated fedtraffic --stream --run-config experiments/security/$e.toml
done
```

## 4. Non-IID derecesi (60 tur)

`--mix 0` = kaynağa göre bölme, `0.5` = yarı karışık, `1` = IID. `--mix 0` ana sonuçla (`fedavg_r60_s42`) aynıdır,
ayrıca çalıştırılmaz. Her `--mix` değeri için önce veriyi yeniden bölün (servisler kapalıyken), sonra çalıştırın:

```bash
# docker compose down; python src/federated/prepare_clients.py --data-root "$DATA_DIR" --mix <değer>; docker compose up -d
FL experiments/noniid/mix05.toml            # --mix 0.5
FL experiments/noniid/mix1.toml             # --mix 1
FL experiments/noniid/mix0_unweighted.toml  # --mix 0 (ağırlıksız FedAvg)
```

Bitince veriyi tekrar `--mix 0` ile bölün (diğer deneyler kaynağa göre bölmeyi kullanır).

## 5. Ağ koşulları ve sıkıştırma

**Sıkıştırma (60 tur).** Sıkıştırmasız karşılaştırma = ana sonuç (`fedavg_r60_s42`), ayrıca çalıştırılmaz:

```bash
FL experiments/compression/fp16.toml
FL experiments/compression/int8.toml
```

**Seçici katman gönderimi (60 tur).** İstemciler yalnızca neck ve Detect katmanlarını (11–23) eğitip gönderir,
backbone (0–10) COCO ağırlıklarında sabit kalır; yükleme yaklaşık yarıya iner:

```bash
FL experiments/compression/neck_head.toml
```

`rounds.csv` içindeki `comm_mb_round` her turda gerçekten gönderilen MB'tır (YOLO11l yükleme: FP32 ~100 MB, fp16 ~50 MB,
int8 ~25 MB, neck-head ~50 MB). Doğruluk kaybı son turdaki mAP ile ölçülür.

**Bağlantısı kopan istemci (60 tur).** Her istemci her turda %30 olasılıkla tura katılamaz; sunucu cevap verenlerin
ortalamasını alır. `rounds.csv` içindeki `clients` sütunu o turda kaç istemcinin katıldığını gösterir. Docker gerekmez:

```bash
FL experiments/network/dropout_p30.toml
```

**Ağ senaryoları.** Doğruluk değil tur süresi ve iletişim maliyeti ölçülür; bu yüzden 3–5 tur yeter (her tur aynı
işi yapar, süre turdan tura değişmez). Senaryolar: `baseline`, `delay100`, `delay300`, `rate20`, `rate5`, `lossy`,
`straggler` (`docker/experiments/net_experiments.ps1`, Windows PowerShell betiği; adım adım talimat: `docs/ag_senaryolari_talimat.md`).

## Sonuç dosyaları

| Deney | Dosya |
|---|---|
| FL çalıştırmaları | `runs/fl/<run-name>/rounds.csv`, `final_model.pt`, `latest.pt` |
| Krum seçimi | `runs/fl/<run-name>/selection.csv` |
| Yerel baseline | `runs/local/summary.json` |
