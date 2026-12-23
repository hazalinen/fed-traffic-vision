# Federated learning deney planı (lab bilgisayarları, YOLO11l)

Bütün deneyler aynı kodla yapılır (`src/federated/`). Her deney ayrı bir çalıştırmadır ve kendi klasörüne
(`runs/fl/<run-name>/rounds.csv`) yazar. Model ve eğitim ayarları `src/federated/pyproject.toml` içinde:
YOLO11l, 800 px, notebook 06'nın eğitim tarifi. Değerlendirme her turda aynı 1.535 karelik val setinde yapılır.

Merkezi referans (yeniden eğitilmez): YOLO11l 06, mAP50 %92,59, mAP50-95 %73,24.

Komutlar Linux kabuğu (bash) içindir. Windows'ta aynı komutlar PowerShell'de çalışır (bkz. `docker/README.md`).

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

Docker gerekmez, tek GPU yeter (`--epochs` = FL tur sayısı):

```bash
python src/federated/local_baseline.py --data-root "$DATA_DIR" --out-dir runs/local --epochs 60 --device 0
```

## 3. İstemci güvenilirliği (5 istemci, 1 saldırgan)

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

## 4. Non-IID derecesi

`--mix 0` = kaynağa göre bölme (1. deneyle aynı), `0.5` = yarı karışık, `1` = IID. Her biri için önce veriyi yeniden
bölün (servisler kapalıyken), sonra çalıştırın. Hepsi aynı tur sayısıyla (ör. 20):

```bash
# her mix değeri için: docker compose down; prepare_clients.py --mix <değer>; docker compose up -d
FL 'num-server-rounds=20 run-name="noniid_mix0"'      # --mix 0
FL 'num-server-rounds=20 run-name="noniid_mix05"'     # --mix 0.5
FL 'num-server-rounds=20 run-name="noniid_mix1"'      # --mix 1
FL 'num-server-rounds=20 strategy="fedavg-unweighted" run-name="noniid_mix0_unweighted"'   # --mix 0
```

## 5. Ağ koşulları ve sıkıştırma

Doğruluk değil süre ve iletişim maliyeti ölçülür; 3–5 tur yeter. Senaryolar: `baseline`, `delay100`, `delay300`,
`rate20`, `rate5`, `lossy`, `straggler` (`docker/experiments/net_experiments.ps1`, Windows PowerShell betiği).

Sıkıştırma (her biri 20 tur, doğruluk kaybı da ölçülür):

```bash
FL 'num-server-rounds=20 compression="none" run-name="comp_none"'
FL 'num-server-rounds=20 compression="fp16" run-name="comp_fp16"'
FL 'num-server-rounds=20 compression="int8" run-name="comp_int8"'
```

`rounds.csv` içindeki `comm_mb_round` her turda gerçekten gönderilen MB'tır (YOLO11l: FP32 ~100 MB, fp16 ~50 MB, int8 ~25 MB yükleme).

## Sonuç dosyaları

| Deney | Dosya |
|---|---|
| FL çalıştırmaları | `runs/fl/<run-name>/rounds.csv`, `final_model.pt`, `latest.pt` |
| Krum seçimi | `runs/fl/<run-name>/selection.csv` |
| Yerel baseline | `runs/local/summary.json` |
