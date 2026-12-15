# Fed-Traffic-Vision: Docker ile federatif eğitim

Komutları proje kökünde, Windows PowerShell 5.1 üzerinden çalıştırın. Compose servisleri `server`, `ua_detrac`, `mio_tcd`, `coco2017` ve `visdrone2019` adlarını kullanır.

## 1. Gereksinimler

- Windows 11 Pro ve WSL2.
- Docker Desktop, WSL2 backend etkin.
- WSL2 için Windows kullanıcı profilindeki `%UserProfile%\.wslconfig` dosyasında 12 GB bellek sınırı. Örnek:

  ```ini
  [wsl2]
  memory=12GB
  ```

  Değişiklikten sonra PowerShell'de `wsl --shutdown` çalıştırıp WSL2'yi yeniden başlatın.
- WSL2 GPU erişimini destekleyen güncel NVIDIA Windows sürücüsü.
- Proje, 4 GB VRAM'li NVIDIA RTX 3050 ile test edildi. Aynı GPU tüm istemcilerce paylaşıldığından Compose `locks` named volume'ünü GPU kilidi için kullanır.

## 2. Veriyi hazırlama

Birleşik veri kümesi ZIP dosyasını OneDrive eşitleme klasörü dışında açın. Örnek veri kökü:

```text
C:/fed-data/unified_traffic_dataset_4source/
  images/
  labels/
  dataset_metadata.csv
```

Proje kökündeki `.env` dosyasında `DATA_DIR` bu veri kökünü göstermelidir. Bu çalışma alanındaki değer:

```dotenv
DATA_DIR=C:/fed-data/unified_traffic_dataset_4source
```

Compose, veri kökünü konteynerlerde `/data` olarak salt okunur bağlar. `RUNS_DIR` ayrıca ayarlanmazsa Compose dosyasındaki `${RUNS_DIR:-./runs}` varsayılanı kullanılır.

## 3. İstemci dosyalarını hazırlama

İstemci YAML ve liste dosyaları, veri kökü altındaki `clients/` klasörüne yazılır. Bu nedenle hazırlık sırasında `/data` yazılabilir olmalıdır. Compose servisindeki `/data` salt okunur bind mount'unu ezmeye çalışmak `Duplicate mount point /data` hatasına neden olabilir. Hazırlığı Compose dışında, aynı imajla çalıştırın:

```powershell
docker compose build ua_detrac
docker run --rm --entrypoint python -v "C:/fed-data/unified_traffic_dataset_4source:/data" fed-traffic-vision-ua_detrac src/federated/prepare_clients.py --data-root /data --max-train-per-client 200
```

`docker run` bind mount'u varsayılan olarak yazılabilir. Daha önce kullanılan imaj adı `fed-traffic-vision-ua_detrac`'tır; farklı Compose proje adıyla oluşturduysanız `docker image ls` ile `ua_detrac` imaj adını bulun ve komutta onu kullanın. `--max-train-per-client 200` smoke test içindir; tüm eğitim görüntülerini kullanmak için bu seçeneği kaldırın.

Hazırlık sonunda dört istemci için `ua_detrac.yaml`, `mio_tcd.yaml`, `coco2017.yaml`, `visdrone2019.yaml` ve bunlara ait `*_train.txt` dosyaları; ayrıca `val_small.txt`, `global_val.yaml` ve `summary.csv` oluşur. Eğitim servislerinde `/data` salt okunur kalır.

## 4. Sistemi başlatma

```powershell
docker compose build
docker compose up -d
docker compose ps
docker compose logs --no-color --since 5m server ua_detrac mio_tcd coco2017 visdrone2019
```

`docker compose ps` çıktısında server sağlıklı, dört istemci çalışır durumda olmalıdır. Loglarda dört SuperNode'un başlatıldığını/kimlik aldığını ve server'a bağlandığını kontrol edin; bağlantı tekrar denemeleri devam ediyorsa eğitime başlamayın.

## 5. Flower CLI ve eğitim

Flower CLI ayarı server konteynerindeki `/root/.flwr/config.toml` dosyasındadır (`~/.flwr/config.toml`). PowerShell 5.1 iç içe tırnakları değiştirebildiğinden, içeriği base64 üzerinden yazmak güvenilir bir seçenektir:

```powershell
$config = @'
[superlink]
default = "fedtraffic"

[superlink.fedtraffic]
address = "127.0.0.1:8000"
insecure = true
'@
$encoded = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($config))
docker compose exec -T server python -c "import base64; from pathlib import Path; p=Path('/root/.flwr/config.toml'); p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(base64.b64decode('$encoded'))"
```

İki turluk smoke eğitimi:

```powershell
docker compose exec server flwr run src/federated fedtraffic --stream --run-config num-server-rounds=2
```

Komut `src/federated/pyproject.toml` içindeki `/data`, `/runs/fl` ve `fedavg` varsayılanlarını kullanır. Sonuç CSV'si konteynerde `/runs/fl/fedavg/rounds.csv`, varsayılan Compose bind mount'u kullanıldığında hostta `runs/fl/fedavg/rounds.csv` konumundadır. Tur ve metrikleri bu CSV üzerinden inceleyin.

## 6. Ağ deneyleri

Önce veri/istemci dosyalarını hazırlayın ve Compose servislerini başlatın. `net_experiments.ps1` her seferinde tek bir senaryo çalıştırır; örneğin:

```powershell
.\docker\experiments\net_experiments.ps1 -Scenario baseline
.\docker\experiments\net_experiments.ps1 -Scenario delay100
.\docker\experiments\net_experiments.ps1 -Scenario straggler
```

Betik `baseline`, `delay100`, `delay300`, `rate20`, `rate5`, `lossy` ve `straggler` senaryolarını destekler. Ayrıntılı çalıştırma logları `runs/fl/net_<senaryo>/` altında tutulur. Paylaşılabilir metrik CSV'leri ve özet raporlar `results/network/` altındadır.

`bw_test.py`, port 9999 üzerinde bir alıcı ve bir gönderici kipine sahiptir. Server listener'ını bir PowerShell penceresinde başlatın:

```powershell
docker compose exec -T server python docker/experiments/bw_test.py listen --bytes 10500000
```

Diğer pencerede koşul kuralını gerekiyorsa `ua_detrac` istemcisinin `eth0` arayüzüne ekleyin, ardından 10.5 MB gönderin:

```powershell
docker compose exec ua_detrac tc qdisc add dev eth0 root netem rate 20mbit
docker compose exec -T ua_detrac python docker/experiments/bw_test.py send --host server --port 9999 --bytes 10500000
docker compose exec ua_detrac tc qdisc del dev eth0 root
docker compose exec ua_detrac tc qdisc show dev eth0
```

Her koşul için listener'ı yeniden başlatın. `rate 5mbit` veya `delay 300ms 50ms` kullanırken `add` komutundaki netem parametresini değiştirin. Kural yok koşulunda `add` adımını atlayın. Her ölçümden sonra `qdisc show` ile `noqueue` durumunu doğrulayın. Bu qdisc istemciden sunucuya giden trafiği etkiler. Sonuçları `results/network/bandwidth_check.md` tablosuna kaydedin.

Deneyler tamamlandığında servisleri kapatın:

```powershell
docker compose down
```

## 7. Sık karşılaşılan sorunlar

### `/data` salt okunur veya `Duplicate mount point /data`

Eğitim için Compose'un `/data` salt okunur mount'u korunur. `prepare_clients.py` ise `/data/clients/` yazar; bu adımda Compose yerine yukarıdaki tek seferlik `docker run --rm --entrypoint python -v "<DATA_DIR>:/data" ...` komutunu kullanın. Host bind mount'u yazılabilir olmalıdır.

### PowerShell 5.1 iç içe tırnak sorunu

PowerShell 5.1, `--run-config` değerindeki iç içe çift tırnakları değiştirebilir. Varsayılan veri ve çıktı yolları için yukarıdaki tırnaksız `--run-config num-server-rounds=2` biçimini kullanın. Ek Flower CLI ayarı yazarken README'deki PowerShell base64 örneği tırnak kaçışını önler.

### `iproute2`, `ip` veya `tc` bulunamıyor

`ip` ve `tc`, Dockerfile'daki `iproute2` sistem paketiyle gelir. İmaj eskiyse proje kökünde `docker compose build` çalıştırıp konteynerleri yeniden oluşturun. Çalışan konteynerde paketi elle kurmak tekrarlanabilir değildir.

### Veri OneDrive altında

Büyük veri klasörünü OneDrive eşitleme dizini dışında tutun. Eşitleme/yerel dosya sağlayıcısı gecikmeleri Docker bind mount erişimini ve çok sayıda görüntü dosyasının okunmasını etkileyebilir. `DATA_DIR` değerini OneDrive dışındaki veri köküne yöneltin.

### Codex `.git` klasörüne yazamıyor

Bazı çalışma alanlarında `.git` metadata klasörü Codex için salt okunur olabilir. Bu durumda dosyalar düzenlenebilir olsa bile branch değiştirme, merge, commit veya push gibi Git metadata yazımları başarısız olabilir. `.git` izinlerini aşmaya çalışmayın; Git işlemi gerekiyorsa yetkili bir yerel PowerShell oturumunda yürütün. Bu proje yönergesinde commit, push, merge ve branch değiştirme yapılmaz.
