# Ağ senaryoları: adım adım talimat (Deniz)

Bu deneyde modelin doğruluğunu değil, **ağ koşullarının bir FL turunu ne kadar uzattığını** ölçüyoruz.
Sunucu ve 4 istemci (kamera) ayrı Docker konteynerlerinde çalışır; istemcilerin ağına yapay gecikme,
düşük bant genişliği ve paket kaybı eklenir. Eğitim gerçek ayarlarla yapılır (YOLO11l, 800 px, tüm veri),
sadece tur sayısı kısadır (5 tur): doğruluk değil tur süresi ölçüldüğü için 60 tura gerek yoktur;
1. tur ısınma sayılır, 2–5. turların süreleri ortalama ± sapma olarak raporlanır.

## Gerekenler

- NVIDIA GPU'lu bir bilgisayar (16 GB+ en iyisi; 8 GB'ta da çalışır, daha yavaş)
- ~40 GB boş disk, 16 GB+ RAM (32 GB önerilir)
- **Windows:** Docker Desktop (WSL2 açık) + güncel NVIDIA sürücüsü
- Python 3 ve Git

GPU'nun Docker'da göründüğünü kontrol edin (PowerShell):

```powershell
docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi
```

Tabloda GPU'nuzun adı görünmeli.

## 1. Kodu indirin

```powershell
git clone -b experiments https://github.com/hazalinen/fed-traffic-vision.git
cd fed-traffic-vision
```

## 2. Veriyi hazırlayın

1. Hazal'ın paylaştığı `unified_traffic_dataset_v6.zip` dosyasını indirin.
2. OneDrive dışında bir klasöre açın, ör. `D:\veri\unified_traffic_dataset_v6`.
   İçinde `images`, `labels` ve `dataset_metadata.csv` olmalı.
3. Veriyi 4 istemciye bölün (kopya oluşturmaz, sadece liste dosyaları yazar):

```powershell
python src/federated/prepare_clients.py --data-root D:/veri/unified_traffic_dataset_v6
```

## 3. Ayar dosyası

Proje klasöründe `.env` adında bir dosya oluşturun (yolda `/` kullanın):

```dotenv
DATA_DIR=D:/veri/unified_traffic_dataset_v6
RUNS_DIR=./runs
CLIENT_MEM_LIMIT=8g
CLIENT_SHM=4gb
SERVER_MEM_LIMIT=8g
```

## 4. Başlatın

```powershell
docker compose build
docker compose up -d
docker compose ps
docker compose exec server sh -c "mkdir -p /root/.flwr && cp experiments/fedavg/flwr_config.toml /root/.flwr/config.toml"
```

`docker compose ps` çıktısında `server` ve 4 istemci `running` olmalı.

## 5. Senaryoları çalıştırın

GPU belleğinize göre batch seçin: **16** (20 GB+), **8** (12–16 GB), **4** (8 GB).
Önce `baseline` (ağ kısıtı yok) çalıştırın; diğerleri buna göre karşılaştırılacak.

```powershell
powershell -ExecutionPolicy Bypass -File docker\experiments\net_experiments.ps1 -Scenario baseline -Batch 16
```

Sorunsuz biterse geri kalan 6 senaryoyu tek komutla art arda çalıştırabilirsiniz:

```powershell
foreach ($s in 'delay100','delay300','rate20','rate5','lossy','straggler') {
  powershell -ExecutionPolicy Bypass -File docker\experiments\net_experiments.ps1 -Scenario $s -Batch 16
}
```

| Senaryo | Ne yapılıyor |
|---|---|
| `baseline` | Ağ kısıtı yok (karşılaştırma noktası) |
| `delay100` | Her istemciye 100 ms gecikme |
| `delay300` | Her istemciye 300 ms gecikme |
| `rate20` | Bant genişliği 20 Mbit/s |
| `rate5` | Bant genişliği 5 Mbit/s |
| `lossy` | 100 ms gecikme + %2 paket kaybı |
| `straggler` | Sadece VisDrone istemcisi çok yavaş (500 ms, 2 Mbit/s) |

**Süre:** bir senaryo güçlü bir GPU'da ~1,5–2,5 saat, 8 GB'lık GPU'da daha uzun. 7 senaryo toplam
yaklaşık 10–18 saat; iki güne bölünebilir. Bilgisayar bu sırada kapanmamalı ve uykuya geçmemeli.

## 6. Sonuçlar

Her senaryo `runs\fl\net_<senaryo>\` klasörüne yazılır. En önemli iki dosya:
- `summary.txt`: tur süreleri ve tur başına iletişim
- `rounds.csv`: her turun ayrıntısı

Bitince `runs\fl` klasöründeki `net_*` klasörlerini zipleyip Hazal'a gönderin.

Kapatmak için: `docker compose down`

## Sorun olursa

- Bir senaryo hata verirse ekranda bir klasör yolu yazar; o klasördeki `.log` dosyalarını Hazal'a gönderin.
- "out of memory" hatası: daha küçük batch ile tekrar deneyin (`-Batch 8` veya `-Batch 4`).
- Betik her senaryodan sonra ağ kısıtlarını kendisi temizler.
