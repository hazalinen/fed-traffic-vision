# TCP bant genişliği doğrulama

`docker/experiments/bw_test.py` ile ua_detrac konteynerinden `server:9999` adresine TCP üzerinden 10,500,000 bayt (10.5 MB, ondalık) gönderildi. Sunucu bayt sayısı ve alım süresini; istemci gönderim süresini ve hızını ölçtü. Tablo hızı server'ın ölçtüğü alım süresinden hesaplar; istemci tarafı ölçümü ayrıca verilmiştir.

| Koşul | `tc` parametresi (ua_detrac eth0) | Alınan bayt | Server süre (s) | Server hız (Mbit/s) | İstemci süre (s) | İstemci hız (Mbit/s) | Sonrası qdisc |
|---|---|---:|---:|---:|---:|---:|---|
| Kural yok | — | 10,500,000 | 0.003668 | 22,902.662 | 0.003616 | 23,226.896 | noqueue |
| Rate 20 | `rate 20mbit` | 10,500,000 | 4.392444 | 19.124 | 3.248972 | 25.854 | noqueue |
| Rate 5 | `rate 5mbit` | 10,500,000 | 17.575771 | 4.779 | 12.939805 | 6.492 | noqueue |
| Delay 300 | `delay 300ms 50ms` | 10,500,000 | 210.365107 | 0.399 | 198.055961 | 0.424 | noqueue |

Her koşuldan sonra ua_detrac üzerindeki kural kaldırılıp `tc qdisc show dev eth0` ile `noqueue` doğrulandı. İş bitiminde diğer üç istemcide de `noqueue` görüldü. Uygulanan egress qdisc istemciden sunucuya giden trafiği sınırladı.
