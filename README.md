# CYT DNA-LAB

**Laboratorium riset untuk Market DNA Encoding, Jensen-Shannon Divergence (JSD), dan Jensen-Shannon Centroid (JSC).**

CYT DNA-LAB adalah proyek eksperimen yang berdiri sendiri dari repository CYT utama. Tujuannya adalah menguji apakah urutan simbol empat-keadaan yang dibentuk dari perilaku harga, volume, dan tekanan transaksi dapat membantu mengenali pola pasar dan memperkirakan distribusi hasil pada horizon mendatang.

> **Status: Research / experimental.** Semua skor, klasifikasi, dan probabilitas harus dianggap sebagai hasil penelitian sampai divalidasi dengan pengujian out-of-sample. Proyek ini bukan sistem rekomendasi atau eksekusi trading.

## Tujuan

1. Mengumpulkan data historis dan terbaru dari Binance USD-M Futures.
2. Melengkapi konteks derivatif dengan data CoinGlass API v4 jika tersedia.
3. Mengubah fitur pasar menjadi tiga sequence DNA terpisah: Price, Volume, dan Pressure.
4. Mengubah sequence menjadi distribusi unigram, bigram, trigram, dan transisi.
5. Membentuk referensi historis Bullish, Sideways, dan Bearish.
6. Mengukur kedekatan distribusi terbaru menggunakan JSD dan Jensen-Shannon Centroid.
7. Menguji apakah informasi tersebut meningkatkan prediksi tiga hari dibanding baseline sederhana.

## Prinsip desain

### 1. Empat simbol / 2-bit

Empat simbol A, C, G, T mewakili empat keadaan diskret. Pemetaan biner bersifat tetap:

| Simbol | 2-bit | Kode numerik |
|---|---|---:|
| A | 00 | 0 |
| C | 01 | 1 |
| G | 10 | 2 |
| T | 11 | 3 |

Makna pasar untuk setiap kanal ditetapkan secara eksplisit:

- **Price DNA:** return negatif kuat, return negatif lemah, return positif lemah, return positif kuat.
- **Volume DNA:** aktivitas volume rendah/tinggi yang dikondisikan terhadap arah return.
- **Pressure DNA:** tekanan agresor jual kuat/lemah dan beli lemah/kuat, berdasarkan taker-buy share bila data tersedia.

Batas kuat/lemah tidak boleh dipilih dengan melihat masa depan. Implementasi awal memakai ambang kuantil yang dihitung hanya dari jendela training yang tersedia pada waktu tersebut. Aturan encoding dan ambang harus disimpan bersama hasil eksperimen agar dapat direproduksi.

### 2. Distribusi pola

Setiap sequence dapat direpresentasikan dengan:
- Unigram: frekuensi A/C/G/T.
- Bigram dan trigram: frekuensi pola berurutan.
- Transition matrix: peluang simbol berikutnya bersyarat pada simbol saat ini.

Distribusi memakai smoothing agar kategori yang belum muncul tidak menghasilkan masalah numerik. Panjang sequence dan jenis n-gram harus sama ketika dua distribusi dibandingkan.

### 3. Jensen-Shannon Divergence

Untuk distribusi P dan Q, M = (P + Q) / 2:

```
JSD(P,Q) = 0.5 * KL(P || M) + 0.5 * KL(Q || M)
KL(P || Q) = sum_i P_i * log(P_i / Q_i)
```

Implementasi menggunakan log natural, sehingga JSD berada pada rentang 0 sampai ln(2). Nilai lebih kecil berarti distribusi lebih dekat. JSD bukan probabilitas prediksi.

### 4. Jensen-Shannon Centroid

Untuk sekumpulan distribusi referensi P_k, centroid dicari pada simplex probabilitas:

```
C* = argmin_C sum_k w_k * JSD(P_k, C)
subject to C_i >= 0 and sum_i C_i = 1
```

Ini adalah centroid berbasis minimisasi JSD (bukan otomatis sama dengan centroid yang meminimalkan akar JSD). Optimisasi numerik, bobot, dan konvergensi harus dicatat.

### 5. Kelas target

Label penelitian awal menggunakan return forward tiga hari:
- Bullish: forward return melampaui ambang positif yang ditetapkan di konfigurasi.
- Bearish: forward return melewati ambang negatif.
- Sideways: berada di antara kedua ambang.

Ambang label harus ditentukan sebelum evaluasi dan diuji sensitivitasnya. Label memakai harga masa depan hanya untuk target training/evaluasi, tidak pernah sebagai fitur saat prediksi.

## Arsitektur

```text
Binance USD-M Futures ─┐
                       ├─> Collectors ─> Validation / Normalization
CoinGlass API v4 ──────┘                         |
                                                 v
                                      Feature Extraction
                                                 |
                           ┌─────────────────────┼────────────────────┐
                           v                     v                    v
                       Price DNA             Volume DNA           Pressure DNA
                           └─────────────────────┼────────────────────┘
                                                 v
                                    N-gram / Transition Distributions
                                                 |
                                                 v
                                  Bull / Sideways / Bear References
                                                 |
                                                 v
                                    JSD + JSC Comparison Engine
                                                 |
                                                 v
                                  Calibrated Model + Walk-forward Test
                                                 |
                                                 v
                                         Scanner / Research UI
```

## Sumber data

### Binance

Binance USD-M Futures dipakai sebagai sumber utama untuk exchangeInfo, klines OHLCV, dan data taker-buy volume yang tersedia pada candle. Banyak endpoint market-data bersifat publik dan tidak membutuhkan API key. API key tidak diperlukan untuk operasi trading karena proyek ini hanya membaca data.

Dokumentasi: https://developers.binance.com/docs/derivatives/usds-margined-futures/market-data

### CoinGlass

CoinGlass API v4 dipakai sebagai sumber tambahan untuk data derivatif lintas bursa seperti open interest, funding, long/short, dan liquidation history, sesuai endpoint dan hak akses paket akun.

- Base URL: https://open-api-v4.coinglass.com
- Header autentikasi: `CG-API-KEY`
- Endpoint dan akses historis bergantung pada paket API.

Dokumentasi: https://docs.coinglass.com/reference/getting-started-with-your-api

**Jangan pernah commit API key atau secret.** Simpan kredensial di environment variables atau secret manager. Jangan pernah menaruhnya di frontend.

## Struktur proyek

```text
.
├── README.md
├── pyproject.toml
├── .env.example
├── .gitignore
├── src/
│   └── cyt_dna_lab/
│       ├── __init__.py
│       ├── config.py
│       ├── dna.py
│       ├── divergence.py
│       ├── labels.py
│       ├── collectors/
│       │   ├── __init__.py
│       │   ├── binance.py
│       │   └── coinglass.py
│       └── scanner.py
└── tests/
    ├── test_dna.py
    ├── test_divergence.py
    └── test_labels.py
```

## Setup

Python 3.11 atau lebih baru disarankan.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
```

Isi `.env` hanya pada mesin/server pribadi. Untuk pengambilan candle publik Binance, API key dapat dikosongkan. CoinGlass memerlukan API key dan paket yang mengizinkan endpoint yang dipakai.

## Contoh penggunaan awal

```bash
# Lihat pasangan USD-M Futures yang aktif
cyt-dna symbols

# Ambil candle BTCUSDT 1d
cyt-dna candles BTCUSDT --interval 1d --limit 100

# Bentuk sequence dan distribusi dari CSV OHLCV
cyt-dna encode path/to/btcusdt.csv
```

Perintah CLI dan cakupannya akan berkembang seiring tahap implementasi. Penggunaan endpoint berbayar CoinGlass tidak diasumsikan aktif sampai kredensial dan izin paket diverifikasi.

## Rencana penelitian

- [x] Definisi ruang lingkup dan arsitektur awal.
- [x] Collector Binance USD-M dan validasi respons.
- [x] Adapter CoinGlass v4 dengan pemeriksaan business code.
- [x] DNA encoding deterministik dan unit tests.
- [x] JSD dan optimisasi JSC dengan constraint simplex.
- [ ] Label forward 3 hari tanpa leakage.
- [ ] Penyimpanan dataset mentah dan metadata eksperimen.
- [ ] Walk-forward backtest, calibration, Brier Score, Log Loss.
- [ ] Dashboard scanner bergaya CYT setelah hasil engine tervalidasi.

## Aturan evaluasi

1. Pisahkan data berdasarkan waktu, bukan random split.
2. Fit quantile, scaler, centroid, dan kalibrasi hanya pada data training.
3. Sisihkan periode out-of-sample yang tidak disentuh saat pemilihan parameter.
4. Bandingkan DNA/JSC dengan baseline return momentum dan distribusi frekuensi sederhana.
5. Laporkan confusion matrix, balanced accuracy, Brier Score, Log Loss, calibration curve, coverage, serta jumlah sampel.
6. Hindari klaim akurasi tinggi dari satu koin atau satu rezim pasar.
7. Simpan versi konfigurasi, rentang data, timestamp pengambilan, dan sumber data.

## Disclaimer

This is a research and hobby project, provided as-is under the MIT License. Use at your own risk. Model outputs are experimental, may be wrong, and are not financial advice. No trading or withdrawal functionality is included.
