# CYT DNA-LAB

**Real-market research laboratory for four-symbol Market DNA Encoding, Jensen-Shannon Divergence (JSD), and Jensen-Shannon Centroid (JSC).**

CYT DNA-LAB is a separate research repository. Its scanner reads actual Binance USD-M Futures market data. CoinGlass API v4 is an optional derivatives-data source when the account's API plan permits the requested endpoint. The application does not generate synthetic candles, prices, volumes, or market observations.

> **Research status:** live data collection, deterministic DNA encoding, per-symbol/per-timeframe JSC centroids, and latest-window JSD comparison are implemented on the research branch. Directional prediction probabilities are not produced by JSC/JSD and are not claimed by this scanner.

## Data sources

### Binance USD-M Futures

Public market-data endpoints are used for active USDT-margined perpetual contracts (exchangeInfo), OHLCV and taker-buy volume (klines), current mark/index price and funding snapshot (premiumIndex), current open interest (openInterest), and recent open-interest statistics (openInterestHist).

A Binance API key is optional for these public endpoints. No order placement, trading, withdrawal, or account-balance endpoint is used.

Official docs: https://developers.binance.com/docs/derivatives/usds-margined-futures/market-data

### CoinGlass API v4

CoinGlass is an optional enrichment source for aggregated open-interest history, funding-rate history, global/top-trader long-short ratios, and liquidation history.

Authentication uses the CG-API-KEY request header. Endpoint access, historical depth, interval granularity, and request limits depend on the subscribed API plan. The client preserves API response fields and does not invent missing observations.

Base URL: https://open-api-v4.coinglass.com  
Official docs: https://docs.coinglass.com/reference/getting-started-with-your-api  
Endpoint catalogue: https://docs.coinglass.com/reference/endpoint-overview

## Current pipeline

~~~text
Binance exchangeInfo
        |
        v
All active USDT perpetual symbols
        |
        v
Closed OHLCV candles (no current incomplete candle)
        |
        +-------------------------+
        |                         |
        v                         v
Price DNA                  Volume DNA
        |                         |
        +------------+------------+
                     |
                     v
               Pressure DNA
                     |
                     v
     2-bit symbols A=00 C=01 G=10 T=11
                     |
                     v
       Four-category A/C/G/T distributions
                     |
                     v
       Historical equal-length windows
                     |
                     v
       CCCP Jensen-Shannon Centroid
                     |
                     v
       Latest-window JSD vs centroid
                     |
                     v
       Real-data CSV/API output + error report

CoinGlass API v4 ----> optional derivatives history
                       (plan permitting)
~~~

## DNA definitions

The binary mapping is fixed:

| Symbol | Bits | Integer |
|---|---|---:|
| A | 00 | 0 |
| C | 01 | 1 |
| G | 10 | 2 |
| T | 11 | 3 |

Initial channel definitions:
- **Price DNA:** strong down, weak down, weak up, strong up, using a rolling absolute-return quantile. The threshold is lagged so the current candle cannot influence its own threshold.
- **Volume DNA:** down/up direction crossed with below/above the prior rolling median volume.
- **Pressure DNA:** taker-buy share buckets. A/C represent stronger/weaker sell-side share; G/T represent weaker/stronger buy-side share.

These are explicit first-pass research encodings, not established market truths. Thresholds and mappings must be versioned and evaluated out-of-sample. Missing observations remain missing; they are not replaced with made-up values.

## Run the real-data scanner

Python 3.11+:

~~~bash
git clone https://github.com/LoOp575/DNA-LAB.git
cd DNA-LAB
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
~~~

Scan all active Binance USDT perpetual pairs using the latest 300 **closed** daily candles (default):

~~~bash
cyt-dna-scan --interval 1d --limit 300 --verbose
~~~

For four-hour data:

~~~bash
cyt-dna-scan --interval 4h --limit 300 --verbose
~~~

For one symbol only:

~~~bash
cyt-dna-scan --interval 1d --limit 300 --symbols BTCUSDT
~~~

The scanner writes a timestamped CSV and JSON error report under datasets/live/. Each symbol and timeframe is analyzed independently. For each of Price DNA, Volume DNA, and Pressure DNA, the engine builds four-category unigram distributions (A/C/G/T) from equal-length, non-overlapping historical windows. It excludes the newest window from centroid construction, computes one JSC with the CCCP iteration, then measures the newest window against that centroid using JSD. Each channel returns its centroid, latest distribution, JSD in nats, historical-window count, convergence flag, and iteration count. Each window contains 20 DNA symbols by default. A minimum of two historical windows plus one latest window is required; otherwise the channel reports insufficient_history. The existing bigram distributions remain descriptive metrics and are not silently mixed into the four-category JSC calculation. Symbols with failed requests are recorded in the error report. Generated datasets are git-ignored.

## BTCUSDT JSC forward-return research

A chronological research runner fetches **real closed BTCUSDT USD-M Futures candles** from Binance, inserts explicit missing-candle rows, calculates DNA/JSC features using only information available at each candle close, and labels subsequent returns at 1, 3, 6, and 12 candles. The default run uses 1h candles and up to 1,500 observations.

~~~bash
cyt-dna-btc-backtest --interval 1h --limit 1500 --horizons 1 3 6 12
~~~

The runner writes a feature/label CSV and a JSON report under `datasets/backtests/`. **Network note:** the hosted GitHub runner returned HTTP 451 from Binance USD-M Futures, which is a region/access restriction rather than a Python test failure. No alternate proxy or synthetic fallback is used. Run the command from a network/location where the official Binance public Futures API is available; otherwise provide a genuine exported BTCUSDT Futures kline CSV for offline research. It uses a chronological 70/30 split and reports holdout Spearman correlation, p-value, feature-sign agreement, mean/median forward return, and a simple training-majority direction baseline. It does **not** fit a trading model, optimize thresholds, or output BUY/SHORT probabilities. Forward horizons overlap, so adjacent labels are dependent; p-values must be treated cautiously. Results must be checked across intervals and out-of-time periods before any predictive claim.

## Configure CoinGlass

Put the API key only in the server-side .env file:

~~~dotenv
COINGLASS_API_KEY=your_key_here
COINGLASS_BASE_URL=https://open-api-v4.coinglass.com
~~~

Example Python use:

~~~python
from cyt_dna_lab.collectors.coinglass import CoinGlassClient

client = CoinGlassClient()
oi = client.history(metric="open_interest", symbol="BTC", interval="1d", limit=90)
print(oi.tail())
~~~

Supported metric names: open_interest, funding_rate, global_long_short, top_trader_account_ratio, top_trader_position_ratio, liquidation. Confirm each endpoint's required parameters and plan permissions in CoinGlass docs. Do not assume every metric is available to every subscription.

## Reading the live JSC comparison

- **Historical center (JSC):** the representative four-category distribution computed from valid historical windows only.
- **Latest distribution:** the four-category composition in the newest complete window, excluded from centroid fitting.
- **JSD (nats):** the distance-like divergence between those two distributions. It measures composition change, not direction or probability.
- **Net-balance delta (pp):** change in (G+T) minus (A+C), compared with the historical center. Positive means the latest window contains a larger share of positive-coded categories; negative means a larger share of negative-coded categories.
- **Pressure DNA:** A=strong sell, C=weak sell, G=weak buy, T=strong buy, based on taker-buy share. G+T is the buy-side category share, not the dollar amount of aggressive buying.
- **Volume DNA:** C+T is the high-relative-volume category share; G+T is the up-candle category share. These are separate dimensions of the same four-category encoding.

A positive net-balance delta is a descriptive composition shift, not a BUY signal. A negative delta is not automatically a SHORT signal. No JSD threshold or directional forecast is currently calibrated. Any predictive claim requires forward-return labels, chronological walk-forward evaluation, sample-size reporting, and comparison with simple baselines.

### Missing-observation integrity

JSC windows are anchored backwards from the latest window and preserve the original candle positions. A historical window containing a missing/invalid DNA symbol is skipped. An incomplete latest window is marked `incomplete_latest_window`; missing symbols are never removed and concatenated across a time gap. This prevents artificial adjacency and fabricated sequences.

## JSD and JSC research math

For probability distributions P and Q, M=(P+Q)/2:

~~~text
JSD(P,Q) = 0.5 KL(P||M) + 0.5 KL(Q||M)
KL(P||Q) = sum_i P_i * ln(P_i / Q_i)
~~~

Natural logarithms are used, so JSD is in nats and bounded by ln(2). Lower JSD means distributions are closer; it is not a probability.

The implemented Jensen-Shannon centroid minimizes weighted sum of JSD values on the probability simplex using the CCCP fixed-point iteration (natural-log coordinates):

~~~text
C* = argmin_C sum_k w_k * JSD(P_k, C)
subject to C_i >= 0 and sum_i C_i = 1
~~~

The CCCP update uses the gradient of the negative entropy generator in natural coordinates and its inverse-gradient softmax. Inputs are normalized; zero categories are moved to machine epsilon because the CCCP gradient requires an interior point of the simplex. The scanner currently uses additive-smoothed A/C/G/T unigram distributions, so all four categories are positive.

For each symbol, interval, and DNA channel, the newest fixed-length window is excluded from the historical centroid. The centroid is computed from the preceding equal-length windows, and the newest window is compared with it using JSD. This gives a per-coin distribution center and a measure of how different the latest distribution is from that center. **Neither the centroid nor JSD is an entry signal, a direction label, or a calibrated probability of an increase/decrease.**

## Research roadmap

- [x] Repository scope, data-source documentation, and architecture.
- [x] Binance USD-M collector and closed-candle handling.
- [x] Full active USDT perpetual universe scan.
- [x] Price, Volume, and Pressure DNA encoding.
- [x] Lagged rolling threshold to reduce look-ahead leakage.
- [x] CoinGlass v4 client for optional derivatives history.
- [x] JSD and CCCP-based JSC mathematical functions.\n- [x] Per-symbol/per-timeframe, per-channel four-category JSC centroids.\n- [x] Latest-window JSD comparison against each historical centroid.
- [x] Initial unit tests.
- [ ] Execute pytest in the deployment/build environment and fix all failures.
- [ ] Run live API collection and inspect coverage / rate-limit behavior.
- [ ] Persist normalized CoinGlass datasets and align timestamps.
- [ ] Validate centroid stability and window-size sensitivity on real historical market data.
- [x] BTCUSDT forward-return research runner with chronological holdout (results still need to be run and reviewed).
- [ ] Calibrate probabilities and report Brier Score, Log Loss, and calibration.
- [ ] Build the CYT-style scanner UI only after engine outputs are validated.

## Evaluation rules

1. Split by time, never random row split.
2. Fit rolling thresholds, scalers, centroids, and probability calibration only on training history.
3. Use forward returns only as labels, never as contemporaneous features.
4. Compare against simple baselines.
5. Report sample size, missingness, coverage, confusion matrix, balanced accuracy, Brier Score, Log Loss, and calibration.
6. Store source, symbol, interval, timestamps, API response metadata, and configuration version.
7. Never claim accuracy or predictive probabilities before out-of-sample validation.

## Security and disclaimer

Never commit .env, API keys, or secrets. Keep credentials on the backend/server. Binance public market-data access does not require a secret key. CoinGlass requires a valid API key and suitable subscription for protected endpoints.

This is a research and hobby project, provided as-is under the MIT License. Use at your own risk. Outputs may be wrong and are not financial advice. No trading or withdrawal functionality is included.
