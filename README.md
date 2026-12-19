# CYT DNA-LAB

**Real-market research laboratory for four-symbol Market DNA Encoding, Jensen-Shannon Divergence (JSD), and Jensen-Shannon Centroid (JSC).**

CYT DNA-LAB is a separate research repository. Its scanner reads actual Binance USD-M Futures market data. CoinGlass API v4 is an optional derivatives-data source when the account's API plan permits the requested endpoint. The application does not generate synthetic candles, prices, volumes, or market observations.

> **Research status:** data collection and deterministic encoding are implemented. Bullish/Sideways/Bearish prediction probabilities are not yet available. A nearest-centroid label must not be presented as a calibrated probability.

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
       Unigram / bigram / entropy metrics
                     |
                     v
       Real-data CSV snapshot + error report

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

Scan all active Binance USDT perpetual pairs using the latest 120 **closed** daily candles:

~~~bash
cyt-dna-scan --interval 1d --limit 120 --verbose
~~~

For four-hour data:

~~~bash
cyt-dna-scan --interval 4h --limit 300 --verbose
~~~

For one symbol only:

~~~bash
cyt-dna-scan --interval 1d --limit 180 --symbols BTCUSDT
~~~

The scanner writes a timestamped CSV and JSON error report under datasets/live/. The CSV contains the latest closed candle, latest DNA symbols, encoded sequences, n-gram distributions, entropy, observation counts, and a data-readiness status. Symbols with failed requests are recorded in the error report. Generated datasets are git-ignored.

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

## JSD and JSC research math

For probability distributions P and Q, M=(P+Q)/2:

~~~text
JSD(P,Q) = 0.5 KL(P||M) + 0.5 KL(Q||M)
KL(P||Q) = sum_i P_i * ln(P_i / Q_i)
~~~

Natural logarithms are used, so JSD is in nats and bounded by ln(2). Lower JSD means distributions are closer; it is not a probability.

The implemented Jensen-Shannon centroid minimizes weighted sum of JSD values on the probability simplex:

~~~text
C* = argmin_C sum_k w_k * JSD(P_k, C)
subject to C_i >= 0 and sum_i C_i = 1
~~~

This objective is not the same as minimizing the sum of square-root JSD distances.

## Research roadmap

- [x] Repository scope, data-source documentation, and architecture.
- [x] Binance USD-M collector and closed-candle handling.
- [x] Full active USDT perpetual universe scan.
- [x] Price, Volume, and Pressure DNA encoding.
- [x] Lagged rolling threshold to reduce look-ahead leakage.
- [x] CoinGlass v4 client for optional derivatives history.
- [x] JSD and constrained JSC mathematical functions.
- [x] Initial unit tests.
- [ ] Execute pytest and fix all failures.
- [ ] Run live API collection and inspect coverage / rate-limit behavior.
- [ ] Persist normalized CoinGlass datasets and align timestamps.
- [ ] Build historical class references using strictly past training windows.
- [ ] Three-day forward-label research and walk-forward backtesting.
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
