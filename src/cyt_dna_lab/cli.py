"""Command-line entry point."""

import argparse
import json

import pandas as pd

from cyt_dna_lab.collectors.binance import BinanceFuturesClient
from cyt_dna_lab.config import settings
from cyt_dna_lab.scanner import inspect_market_frame


def main() -> None:
    parser = argparse.ArgumentParser(prog="cyt-dna", description="CYT DNA-LAB research CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("symbols", help="List active USDT perpetual futures symbols")

    candles = sub.add_parser("candles", help="Download public Binance futures klines")
    candles.add_argument("symbol", nargs="?", default=settings.default_symbol)
    candles.add_argument("--interval", default=settings.default_interval)
    candles.add_argument("--limit", type=int, default=settings.default_limit)
    candles.add_argument("--output", default=None)

    encode = sub.add_parser("encode", help="Encode a local Binance-style OHLCV CSV")
    encode.add_argument("csv_path")
    encode.add_argument("--n", type=int, default=2)

    args = parser.parse_args()
    client = BinanceFuturesClient()

    if args.command == "symbols":
        for symbol in client.usdt_perpetual_symbols():
            print(symbol)
    elif args.command == "candles":
        frame = client.klines(args.symbol, args.interval, args.limit)
        if args.output:
            frame.to_csv(args.output, index=False)
            print(f"Saved {len(frame)} rows to {args.output}")
        else:
            print(frame.tail().to_string(index=False))
    elif args.command == "encode":
        frame = pd.read_csv(args.csv_path)
        report = inspect_market_frame(frame, n=args.n)
        for key, value in report.items():
            if key == "encoded":
                continue
            if key.endswith("_distribution"):
                print(f"{key}: {json.dumps(value)}")
            else:
                print(f"{key}: {value}")


if __name__ == "__main__":
    main()
