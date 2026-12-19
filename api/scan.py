"""Vercel Python function: small live Binance Futures scanner endpoint."""
from __future__ import annotations
import json
import os
import sys
from http.server import BaseHTTPRequestHandler
from urllib.parse import parse_qs, urlparse

ROOT = os.path.dirname(os.path.dirname(__file__))
sys.path.insert(0, os.path.join(ROOT, "src"))

from cyt_dna_lab.collectors.binance import BinanceFuturesClient
from cyt_dna_lab.live_scan import analyze_symbol

class handler(BaseHTTPRequestHandler):
    def do_GET(self):
        query = parse_qs(urlparse(self.path).query)
        interval = query.get("interval", ["1d"])[0]
        limit = min(max(int(query.get("limit", ["120"])[0]), 30), 500)
        symbol = query.get("symbol", [None])[0]
        client = BinanceFuturesClient()
        try:
            if symbol:
                symbols = [symbol.upper()]
            else:
                symbols = client.usdt_perpetual_symbols()
            # Keep the first Vercel smoke test deliberately bounded.
            # Full-universe scans are run by the CLI/worker, not one serverless request.
            cap = min(max(int(query.get("cap", ["12"])[0]), 1), 30)
            selected = symbols[:cap]
            records = []
            errors = {}
            for item in selected:
                try:
                    frame = client.klines(item, interval=interval, limit=limit, closed_only=True)
                    records.append(analyze_symbol(item, frame))
                except Exception as exc:
                    errors[item] = str(exc)
            payload = {
                "source": "Binance USD-M Futures public API",
                "interval": interval,
                "requested_universe": len(symbols),
                "scanned": len(selected),
                "analyzed": len(records),
                "errors": errors,
                "results": records,
                "note": "Preview scan is capped to protect serverless execution time. No synthetic market data is used."
            }
            body = json.dumps(payload, default=str).encode()
            self.send_response(200)
        except Exception as exc:
            body = json.dumps({"error": str(exc)}).encode()
            self.send_response(502)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)
