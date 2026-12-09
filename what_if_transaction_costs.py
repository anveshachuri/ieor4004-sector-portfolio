import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--fee-bps", type=float, nargs="+", default=[0, 10, 25],
                        help="Fee per dollar purchased, in basis points (10 = 0.10%%).")
    args = parser.parse_args()
    if any(not np.isfinite(bps) or bps < 0 for bps in args.fee_bps):
        parser.error("Fee rates must be finite and nonnegative.")

    budget = 1_000_000
    weights = pd.read_csv(args.repo / "optimal_portfolio.csv").set_index("Ticker")["weight"]
    if (not weights.index.is_unique or not np.isfinite(weights).all()
            or (weights < 0).any() or abs(weights.sum() - 1) > 1e-6):
        raise ValueError("The baseline weights must be unique, nonnegative and sum to one.")
    weights = weights / weights.sum()

    raw = pd.read_csv(args.repo / "data/etf_daily_2023_2026.csv")
    prices = raw.pivot(index="Date", columns="Ticker", values="Adj Close")
    endpoints = prices.loc[["2025-12-31", "2026-09-30"], weights.index]
    if not np.isfinite(endpoints).all().all() or (endpoints <= 0).any().any():
        raise ValueError("Both dates need a positive adjusted close for every ETF.")
    growth = float((endpoints.iloc[1] / endpoints.iloc[0]) @ weights)
    rows = []
    for bps in sorted(set([0.0, *args.fee_bps])):
        rate = bps / 10_000
        invested = budget / (1 + rate)
        ending_value = invested * growth
        rows.append({
            "fee_bps": bps, "amount_invested": invested, "entry_fee": invested * rate,
            "ending_value": ending_value, "net_return_pct": 100 * (ending_value / budget - 1),
            "ending_value_lost_to_fee": budget * growth - ending_value,
        })

    results = pd.DataFrame(rows)
    output = args.repo / "results/what_if_transaction_costs.csv"
    output.parent.mkdir(exist_ok=True)
    results.to_csv(output, index=False)
    print("Buy and hold, January through September 2026. Holdings are valued at the September close.")
    print(results.to_string(index=False, float_format=lambda x: f"{x:,.2f}"))
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
