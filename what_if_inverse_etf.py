import argparse
from pathlib import Path

import gurobipy as gp
import numpy as np
import pandas as pd


BUDGET = 1_000_000
RETURN_TARGET = 0.20
WEIGHT_CAP = 0.20
LIQUIDITY_PENALTY = 0.01
ENTRY = "2025-12-31"
END = "2026-09-30"


def load_inputs(repo, sqqq_file):
    baseline = pd.read_csv(repo / "optimal_portfolio.csv").set_index("Ticker")["weight"]
    if (not baseline.index.is_unique or not np.isfinite(baseline).all()
            or (baseline < 0).any() or abs(baseline.sum() - 1) > 1e-6):
        raise ValueError("Invalid weights in optimal_portfolio.csv.")
    baseline = baseline / baseline.sum()
    sectors = pd.read_csv(repo / "data/etf_daily_2023_2026.csv", parse_dates=["Date"])
    sectors = sectors[sectors["Ticker"].isin(baseline.index)]
    sqqq = pd.read_csv(sqqq_file, parse_dates=["Date"])
    if set(sqqq["Ticker"]) != {"SQQQ"}:
        raise ValueError("The additional ETF price file must contain SQQQ.")
    raw = pd.concat([sectors, sqqq], ignore_index=True)
    raw = raw[raw["Date"].between("2023-12-01", END)].copy()
    raw["dollar_volume"] = raw["Close"] * raw["Volume"]
    tickers = [*baseline.index, "SQQQ"]
    prices = raw.pivot(index="Date", columns="Ticker", values="Adj Close")[tickers].sort_index()
    volume = raw.pivot(index="Date", columns="Ticker", values="dollar_volume")[tickers]
    training_volume = volume.loc["2024-01-01":ENTRY]
    if (len(training_volume) != 502 or not np.isfinite(training_volume).all().all()
            or (training_volume <= 0).any().any()):
        raise ValueError("Expected 502 trading days of dollar volume for every ETF in 2024–2025.")
    if not np.isfinite(prices).all().all() or (prices <= 0).any().any():
        raise ValueError("Prices must cover the same trading days for all ETFs.")
    train = prices.loc[:ENTRY]
    monthly = train.groupby(train.index.to_period("M")).last().pct_change().iloc[1:]
    if len(monthly) != 24 or monthly.isna().any().any():
        raise ValueError("Expected 24 monthly returns from January 2024 through December 2025.")
    avg_volume = training_volume.mean()
    q = avg_volume.min() / avg_volume
    test = prices.loc[ENTRY:END]
    if len(test) != 188 or test.index[0] != pd.Timestamp(ENTRY) or test.index[-1] != pd.Timestamp(END):
        raise ValueError("Expected the entry close and all 187 backtest trading days.")
    return baseline.reindex(tickers, fill_value=0), 12 * monthly.mean(), 12 * monthly.cov(), q, test


def optimize(mu, cov, q):
    with gp.Env(empty=True) as env:
        env.setParam("OutputFlag", 0)
        env.start()
        with gp.Model(env=env) as model:
            model.Params.BarConvTol = 1e-10
            w = model.addMVar(len(mu), lb=0, ub=WEIGHT_CAP, name="weight")
            model.addConstr(w.sum() == 1)
            model.addConstr(mu.to_numpy() @ w >= RETURN_TARGET)
            model.setObjective(w @ cov.to_numpy() @ w + LIQUIDITY_PENALTY * (q.to_numpy() @ w))
            model.optimize()
            if model.Status != gp.GRB.OPTIMAL:
                raise RuntimeError(f"Gurobi returned status {model.Status} for the expanded portfolio.")
            weights = pd.Series(w.X, index=mu.index)
    return weights / weights.sum()


def main():
    parser = argparse.ArgumentParser(description="Test SQQQ in the sector portfolio.")
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--sqqq-file", type=Path, help="Defaults to data/sqqq_daily.csv in the repository.")
    parser.add_argument("--sqqq-pct", type=float, default=5, help="Initial SQQQ percentage in the fixed example.")
    args = parser.parse_args()
    if not 0 <= args.sqqq_pct <= 100 * WEIGHT_CAP:
        parser.error("The fixed SQQQ allocation must be between 0 and 20 percent.")

    sqqq_file = args.sqqq_file or args.repo / "data/sqqq_daily.csv"
    baseline, mu, cov, q, prices = load_inputs(args.repo, sqqq_file)
    optimal = optimize(mu, cov, q)
    share = args.sqqq_pct / 100
    fixed = (1 - share) * baseline
    fixed.loc["SQQQ"] = share
    portfolios = {"Original": baseline, "SQQQ allowed": optimal, f"Fixed {args.sqqq_pct:g}% SQQQ": fixed}

    relative_prices = prices / prices.iloc[0]
    rows = []
    for name, weights in portfolios.items():
        wealth = relative_prices @ weights
        estimate = float(mu @ weights)
        rows.append({
            "portfolio": name, "sqqq_weight_pct": 100 * weights["SQQQ"],
            "estimated_annual_return_pct": 100 * estimate,
            "meets_20pct_estimated_target": bool(estimate >= RETURN_TARGET - 1e-6),
            "backtest_return_pct": 100 * (wealth.iloc[-1] - 1),
            "annualized_volatility_pct": 100 * np.sqrt(252) * wealth.pct_change().std(),
            "max_drawdown_pct": 100 * (wealth / wealth.cummax() - 1).min(),
            "ending_value": BUDGET * wealth.iloc[-1],
        })

    results = pd.DataFrame(rows)
    output = args.repo / "results"
    output.mkdir(exist_ok=True)
    results.to_csv(output / "what_if_inverse_etf.csv", index=False)
    pd.DataFrame(portfolios).to_csv(output / "what_if_inverse_weights.csv", index_label="Ticker")
    print("January through September 2026, buy and hold, no explicit trading fees.")
    print(results.to_string(index=False, float_format=lambda x: f"{x:,.2f}"))
    print(f"SQQQ alone returned {relative_prices['SQQQ'].iloc[-1] - 1:.2%}.")
    print(f"Saved the comparison and starting weights in {output}")


if __name__ == "__main__":
    main()
