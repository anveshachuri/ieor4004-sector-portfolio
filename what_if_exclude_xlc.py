import argparse
from pathlib import Path

import pandas as pd


def main():
    parser = argparse.ArgumentParser(description="Check the 20% return target with and without XLC.")
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    args = parser.parse_args()
    returns = pd.read_csv(args.repo / "data/mu.csv", index_col="Ticker")["mu"]
    if not returns.index.is_unique or returns.isna().any():
        raise ValueError("Expected one estimated return per ETF.")

    rows = []
    for label, eligible in [("All ETFs", returns), ("Without XLC", returns.drop("XLC"))]:
        top_five = eligible.nlargest(5)
        if len(top_five) < 5:
            raise ValueError("At least five ETFs are needed with a 20% cap.")
        maximum = top_five.mean()
        feasible = "feasible" if maximum >= 0.20 else "infeasible"
        rows.append({
            "scenario": label,
            "etfs_at_20pct_each": ", ".join(top_five.index),
            "max_estimated_annual_return_pct": 100 * maximum,
            "annual_return_target_pct": 20,
            "target_feasibility": feasible,
        })
        print(f"{label}: {', '.join(top_five.index)} at 20% each")
        print(f"Maximum estimated annual return: {maximum:.4%}; 20% target: {feasible}")

    output = args.repo / "results/what_if_exclude_xlc.csv"
    output.parent.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(output, index=False, float_format="%.6f")
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
