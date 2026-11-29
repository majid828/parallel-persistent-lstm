"""Compare the three daily seq_length = 365 runs on the test period.

Usage (from the repository root, after training and `nh-run evaluate --period test` of every run):

    python test/test_configs/seq365_comparison/compare_seq365.py /home/mhshah1/runs/seq365_comparison

For every experiment the newest run folder '<experiment_name>_<ddmm_HHMMSS>' is used, and in it the test metrics of
the latest evaluated epoch. Writes seq365_comparison_metrics.csv (one row per basin) and seq365_comparison_nse_cdf.png
next to the run folders.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

EXPERIMENTS = {
    "seq365_fixed_lstm": "Fixed-sequence LSTM",
    "seq365_persistent_homogeneous": "Persistent LSTM (homogeneous)",
    "seq365_persistent_parallel": "Persistent LSTM (parallel)",
}
METRICS = ["NSE", "KGE", "Alpha-NSE", "Beta-NSE"]


def _latest_test_metrics(run_root: Path, experiment: str) -> Path:
    runs = sorted((p for p in run_root.glob(f"{experiment}_*") if p.is_dir()), key=lambda p: p.stat().st_mtime)
    if not runs:
        raise FileNotFoundError(f"No run folder '{experiment}_*' in {run_root}.")
    run = runs[-1]
    files = sorted((run / "test").glob("model_epoch*/test_metrics.csv"))
    if not files:
        raise FileNotFoundError(f"No test metrics in {run}. Run: nh-run evaluate --run-dir {run} --period test")
    return files[-1]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_root", type=Path, help="run_dir of the three configs")
    args = parser.parse_args(argv)

    tables = {}
    for experiment, label in EXPERIMENTS.items():
        path = _latest_test_metrics(args.run_root, experiment)
        print(f"{label:32s} {path}")
        df = pd.read_csv(path, dtype={"basin": str}).set_index("basin")
        tables[label] = df[[m for m in METRICS if m in df.columns]]

    # only basins evaluated by all three runs
    common = sorted(set.intersection(*(set(t.index) for t in tables.values())))
    print(f"\n{len(common)} basins evaluated by all three runs (test period).\n")

    rows = []
    for label, df in tables.items():
        df = df.loc[common]
        row = {"model": label}
        for m in df.columns:
            row[f"median {m}"] = df[m].median()
        row["mean NSE"] = df["NSE"].mean()
        row["basins NSE < 0"] = int((df["NSE"] < 0).sum())
        rows.append(row)
    summary = pd.DataFrame(rows).set_index("model")
    with pd.option_context("display.float_format", "{:.3f}".format, "display.width", 200):
        print(summary.to_string())

    print("\nHead-to-head (share of basins where the row model has the higher test NSE):")
    labels = list(tables)
    nse = pd.DataFrame({label: tables[label].loc[common, "NSE"] for label in labels})
    for a in labels:
        for b in labels:
            if a != b:
                valid = nse[[a, b]].dropna()
                print(f"  {a:32s} vs {b:32s} {100 * (valid[a] > valid[b]).mean():5.1f} %  (n={len(valid)})")

    merged = pd.concat({label: tables[label].loc[common] for label in labels}, axis=1)
    out_csv = args.run_root / "seq365_comparison_metrics.csv"
    merged.to_csv(out_csv)
    print(f"\nPer-basin metrics: {out_csv}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available: no figure written.")
        return 0
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for label, style in zip(labels, ["-", "--", ":"]):
        values = np.sort(nse[label].dropna().values)
        ax.plot(values, np.arange(1, len(values) + 1) / len(values), style, lw=1.8, color="black", label=label)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Test NSE")
    ax.set_ylabel("Fraction of basins (CDF)")
    ax.set_title(f"Daily, seq_length = 365, {len(common)} basins", fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    out_png = args.run_root / "seq365_comparison_nse_cdf.png"
    fig.savefig(out_png, dpi=200)
    print(f"NSE CDF figure:     {out_png}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
