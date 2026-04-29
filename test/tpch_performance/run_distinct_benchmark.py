#!/usr/bin/env python3
"""
Run benchmark_and_validate.sh for Q23-26 at SF 1, 10, 50 and plot results.

Cardinality classification:
  LOW    Q23: DISTINCT (l_shipmode, l_returnflag, l_linestatus) — ~42 combos, constant
  MEDIUM Q24: DISTINCT l_suppkey (~10K×SF)
         Q26: DISTINCT o_custkey WHERE o_orderstatus='O' (~50K×SF filtered)
  HIGH   Q25: DISTINCT (l_orderkey, l_linenumber) — ~6M×SF near-unique rows

Usage:
  # Run benchmarks and plot:
  python run_distinct_benchmark.py

  # Skip benchmarks, plot from existing run dirs:
  python run_distinct_benchmark.py --plot-only \\
      --sf1-dir runs/2026-..._sf1_2iter \\
      --sf10-dir runs/2026-..._sf10_2iter \\
      --sf50-dir runs/2026-..._sf50_2iter
"""

import argparse
import csv
import glob
import os
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).parent.resolve()
PROJECT_DIR = (SCRIPT_DIR / "../..").resolve()
BENCHMARK_SCRIPT = SCRIPT_DIR / "benchmark_and_validate.sh"
RUNS_DIR = PROJECT_DIR / "runs"

DEFAULT_SCALE_FACTORS = [1, 10, 25]
QUERIES = [23, 24, 25, 26]
SCALE_FACTORS = DEFAULT_SCALE_FACTORS  # overridden by --scale-factors at runtime

CARDINALITY = {
    "LOW": {
        "queries": [23],
        "label": "Low Cardinality",
        "desc": "Q23: DISTINCT (l_shipmode, l_returnflag, l_linestatus)\n~42 distinct combos — constant across scale factors",
    },
    "MEDIUM": {
        "queries": [24, 26],
        "label": "Medium Cardinality",
        "desc": "Q24: DISTINCT l_suppkey  (~10K × SF rows)\nQ26: DISTINCT o_custkey WHERE o_orderstatus='O'",
    },
    "HIGH": {
        "queries": [25],
        "label": "High Cardinality",
        "desc": "Q25: DISTINCT (l_orderkey, l_linenumber)\n~6M × SF near-unique rows",
    },
}

DUCK_COLOR = "#4472C4"
SIR_COLOR = "#ED7D31"


# ---------------------------------------------------------------------------
# Benchmark runner
# ---------------------------------------------------------------------------
def run_benchmark(sf: int, timeout_s: int, iterations: int) -> Path | None:
    """Run benchmark_and_validate.sh for the given SF and return the run dir."""
    print(f"\n{'='*60}")
    print(f"Running benchmark: SF={sf}, queries={QUERIES}, "
          f"timeout={timeout_s}s, iterations={iterations}")
    print("="*60)

    env = os.environ.copy()
    if "SIRIUS_CONFIG_FILE" not in env:
        default_cfg = PROJECT_DIR / "test/cpp/integration/integration.cfg"
        if default_cfg.exists():
            env["SIRIUS_CONFIG_FILE"] = str(default_cfg)
            print(f"Using config: {default_cfg}")

    cmd = (
        ["bash", str(BENCHMARK_SCRIPT),
         "--timeout", str(timeout_s),
         "--iterations", str(iterations),
         str(sf)]
        + [str(q) for q in QUERIES]
    )

    # Pipe empty newline to skip the interactive "run note" prompt.
    proc = subprocess.run(
        cmd,
        input="\n",
        text=True,
        env=env,
        cwd=str(PROJECT_DIR),
    )

    if proc.returncode != 0:
        print(f"WARNING: benchmark exited with code {proc.returncode}")

    # Find the most-recently-modified run dir for this SF.
    matches = sorted(
        glob.glob(str(RUNS_DIR / f"*_sf{sf}_*iter")),
        key=os.path.getmtime,
        reverse=True,
    )
    if not matches:
        print(f"ERROR: no run directory found for SF={sf}")
        return None
    run_dir = Path(matches[0])
    print(f"Run dir: {run_dir}")
    return run_dir


# ---------------------------------------------------------------------------
# Timings parser
# ---------------------------------------------------------------------------
def parse_timings(run_dir: Path) -> dict:
    """
    Parse <run_dir>/timings.csv.
    Returns {engine: {query_key: warm_time_s}}, e.g. {"duckdb": {"Q23": 1.5}, ...}.
    Warm time = min of iterations 2+ (fallback to iter 1 if only one iteration).
    """
    timings_csv = run_dir / "timings.csv"
    if not timings_csv.exists():
        print(f"WARNING: {timings_csv} not found")
        return {}

    raw: dict[str, dict[str, dict[int, float]]] = {}
    with open(timings_csv, newline="") as f:
        for row in csv.DictReader(f):
            eng = row["engine"]
            q = row["query"]
            it = int(row["iteration"])
            try:
                t = float(row["runtime_s"])
            except (ValueError, KeyError):
                continue  # timed-out / errored queries write N/A
            raw.setdefault(eng, {}).setdefault(q, {})[it] = t

    result: dict[str, dict[str, float]] = {}
    for eng, queries in raw.items():
        result[eng] = {}
        for q, iters in queries.items():
            warm = {k: v for k, v in iters.items() if k > 1}
            if warm:
                result[eng][q] = min(warm.values())
            elif iters:
                result[eng][q] = iters[max(iters.keys())]
    return result


# ---------------------------------------------------------------------------
# Plot helpers
# ---------------------------------------------------------------------------
def _bar_group_positions(n_sfs: int, n_queries: int, group_gap: float = 0.6) -> list:
    """Return flat list of centre positions for each (sf, query) pair."""
    positions = []
    for sf_i in range(n_sfs):
        for q_i in range(n_queries):
            positions.append(sf_i * (n_queries + group_gap) + q_i)
    return positions


def _draw_cardinality_ax(
    ax: plt.Axes,
    card_key: str,
    all_timings: dict,
    bar_w: float = 0.35,
) -> None:
    """Populate a single Axes with bars and speedup annotations."""
    info = CARDINALITY[card_key]
    qs = info["queries"]
    positions = _bar_group_positions(len(SCALE_FACTORS), len(qs))

    duck_vals, sir_vals, speedups, x_labels = [], [], [], []

    for sf_i, sf in enumerate(SCALE_FACTORS):
        for q_i, q in enumerate(qs):
            qk = f"Q{q}"
            sf_data = all_timings.get(sf, {})
            d = sf_data.get("duckdb", {}).get(qk)
            s = sf_data.get("sirius", {}).get(qk)
            duck_vals.append(d if d is not None else 0)
            sir_vals.append(s if s is not None else 0)
            speedups.append(d / s if (d and s and s > 0) else None)
            x_labels.append(f"Q{q}\nSF{sf}")

    x = np.array(positions, dtype=float)

    ax.bar(x - bar_w / 2, duck_vals, bar_w,
           label="DuckDB CPU", color=DUCK_COLOR, alpha=0.88, zorder=3)
    ax.bar(x + bar_w / 2, sir_vals, bar_w,
           label="Sirius GPU", color=SIR_COLOR, alpha=0.88, zorder=3)

    # Speedup annotations
    for xp, spd, dv, sv in zip(x, speedups, duck_vals, sir_vals):
        if spd is not None:
            top = max(dv, sv)
            color = "green" if spd >= 1.0 else "red"
            ax.text(xp, top * 1.04 + ax.get_ylim()[1] * 0.005,
                    f"{spd:.1f}×",
                    ha="center", va="bottom", fontsize=8,
                    fontweight="bold", color=color)

    # SF group separators
    n_q = len(qs)
    group_gap = 0.6
    for sf_i in range(1, len(SCALE_FACTORS)):
        sep = sf_i * (n_q + group_gap) - group_gap / 2
        ax.axvline(x=sep, color="gray", linestyle="--", alpha=0.4, lw=0.8)

    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, fontsize=8)
    ax.set_ylabel("Execution Time (s)", fontsize=10)
    ax.set_xlabel("Query / Scale Factor", fontsize=10)
    ax.set_title(f"{info['label']}\n{info['desc']}", fontsize=9)
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3, zorder=0)
    ax.set_ylim(bottom=0)


def plot_graphs(all_timings: dict, output_dir: Path) -> None:
    """Generate three individual cardinality graphs + one combined figure."""
    output_dir.mkdir(parents=True, exist_ok=True)

    card_keys = ["LOW", "MEDIUM", "HIGH"]

    # --- Combined figure ---
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    fig.suptitle(
        "DuckDB CPU vs Sirius GPU — TPC-H DISTINCT Queries (Q23–Q26)\n"
        "Warm execution time; speedup annotations in green/red",
        fontsize=13, fontweight="bold",
    )
    for ax, ck in zip(axes, card_keys):
        _draw_cardinality_ax(ax, ck, all_timings)
        # Re-run to fix ylim for annotations
        _draw_cardinality_ax(ax, ck, all_timings)
    plt.tight_layout()
    combined_path = output_dir / "distinct_benchmark_combined.png"
    fig.savefig(combined_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Combined plot saved → {combined_path}")

    # --- Individual figures ---
    for ck in card_keys:
        fig, ax = plt.subplots(figsize=(9, 5))
        _draw_cardinality_ax(ax, ck, all_timings)
        fig.suptitle(
            "DuckDB CPU vs Sirius GPU Execution Time\n"
            "TPC-H DISTINCT Queries — warm run (speedup in green/red)",
            fontsize=11, fontweight="bold",
        )
        plt.tight_layout()
        out = output_dir / f"distinct_benchmark_{ck.lower()}_cardinality.png"
        fig.savefig(out, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"{ck} cardinality plot saved → {out}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--plot-only",
        action="store_true",
        help="Skip running benchmarks; parse existing run directories instead.",
    )
    p.add_argument(
        "--scale-factors", metavar="SF", nargs="+", type=int,
        default=DEFAULT_SCALE_FACTORS,
        help="Scale factors to benchmark (default: 1 10 50).",
    )
    p.add_argument(
        "--timeout", metavar="SECONDS", type=int, default=1200,
        help="Per-query timeout passed to benchmark_and_validate.sh (default: 1200).",
    )
    p.add_argument(
        "--iterations", metavar="N", type=int, default=2,
        help="Iterations per query (1 cold + N-1 warm, default: 2).",
    )
    p.add_argument("--sf1-dir", metavar="DIR",
                   help="Existing run directory for SF=1 (implies --plot-only).")
    p.add_argument("--sf10-dir", metavar="DIR",
                   help="Existing run directory for SF=10 (implies --plot-only).")
    p.add_argument("--sf50-dir", metavar="DIR",
                   help="Existing run directory for SF=50 (implies --plot-only).")
    p.add_argument(
        "--output-dir", metavar="DIR",
        default=str(SCRIPT_DIR / "plots"),
        help="Directory for output plots (default: test/tpch_performance/plots/).",
    )
    return p


def main() -> None:
    global SCALE_FACTORS
    args = build_parser().parse_args()
    SCALE_FACTORS = sorted(args.scale_factors)

    plot_only = args.plot_only or any(
        [args.sf1_dir, args.sf10_dir, args.sf50_dir]
    )

    explicit_dirs = {
        1:  Path(args.sf1_dir)  if args.sf1_dir  else None,
        10: Path(args.sf10_dir) if args.sf10_dir else None,
        50: Path(args.sf50_dir) if args.sf50_dir else None,
    }

    all_timings: dict[int, dict] = {}

    if plot_only:
        for sf in SCALE_FACTORS:
            run_dir = explicit_dirs.get(sf)
            if run_dir is None:
                matches = sorted(
                    glob.glob(str(RUNS_DIR / f"*_sf{sf}_*iter")),
                    key=os.path.getmtime,
                    reverse=True,
                )
                if matches:
                    run_dir = Path(matches[0])
                    print(f"SF={sf}: using latest run dir {run_dir}")
                else:
                    print(f"SF={sf}: no run directory found, skipping.")
                    all_timings[sf] = {}
                    continue
            print(f"SF={sf}: parsing {run_dir}")
            all_timings[sf] = parse_timings(run_dir)
    else:
        for sf in SCALE_FACTORS:
            run_dir = run_benchmark(sf, args.timeout, args.iterations)
            all_timings[sf] = parse_timings(run_dir) if run_dir else {}

    plot_graphs(all_timings, Path(args.output_dir))
    print("\nAll done.")


if __name__ == "__main__":
    main()
