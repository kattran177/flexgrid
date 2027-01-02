#!/usr/bin/env python3
"""
run_v0.py: run the v0 model for every scenario and event and write tables and figures.

    python run_v0.py --params params.csv
    python run_v0.py --params params.csv --scenarios A B C --Ns 1000 10000 100000 --no-plots

Columns: ratio = P90 / headline (includes structural losses); exp.ratio = expected / headline;
firmness = P90 / expected (how much of the expected delivery holds at 90%).

Outputs (default folder ./results_v0):
    results_v0.csv        one row per scenario x event x portfolio size x (independent | correlated)
    sensitivity_v0.csv    one-at-a-time low/high swings for the reliability ratio
    fig1_distribution.png headline vs dependable, independent vs correlated
    fig2_ratio_vs_N.png   reliability ratio against portfolio size
    fig3_scenarios.png    scenario comparison
    fig4_tornado.png      what drives the answer

EVERYTHING HERE IS v0: values are your register's numbers, and rows that are not
"verified" are placeholders. Do not quote these outputs in the report.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from params import load_params
from simulate import EVENTS, SCENARIOS, params_used, run_scenario, tornado
from technical import REGIMES, technical_params_used


def evidence_summary(ps, scenario_list, windows=None, technical="none"):
    used = set()
    for s in scenario_list:
        for e in EVENTS:
            used.update(params_used(s, e))
    if windows is not None:
        used -= {"event_hours_peak", "event_hours_surplus"}
    if technical and technical != "none":
        used.update(technical_params_used(technical))
    verified = sorted(p for p in used if ps.is_verified(p) and p not in ps.defaults_used)
    defaults = sorted(set(ps.defaults_used) & used)
    # NEW: distinguish unchecked (source found, not read) from assumption (no source)
    unchecked = sorted(p for p in used
                       if p not in verified and p not in defaults
                       and "unchecked" in ps.status(p).lower())
    assumption = sorted(p for p in used
                        if p not in verified and p not in defaults
                        and "unchecked" not in ps.status(p).lower())
    return verified, unchecked, assumption, defaults


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--params", default="params.csv")
    ap.add_argument("--out", default="results_v0")
    ap.add_argument("--scenarios", nargs="+", default=["A", "B", "B_manual", "C"], choices=list(SCENARIOS))
    ap.add_argument("--Ns", nargs="+", type=int, default=[1000, 10000, 100000])
    ap.add_argument("--portfolios", type=int, default=200)
    ap.add_argument("--events", type=int, default=50)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--no-plots", action="store_true")
    ap.add_argument("--windows", default=None, help="path to event_windows.csv from events.py (T19); default uses register placeholders")
    ap.add_argument(
        "--technical",
        default="none",
        choices=list(REGIMES),
        help="technical reliability regime (T23); default 'none' keeps v0 behavioural output unchanged",
    )
    args = ap.parse_args(argv)

    ps = load_params(args.params)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tech_arg = None if args.technical == "none" else args.technical
    kw = dict(portfolios=args.portfolios, events=args.events, seed=args.seed,
              windows=args.windows, technical=tech_arg)

    print("=" * 78)
    print("v0 MODEL: PLACEHOLDER-GRADE OUTPUT. Not for the report until parameters are verified.")
    if tech_arg is not None:
        print(f"Technical reliability layer enabled: regime = {tech_arg} (T23)")
    print("=" * 78)

    rows = []
    for event in EVENTS:
        for scen in args.scenarios:
            for N in args.Ns:
                for label, sigma in (("independent", 0.0), ("correlated", None)):
                    r = run_scenario(ps, scen, event, N=N, sigma=sigma, **kw)
                    rows.append({"scenario": scen, "event": event, "N": N, "responses": label, "sigma": r.sigma,
                                 "p_eff_kw": round(r.p_eff_kw, 3), **{k: round(v, 4) for k, v in r.summary.items()}})
    with (out / "results_v0.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # console table: central portfolio size, correlated responses
    N0 = int(round(ps.get("N")))
    print(f"\nPortfolio N = {N0:,}; correlated responses (sigma = {ps.get('sigma'):g}); P90 = 10th percentile\n")
    print(f"{'event':<18}{'scen':<10}{'headline MW':>12}{'expected MW':>13}{'P90 MW':>9}{'ratio':>8}{'exp.ratio':>11}{'firmness':>10}")
    for event in EVENTS:
        for scen in args.scenarios:
            r = run_scenario(ps, scen, event, N=N0, **kw)
            s = r.summary
            print(f"{event:<18}{scen:<10}{s['headline_mw']:>12.2f}{s['expected_mw']:>13.3f}{s['dependable_p90_mw']:>9.3f}"
                  f"{s['reliability_ratio']:>8.1%}{s['expected_ratio']:>11.1%}{s['firmness']:>10.1%}")

    # sensitivity for scenario B (or the first requested), both events
    focus = "B" if "B" in args.scenarios else args.scenarios[0]
    sens = []
    for event in EVENTS:
        for row in tornado(ps, focus, event, N=N0, **kw):
            sens.append({"scenario": focus, "event": event, **{k: round(v, 5) if isinstance(v, float) else v for k, v in row.items()}})
    with (out / "sensitivity_v0.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(sens[0]))
        w.writeheader()
        w.writerows(sens)

    verified, unchecked, assumption, defaults = evidence_summary(
        ps, args.scenarios, windows=args.windows, technical=args.technical
    )
    print(f"\nParameters used: {len(verified)} verified, {len(unchecked)} source-found-unchecked, "
      f"{len(assumption)} assumption, {len(defaults)} CODE DEFAULTS")
    if unchecked:
        print("  source found unchecked :", ", ".join(unchecked))
    if assumption:
        print("  assumption (no source)  :", ", ".join(assumption))
    if defaults:
        print("  CODE DEFAULTS (not in your CSV, replace them):", ", ".join(defaults))
    for n in ps.notes:
        print("  note:", n)
    print(f"\nTables written to {out}/")

    if not args.no_plots:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            print("matplotlib not available, tables only.")
            return 0

        n_ev = len(EVENTS)
        # Fig 1: distribution, focus scenario, all events, independent vs correlated
        fig, axes = plt.subplots(1, n_ev, figsize=(5.5 * n_ev, 4))
        for ax, event in zip(np.atleast_1d(axes), EVENTS):
            for label, sigma, colour in (("independent", 0.0, "#1f77b4"), ("correlated", None, "#d62728")):
                r = run_scenario(ps, focus, event, N=N0, sigma=sigma, **kw)
                ax.hist(r.delivered_mw, bins=40, alpha=0.5, color=colour, label=label)
                ax.axvline(r.summary["dependable_p90_mw"], color=colour, ls="--")
            top = max(float(r.delivered_mw.max()), 1e-9)
            ax.set_xlim(0, top * 1.35)  # zoom on the distribution; the headline is usually far off-scale
            ax.text(0.98, 0.95, f"headline = {r.headline_mw:.0f} MW\n(off-scale)", transform=ax.transAxes,
                    ha="right", va="top", fontsize=8)
            ax.set_title(f"{event} event, scenario {focus}")
            ax.set_xlabel("delivered MW")
            ax.legend(fontsize=8)
        fig.suptitle("v0 PLACEHOLDER: headline vs dependable (dashed = P90)")
        fig.tight_layout()
        fig.savefig(out / "fig1_distribution.png", dpi=150)
        plt.close(fig)

        # Fig 2: ratio vs N
        Ns = sorted(set(args.Ns + [N0]))
        fig, axes = plt.subplots(1, n_ev, figsize=(5.5 * n_ev, 4))
        for ax, event in zip(np.atleast_1d(axes), EVENTS):
            for label, sigma, ls in (("independent", 0.0, "-"), ("correlated", None, "--")):
                ys = [run_scenario(ps, focus, event, N=n, sigma=sigma, **kw).summary["reliability_ratio"] for n in Ns]
                ax.plot(Ns, ys, ls, marker="o", label=label)
            ax.set_xscale("log")
            ax.set_title(f"{event}, scenario {focus}")
            ax.set_xlabel("portfolio size N")
            ax.set_ylabel("P90 / headline")
            ax.legend(fontsize=8)
        fig.suptitle("v0 PLACEHOLDER: reliability ratio vs portfolio size")
        fig.tight_layout()
        fig.savefig(out / "fig2_ratio_vs_N.png", dpi=150)
        plt.close(fig)

        # Fig 3: scenario comparison
        fig, axes = plt.subplots(1, n_ev, figsize=(5.5 * n_ev, 4))
        for ax, event in zip(np.atleast_1d(axes), EVENTS):
            vals = [run_scenario(ps, s, event, N=N0, **kw).summary["reliability_ratio"] for s in args.scenarios]
            ax.bar(args.scenarios, vals, color="#4c78a8")
            ax.set_title(f"{event} event")
            ax.set_ylabel("P90 / headline")
        fig.suptitle("v0 PLACEHOLDER: scenario comparison (correlated responses)")
        fig.tight_layout()
        fig.savefig(out / "fig3_scenarios.png", dpi=150)
        plt.close(fig)

        # Fig 4: tornado
        fig, axes = plt.subplots(1, n_ev, figsize=(5.5 * n_ev, 4.5))
        for ax, event in zip(np.atleast_1d(axes), EVENTS):
            data = [r for r in sens if r["event"] == event][:8][::-1]
            base = data[0]["base"]
            for i, r in enumerate(data):
                lo, hi = sorted((r["ratio_at_low"], r["ratio_at_high"]))
                ax.barh(i, hi - lo, left=lo, color="#f58518")
            ax.axvline(base, color="black", lw=1)
            ax.set_yticks(range(len(data)))
            ax.set_yticklabels([r["param"] for r in data])
            ax.set_title(f"{event}, scenario {focus}")
            ax.set_xlabel("P90 / headline")
        fig.suptitle("v0 PLACEHOLDER: what drives the answer")
        fig.tight_layout()
        fig.savefig(out / "fig4_tornado.png", dpi=150)
        plt.close(fig)
        print("Figures written.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
