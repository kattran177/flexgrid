"""
make_all_figures.py: every report figure from params + seed + (optional) windows (T30).

Orchestrates the existing figure code in run_v0.py and the scenario/value tables
from scenarios.py and value.py, so `python make_all_figures.py --params params.csv`
regenerates every figure reproducibly. Fixed seeds.

Figures produced (default ./figures):
    fig1_distribution.png    headline vs dependable, independent vs correlated (focus scenario)
    fig2_ratio_vs_N.png      reliability ratio against portfolio size (from scenarios.portfolio_sweep)
    fig3_scenarios.png       scenario comparison (from scenarios.scenario_compare)
    fig4_tornado.png         top drivers (from sensitivity.tornado)
    fig5_value.png           dependable MW -> share of peak, share of dispatch-down, CO2 per event
    fig6_inclusion.png       inclusion: eligible share by scenario + population shares

Tables written alongside (./figures/tables):
    portfolio_sweep.csv, scenario_compare.csv, inclusion.csv,
    peak_value.csv, surplus_value.csv, co2_value.csv, sensitivity.csv

USAGE
    python make_all_figures.py --params params.csv
    python make_all_figures.py --params params.csv --windows data/processed/event_windows.csv
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from params import load_params
from simulate import EVENTS, SCENARIOS, run_scenario, tornado
from scenarios import portfolio_sweep, scenario_compare, inclusion_metrics, SWEEP_NS
from value import SURPLUS_EVENTS, peak_value, surplus_value, co2_value

SEED = 1
PORTFOLIOS = 200
EVENTS_N = 50


def _write(rows, path: Path):
    if not rows:
        path.write_text("")
        return
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--params", default="params.csv")
    ap.add_argument("--windows", default=None)
    ap.add_argument("--out", default="figures")
    ap.add_argument("--focus", default="B", choices=list(SCENARIOS))
    args = ap.parse_args(argv)

    ps = load_params(args.params)
    out = Path(args.out)
    tables = out / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    kw = dict(portfolios=PORTFOLIOS, events=EVENTS_N, seed=SEED, windows=args.windows)

    print("=" * 78)
    print("T30 make_all_figures: v0 PLACEHOLDER-GRADE until the register is verified")
    print("=" * 78)

    N0 = int(round(ps.get("N")))

    # --- tables ---
    sweep = portfolio_sweep(ps, scenarios=list(SCENARIOS), **kw)
    _write(sweep, tables / "portfolio_sweep.csv")
    comp = scenario_compare(ps, N=N0, scenarios=list(SCENARIOS), **kw)
    _write(comp, tables / "scenario_compare.csv")
    incl = inclusion_metrics(ps)
    _write(incl, tables / "inclusion.csv")

    # sensitivity (focus scenario, both events)
    sens = []
    for event in EVENTS:
        for r in tornado(ps, args.focus, event, N=N0, **kw):
            sens.append({"event": event, "param": r["param"],
                         "ratio_at_low": round(r["ratio_at_low"], 5),
                         "ratio_at_high": round(r["ratio_at_high"], 5),
                         "base": round(r["base"], 5), "swing": round(r["swing"], 5)})
    _write(sens, tables / "sensitivity.csv")

    # value (focus scenario, peak plus each surplus event)
    res = {e: run_scenario(ps, args.focus, e, N=N0, **kw).summary for e in EVENTS}
    peak_rows = peak_value(ps, {args.focus: res["peak"]["dependable_p90_mw"]})
    loaded_ws = []
    if args.windows:
        from simulate import load_windows
        loaded_ws = load_windows(args.windows)
    surplus_rows: list[dict] = []
    for ev_type in SURPLUS_EVENTS:
        ev_ws = [w for w in loaded_ws if w.type == ev_type]
        hours_ev = (sum(w.hours for w in ev_ws) / len(ev_ws)) if ev_ws else ps.get("event_hours_surplus")
        surplus_rows.extend(surplus_value(ps, {args.focus: res[ev_type]["dependable_p90_mw"]}, hours_ev, event=ev_type))
    co2_rows = co2_value(ps, surplus_rows)
    _write(peak_rows, tables / "peak_value.csv")
    _write(surplus_rows, tables / "surplus_value.csv")
    _write(co2_rows, tables / "co2_value.csv")

    # --- figures ---
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available: tables only.")
        return 0

    # fig1: distribution (focus scenario, both events, independent vs correlated)
    n = len(EVENTS)
    fig, axes = plt.subplots(1, n, figsize=(5.5 * n, 4))
    for ax, event in zip(axes, EVENTS):
        for label, sigma, colour in (("independent", 0.0, "#1f77b4"), ("correlated", None, "#d62728")):
            r = run_scenario(ps, args.focus, event, N=N0, sigma=sigma, **kw)
            ax.hist(r.delivered_mw, bins=40, alpha=0.5, color=colour, label=label)
            ax.axvline(r.summary["dependable_p90_mw"], color=colour, ls="--")
        top = max(float(r.delivered_mw.max()), 1e-9)
        ax.set_xlim(0, top * 1.35)
        ax.text(0.98, 0.95, f"headline = {r.headline_mw:.0f} MW\n(off-scale)", transform=ax.transAxes,
                ha="right", va="top", fontsize=8)
        ax.set_title(f"{event} event, scenario {args.focus}")
        ax.set_xlabel("delivered MW")
        ax.legend(fontsize=8)
    fig.suptitle("v0 PLACEHOLDER: headline vs dependable (dashed = P90)")
    fig.tight_layout()
    fig.savefig(out / "fig1_distribution.png", dpi=150)
    plt.close(fig)

    # fig2: ratio vs N
    n = len(EVENTS)
    fig, axes = plt.subplots(1, n, figsize=(5.5 * n, 4))
    Ns = sorted({int(r["N"]) for r in sweep})
    for ax, event in zip(axes, EVENTS):
        for label, ls in (("independent", "-"), ("correlated", "--")):
            sub = [r for r in sweep if r["event"] == event and r["scenario"] == args.focus and r["responses"] == label]
            sub.sort(key=lambda r: r["N"])
            ax.plot([r["N"] for r in sub], [r["reliability_ratio"] for r in sub], ls, marker="o", label=label)
        ax.set_xscale("log")
        ax.set_title(f"{event}, scenario {args.focus}")
        ax.set_xlabel("portfolio size N")
        ax.set_ylabel("P90 / headline")
        ax.legend(fontsize=8)
    fig.suptitle("v0 PLACEHOLDER: reliability ratio vs portfolio size")
    fig.tight_layout()
    fig.savefig(out / "fig2_ratio_vs_N.png", dpi=150)
    plt.close(fig)

    # fig3: scenario comparison
    n = len(EVENTS)
    fig, axes = plt.subplots(1, n, figsize=(5.5 * n, 4))
    for ax, event in zip(axes, EVENTS):
        sub = [r for r in comp if r["event"] == event]
        ax.bar([r["scenario"] for r in sub], [r["reliability_ratio"] for r in sub], color="#4c78a8")
        ax.set_title(f"{event} event")
        ax.set_ylabel("P90 / headline")
    fig.suptitle("v0 PLACEHOLDER: scenario comparison (correlated responses)")
    fig.tight_layout()
    fig.savefig(out / "fig3_scenarios.png", dpi=150)
    plt.close(fig)

    # fig4: tornado
    n = len(EVENTS)
    fig, axes = plt.subplots(1, n, figsize=(5.5 * n, 4))
    for ax, event in zip(axes, EVENTS):
        data = [r for r in sens if r["event"] == event][:8][::-1]
        base = data[0]["base"] if data else 0.0
        for i, r in enumerate(data):
            lo, hi = sorted((r["ratio_at_low"], r["ratio_at_high"]))
            ax.barh(i, hi - lo, left=lo, color="#f58518")
        ax.axvline(base, color="black", lw=1)
        ax.set_yticks(range(len(data)))
        ax.set_yticklabels([r["param"] for r in data])
        ax.set_title(f"{event}, scenario {args.focus}")
        ax.set_xlabel("P90 / headline")
    fig.suptitle("v0 PLACEHOLDER: what drives the answer")
    fig.tight_layout()
    fig.savefig(out / "fig4_tornado.png", dpi=150)
    plt.close(fig)

    # fig5: value — annotate each bar with absolute MW and percentage so the
    # tiny bars are readable; note that all numbers are per-event at N=N0.
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    # panel 0: peak dependable MW as share of Peak_MW
    bars0 = axes[0].bar([args.focus], [peak_rows[0]["share_of_peak_pct"]], color="#4c78a8")
    for bar, row in zip(bars0, peak_rows):
        axes[0].text(bar.get_x() + bar.get_width() / 2,
                     bar.get_height() + max(peak_rows[0]["share_of_peak_pct"] * 0.03, 0.001),
                     f"{row['dependable_mw']:.2f} MW\n({row['share_of_peak_pct']:.3f}%)",
                     ha="center", va="bottom", fontsize=8)
    axes[0].set_title("peak: dependable MW as % of Peak_MW")
    axes[0].set_ylabel("share of Peak_MW (%)")
    axes[0].set_ylim(0, peak_rows[0]["share_of_peak_pct"] * 1.5)
    # panel 1: surplus GWh per event as share of annual DD_GWh
    ev_labels = [r["event"].replace("surplus_", "") for r in surplus_rows]
    bars1 = axes[1].bar(ev_labels, [r["share_of_dd_pct"] for r in surplus_rows], color="#4c78a8")
    max_dd = max(r["share_of_dd_pct"] for r in surplus_rows)
    for bar, row in zip(bars1, surplus_rows):
        axes[1].text(bar.get_x() + bar.get_width() / 2,
                     bar.get_height() + max_dd * 0.03,
                     f"{row['dependable_mw']:.2f} MW\n{row['gwh_per_event']:.4f} GWh\n({row['share_of_dd_pct']:.4f}%)",
                     ha="center", va="bottom", fontsize=7)
    axes[1].set_title("surplus: GWh per event as % of DD_GWh")
    axes[1].set_ylabel("share of DD_GWh (%)")
    axes[1].set_ylim(0, max_dd * 1.6)
    # panel 2: CO2 tonnes avoided per event
    bars2 = axes[2].bar(ev_labels, [r["co2_tonnes_per_event"] for r in co2_rows], color="#4c78a8")
    max_co2 = max(r["co2_tonnes_per_event"] for r in co2_rows)
    for bar, row in zip(bars2, co2_rows):
        axes[2].text(bar.get_x() + bar.get_width() / 2,
                     bar.get_height() + max_co2 * 0.03,
                     f"{row['co2_tonnes_per_event']:.1f} t",
                     ha="center", va="bottom", fontsize=8)
    axes[2].set_title("CO2: tonnes avoided per event")
    axes[2].set_ylabel("tonnes CO2 per event")
    axes[2].set_ylim(0, max_co2 * 1.4)
    for ax in axes:
        ax.tick_params(axis="x", rotation=0)
    fig.suptitle(f"v0 PLACEHOLDER: value per event, scenario {args.focus}, N={N0:,} — not annual totals")
    fig.tight_layout()
    fig.savefig(out / "fig5_value.png", dpi=150)
    plt.close(fig)

    # fig6: inclusion
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.bar([r["scenario"] for r in incl], [r["eligible_share"] for r in incl], color="#54a24b")
    ax.set_ylim(0, 1)
    ax.set_ylabel("eligible share of EV-owning population")
    ax.set_title("Inclusion: share with a route to participate")
    fig.tight_layout()
    fig.savefig(out / "fig6_inclusion.png", dpi=150)
    plt.close(fig)

    print(f"Figures written to {out}/; tables to {tables}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())