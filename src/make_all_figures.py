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
    fig7_technical_ccf.png   effect of independent faults, cloud CCF, and fail-safe design rules
    fig8_rebound_stagger.png post-event 1-minute rebound peak and ramp rate across restart windows W

Tables written alongside (./figures/tables):
    portfolio_sweep.csv, scenario_compare.csv, inclusion.csv,
    peak_value.csv, surplus_value.csv, co2_value.csv, sensitivity.csv,
    technical_ccf.csv, technical_rebound_summary.csv, technical_rebound_timeseries.csv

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
from technical import (
    DEFAULT_STAGGER_WINDOWS,
    REGIMES,
    compare_rebound_windows,
    rebound_params_from_params,
)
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
    ap.add_argument(
        "--technical",
        default="none",
        choices=list(REGIMES),
        help="technical reliability regime for core figures (T23); default 'none' keeps behavioural headline unchanged",
    )
    args = ap.parse_args(argv)

    ps = load_params(args.params)
    out = Path(args.out)
    tables = out / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    tech_arg = None if args.technical == "none" else args.technical
    base_kw = dict(portfolios=PORTFOLIOS, events=EVENTS_N, seed=SEED, windows=args.windows)
    kw = dict(**base_kw, technical=tech_arg)

    print("=" * 78)
    print("T30 make_all_figures: v0 PLACEHOLDER-GRADE until the register is verified")
    if tech_arg is not None:
        print(f"Technical reliability layer enabled on core figures: regime = {tech_arg} (T23)")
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

    # technical layer (T23): faults + CCF across regimes, plus 1-minute rebound across W
    tech_ccf_rows: list[dict] = []
    behav_peak_expected_mw = res["peak"]["expected_mw"]
    for event in EVENTS:
        # Always anchor D_factor and P90 drop against the behavioural-only ('none') run.
        behav_run = run_scenario(ps, args.focus, event, N=N0, technical="none", **base_kw)
        base_p90 = behav_run.summary["dependable_p90_mw"]
        if event == "peak":
            behav_peak_expected_mw = behav_run.summary["expected_mw"]
        for regime in REGIMES:
            tr = behav_run if regime == "none" else run_scenario(ps, args.focus, event, N=N0, technical=regime, **base_kw)
            s = tr.summary
            tr_res = tr.tech_result
            d_factor = (s["dependable_p90_mw"] / base_p90) if base_p90 > 0 else 1.0
            p90_drop = (100.0 * (base_p90 - s["dependable_p90_mw"]) / base_p90) if base_p90 > 0 else 0.0
            tech_ccf_rows.append({
                "scenario": args.focus,
                "event": event,
                "regime": regime,
                "N": N0,
                "expected_mw": round(s["expected_mw"], 4),
                "dependable_p90_mw": round(s["dependable_p90_mw"], 4),
                "D_factor": round(d_factor, 4),
                "reliability_ratio": round(s["reliability_ratio"], 5),
                "firmness": round(s["firmness"], 5),
                "tech_factor_mean": round(tr_res.summary["tech_factor_mean"], 4) if tr_res else 1.0,
                "tech_factor_p90": round(tr_res.summary["tech_factor_p90"], 4) if tr_res else 1.0,
                "hhi": round(tr_res.hhi, 4) if tr_res else 0.0,
                "outage_event_rate": round(tr_res.outage_event_rate, 4) if tr_res else 0.0,
                "p90_drop_from_behav_pct": round(p90_drop, 2),
            })
    _write(tech_ccf_rows, tables / "technical_ccf.csv")

    # Anchor the peak rebound curve on the focus scenario's peak EV load and expected shed.
    elig_key = SCENARIOS[args.focus]["elig"]
    baseline_peak_ev_mw = N0 * ps.get(elig_key) * ps.get("S_peak") * ps.get("P_kW") / 1000.0
    shed_peak_mw = min(behav_peak_expected_mw, baseline_peak_ev_mw)
    reb_params = rebound_params_from_params(ps)
    rebound_profiles = compare_rebound_windows(
        baseline_ev_mw=baseline_peak_ev_mw,
        shed_mw=shed_peak_mw,
        windows=DEFAULT_STAGGER_WINDOWS,
        payback_duration_min=int(reb_params["payback_duration_min"]),
        ambient_return_fraction=float(reb_params["ambient_return_fraction"]),
    )
    rebound_summary_rows = [
        {"scenario": args.focus, "N": N0, "shed_mw": round(shed_peak_mw, 3), **p.summary()}
        for p in rebound_profiles
    ]
    rebound_ts_rows: list[dict] = []
    for i, minute in enumerate(rebound_profiles[0].minutes):
        row = {"minute_from_event_start": int(minute)}
        for p in rebound_profiles:
            row[f"load_mw_W{p.stagger_window_min}"] = round(float(p.load_mw[i]), 4)
        rebound_ts_rows.append(row)
    _write(rebound_summary_rows, tables / "technical_rebound_summary.csv")
    _write(rebound_ts_rows, tables / "technical_rebound_timeseries.csv")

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

    # fig7: technical layer (effect of independent faults, cloud CCF, and fail-safe rules)
    n_ev = len(EVENTS)
    fig, axes = plt.subplots(1, n_ev, figsize=(5.2 * n_ev, 4.0))
    colours = {"none": "#4c78a8", "baseline": "#e45756", "design_rules": "#54a24b"}
    for ax, event in zip(np.atleast_1d(axes), EVENTS):
        sub = [r for r in tech_ccf_rows if r["event"] == event]
        bars = ax.bar(
            [r["regime"] for r in sub],
            [r["dependable_p90_mw"] for r in sub],
            color=[colours[r["regime"]] for r in sub],
        )
        top_mw = max(r["dependable_p90_mw"] for r in sub)
        for bar, r in zip(bars, sub):
            label = f"{r['dependable_p90_mw']:.2f} MW"
            if r["regime"] != "none":
                label += f"\n(-{r['p90_drop_from_behav_pct']:.1f}%)"
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max(top_mw * 0.03, 0.02),
                label, ha="center", va="bottom", fontsize=8,
            )
        ax.set_ylim(0, max(top_mw * 1.32, 0.1))
        ax.set_title(f"{event}, scenario {args.focus}")
        ax.set_ylabel("dependable P90 (MW)")
    fig.suptitle(f"Technical layer (T23 placeholder defaults): CCF vs fail-safe design rules, N={N0:,}")
    fig.tight_layout()
    fig.savefig(out / "fig7_technical_ccf.png", dpi=150)
    plt.close(fig)

    # fig8: 1-minute rebound peak and ramp rate with staggered restarts
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    for p in rebound_profiles:
        axes[0].plot(
            p.minutes, p.load_mw,
            label=f"W = {p.stagger_window_min} min (peak {p.peak_mw:.2f} MW)",
        )
    axes[0].axvline(0, color="grey", ls=":", lw=1)
    axes[0].axvline(120, color="grey", ls="--", lw=1)
    axes[0].set_xlabel("minutes from peak pause start (0 = pause, 120 = release)")
    axes[0].set_ylabel("aggregate EV load (MW)")
    axes[0].set_title(f"Post-event EV rebound profile (scenario {args.focus}, N={N0:,})")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.25)

    w_labels = [f"{p.stagger_window_min} min" for p in rebound_profiles]
    ramps = [p.max_ramp_mw_per_min for p in rebound_profiles]
    bars = axes[1].bar(w_labels, ramps, color="#f58518")
    top_ramp = max(ramps) if ramps else 1.0
    for bar, val in zip(bars, ramps):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + top_ramp * 0.03,
            f"{val:.2f}", ha="center", va="bottom", fontsize=8,
        )
    axes[1].set_ylim(0, max(top_ramp * 1.25, 0.1))
    axes[1].set_xlabel("randomised restart window W")
    axes[1].set_ylabel("max 1-minute ramp rate (MW/min)")
    axes[1].set_title("Peak 1-minute ramp rate across restart windows")
    axes[1].grid(axis="y", alpha=0.25)
    fig.suptitle("Technical layer (T23): rebound peak and ramp rate with staggered restarts")
    fig.tight_layout()
    fig.savefig(out / "fig8_rebound_stagger.png", dpi=150)
    plt.close(fig)

    print(f"Figures written to {out}/; tables to {tables}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())