"""
value.py: translate dependable MW into peak and surplus value and CO2 (T25).

Inputs: the register's Peak_MW (annual peak demand, MW), DD_GWh (annual
dispatch-down, GWh) and EF_CO2 (emissions factor, gCO2/kWh), plus the
dependable MW from simulate.run_scenario.

WHAT THIS IS
An order-of-magnitude translation, not a market model. It answers:
  * peak: what share of the annual peak does the dependable MW cover?
  * surplus: what share of annual dispatch-down (GWh) could the dependable
    surplus absorption offset, at the event durations the model uses?
  * CO2: what CO2 does that offset avoid, at EF_CO2?

WHAT THIS IS NOT
  * No balancing-market or capacity-market prices: value in MW and GWh, not EUR.
  * No network constraints, no rebound cost, no degradation cost.
  * The DD_GWh range mixes 2025 measured (12.0% all-island, 10.4% ROI,
    19.0% NI) and 2030 modelled (FNA 13.32% base, 30.10% high-RES): say which
    one the central is. The register's central 1,636 GWh is the value to use
    until you pin the source; flag it.

USAGE
    python value.py --params params.csv
    python value.py --params params.csv --windows data/processed/event_windows.csv
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from params import ParamSet, load_params
from simulate import EVENTS, run_scenario


def _dependable_by_event(ps: ParamSet, scenario: str, N: int | None, sigma: float | None = None,
                         **kw) -> dict[str, dict]:
    """Run the scenario for both events and return the summary dicts."""
    out = {}
    for event in EVENTS:
        r = run_scenario(ps, scenario, event, N=N, sigma=sigma, **kw)
        out[event] = r.summary
    return out


def peak_value(ps: ParamSet, dependable_mw: dict[str, float], case: str = "central") -> list[dict]:
    """Dependable MW as a share of annual peak demand (Peak_MW)."""
    peak = ps.get("Peak_MW", case)
    rows = []
    for scen, mw in dependable_mw.items():
        rows.append({
            "scenario": scen,
            "dependable_mw": round(mw, 3),
            "peak_mw": round(peak, 1),
            "share_of_peak_pct": round(100.0 * mw / peak, 4) if peak else float("nan"),
            "definition": "dependable MW / annual peak demand (Peak_MW); share, not a capacity credit",
        })
    return rows


SURPLUS_EVENTS = [e for e in EVENTS if e.startswith("surplus")]


def surplus_value(ps: ParamSet, dependable_mw: dict[str, float], hours_surplus: float,
                  case: str = "central", event: str = "surplus_overnight") -> list[dict]:
    """Dependable surplus absorption in GWh over the event window, as a share of
    annual dispatch-down (DD_GWh)."""
    dd = ps.get("DD_GWh", case)  # GWh
    rows = []
    for scen, mw in dependable_mw.items():
        gwh_per_event = mw * hours_surplus / 1000.0  # MW x h / 1000 = GWh
        rows.append({
            "event": event,
            "scenario": scen,
            "dependable_mw": round(mw, 3),
            "event_hours": round(hours_surplus, 2),
            "gwh_per_event": round(gwh_per_event, 4),
            "dd_gwh": round(dd, 1),
            "share_of_dd_pct": round(100.0 * gwh_per_event / dd, 4) if dd else float("nan"),
            "definition": "dependable MW x event hours / 1000 = GWh per event; share of annual DD_GWh (not a full-year offset)",
        })
    return rows


def co2_value(ps: ParamSet, gwh_rows: list[dict], case: str = "central") -> list[dict]:
    """CO2 avoided at EF_CO2 (gCO2/kWh) for the surplus GWh per event."""
    ef = ps.get("EF_CO2", case)  # gCO2/kWh
    rows = []
    for r in gwh_rows:
        # GWh -> kWh: x1e6; g -> t: /1e6; so GWh x EF(g/kWh) = tonnes
        tonnes = r["gwh_per_event"] * 1e6 * ef / 1e6  # = GWh * EF
        rows.append({
            "event": r.get("event", "surplus_overnight"),
            "scenario": r["scenario"],
            "gwh_per_event": r["gwh_per_event"],
            "ef_gco2_per_kwh": round(ef, 1),
            "co2_tonnes_per_event": round(tonnes, 2),
            "definition": "GWh per event x EF_CO2 (gCO2/kWh); tonnes CO2 per event, not annual",
        })
    return rows


def write_csv(rows: list[dict], path: Path) -> None:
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
    ap.add_argument("--out", default="results_value")
    ap.add_argument("--windows", default=None)
    ap.add_argument("--scenario", default="B", choices=["A", "B", "B_manual", "C"])
    ap.add_argument("--portfolios", type=int, default=200)
    ap.add_argument("--events", type=int, default=50)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args(argv)

    ps = load_params(args.params)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    kw = dict(portfolios=args.portfolios, events=args.events, seed=args.seed, windows=args.windows)

    print("=" * 78)
    print("T25 value: v0 PLACEHOLDER-GRADE OUTPUT until the register is verified")
    print("=" * 78)

    # Dependable MW for the chosen scenario across all events
    res = _dependable_by_event(ps, args.scenario, None, **kw)
    dep_peak = res["peak"]["dependable_p90_mw"]

    loaded_ws = []
    if args.windows:
        from simulate import load_windows
        loaded_ws = load_windows(args.windows)

    peak_rows = peak_value(ps, {args.scenario: dep_peak})
    surplus_rows: list[dict] = []
    for ev_type in SURPLUS_EVENTS:
        dep_ev = res[ev_type]["dependable_p90_mw"]
        ev_ws = [w for w in loaded_ws if w.type == ev_type]
        hours_ev = (sum(w.hours for w in ev_ws) / len(ev_ws)) if ev_ws else ps.get("event_hours_surplus")
        surplus_rows.extend(surplus_value(ps, {args.scenario: dep_ev}, hours_ev, event=ev_type))
    co2_rows = co2_value(ps, surplus_rows)

    write_csv(peak_rows, out / "peak_value.csv")
    write_csv(surplus_rows, out / "surplus_value.csv")
    write_csv(co2_rows, out / "co2_value.csv")

    surplus_summary = ", ".join(
        f"{ev} {res[ev]['dependable_p90_mw']:.2f} MW" for ev in SURPLUS_EVENTS
    )
    print(f"\nScenario {args.scenario}: dependable peak {dep_peak:.2f} MW, {surplus_summary}\n")
    for r in peak_rows:
        print(f"  peak: {r['dependable_mw']:.2f} MW = {r['share_of_peak_pct']:.3f}% of "
              f"Peak_MW ({r['peak_mw']:.0f} MW)")
    for r in surplus_rows:
        print(f"  {r['event']}: {r['dependable_mw']:.2f} MW x {r['event_hours']:.1f} h = "
              f"{r['gwh_per_event']:.3f} GWh = {r['share_of_dd_pct']:.3f}% of DD_GWh ({r['dd_gwh']:.0f} GWh)")
    for r in co2_rows:
        print(f"  CO2 ({r['event']}): {r['gwh_per_event']:.3f} GWh x {r['ef_gco2_per_kwh']:.1f} g/kWh = "
              f"{r['co2_tonnes_per_event']:.0f} t CO2 per event")

    print(f"\nTables written to {out}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())