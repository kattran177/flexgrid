"""
sensitivity.py: one-at-a-time sensitivity of the reliability ratio (T26).

Wraps simulate.tornado and writes the tornado-chart data for both events and
all scenarios (or a chosen subset). The ranges are the register's Low/High
columns; no new evidence is needed.

USAGE
    python sensitivity.py --params params.csv
    python sensitivity.py --params params.csv --windows data/processed/event_windows.csv
    python sensitivity.py --params params.csv --scenarios B --events peak

Outputs (default ./results_sensitivity):
    sensitivity.csv        param, low/high ratio, base, swing per scenario x event
    tornado_data.csv       top 8 params per event for the chart (scenario B by default)

NOTE: N_events is excluded (not read by simulate.py); N is excluded (explored
by scenarios.py, not a one-at-a-time swing).
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from params import load_params
from simulate import EVENTS, SCENARIOS, tornado


def _run(ps, scenarios, event_types, N, **kw):
    """Run tornado for each scenario x event type. `event_types` is the list
    of event types (peak/surplus); `kw` carries the Monte Carlo `events`
    count (forwarded to run_scenario) and other run options."""
    rows = []
    for scen in scenarios:
        for event in event_types:
            for r in tornado(ps, scen, event, N=N, **kw):
                rows.append({"scenario": scen, "event": event,
                             "param": r["param"],
                             "ratio_at_low": round(r["ratio_at_low"], 5),
                             "ratio_at_high": round(r["ratio_at_high"], 5),
                             "base": round(r["base"], 5),
                             "swing": round(r["swing"], 5)})
    rows.sort(key=lambda r: (r["scenario"], r["event"], -r["swing"]))
    return rows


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
    ap.add_argument("--out", default="results_sensitivity")
    ap.add_argument("--windows", default=None)
    ap.add_argument("--scenarios", nargs="+", default=list(SCENARIOS), choices=list(SCENARIOS))
    ap.add_argument("--events", nargs="+", default=list(EVENTS), choices=list(EVENTS),
                    help="event TYPES to run (peak, surplus)")
    ap.add_argument("--portfolios", type=int, default=200)
    ap.add_argument("--events-per", type=int, default=50, dest="n_events",
                    help="Monte Carlo events per portfolio (run_scenario's `events`)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--top", type=int, default=8, help="top N params per event for the chart")
    args = ap.parse_args(argv)

    ps = load_params(args.params)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    kw = dict(portfolios=args.portfolios, events=args.n_events, seed=args.seed, windows=args.windows)

    print("=" * 78)
    print("T26 sensitivity: v0 PLACEHOLDER-GRADE OUTPUT until the register is verified")
    print("=" * 78)

    N0 = int(round(ps.get("N")))
    rows = _run(ps, args.scenarios, args.events, N0, **kw)
    _write(rows, out / "sensitivity.csv")

    focus = "B" if "B" in args.scenarios else args.scenarios[0]
    chart_rows = []
    for event in args.events:
        ev_rows = [r for r in rows if r["scenario"] == focus and r["event"] == event][:args.top]
        chart_rows.extend(ev_rows)
    _write(chart_rows, out / "tornado_data.csv")

    print(f"\nTop drivers of P90/headline at N = {N0:,}, scenario {focus} (swing = |high - low|)\n")
    for event in args.events:
        print(f"  {event}:")
        for r in [x for x in chart_rows if x["event"] == event]:
            print(f"    {r['param']:<18} low {r['ratio_at_low']:.4f}  high {r['ratio_at_high']:.4f}  swing {r['swing']:.4f}")
    print(f"\nTables written to {out}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())