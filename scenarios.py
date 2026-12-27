"""
scenarios.py: portfolio-size sweep, scenario comparison and inclusion metrics (T24).

Built on simulate.run_scenario. No new model logic: this module orchestrates the
sweep the report needs (fig2 reliability vs N, fig3 scenario comparison) and
computes the inclusion metrics from the register's population shares.

USAGE
    python scenarios.py --params params.csv
    python scenarios.py --params params.csv --windows data/processed/event_windows.csv
    python scenarios.py --params params.csv --out results_scenarios
    python scenarios.py --params params.csv --N 100000   # scenario-compare at a different N

Outputs (default ./results_scenarios):
    portfolio_sweep.csv   one row per scenario x event x N x (independent|correlated)
    scenario_compare.csv  one row per scenario x event at the central N (or --N)
    inclusion.csv         inclusion metrics per scenario (share of population with a route)
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from params import ParamSet, load_params
from simulate import EVENTS, SCENARIOS, run_scenario

# Portfolio sizes from the plan: 1,000 to 100,000 households, anchored to the
# 2030 EV count (EV_2030 ~950k; N=100,000 is ~10% of that).
SWEEP_NS = [1000, 10000, 100000]


def _row(r, scenario, event, N, label):
    s = r.summary
    return {
        "scenario": scenario, "event": event, "N": N, "responses": label,
        "sigma": round(r.sigma, 3), "p_eff_kw": round(r.p_eff_kw, 3),
        **{k: round(v, 5) for k, v in s.items()},
    }


def portfolio_sweep(ps: ParamSet, Ns=None, scenarios=None, **kw) -> list[dict]:
    """Reliability ratio vs portfolio size, independent and correlated.
    Feeds fig2_ratio_vs_N. `Ns` defaults to SWEEP_NS; `kw` must NOT contain N."""
    Ns = SWEEP_NS if Ns is None else list(Ns)
    scenarios = scenarios or list(SCENARIOS)
    kw = {k: v for k, v in kw.items() if k != "N"}   # defensive: N comes from Ns here
    rows = []
    for event in EVENTS:
        for scen in scenarios:
            for N in Ns:
                for label, sigma in (("independent", 0.0), ("correlated", None)):
                    r = run_scenario(ps, scen, event, N=N, sigma=sigma, **kw)
                    rows.append(_row(r, scen, event, N, label))
    return rows


def scenario_compare(ps: ParamSet, N: int | None = None, scenarios=None, **kw) -> list[dict]:
    """Scenario comparison at the central portfolio size (correlated responses).
    Feeds fig3_scenarios. `kw` must NOT contain N."""
    scenarios = scenarios or list(SCENARIOS)
    N0 = int(round(ps.get("N"))) if N is None else int(N)
    kw = {k: v for k, v in kw.items() if k not in ("N", "sigma")}  # sigma fixed correlated
    rows = []
    for event in EVENTS:
        for scen in scenarios:
            r = run_scenario(ps, scen, event, N=N0, **kw)
            rows.append(_row(r, scen, event, N0, "correlated"))
    return rows


def inclusion_metrics(ps: ParamSet) -> list[dict]:
    """Inclusion metrics per scenario, from the register's population shares."""
    sh_renter = ps.get("sh_renter")
    sh_nopark = ps.get("sh_nopark")
    sh_digex = ps.get("sh_digex")
    S_home = ps.get("S_home")
    elig_C = ps.get("elig_C")
    rows = [
        {"scenario": "A", "eligible_share": round(S_home, 4),
         "note": "home charging only; renters/flats without off-street parking excluded",
         "sh_renter": round(sh_renter, 4), "sh_nopark": round(sh_nopark, 4),
         "sh_digex": round(sh_digex, 4)},
        {"scenario": "B", "eligible_share": round(S_home, 4),
         "note": "defaults widen participation, not eligibility",
         "sh_renter": round(sh_renter, 4), "sh_nopark": round(sh_nopark, 4),
         "sh_digex": round(sh_digex, 4)},
        {"scenario": "B_manual", "eligible_share": round(S_home, 4),
         "note": "as B, prompts without automation",
         "sh_renter": round(sh_renter, 4), "sh_nopark": round(sh_nopark, 4),
         "sh_digex": round(sh_digex, 4)},
        {"scenario": "C", "eligible_share": round(elig_C, 4),
         "note": "inclusive routes: community/shared assets, no-app, renters and no-parking",
         "sh_renter": round(sh_renter, 4), "sh_nopark": round(sh_nopark, 4),
         "sh_digex": round(sh_digex, 4)},
    ]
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
    ap.add_argument("--out", default="results_scenarios")
    ap.add_argument("--windows", default=None,
                    help="event_windows.csv from events.py (T19); default register placeholders")
    ap.add_argument("--scenarios", nargs="+", default=list(SCENARIOS), choices=list(SCENARIOS))
    ap.add_argument("--portfolios", type=int, default=200)
    ap.add_argument("--events", type=int, default=50)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--N", type=int, default=None,
                    help="portfolio size for scenario_compare (default: register N central)")
    args = ap.parse_args(argv)

    ps = load_params(args.params)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    kw = dict(portfolios=args.portfolios, events=args.events, seed=args.seed,
              windows=args.windows)   # N is NOT here; passed explicitly

    print("=" * 78)
    print("T24 scenarios: v0 PLACEHOLDER-GRADE OUTPUT until the register is verified")
    print("=" * 78)

    sweep = portfolio_sweep(ps, scenarios=args.scenarios, **kw)
    write_csv(sweep, out / "portfolio_sweep.csv")

    comp = scenario_compare(ps, N=args.N, scenarios=args.scenarios, **kw)
    write_csv(comp, out / "scenario_compare.csv")

    incl = inclusion_metrics(ps)
    write_csv(incl, out / "inclusion.csv")

    N0 = args.N if args.N is not None else int(round(ps.get("N")))
    print(f"\nScenario comparison at N = {N0:,} (correlated responses)\n")
    print(f"{'event':<18}{'scen':<10}{'P90 MW':>9}{'ratio':>8}{'firmness':>10}")
    for r in comp:
        print(f"{r['event']:<18}{r['scenario']:<10}{r['dependable_p90_mw']:>9.3f}"
              f"{r['reliability_ratio']:>8.1%}{r['firmness']:>10.1%}")

    print("\nInclusion (eligible share of EV-owning population):")
    for r in incl:
        print(f"  {r['scenario']:<9} {r['eligible_share']:.0%}  — {r['note']}")

    print(f"\nTables written to {out}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())