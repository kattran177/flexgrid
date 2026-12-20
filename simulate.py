"""
simulate.py: v0 Monte Carlo engine for "Firm Flex".

WHAT IT MODELS
One event at a time, for a portfolio of N EV-owning households, in two event types:
  * peak     : reduce load in an evening window (needs EVs that are DRAWING power)
  * surplus  : absorb surplus renewable energy overnight (needs EVs PLUGGED IN with room)

Per simulated event:
  eligible   = N x eligibility                      (home charging, or inclusive routes in C)
  enrolled   ~ Binomial(eligible, pP)               drawn ONCE per portfolio (sign-up is fixed)
  available  ~ Binomial(enrolled, S)                drawn per event (who is available now)
  responders ~ Binomial(available, p_event)         drawn per event (who does not override)
  p_event    = sigmoid( logit(pR x (1-f)^k) + z )   z ~ Normal(0, sigma): one SHARED shock per event
  delivered  = responders x p_eff / 1000   [MW]
  p_eff      = min(P_kW, E_sess / event_hours) x scale   (an EV cannot shift more energy than it
               has: long events are energy-limited, which matters for long surplus blocks)

DEFINITIONS
  headline   = N x P_kW / 1000                      every EV owner at full charger power
  dependable = 10th percentile of delivered MW      met or exceeded in 90% of events (P90)
  ratio      = dependable / headline        (includes structural losses: who is enrolled and available)
  firmness   = dependable / expected        (how much of the expected delivery holds at 90%)

SCENARIOS
  A         opt-in, manual response
  B         default enrolment, AUTOMATED control with easy override
  B_manual  default enrolment, prompts only (passive enrolees deliver kW_scale of an active one)
  C         default + automation + inclusive routes (wider eligibility)

THIS IS v0. Households are identical within a scenario (so the chain above is exact), the
technical layer (device faults, common-cause failure, rebound) is NOT included, and event
windows are placeholders until you define them from the EirGrid archive. Hook for the
technical layer: apply_technical().
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from params import ParamSet

SCENARIOS = {
    "A": dict(elig="S_home", pP="pP_A", pR="pR_A", scale=None),
    "B": dict(elig="S_home", pP="pP_B", pR="pR_B", scale=None),
    "B_manual": dict(elig="S_home", pP="pP_B", pR="pR_B_manual", scale="kW_scale"),
    "C": dict(elig="elig_C", pP="pP_C", pR="pR_C", scale=None),
}
EVENTS = {
    "peak": dict(avail="S_peak", hours="event_hours_peak"),
    "surplus": dict(avail="S_surplus", hours="event_hours_surplus"),
}


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def params_used(scenario: str, event: str) -> list[str]:
    sc, ev = SCENARIOS[scenario], EVENTS[event]
    ids = ["N", "P_kW", "E_sess", "sigma", "f_fatigue", "K_events", sc["elig"], sc["pP"], sc["pR"], ev["avail"], ev["hours"]]
    if sc["scale"]:
        ids.append(sc["scale"])
    return ids


def apply_technical(delivered_mw: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Hook for the technical layer (device faults, common-cause failure, rebound).
    v0 returns delivered MW unchanged."""
    return delivered_mw


@dataclass
class Result:
    scenario: str
    event: str
    N: int
    sigma: float
    delivered_mw: np.ndarray
    headline_mw: float
    p_eff_kw: float
    summary: dict


def summarise(delivered: np.ndarray, headline: float) -> dict:
    dep = float(np.percentile(delivered, 10))  # met or exceeded in 90% of events
    return {
        "headline_mw": headline,
        "expected_mw": float(delivered.mean()),
        "median_mw": float(np.median(delivered)),
        "dependable_p90_mw": dep,
        "reliability_ratio": dep / headline if headline else float("nan"),
        "expected_ratio": float(delivered.mean()) / headline if headline else float("nan"),
        # firmness: how much of the EXPECTED delivery can be counted on at 90%. Unlike the
        # reliability ratio, it ignores structural losses (who is enrolled and available) and
        # isolates the variability risk a TSO actually has to plan around.
        "firmness": dep / float(delivered.mean()) if delivered.mean() > 0 else float("nan"),
        "sd_mw": float(delivered.std()),
    }


def run_scenario(
    ps: ParamSet,
    scenario: str,
    event: str,
    case: str = "central",
    overrides: dict | None = None,
    N: int | None = None,
    sigma: float | None = None,
    portfolios: int = 200,
    events: int = 50,
    seed: int = 1,
    fatigue: bool = True,
) -> Result:
    if scenario not in SCENARIOS:
        raise KeyError(f"Unknown scenario {scenario!r}; choose from {list(SCENARIOS)}")
    if event not in EVENTS:
        raise KeyError(f"Unknown event {event!r}; choose from {list(EVENTS)}")
    sc, ev = SCENARIOS[scenario], EVENTS[event]
    overrides = overrides or {}
    v = lambda pid: float(overrides[pid]) if pid in overrides else ps.get(pid, case)

    rng = np.random.default_rng(seed)
    n_hh = int(round(N if N is not None else v("N")))
    sig = float(sigma) if sigma is not None else v("sigma")
    P, E = v("P_kW"), v("E_sess")
    hours = v(ev["hours"])
    scale = v(sc["scale"]) if sc["scale"] else 1.0
    p_eff_kw = min(P, E / hours) * scale

    eligible = int(round(n_hh * v(sc["elig"])))
    enrolled = rng.binomial(eligible, v(sc["pP"]), size=(portfolios, 1))
    enrolled = np.repeat(enrolled, events, axis=1)
    available = rng.binomial(enrolled, v(ev["avail"]))

    f = v("f_fatigue") if fatigue else 0.0
    K = max(int(round(v("K_events"))), 1)
    k = rng.integers(0, K, size=(portfolios, events))
    pR_eff = v(sc["pR"]) * (1.0 - f) ** k
    z = rng.normal(0.0, sig, size=(portfolios, events)) if sig > 0 else 0.0
    p_event = _sigmoid(_logit(pR_eff) + z)
    responders = rng.binomial(available, p_event)

    delivered = (responders * p_eff_kw / 1000.0).ravel()
    delivered = apply_technical(delivered, rng)
    headline = n_hh * P / 1000.0
    return Result(scenario, event, n_hh, sig, delivered, headline, p_eff_kw, summarise(delivered, headline))


def expected_share(ps: ParamSet, scenario: str, event: str, case: str = "central", overrides: dict | None = None) -> float:
    """Closed-form expected delivered / headline with sigma = 0 and no fatigue. A sanity check."""
    sc, ev = SCENARIOS[scenario], EVENTS[event]
    overrides = overrides or {}
    v = lambda pid: float(overrides[pid]) if pid in overrides else ps.get(pid, case)
    P, E, hours = v("P_kW"), v("E_sess"), v(ev["hours"])
    scale = v(sc["scale"]) if sc["scale"] else 1.0
    return v(sc["elig"]) * v(sc["pP"]) * v(ev["avail"]) * v(sc["pR"]) * (min(P, E / hours) * scale / P)


def tornado(ps: ParamSet, scenario: str, event: str, **kw) -> list[dict]:
    """One-at-a-time sensitivity of the reliability ratio to each parameter's low and high."""
    base = run_scenario(ps, scenario, event, **kw).summary["reliability_ratio"]
    rows = []
    for pid in params_used(scenario, event):
        if pid == "N":
            continue  # portfolio size is explored separately
        lo = run_scenario(ps, scenario, event, overrides={pid: ps.get(pid, "low")}, **kw).summary["reliability_ratio"]
        hi = run_scenario(ps, scenario, event, overrides={pid: ps.get(pid, "high")}, **kw).summary["reliability_ratio"]
        rows.append({"param": pid, "ratio_at_low": lo, "ratio_at_high": hi, "base": base, "swing": abs(hi - lo)})
    return sorted(rows, key=lambda r: -r["swing"])
