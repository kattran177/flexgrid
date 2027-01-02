"""
simulate.py: v0 Monte Carlo engine for "Firm Flex", with T19 event-window wiring.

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

T19 EVENT WINDOWS
By default (windows=None) the engine behaves exactly as v0: availability comes from the
register's S_peak / S_surplus and the energy limit uses event_hours_peak / event_hours_surplus.
If you pass `windows=` (a list of EventWindow from events.py, or a path to event_windows.csv),
each simulated event is a REAL window: its type picks the availability share, its duration
drives the energy limit, and the window's start/end/rule are carried into the Result so the
report can cite them. The window is drawn uniformly from the supplied list (with replacement)
for each simulated event. Availability is still a share applied to that window — deriving
S_peak / S_surplus from the archive is the next step after T19, not part of it.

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
windows are register placeholders until T10/T19. Hook for the technical layer:
apply_technical().
"""
from __future__ import annotations

import csv
import warnings
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from params import ParamSet
from technical import TechConfig, TechResult, apply_faults, config_from_params

SCENARIOS = {
    "A": dict(elig="S_home", pP="pP_A", pR="pR_A", scale=None),
    "B": dict(elig="S_home", pP="pP_B", pR="pR_B", scale=None),
    "B_manual": dict(elig="S_home", pP="pP_B", pR="pR_B_manual", scale="kW_scale"),
    "C": dict(elig="elig_C", pP="pP_C", pR="pR_C", scale=None),
}
EVENTS = {
    "peak": dict(avail="S_peak", hours="event_hours_peak"),
    "surplus_overnight": dict(avail="S_surplus", hours="event_hours_surplus"),
    "surplus_midday": dict(avail="S_surplus_midday", hours="event_hours_surplus"),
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


def apply_technical(
    delivered_mw: np.ndarray,
    rng: np.random.Generator,
    *,
    headline_mw: float = 0.0,
    responders: np.ndarray | None = None,
    tech_cfg: TechConfig | None = None,
    return_result: bool = False,
):
    """Hook for the technical layer (independent faults and common-cause failure).

    When `tech_cfg` is None or uses regime 'none', returns delivered MW unchanged
    so existing v0 runs stay identical.
    """
    if tech_cfg is None or tech_cfg.regime == "none":
        return (delivered_mw, None) if return_result else delivered_mw
    res = apply_faults(
        delivered_mw,
        headline_mw=headline_mw,
        cfg=tech_cfg,
        rng=rng,
        responders=responders,
    )
    return (res.delivered_mw, res) if return_result else res.delivered_mw


# --- T19: event-window loading -------------------------------------------------

@dataclass(frozen=True)
class Window:
    """One event window, loaded from event_windows.csv (events.py output)."""
    start: datetime
    end: datetime
    type: str            # "peak" | "surplus"
    rule: str

    @property
    def hours(self) -> float:
        return (self.end - self.start).total_seconds() / 3600.0


def load_windows(source) -> list[Window]:
    """Load event_windows.csv (path or iterable of dicts) into Window objects.
    Rows with an unknown type or non-positive duration are dropped with a warning."""
    if isinstance(source, (str, Path)):
        with Path(source).open(newline="", encoding="utf-8-sig") as fh:
            rows = list(csv.DictReader(fh))
    else:
        rows = [dict(r) for r in source]
    out = []
    for r in rows:
        try:
            t = str(r["type"]).strip().lower()
            if t not in EVENTS:
                continue
            start = datetime.fromisoformat(str(r["start"]).replace("Z", "+00:00"))
            end = datetime.fromisoformat(str(r["end"]).replace("Z", "+00:00"))
        except (KeyError, ValueError):
            continue
        if (end - start).total_seconds() <= 0:
            continue
        out.append(Window(start, end, t, str(r.get("rule", ""))))
    return out


# --- results -------------------------------------------------------------------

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
    # T19: the windows actually drawn (one per simulated event) when windows= was
    # supplied; empty when the register placeholders were used. Kept out of the
    # summary dict so the CSV schema in run_v0.py is unchanged.
    window_draw: list[Window] | None = None
    # T23: full technical-layer breakdown when run_scenario(..., technical=...) is enabled.
    tech_result: TechResult | None = None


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
    windows: list[Window] | str | Path | None = None,
    technical: str | TechConfig | None = None,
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
    scale = v(sc["scale"]) if sc["scale"] else 1.0

    # T19: if windows are supplied, filter to this event type and draw one per event.
    # If the archive only covers part of the year (for example autumn/winter, with no
    # midday solar windows yet), warn and fall back to the register duration placeholder
    # instead of failing the whole multi-event run.
    win_list: list[Window] | None = None
    idx = None
    hours_draw = None
    if windows is not None:
        ws = load_windows(windows) if isinstance(windows, (str, Path)) else list(windows)
        if not ws:
            raise ValueError("No valid event windows loaded from the supplied windows source.")
        win_list = [w for w in ws if w.type == event]
        if win_list:
            win_hours = np.array([w.hours for w in win_list])
            idx = rng.integers(0, len(win_list), size=(portfolios, events))
            hours_draw = win_hours[idx]              # shape (portfolios, events)
            hours = float(hours_draw.mean())         # headline energy limit uses the mean
        else:
            warnings.warn(
                f"No windows of type {event!r} in supplied windows ({len(ws)} loaded); "
                f"falling back to register duration {ev['hours']}."
            )
            win_list = None
            hours = v(ev["hours"])
    else:
        hours = v(ev["hours"])

    # Energy limit: an EV cannot deliver more than it holds. With windows, the limit
    # is per-event (long surplus blocks are energy-limited, short peak events are not).
    if hours_draw is None:
        p_eff_kw = min(P, E / hours) * scale
        p_eff_kw_draw = None
    else:
        p_eff_kw_draw = np.minimum(P, E / np.maximum(hours_draw, 1e-9)) * scale
        p_eff_kw = float(p_eff_kw_draw.mean())       # reported average, for the summary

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

    if p_eff_kw_draw is None:
        delivered = (responders * p_eff_kw / 1000.0).ravel()
    else:
        delivered = (responders * p_eff_kw_draw / 1000.0).ravel()

    headline = n_hh * P / 1000.0
    if isinstance(technical, TechConfig):
        tech_cfg = technical
    elif isinstance(technical, str):
        tech_cfg = config_from_params(ps=ps, regime=technical, case=case, overrides=overrides)
    elif technical is None:
        tech_cfg = None
    else:
        raise TypeError("technical must be None, a regime name, or a TechConfig instance")

    delivered, tech_res = apply_technical(
        delivered,
        rng,
        headline_mw=headline,
        responders=responders.ravel(),
        tech_cfg=tech_cfg,
        return_result=True,
    )

    # T19: record the drawn windows (flattened, one per simulated event) when in use.
    window_draw = None
    if win_list is not None:
        window_draw = [win_list[i] for i in idx.flat]

    return Result(scenario, event, n_hh, sig, delivered, headline, p_eff_kw,
                  summarise(delivered, headline), window_draw=window_draw,
                  tech_result=tech_res)


def expected_share(ps: ParamSet, scenario: str, event: str, case: str = "central",
                   overrides: dict | None = None, hours: float | None = None) -> float:
    """Closed-form expected delivered / headline with sigma = 0 and no fatigue. A sanity check.
    T19: pass `hours=` to override the register's event_hours_* (e.g. the mean window duration)."""
    sc, ev = SCENARIOS[scenario], EVENTS[event]
    overrides = overrides or {}
    v = lambda pid: float(overrides[pid]) if pid in overrides else ps.get(pid, case)
    P, E = v("P_kW"), v("E_sess")
    h = float(hours) if hours is not None else v(ev["hours"])
    scale = v(sc["scale"]) if sc["scale"] else 1.0
    return v(sc["elig"]) * v(sc["pP"]) * v(ev["avail"]) * v(sc["pR"]) * (min(P, E / h) * scale / P)


def tornado(ps: ParamSet, scenario: str, event: str, **kw) -> list[dict]:
    """One-at-a-time sensitivity of the reliability ratio to each parameter's low and high.
    T19: passes windows= through to run_scenario if supplied in kw."""
    base = run_scenario(ps, scenario, event, **kw).summary["reliability_ratio"]
    rows = []
    for pid in params_used(scenario, event):
        if pid == "N":
            continue  # portfolio size is explored separately
        lo = run_scenario(ps, scenario, event, overrides={pid: ps.get(pid, "low")}, **kw).summary["reliability_ratio"]
        hi = run_scenario(ps, scenario, event, overrides={pid: ps.get(pid, "high")}, **kw).summary["reliability_ratio"]
        rows.append({"param": pid, "ratio_at_low": lo, "ratio_at_high": hi, "base": base, "swing": abs(hi - lo)})
    return sorted(rows, key=lambda r: -r["swing"])