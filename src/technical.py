#!/usr/bin/env python3
"""
technical.py: technical reliability layer for Firm Flex (T23, Steps A and B).

This module adjusts behavioural delivered MW from `simulate.py` and models
post-event recovery across three parts:
  1. Independent device faults: chargers that are offline, miss a command, or
     only deliver part of the requested power.
  2. Common-cause failures (CCF): single outages that disable a whole group of
     devices at once (for example a vendor cloud outage or a wider telecom
     disruption), softened by local fail-safe schedule retention.
  3. Rebound peak and ramp rates: 1-minute load trajectories after a peak-pause
     event (and at a cheap tariff boundary), comparing immediate restart (W = 0)
     against uniform randomised restart offsets over a window W.

Every default parameter below is a placeholder assumption until verified
evidence from T16 is added to `params.csv`. Placeholders are tracked in
`defaults_used` so they are never mixed up with checked evidence.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

# Vendor/aggregator cloud market shares used to test concentration (must sum to 1.0).
VENDOR_SHARES_CONCENTRATED: tuple[float, ...] = (0.60, 0.25, 0.10, 0.05)  # HHI = 0.435
VENDOR_SHARES_DIVERSIFIED: tuple[float, ...] = (0.25, 0.25, 0.20, 0.15, 0.15)  # HHI = 0.210

# (low, central, high, unit, description) - placeholder defaults until T16 is verified.
TECH_DEFAULTS: dict[str, tuple[float, float, float, str, str]] = {
    "p_online": (
        0.90, 0.95, 0.99, "share",
        "chance a device is online, receives the command, and acts on it (placeholder)",
    ),
    "partial_delivery": (
        0.88, 0.96, 1.00, "ratio",
        "average share of requested power delivered when a device responds (placeholder)",
    ),
    "p_cloud_outage": (
        0.01, 0.03, 0.08, "share",
        "per-event probability that a single vendor cloud backend fails (placeholder)",
    ),
    "p_telecom_outage": (
        0.002, 0.01, 0.03, "share",
        "per-event probability of a wider shared telecom or network outage (placeholder)",
    ),
    "telecom_affected_share": (
        0.15, 0.30, 0.50, "share",
        "share of connected devices impacted during a shared telecom outage (placeholder)",
    ),
    "local_failsafe_base": (
        0.00, 0.10, 0.25, "share",
        "baseline share of chargers retaining paused schedules offline (placeholder)",
    ),
    "local_failsafe_rule": (
        0.70, 0.85, 0.95, "share",
        "share retaining local schedules under fail-safe design rules (placeholder)",
    ),
}

REBOUND_DEFAULTS: dict[str, tuple[float, float, float, str, str]] = {
    "payback_duration_min": (
        30.0, 45.0, 60.0, "minutes",
        "duration over which paused EVs draw catch-up energy after release (placeholder)",
    ),
    "ambient_return_fraction": (
        0.60, 0.80, 1.00, "share",
        "share of held-back ambient charging demand resuming after peak pause (placeholder)",
    ),
}

REGIMES = ("none", "baseline", "design_rules")
CASES = ("low", "central", "high")
DEFAULT_STAGGER_WINDOWS: tuple[int, ...] = (0, 10, 30, 60, 120)


@dataclass(frozen=True)
class TechConfig:
    """Parameters for independent faults and common-cause failures."""
    regime: str = "baseline"
    p_online: float = 0.95
    partial_delivery: float = 0.96
    vendor_shares: tuple[float, ...] = VENDOR_SHARES_CONCENTRATED
    p_cloud_outage: float = 0.03
    p_telecom_outage: float = 0.01
    telecom_affected_share: float = 0.30
    local_failsafe: float = 0.10
    defaults_used: tuple[str, ...] = field(default_factory=tuple)


@dataclass
class TechResult:
    """Outputs of applying the technical layer to a vector of simulated events."""
    regime: str
    delivered_mw: np.ndarray
    tech_factor: np.ndarray
    comms_lost: np.ndarray
    hhi: float
    outage_event_rate: float
    defaults_used: list[str]
    summary: dict


def compute_hhi(shares: Sequence[float]) -> float:
    """Calculate the Herfindahl-Hirschman Index on [0, 1] for vendor cloud shares."""
    if not shares:
        raise ValueError("vendor_shares must not be empty")
    vals = [float(s) for s in shares]
    if any(s < 0.0 for s in vals):
        raise ValueError(f"vendor_shares must be non-negative, got {vals}")
    total = sum(vals)
    if not math.isclose(total, 1.0, rel_tol=1e-6, abs_tol=1e-6):
        raise ValueError(f"vendor_shares must sum to 1.0, got {total:.6f}")
    return sum(s * s for s in vals)


def _lookup_param(ps, pid: str, case: str, overrides: dict | None, defaults_used: list[str]) -> float:
    """Read a technical parameter from overrides, ParamSet (if present), or TECH_DEFAULTS."""
    if overrides and pid in overrides:
        return float(overrides[pid])
    if ps is not None and pid.lower() in getattr(ps, "params", {}):
        return float(ps.get(pid, case))
    if pid not in TECH_DEFAULTS:
        raise KeyError(f"Unknown technical parameter {pid!r}")
    idx = CASES.index(case)
    defaults_used.append(pid)
    return float(TECH_DEFAULTS[pid][idx])


def technical_params_used(regime: str) -> tuple[str, ...]:
    """Return the parameter IDs consumed by a technical fault/CCF regime."""
    if regime not in REGIMES:
        raise ValueError(f"Unknown regime {regime!r}; choose from {REGIMES}")
    if regime == "none":
        return ()
    failsafe_key = "local_failsafe_base" if regime == "baseline" else "local_failsafe_rule"
    return (
        "p_online",
        "partial_delivery",
        "p_cloud_outage",
        "p_telecom_outage",
        "telecom_affected_share",
        failsafe_key,
    )


def rebound_params_from_params(ps=None, case: str = "central") -> dict[str, float]:
    """Read rebound parameters from ParamSet if present, otherwise REBOUND_DEFAULTS."""
    if case not in CASES:
        raise ValueError(f"Unknown case {case!r}; choose from {CASES}")
    idx = CASES.index(case)
    out: dict[str, float] = {}
    for pid, vals in REBOUND_DEFAULTS.items():
        if ps is not None and pid.lower() in getattr(ps, "params", {}):
            out[pid] = float(ps.get(pid, case))
        else:
            out[pid] = float(vals[idx])
    out["payback_duration_min"] = int(round(out["payback_duration_min"]))
    return out


def config_from_params(
    ps=None,
    regime: str = "baseline",
    case: str = "central",
    overrides: dict | None = None,
) -> TechConfig:
    """Build a TechConfig for the requested regime ('none', 'baseline', or 'design_rules')."""
    if regime not in REGIMES:
        raise ValueError(f"Unknown regime {regime!r}; choose from {REGIMES}")
    if case not in CASES:
        raise ValueError(f"Unknown case {case!r}; choose from {CASES}")

    if regime == "none":
        return TechConfig(
            regime="none",
            p_online=1.0,
            partial_delivery=1.0,
            vendor_shares=(1.0,),
            p_cloud_outage=0.0,
            p_telecom_outage=0.0,
            telecom_affected_share=0.0,
            local_failsafe=1.0,
            defaults_used=(),
        )

    defaults_used: list[str] = []
    if regime == "baseline":
        shares = VENDOR_SHARES_CONCENTRATED
        failsafe_key = "local_failsafe_base"
    else:
        shares = VENDOR_SHARES_DIVERSIFIED
        failsafe_key = "local_failsafe_rule"

    if overrides and "vendor_shares" in overrides:
        shares = tuple(float(x) for x in overrides["vendor_shares"])

    return TechConfig(
        regime=regime,
        p_online=_lookup_param(ps, "p_online", case, overrides, defaults_used),
        partial_delivery=_lookup_param(ps, "partial_delivery", case, overrides, defaults_used),
        vendor_shares=shares,
        p_cloud_outage=_lookup_param(ps, "p_cloud_outage", case, overrides, defaults_used),
        p_telecom_outage=_lookup_param(ps, "p_telecom_outage", case, overrides, defaults_used),
        telecom_affected_share=_lookup_param(ps, "telecom_affected_share", case, overrides, defaults_used),
        local_failsafe=_lookup_param(ps, failsafe_key, case, overrides, defaults_used),
        defaults_used=tuple(defaults_used),
    )


def _check_prob(name: str, val: float) -> float:
    if not (0.0 <= val <= 1.0):
        raise ValueError(f"{name} must be between 0 and 1, got {val}")
    return float(val)


def apply_faults(
    delivered_mw: np.ndarray,
    headline_mw: float,
    cfg: TechConfig,
    rng: np.random.Generator | None = None,
    seed: int = 1001,
    responders: np.ndarray | None = None,
) -> TechResult:
    """
    Apply independent device faults and cloud/telecom common-cause failures to
    a 1D array of simulated delivered MW values.

    If `responders` (device counts per event) is supplied, per-device online
    availability is sampled via a binomial draw; otherwise the expected share
    `p_online` is applied directly.
    """
    delivered = np.asarray(delivered_mw, dtype=float).ravel()
    n_events = delivered.size
    if n_events == 0:
        raise ValueError("delivered_mw must not be empty")

    p_online = _check_prob("p_online", cfg.p_online)
    partial = _check_prob("partial_delivery", cfg.partial_delivery)
    p_cloud = _check_prob("p_cloud_outage", cfg.p_cloud_outage)
    p_telecom = _check_prob("p_telecom_outage", cfg.p_telecom_outage)
    tel_share = _check_prob("telecom_affected_share", cfg.telecom_affected_share)
    failsafe = _check_prob("local_failsafe", cfg.local_failsafe)
    hhi = compute_hhi(cfg.vendor_shares)

    gen = rng if rng is not None else np.random.default_rng(seed)

    # 1. Independent faults (device offline/command failure + partial power delivery)
    if responders is not None:
        counts = np.asarray(responders, dtype=int).ravel()
        if counts.size != n_events:
            raise ValueError(f"responders length ({counts.size}) must match delivered_mw ({n_events})")
        if p_online <= 0.0:
            online_frac = np.zeros(n_events, dtype=float)
        elif p_online >= 1.0:
            online_frac = np.where(counts > 0, 1.0, 0.0)
        else:
            safe_counts = np.maximum(counts, 0)
            online_n = gen.binomial(safe_counts, p_online)
            online_frac = np.divide(
                online_n, safe_counts, out=np.zeros(n_events, dtype=float), where=safe_counts > 0
            )
    else:
        online_frac = np.full(n_events, p_online, dtype=float)
    indep_factor = online_frac * partial

    # 2. Common-cause failures: vendor cloud outages + shared telecom outages
    shares_arr = np.asarray(cfg.vendor_shares, dtype=float)
    if p_cloud > 0.0:
        vendor_hits = gen.random((n_events, shares_arr.size)) < p_cloud
        vendor_lost = vendor_hits @ shares_arr
    else:
        vendor_lost = np.zeros(n_events, dtype=float)

    if p_telecom > 0.0 and tel_share > 0.0:
        telecom_hits = gen.random(n_events) < p_telecom
        telecom_lost = np.where(telecom_hits, tel_share, 0.0)
    else:
        telecom_lost = np.zeros(n_events, dtype=float)

    # Combine vendor and telecom disruptions assuming independent overlap.
    comms_lost = 1.0 - (1.0 - vendor_lost) * (1.0 - telecom_lost)
    ccf_loss = comms_lost * (1.0 - failsafe)

    tech_factor = np.clip(indep_factor * (1.0 - ccf_loss), 0.0, 1.0)
    adjusted = delivered * tech_factor
    outage_rate = float(np.mean(comms_lost > 0.0))

    pre_p90 = float(np.percentile(delivered, 10))
    post_p90 = float(np.percentile(adjusted, 10))
    post_mean = float(adjusted.mean())
    p90_drop_pct = (100.0 * (pre_p90 - post_p90) / pre_p90) if pre_p90 > 0.0 else 0.0

    summary = {
        "headline_mw": float(headline_mw),
        "expected_mw": post_mean,
        "median_mw": float(np.median(adjusted)),
        "dependable_p90_mw": post_p90,
        "reliability_ratio": (post_p90 / headline_mw) if headline_mw else float("nan"),
        "expected_ratio": (post_mean / headline_mw) if headline_mw else float("nan"),
        "firmness": (post_p90 / post_mean) if post_mean > 0.0 else float("nan"),
        "sd_mw": float(adjusted.std()),
        "tech_factor_mean": float(tech_factor.mean()),
        "tech_factor_p90": float(np.percentile(tech_factor, 10)),
        "tech_factor_min": float(tech_factor.min()),
        "hhi": float(hhi),
        "outage_event_rate": outage_rate,
        "p90_drop_from_tech_pct": p90_drop_pct,
    }
    return TechResult(
        regime=cfg.regime,
        delivered_mw=adjusted,
        tech_factor=tech_factor,
        comms_lost=comms_lost,
        hhi=hhi,
        outage_event_rate=outage_rate,
        defaults_used=list(cfg.defaults_used),
        summary=summary,
    )


def compare_regimes(
    delivered_mw: np.ndarray,
    headline_mw: float,
    ps=None,
    responders: np.ndarray | None = None,
    case: str = "central",
    seed: int = 1001,
) -> list[TechResult]:
    """Compare behavioural-only ('none'), 'baseline', and 'design_rules' on the same seed."""
    results: list[TechResult] = []
    for regime in REGIMES:
        cfg = config_from_params(ps=ps, regime=regime, case=case)
        results.append(
            apply_faults(
                delivered_mw,
                headline_mw=headline_mw,
                cfg=cfg,
                seed=seed,
                responders=responders,
            )
        )
    return results


@dataclass
class ReboundProfile:
    """1-minute EV fleet load and ramp trajectory for a given restart window W."""
    stagger_window_min: int
    minutes: np.ndarray
    load_mw: np.ndarray
    ramp_mw_per_min: np.ndarray
    reference_mw: float
    peak_mw: float
    overshoot_mw: float
    overshoot_pct: float
    max_ramp_mw_per_min: float
    max_ramp_mw_per_10min: float

    def summary(self) -> dict:
        return {
            "stagger_window_min": self.stagger_window_min,
            "reference_mw": round(self.reference_mw, 3),
            "peak_mw": round(self.peak_mw, 3),
            "overshoot_mw": round(self.overshoot_mw, 3),
            "overshoot_pct": round(self.overshoot_pct, 2),
            "max_ramp_mw_per_min": round(self.max_ramp_mw_per_min, 3),
            "max_ramp_mw_per_10min": round(self.max_ramp_mw_per_10min, 3),
        }


def _uniform_step_fraction(elapsed: np.ndarray, window_min: int) -> np.ndarray:
    """Share of held-back ambient load resumed by `elapsed` min under U[0, window_min]."""
    if window_min <= 0:
        return np.where(elapsed >= 0.0, 1.0, 0.0)
    return np.clip(elapsed / float(window_min), 0.0, 1.0)


def _uniform_active_fraction(elapsed: np.ndarray, window_min: int, run_min: int) -> np.ndarray:
    """Share of deferred chargers active at `elapsed` min when starts are U[0, window_min]."""
    if window_min <= 0:
        return np.where((elapsed >= 0.0) & (elapsed < float(run_min)), 1.0, 0.0)
    lo = np.maximum(0.0, elapsed - float(run_min))
    hi = np.minimum(float(window_min), np.maximum(0.0, elapsed))
    return np.maximum(0.0, hi - lo) / float(window_min)


def _build_rebound_profile(
    minutes: np.ndarray,
    load_mw: np.ndarray,
    reference_mw: float,
    stagger_window_min: int,
) -> ReboundProfile:
    ramps = np.zeros_like(load_mw, dtype=float)
    ramps[1:] = np.diff(load_mw)
    # Rolling 10-minute net rise (useful alongside 1-minute step ramps).
    idx_prev = np.maximum(0, np.arange(load_mw.size) - 10)
    ramps_10 = load_mw - load_mw[idx_prev]

    peak = float(load_mw.max())
    overshoot = max(0.0, peak - reference_mw)
    overshoot_pct = (100.0 * overshoot / reference_mw) if reference_mw > 0.0 else 0.0
    return ReboundProfile(
        stagger_window_min=int(stagger_window_min),
        minutes=minutes,
        load_mw=load_mw,
        ramp_mw_per_min=ramps,
        reference_mw=float(reference_mw),
        peak_mw=peak,
        overshoot_mw=overshoot,
        overshoot_pct=overshoot_pct,
        max_ramp_mw_per_min=float(ramps.max()),
        max_ramp_mw_per_10min=float(ramps_10.max()),
    )


def simulate_rebound_profile(
    baseline_ev_mw: float,
    shed_mw: float,
    stagger_window_min: int = 0,
    pre_minutes: int = 30,
    event_minutes: int = 120,
    recovery_minutes: int = 180,
    payback_duration_min: int = 45,
    ambient_return_fraction: float = 0.80,
) -> ReboundProfile:
    """
    Model a 1-minute aggregate EV load curve before, during, and after a peak pause.

    Before minute 0, load sits at `baseline_ev_mw`. During [0, event_minutes),
    `shed_mw` is paused. At `event_minutes`, both held-back ambient load
    (`ambient_return_fraction * shed_mw`) and deferred payback load (`shed_mw`,
    lasting `payback_duration_min`) restart with uniform random offsets across
    [0, stagger_window_min].

    Windows 0 < W <= payback_duration_min reduce 1-minute ramp rates proportionally
    to W (for example W = 10 min cuts MW/min by 10x), while windows
    W > payback_duration_min also lower the secondary rebound peak MW.
    """
    if baseline_ev_mw < 0.0 or shed_mw < 0.0:
        raise ValueError("baseline_ev_mw and shed_mw must be non-negative")
    if shed_mw > baseline_ev_mw + 1e-9:
        raise ValueError(f"shed_mw ({shed_mw}) cannot exceed baseline_ev_mw ({baseline_ev_mw})")
    if stagger_window_min < 0:
        raise ValueError("stagger_window_min must be >= 0")
    if event_minutes <= 0 or payback_duration_min <= 0 or recovery_minutes <= 0 or pre_minutes < 0:
        raise ValueError("event_minutes, payback_duration_min, and recovery_minutes must be > 0 (pre_minutes >= 0)")
    _check_prob("ambient_return_fraction", ambient_return_fraction)

    minutes = np.arange(-pre_minutes, event_minutes + recovery_minutes + 1, dtype=int)
    unpaused_mw = max(0.0, baseline_ev_mw - shed_mw)
    returning_ambient_mw = ambient_return_fraction * shed_mw

    load = np.full(minutes.size, baseline_ev_mw, dtype=float)
    in_event = (minutes >= 0) & (minutes < event_minutes)
    after_event = minutes >= event_minutes
    load[in_event] = unpaused_mw

    elapsed = (minutes[after_event] - event_minutes).astype(float)
    amb_frac = _uniform_step_fraction(elapsed, stagger_window_min)
    pay_frac = _uniform_active_fraction(elapsed, stagger_window_min, payback_duration_min)
    load[after_event] = unpaused_mw + returning_ambient_mw * amb_frac + shed_mw * pay_frac

    return _build_rebound_profile(minutes, load, reference_mw=baseline_ev_mw, stagger_window_min=stagger_window_min)


def simulate_tariff_cliff_profile(
    scheduled_ev_mw: float,
    stagger_window_min: int = 0,
    pre_minutes: int = 15,
    post_minutes: int = 180,
    charge_duration_min: int = 90,
) -> ReboundProfile:
    """Model a 1-minute start ramp when EVs switch on together at a cheap tariff boundary."""
    if scheduled_ev_mw < 0.0:
        raise ValueError("scheduled_ev_mw must be non-negative")
    if stagger_window_min < 0:
        raise ValueError("stagger_window_min must be >= 0")
    if charge_duration_min <= 0 or post_minutes <= 0 or pre_minutes < 0:
        raise ValueError("charge_duration_min and post_minutes must be > 0 (pre_minutes >= 0)")

    minutes = np.arange(-pre_minutes, post_minutes + 1, dtype=int)
    elapsed = minutes.astype(float)
    load = scheduled_ev_mw * _uniform_active_fraction(elapsed, stagger_window_min, charge_duration_min)
    return _build_rebound_profile(minutes, load, reference_mw=scheduled_ev_mw, stagger_window_min=stagger_window_min)


def compare_rebound_windows(
    baseline_ev_mw: float,
    shed_mw: float,
    windows: Sequence[int] = DEFAULT_STAGGER_WINDOWS,
    **kw,
) -> list[ReboundProfile]:
    """Run `simulate_rebound_profile` across a sequence of stagger windows W (minutes)."""
    return [simulate_rebound_profile(baseline_ev_mw, shed_mw, stagger_window_min=w, **kw) for w in windows]


if __name__ == "__main__":
    # Quick standalone check on synthetic data (not report findings).
    demo_rng = np.random.default_rng(42)
    demo_delivered = np.clip(demo_rng.normal(loc=20.0, scale=4.0, size=10000), 0.0, 70.0)
    print("PLACEHOLDER TECHNICAL DEFAULTS (Steps A + B check - not report findings)")
    print("\n1. Fault and common-cause failure presets:")
    print(f"{'regime':<14}{'P90 MW':>9}{'t mean':>9}{'t P90':>9}{'HHI':>8}{'outage %':>10}{'P90 drop':>10}")
    for res in compare_regimes(demo_delivered, headline_mw=70.0, seed=1001):
        s = res.summary
        print(
            f"{res.regime:<14}{s['dependable_p90_mw']:>9.3f}{s['tech_factor_mean']:>9.3f}"
            f"{s['tech_factor_p90']:>9.3f}{s['hhi']:>8.3f}"
            f"{100.0 * s['outage_event_rate']:>9.1f}%{s['p90_drop_from_tech_pct']:>9.1f}%"
        )

    print("\n2. Post-event 1-minute rebound (baseline = 30 MW, shed = 18 MW, payback = 45 min):")
    print(f"{'W (min)':>8}{'peak MW':>10}{'overshoot':>11}{'overshoot %':>13}{'MW/min':>10}{'MW/10min':>10}")
    for prof in compare_rebound_windows(baseline_ev_mw=30.0, shed_mw=18.0):
        print(
            f"{prof.stagger_window_min:>8d}{prof.peak_mw:>10.2f}{prof.overshoot_mw:>11.2f}"
            f"{prof.overshoot_pct:>12.1f}%{prof.max_ramp_mw_per_min:>10.2f}{prof.max_ramp_mw_per_10min:>10.2f}"
        )
