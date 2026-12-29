#!/usr/bin/env python3
"""
technical.py: technical reliability layer for Firm Flex (T23, Step A).

This module adjusts behavioural delivered MW from `simulate.py` for:
  1. Independent device faults: chargers that are offline, miss a command, or
     only deliver part of the requested power.
  2. Common-cause failures (CCF): single outages that disable a whole group of
     devices at once (for example a vendor cloud outage or a wider telecom
     disruption), softened by local fail-safe schedule retention.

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

REGIMES = ("none", "baseline", "design_rules")
CASES = ("low", "central", "high")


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


if __name__ == "__main__":
    # Quick standalone check on synthetic data (not report findings).
    demo_rng = np.random.default_rng(42)
    demo_delivered = np.clip(demo_rng.normal(loc=20.0, scale=4.0, size=10000), 0.0, 70.0)
    print("PLACEHOLDER TECHNICAL DEFAULTS (Step A check - not report findings)")
    print(f"{'regime':<14}{'P90 MW':>9}{'t mean':>9}{'t P90':>9}{'HHI':>8}{'outage %':>10}{'P90 drop':>10}")
    for res in compare_regimes(demo_delivered, headline_mw=70.0, seed=1001):
        s = res.summary
        print(
            f"{res.regime:<14}{s['dependable_p90_mw']:>9.3f}{s['tech_factor_mean']:>9.3f}"
            f"{s['tech_factor_p90']:>9.3f}{s['hhi']:>8.3f}"
            f"{100.0 * s['outage_event_rate']:>9.1f}%{s['p90_drop_from_tech_pct']:>9.1f}%"
        )
