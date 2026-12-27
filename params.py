"""
params.py: load and validate the assumption register exported as CSV.

Accepts the CSV exported from your workbook's "Assumption register" sheet (title rows
above the header are fine). Columns are matched by name, ignoring case, so
"Param ID" / "ID" / "Code", "Low", "Central", "High", "Unit" and "Status" all work.

Numbers may look like "~950,000", "5,000", "12%" or be blank / "None" / "-".

If the model needs a parameter your CSV doesn't contain, a clearly flagged CODE DEFAULT
is used and recorded in `ParamSet.defaults_used`, so a placeholder can never be mistaken
for evidence. Defaults are placeholders, not findings.

Evidence status: rows whose status contains "verified" count as verified. Anything else
is reported as unchecked, so results can show how much of a run rests on checked evidence.
"""
from __future__ import annotations

import csv
import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path

CASES = ("low", "central", "high")

# (low, central, high, unit, description). PLACEHOLDERS for parameters your CSV lacks.
DEFAULTS: dict[str, tuple] = {
    "N": (1000, 10000, 100000, "households", "EV-owning households in the portfolio (a scenario choice, not evidence)"),
    "P_kW": (3.6, 7.0, 7.4, "kW", "home charger power"),
    "E_sess": (8, 12, 18, "kWh", "energy per home charging session"),
    "S_home": (0.80, 0.86, 0.95, "share", "share of EV owners with home charging"),
    "S_peak": (0.03, 0.06, 0.12, "share", "share of EVs drawing power at the evening peak (bounds are an assumption)"),
    "S_surplus": (0.35, 0.55, 0.75, "share", "share of EVs plugged in with spare capacity on a windy night"),
    "S_surplus_midday": (0.15, 0.25, 0.40, "share", "share of EVs plugged in with spare capacity at midday (placeholder)"),
    "pP_A": (0.01, 0.15, 0.25, "share", "participation, scenario A (opt-in)"),
    "pP_B": (0.65, 0.80, 0.92, "share", "participation, scenario B (default enrolment)"),
    "pP_C": (0.75, 0.88, 0.95, "share", "participation, scenario C (default plus inclusive routes)"),
    "pR_A": (0.20, 0.32, 0.45, "share", "response, scenario A (manual)"),
    "pR_B": (0.70, 0.78, 0.87, "share", "response, scenario B (automated default with easy override)"),
    "pR_B_manual": (0.25, 0.45, 0.65, "share", "response, scenario B-manual (prompts without automation)"),
    "pR_C": (0.85, 0.90, 0.95, "share", "response, scenario C (optimised automation)"),
    "kW_scale": (0.30, 0.40, 0.50, "ratio", "per-household delivery of passive default enrolees vs active opt-in"),
    "sigma": (0.0, 1.0, 1.5, "logit sd", "size of the shared event-level shock (a modelling choice)"),
    "f_fatigue": (0.001, 0.005, 0.015, "per event", "decline in response per previous event"),
    "K_events": (10, 20, 40, "events", "events per season, used to spread fatigue (an assumption)"),
    "elig_C": (0.90, 0.95, 1.00, "share", "share of EV owners with a feasible route in scenario C (an assumption)"),
    "sh_renter": (0.25, 0.30, 0.35, "share", "share of households renting (placeholder)"),
    "sh_nopark": (0.15, 0.25, 0.35, "share", "share of households without off-street parking (placeholder)"),
    "sh_digex": (0.05, 0.08, 0.12, "share", "share of households facing digital exclusion (placeholder)"),
    "Peak_MW": (5500.0, 5925.0, 6500.0, "MW", "annual ROI peak electricity demand (placeholder)"),
    "DD_GWh": (1266.0, 1636.0, 2139.0, "GWh", "annual renewable dispatch-down (placeholder)"),
    "EF_CO2": (197.9, 250.0, 400.0, "gCO2/kWh", "electricity emissions factor (placeholder)"),
    "event_hours_peak": (1.5, 2.0, 3.0, "hours", "duration of the peak-reduction event (pending event definition)"),
    "event_hours_surplus": (2.0, 3.0, 6.0, "hours", "duration of the surplus-absorption event (pending event definition)"),
}


def _norm(s) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(s or "").lower()).strip()


def _num(x):
    """Parse a cell to float, or None if it is blank or not a number."""
    if x is None:
        return None
    s = str(x).strip()
    if s.lower() in {"", "none", "nan", "-", "n/a", "na", "null"}:
        return None
    pct = "%" in s
    s = re.sub(r"[~,%\s]", "", s)
    try:
        v = float(s)
    except ValueError:
        return None
    return v / 100 if pct else v


@dataclass
class Param:
    id: str
    low: float | None
    central: float | None
    high: float | None
    unit: str = ""
    status: str = ""
    description: str = ""
    from_default: bool = False
    central_imputed: bool = False

    @property
    def verified(self) -> bool:
        return "verified" in self.status.lower()

    def value(self, case: str = "central") -> float:
        if case not in CASES:
            raise ValueError(f"case must be one of {CASES}, got {case!r}")
        v = getattr(self, case)
        if v is None:
            v = self.central  # no bound given: fall back to central (no sensitivity for this row)
        if v is None:
            raise ValueError(f"Parameter {self.id} has no usable value")
        return float(v)


@dataclass
class ParamSet:
    params: dict[str, Param] = field(default_factory=dict)
    defaults_used: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def get(self, pid: str, case: str = "central") -> float:
        key = pid.lower()
        if key not in self.params:
            if pid not in DEFAULTS:
                raise KeyError(f"Parameter {pid!r} is not in the CSV and has no code default")
            lo, ce, hi, unit, desc = DEFAULTS[pid]
            self.params[key] = Param(pid, lo, ce, hi, unit, "CODE DEFAULT (placeholder)", desc, from_default=True)
            self.defaults_used.append(pid)
        return self.params[key].value(case)

    def status(self, pid: str) -> str:
        self.get(pid)  # ensures the row (or a flagged default) exists
        return self.params[pid.lower()].status

    def is_verified(self, pid: str) -> bool:
        self.get(pid)
        return self.params[pid.lower()].verified


def _find_header(rows: list[list[str]]) -> int:
    for i, row in enumerate(rows[:15]):
        names = {_norm(c) for c in row}
        if {"low", "central", "high"} <= names:
            return i
    raise ValueError("Could not find a header row containing Low, Central and High")


def load_params(path: str | Path) -> ParamSet:
    path = Path(path)
    with path.open(newline="", encoding="utf-8-sig") as fh:
        rows = list(csv.reader(fh))
    h = _find_header(rows)
    header = [_norm(c) for c in rows[h]]

    def col(*names):
        for n in names:
            if n in header:
                return header.index(n)
        return None

    c_id = col("param id", "parameter id", "id", "code", "param")
    c_low, c_cen, c_high = col("low"), col("central"), col("high")
    c_unit = col("unit", "units")
    c_stat = col("status", "evidence status")
    c_desc = col("description", "parameter", "parameter description")
    if c_id is None:
        raise ValueError("Could not find an ID column (expected 'Param ID', 'ID' or 'Code')")

    ps = ParamSet()
    for row in rows[h + 1:]:
        if len(row) <= c_id or not row[c_id].strip():
            continue
        pid = row[c_id].strip()
        if " " in pid and len(pid) > 20:  # a notes row, not a parameter
            continue
        get = lambda c: row[c] if c is not None and c < len(row) else None
        lo, ce, hi = _num(get(c_low)), _num(get(c_cen)), _num(get(c_high))
        imputed = False
        if ce is None and lo is not None and hi is not None:
            ce, imputed = (lo + hi) / 2, True
            ps.notes.append(f"{pid}: central was blank, midpoint of low and high used")
            warnings.warn(f"{pid}: central blank, using midpoint {ce:g}")
        for a, b, name in ((lo, ce, "low > central"), (ce, hi, "central > high")):
            if a is not None and b is not None and a > b:
                raise ValueError(f"{pid}: {name} ({lo}, {ce}, {hi})")
        if lo is None and ce is None and hi is None:
            continue  # nothing usable: treated as missing, so a flagged default is used instead
        ps.params[pid.lower()] = Param(
            pid, lo, ce, hi, (get(c_unit) or "").strip(), (get(c_stat) or "").strip(),
            (get(c_desc) or "").strip(), central_imputed=imputed,
        )
    return ps
