"""
events.py: define peak-reduction and surplus-absorption event windows from the
EirGrid wide analysis table (the output of `eirgrid_ingest.py build`).

Contract (plan section 8.3):
    input : wide analysis table (CSV path or list of dicts) with a timestamp column
            and at least demand_mw, wind_mw, snsp_pct (names configurable)
    output: list of EventWindow(start, end, type, rule) — one per window

RULES (documented, so T10 is satisfied by construction)
-------------------------------------------------------
PEAK REDUCTION (evening):
    Winter weekdays (Nov-Feb, excluding 24 Dec-1 Jan).
    Window = the 2-hour block ending at the evening demand peak, where the
    evening peak is the maximum of a 2-hour rolling mean of demand between
    16:00 and 20:00 local time. One window per qualifying day.

SURPLUS ABSORPTION - OVERNIGHT (windy night):
    Any day where the overnight (02:00-06:00 local) mean wind is at least
    WIND_THRESHOLD_MW and the overnight mean SNSP is at least SNSP_THRESHOLD_PCT.
    Window = 02:00-06:00 local on that day (4 hours).

SURPLUS ABSORPTION - MIDDAY (solar/wind surplus in the solar season):
    April-September, any day where the midday (11:00-15:00 local) mean combined
    renewable output (wind + solar, if a solar column exists; otherwise wind
    only) is at least MIDDAY_RENEWABLE_MW and the midday mean SNSP is at least
    MIDDAY_SNSP_THRESHOLD_PCT. Window = 11:00-15:00 local on that day (4 hours).
    This captures the April curtailment peak around 13:00-14:00 identified in
    the FNA (FNA-1, Executive Summary p. 83).

TIMEZONE: `eirgrid_ingest.py build` writes timezone-aware UTC timestamps in
`t_utc`. Window boundaries are evaluated in exact `Europe/Dublin` local time
using `zoneinfo.ZoneInfo`, which handles GMT/IST transitions cleanly. If naive
timestamps are passed directly, `ARCHIVE_TZ` ("local" or "utc") controls how
they are localised.

THRESHOLDS are parameters (defaults below); the rule string records the value
used for every window.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass, asdict
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from typing import Iterable, Sequence
from zoneinfo import ZoneInfo

# --- configuration ---------------------------------------------------------

DUBLIN_TZ = ZoneInfo("Europe/Dublin")
ARCHIVE_TZ = "local"        # used only for naive timestamps ("local" or "utc")
DEFAULT_REGION = "ROI"      # ROI, ALL, or NI when loading eirgrid_wide.csv

PEAK_START_LOCAL = time(16, 0)
PEAK_END_LOCAL = time(20, 0)
PEAK_BLOCK_HOURS = 2
PEAK_MONTHS = (11, 12, 1, 2)
PEAK_EXCLUDE = ((12, 24), (12, 25), (12, 26), (12, 27), (12, 28), (12, 29),
                (12, 30), (12, 31), (1, 1))

SURPLUS_START_LOCAL = time(2, 0)
SURPLUS_END_LOCAL = time(6, 0)
WIND_THRESHOLD_MW = 2750.0
SNSP_THRESHOLD_PCT = 60.0

# midday surplus (solar season)
MIDDAY_START_LOCAL = time(11, 0)
MIDDAY_END_LOCAL = time(15, 0)
MIDDAY_MONTHS = (4, 5, 6, 7, 8, 9)
MIDDAY_RENEWABLE_MW = 2500.0   # wind + solar (or wind only if no solar column)
MIDDAY_SNSP_THRESHOLD_PCT = 60.0

# --- data model ------------------------------------------------------------

@dataclass(frozen=True)
class EventWindow:
    start: datetime          # UTC
    end: datetime            # UTC
    type: str                # "peak" | "surplus_overnight" | "surplus_midday"
    rule: str

    def as_dict(self) -> dict:
        d = asdict(self)
        d["start"] = self.start.isoformat()
        d["end"] = self.end.isoformat()
        return d


# --- timezone helpers --------------------------------------------------------

def _to_utc(ts: datetime) -> datetime:
    if ts.tzinfo is not None:
        return ts.astimezone(timezone.utc)
    if ARCHIVE_TZ == "local":
        return ts.replace(tzinfo=DUBLIN_TZ).astimezone(timezone.utc)
    return ts.replace(tzinfo=timezone.utc)


def _local_dt(ts_utc: datetime) -> datetime:
    return ts_utc.astimezone(DUBLIN_TZ)


def _local_date(ts_utc: datetime) -> date:
    return _local_dt(ts_utc).date()


def _local_time(ts_utc: datetime) -> time:
    return _local_dt(ts_utc).time()


def _local_to_utc(d: date, t: time) -> datetime:
    return datetime.combine(d, t, tzinfo=DUBLIN_TZ).astimezone(timezone.utc)


# --- loading ---------------------------------------------------------------

def _to_dt(s) -> datetime:
    if isinstance(s, datetime):
        return s
    s = str(s).strip().replace("Z", "+00:00")
    for fmt in ("%Y-%m-%dT%H:%M:%S%z", "%Y-%m-%d %H:%M:%S%z",
                "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S",
                "%Y-%m-%dT%H:%M", "%Y-%m-%d %H:%M"):
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            continue
    return datetime.fromisoformat(s)


def load_rows(source, region: str = DEFAULT_REGION) -> list[dict]:
    if isinstance(source, (str, Path)):
        with Path(source).open(newline="", encoding="utf-8-sig") as fh:
            rows = list(csv.DictReader(fh))
    else:
        rows = [dict(r) for r in source]
    if not rows:
        return []
    norm = {k.lower().strip(): k for k in rows[0]}
    reg = region.lower().strip()

    def pick(*names):
        for n in names:
            if n in norm:
                return norm[n]
        return None

    c_ts = pick("t_utc", "timestamp", "time", "datetime", "ts")
    c_dem = pick(f"demand_{reg}", "demand_mw", "demand", "system_demand_mw", "demand_roi", "demand_all")
    c_wind = pick(f"wind_actual_{reg}", "wind_mw", "wind", "wind_generation_mw", "wind_actual_roi", "wind_actual_all")
    c_solar = pick(
        f"solar_actual_clipped_{reg}",
        f"solar_actual_{reg}",
        "solar_mw",
        "solar",
        "solar_generation_mw",
        "solar_actual_clipped_roi",
        "solar_actual_roi",
    )
    c_snsp = pick("snsp_pct_all_ffill30", "snsp_pct_all", "snsp_pct", "snsp", "snsp_percent")
    if c_ts is None or c_dem is None:
        raise ValueError("events.py: need a timestamp column (e.g. t_utc) and a demand column (e.g. demand_ROI)")
    out = []
    for r in rows:
        solar_raw = float(r[c_solar]) if c_solar and r.get(c_solar) not in (None, "") else None
        out.append({
            "ts": _to_dt(r[c_ts]),
            "demand": float(r[c_dem]) if r.get(c_dem) not in (None, "") else None,
            "wind": float(r[c_wind]) if c_wind and r.get(c_wind) not in (None, "") else None,
            "solar": max(0.0, solar_raw) if solar_raw is not None else None,
            "snsp": float(r[c_snsp]) if c_snsp and r.get(c_snsp) not in (None, "") else None,
        })
    out.sort(key=lambda x: _to_utc(x["ts"]))
    return out


# --- rules -----------------------------------------------------------------

def _is_peak_day(d: date) -> bool:
    if d.month not in PEAK_MONTHS:
        return False
    if (d.month, d.day) in PEAK_EXCLUDE:
        return False
    return d.weekday() < 5


def find_peak_windows(rows: Sequence[dict]) -> list[EventWindow]:
    by_day: dict[date, list[dict]] = {}
    for r in rows:
        if r["demand"] is None:
            continue
        t = _to_utc(r["ts"])
        d = _local_date(t)
        if _is_peak_day(d):
            by_day.setdefault(d, []).append(r)
    windows = []
    for d, day_rows in sorted(by_day.items()):
        best = None
        for start_h in range(PEAK_START_LOCAL.hour, PEAK_END_LOCAL.hour - PEAK_BLOCK_HOURS + 1):
            block = [r for r in day_rows
                     if start_h <= _local_time(_to_utc(r["ts"])).hour < start_h + PEAK_BLOCK_HOURS]
            if not block:
                continue
            mean_dem = sum(r["demand"] for r in block) / len(block)
            if best is None or mean_dem > best[0]:
                best = (mean_dem, start_h)
        if best is None:
            continue
        mean_dem, start_h = best
        start_utc = _local_to_utc(d, time(start_h, 0))
        end_utc = _local_to_utc(d, time(start_h + PEAK_BLOCK_HOURS, 0))
        rule = (f"peak: winter weekday {d.isoformat()}; "
                f"2h block ending at evening demand peak "
                f"(block {start_h:02d}:00-{start_h + PEAK_BLOCK_HOURS:02d}:00 local); "
                f"mean demand {mean_dem:.0f} MW; months {PEAK_MONTHS}")
        windows.append(EventWindow(start_utc, end_utc, "peak", rule))
    return windows


def find_surplus_windows(
    rows: Sequence[dict],
    wind_threshold_mw: float = WIND_THRESHOLD_MW,
    snsp_threshold_pct: float = SNSP_THRESHOLD_PCT,
) -> list[EventWindow]:
    """Overnight surplus (02:00-06:00 local) on windy, high-SNSP nights."""
    by_day: dict[date, list[dict]] = {}
    for r in rows:
        t = _to_utc(r["ts"])
        lt = _local_time(t)
        if SURPLUS_START_LOCAL <= lt < SURPLUS_END_LOCAL:
            by_day.setdefault(_local_date(t), []).append(r)
    windows = []
    for d, night_rows in sorted(by_day.items()):
        winds = [r["wind"] for r in night_rows if r["wind"] is not None]
        snsps = [r["snsp"] for r in night_rows if r["snsp"] is not None]
        if not winds:
            continue
        mean_wind = sum(winds) / len(winds)
        mean_snsp = (sum(snsps) / len(snsps)) if snsps else None
        ok_wind = mean_wind >= wind_threshold_mw
        ok_snsp = (mean_snsp is not None and mean_snsp >= snsp_threshold_pct)
        if snsps:
            qualifies = ok_wind and ok_snsp
            why = (f"mean wind {mean_wind:.0f} MW (>= {wind_threshold_mw:.0f}), "
                   f"mean SNSP {mean_snsp:.1f}% (>= {snsp_threshold_pct:.1f}%, snsp_pct_ALL_ffill30)")
        else:
            qualifies = ok_wind
            why = (f"mean wind {mean_wind:.0f} MW (>= {wind_threshold_mw:.0f}); "
                   f"no SNSP column, wind-only rule")
        if not qualifies:
            continue
        start_utc = _local_to_utc(d, SURPLUS_START_LOCAL)
        end_utc = _local_to_utc(d, SURPLUS_END_LOCAL)
        rule = (f"surplus_overnight: {d.isoformat()} 02:00-06:00 local; {why}; "
                f"window {SURPLUS_START_LOCAL.strftime('%H:%M')}-"
                f"{SURPLUS_END_LOCAL.strftime('%H:%M')} local")
        windows.append(EventWindow(start_utc, end_utc, "surplus_overnight", rule))
    return windows


def find_midday_windows(
    rows: Sequence[dict],
    renewable_threshold_mw: float = MIDDAY_RENEWABLE_MW,
    snsp_threshold_pct: float = MIDDAY_SNSP_THRESHOLD_PCT,
) -> list[EventWindow]:
    """Midday surplus (11:00-15:00 local) in the solar season (Apr-Sept).
    Uses wind + solar if a solar column exists, else wind only (rule says so)."""
    by_day: dict[date, list[dict]] = {}
    for r in rows:
        t = _to_utc(r["ts"])
        lt = _local_time(t)
        if MIDDAY_START_LOCAL <= lt < MIDDAY_END_LOCAL:
            by_day.setdefault(_local_date(t), []).append(r)
    windows = []
    for d, day_rows in sorted(by_day.items()):
        if d.month not in MIDDAY_MONTHS:
            continue
        winds = [r["wind"] for r in day_rows if r["wind"] is not None]
        solars = [r["solar"] for r in day_rows if r["solar"] is not None]
        snsps = [r["snsp"] for r in day_rows if r["snsp"] is not None]
        if not winds:
            continue
        mean_wind = sum(winds) / len(winds)
        mean_solar = (sum(solars) / len(solars)) if solars else 0.0
        mean_ren = mean_wind + mean_solar
        mean_snsp = (sum(snsps) / len(snsps)) if snsps else None
        ok_ren = mean_ren >= renewable_threshold_mw
        ok_snsp = (mean_snsp is not None and mean_snsp >= snsp_threshold_pct)
        if snsps:
            qualifies = ok_ren and ok_snsp
            why = (f"mean wind+solar {mean_ren:.0f} MW (>= {renewable_threshold_mw:.0f}), "
                   f"mean SNSP {mean_snsp:.1f}% (>= {snsp_threshold_pct:.1f}%, snsp_pct_ALL_ffill30)")
        else:
            qualifies = ok_ren
            why = (f"mean wind+solar {mean_ren:.0f} MW (>= {renewable_threshold_mw:.0f}); "
                   f"no SNSP column, renewable-only rule")
        if not qualifies:
            continue
        start_utc = _local_to_utc(d, MIDDAY_START_LOCAL)
        end_utc = _local_to_utc(d, MIDDAY_END_LOCAL)
        rule = (f"surplus_midday: {d.isoformat()} 11:00-15:00 local; {why}; "
                f"months {MIDDAY_MONTHS}; solar column {'present' if solars else 'absent (wind only)'}")
        windows.append(EventWindow(start_utc, end_utc, "surplus_midday", rule))
    return windows


def define_windows(
    source,
    types=("peak", "surplus_overnight", "surplus_midday"),
    region: str = DEFAULT_REGION,
    wind_threshold_mw: float = WIND_THRESHOLD_MW,
    snsp_threshold_pct: float = SNSP_THRESHOLD_PCT,
    midday_renewable_mw: float = MIDDAY_RENEWABLE_MW,
    midday_snsp_pct: float = MIDDAY_SNSP_THRESHOLD_PCT,
) -> list[EventWindow]:
    rows = load_rows(source, region=region)
    out: list[EventWindow] = []
    if "peak" in types:
        out += find_peak_windows(rows)
    if "surplus_overnight" in types:
        out += find_surplus_windows(rows, wind_threshold_mw=wind_threshold_mw, snsp_threshold_pct=snsp_threshold_pct)
    if "surplus_midday" in types:
        out += find_midday_windows(rows, renewable_threshold_mw=midday_renewable_mw, snsp_threshold_pct=midday_snsp_pct)
    out.sort(key=lambda w: w.start)
    return out


def write_windows(windows: Iterable[EventWindow], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [w.as_dict() for w in windows]
    if not rows:
        path.write_text("start,end,type,rule\n")
        return
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["start", "end", "type", "rule"])
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    import argparse
    from collections import Counter
    ap = argparse.ArgumentParser(description="Define event windows from eirgrid_wide.csv")
    ap.add_argument("--archive", default="src/data/processed/eirgrid_wide.csv")
    ap.add_argument("--out", default="src/data/processed/event_windows.csv")
    ap.add_argument("--region", default=DEFAULT_REGION, choices=["ROI", "ALL", "NI"])
    ap.add_argument("--wind-threshold", type=float, default=WIND_THRESHOLD_MW)
    ap.add_argument("--snsp-threshold", type=float, default=SNSP_THRESHOLD_PCT)
    ap.add_argument("--types", nargs="+", default=["peak", "surplus_overnight", "surplus_midday"],
                    choices=["peak", "surplus_overnight", "surplus_midday"])
    args = ap.parse_args()
    ws = define_windows(
        args.archive,
        tuple(args.types),
        region=args.region,
        wind_threshold_mw=args.wind_threshold,
        snsp_threshold_pct=args.snsp_threshold,
        midday_snsp_pct=args.snsp_threshold,
    )
    write_windows(ws, args.out)
    c = Counter(w.type for w in ws)
    counts = ", ".join(f"{k}={v}" for k, v in sorted(c.items())) or "none"
    print(f"Wrote {len(ws)} windows ({counts}) for region={args.region} to {args.out}")
    for w in ws[:3]:
        print(" ", w.type, w.start.isoformat(), "->", w.end.isoformat())
        print("    rule:", w.rule)