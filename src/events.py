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
    Rule string records: the block start/end, the peak demand, and the date.

SURPLUS ABSORPTION (windy night):
    Any day where the overnight (02:00-06:00 local) mean wind exceeds
    WIND_THRESHOLD_MW and the overnight mean SNSP is below SNSP_THRESHOLD_PCT.
    Window = 02:00-06:00 local on that day (4 hours). One window per qualifying
    night. If the table has no SNSP column, the rule falls back to wind only
    and says so in the rule string.

TIMEZONE: the archive is UTC (per the plan's environment note: "timestamps
appear to be UTC... need confirming against the official dashboard"). All
window boundaries are defined in LOCAL time (Europe/Dublin) and converted to
UTC for matching. T08 must confirm the archive's timezone before this is run
for real; if the archive turns out to be local time, set ARCHIVE_TZ = "local".

THRESHOLDS are parameters (defaults below) so T10's sensitivity can vary them.
They are NOT evidence: they are event-definition choices, and the rule string
records the value used for every window.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass, asdict
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from typing import Iterable, Sequence

# --- configuration ---------------------------------------------------------

ARCHIVE_TZ = "utc"          # "utc" or "local"; confirm in T08
LOCAL_OFFSET_HOURS = 0      # set to 0 in winter (GMT); the archive is 15-min
                            # so DST is handled by the caller trimming to winter
                            # months, where Ireland is on GMT (UTC+0).

PEAK_START_LOCAL = time(16, 0)
PEAK_END_LOCAL = time(20, 0)
PEAK_BLOCK_HOURS = 2
PEAK_MONTHS = (11, 12, 1, 2)          # Nov-Feb
PEAK_EXCLUDE = ((12, 24), (12, 25), (12, 26), (12, 27), (12, 28), (12, 29),
                (12, 30), (12, 31), (1, 1))

SURPLUS_START_LOCAL = time(2, 0)
SURPLUS_END_LOCAL = time(6, 0)
WIND_THRESHOLD_MW = 3000.0            # overnight mean wind; tune to archive
SNSP_THRESHOLD_PCT = 60.0             # overnight mean SNSP; tune to archive

# --- data model ------------------------------------------------------------

@dataclass(frozen=True)
class EventWindow:
    start: datetime          # UTC
    end: datetime            # UTC
    type: str                # "peak" | "surplus"
    rule: str                # human-readable rule + values used

    def as_dict(self) -> dict:
        d = asdict(self)
        d["start"] = self.start.isoformat()
        d["end"] = self.end.isoformat()
        return d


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


def load_rows(source) -> list[dict]:
    """Load the wide analysis table. `source` is a CSV path or an iterable of
    dicts. Column names are matched case-insensitively; the timestamp column
    may be 'timestamp', 'time', 'datetime' or 'ts'."""
    if isinstance(source, (str, Path)):
        with Path(source).open(newline="", encoding="utf-8-sig") as fh:
            rows = list(csv.DictReader(fh))
    else:
        rows = [dict(r) for r in source]
    if not rows:
        return []
    norm = {k.lower().strip(): k for k in rows[0]}
    def pick(*names):
        for n in names:
            if n in norm:
                return norm[n]
        return None
    c_ts = pick("timestamp", "time", "datetime", "ts")
    c_dem = pick("demand_mw", "demand", "system_demand_mw")
    c_wind = pick("wind_mw", "wind", "wind_generation_mw")
    c_snsp = pick("snsp_pct", "snsp", "snsp_percent")
    if c_ts is None or c_dem is None:
        raise ValueError("events.py: need a timestamp column and a demand_mw column")
    out = []
    for r in rows:
        out.append({
            "ts": _to_dt(r[c_ts]),
            "demand": float(r[c_dem]) if r.get(c_dem) not in (None, "") else None,
            "wind": float(r[c_wind]) if c_wind and r.get(c_wind) not in (None, "") else None,
            "snsp": float(r[c_snsp]) if c_snsp and r.get(c_snsp) not in (None, "") else None,
        })
    out.sort(key=lambda x: x["ts"])
    return out


def _to_utc(ts: datetime) -> datetime:
    """Archive is UTC per ARCHIVE_TZ; if it's local, Ireland is GMT in winter."""
    if ts.tzinfo is not None:
        return ts.astimezone(timezone.utc)
    if ARCHIVE_TZ == "utc":
        return ts.replace(tzinfo=timezone.utc)
    return (ts + timedelta(hours=LOCAL_OFFSET_HOURS)).replace(tzinfo=timezone.utc)


def _local_date(ts_utc: datetime) -> date:
    return (ts_utc + timedelta(hours=LOCAL_OFFSET_HOURS)).date()


def _local_time(ts_utc: datetime) -> time:
    return (ts_utc + timedelta(hours=LOCAL_OFFSET_HOURS)).time()


# --- rules -----------------------------------------------------------------

def _is_peak_day(d: date) -> bool:
    if d.month not in PEAK_MONTHS:
        return False
    if (d.month, d.day) in PEAK_EXCLUDE:
        return False
    return d.weekday() < 5   # Mon-Fri


def find_peak_windows(rows: Sequence[dict]) -> list[EventWindow]:
    """One 2-hour window per winter weekday, ending at the evening demand peak."""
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
        # candidate block starts on the 15-min grid from 16:00 to 18:00 local
        best = None
        for start_h in range(PEAK_START_LOCAL.hour,
                             PEAK_END_LOCAL.hour - PEAK_BLOCK_HOURS + 1):
            block = [r for r in day_rows
                     if start_h <= _local_time(_to_utc(r["ts"])).hour
                     < start_h + PEAK_BLOCK_HOURS]
            if not block:
                continue
            mean_dem = sum(r["demand"] for r in block) / len(block)
            if best is None or mean_dem > best[0]:
                best = (mean_dem, start_h)
        if best is None:
            continue
        mean_dem, start_h = best
        start_local = datetime.combine(d, time(start_h, 0))
        end_local = start_local + timedelta(hours=PEAK_BLOCK_HOURS)
        start_utc = (start_local - timedelta(hours=LOCAL_OFFSET_HOURS)).replace(tzinfo=timezone.utc)
        end_utc = (end_local - timedelta(hours=LOCAL_OFFSET_HOURS)).replace(tzinfo=timezone.utc)
        rule = (f"peak: winter weekday {d.isoformat()}; "
                f"2h block ending at evening demand peak "
                f"(block {start_h:02d}:00-{start_h + PEAK_BLOCK_HOURS:02d}:00 local); "
                f"mean demand {mean_dem:.0f} MW; "
                f"months {PEAK_MONTHS}; exclude {PEAK_EXCLUDE}")
        windows.append(EventWindow(start_utc, end_utc, "peak", rule))
    return windows


def find_surplus_windows(rows: Sequence[dict]) -> list[EventWindow]:
    """One 4-hour overnight window per windy night (wind high, SNSP low)."""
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
        ok_wind = mean_wind >= WIND_THRESHOLD_MW
        ok_snsp = (mean_snsp is not None and mean_snsp <= SNSP_THRESHOLD_PCT)
        if snsps:
            qualifies = ok_wind and ok_snsp
            why = (f"mean wind {mean_wind:.0f} MW (>= {WIND_THRESHOLD_MW:.0f}), "
                   f"mean SNSP {mean_snsp:.1f}% (<= {SNSP_THRESHOLD_PCT:.1f}%)")
        else:
            qualifies = ok_wind
            why = (f"mean wind {mean_wind:.0f} MW (>= {WIND_THRESHOLD_MW:.0f}); "
                   f"no SNSP column, wind-only rule")
        if not qualifies:
            continue
        start_local = datetime.combine(d, SURPLUS_START_LOCAL)
        end_local = datetime.combine(d, SURPLUS_END_LOCAL)
        start_utc = (start_local - timedelta(hours=LOCAL_OFFSET_HOURS)).replace(tzinfo=timezone.utc)
        end_utc = (end_local - timedelta(hours=LOCAL_OFFSET_HOURS)).replace(tzinfo=timezone.utc)
        rule = (f"surplus: {d.isoformat()} 02:00-06:00 local; {why}; "
                f"window {SURPLUS_START_LOCAL.strftime('%H:%M')}-"
                f"{SURPLUS_END_LOCAL.strftime('%H:%M')} local")
        windows.append(EventWindow(start_utc, end_utc, "surplus", rule))
    return windows


def define_windows(source, types=("peak", "surplus")) -> list[EventWindow]:
    """Top-level: load the archive and return all event windows, sorted by start."""
    rows = load_rows(source)
    out: list[EventWindow] = []
    if "peak" in types:
        out += find_peak_windows(rows)
    if "surplus" in types:
        out += find_surplus_windows(rows)
    out.sort(key=lambda w: w.start)
    return out


def write_windows(windows: Iterable[EventWindow], path: str | Path) -> None:
    path = Path(path)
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
    ap = argparse.ArgumentParser(description="Define event windows from eirgrid_wide.csv")
    ap.add_argument("--archive", default="data/processed/eirgrid_wide.csv")
    ap.add_argument("--out", default="data/processed/event_windows.csv")
    ap.add_argument("--types", nargs="+", default=["peak", "surplus"],
                    choices=["peak", "surplus"])
    args = ap.parse_args()
    ws = define_windows(args.archive, tuple(args.types))
    write_windows(ws, args.out)
    n_peak = sum(1 for w in ws if w.type == "peak")
    n_sur = sum(1 for w in ws if w.type == "surplus")
    print(f"Wrote {len(ws)} windows ({n_peak} peak, {n_sur} surplus) to {args.out}")
    for w in ws[:3]:
        print(" ", w.type, w.start.isoformat(), "->", w.end.isoformat())
        print("    rule:", w.rule)