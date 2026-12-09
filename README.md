# Firm Flex: Dependable by Design (CleanerGrid 2027)

Repository for the EirGrid CleanerGrid 2027 team entry *"Firm Flex: dependable by design"* (theme: *"Powering Up the Energy Citizen"*). The aim of the codebase is to run a reproducible Monte Carlo simulation and technical reliability checks using real EirGrid system data, supporting the written report and video due on 12th February 2027 (internal target: 10th February 2027).

The active two-person plan is `CleanerGrid 2027 Team Plan.pdf` (Kathy Tran as research, report and video lead; Oladeji Sanyaolu as engineering lead; sponsor: Eoin McLoughlin).

## Current status

This repository currently holds the walking skeleton, the EirGrid data ingestion script with offline unit tests, and the archived dataset (25/09/2026 to 09/12/2026).

### Commands

`fetch`, `report`, and the core offline unit tests only use the Python standard library, so they run without installing `pandas`.

```bash
# Check archive coverage, missing timestamps, and blank value percentages
python3 src/eirgrid_ingest.py report

# Pull the latest trailing 30-day window from grid.18for0.ie (run at least weekly)
EIRGRID_USER_AGENT="cleanergrid-firmflex/0.2 (your-email@example.com)" python3 src/eirgrid_ingest.py fetch

# Run offline tests for the ingestion script
python3 -m unittest discover -s src -p "test_*.py" -v

# Optional: build the 15-minute wide CSV (requires pandas < 3)
python3 src/eirgrid_ingest.py build
```

Note on Windows laptops: `pandas 3` was blocked by an Application Control policy on one team machine, so `pyproject.toml` pins `pandas>=2.2,<3` as an optional dependency.

## Repository layout

```text
flexgrid/
├── README.md
├── pyproject.toml
├── .gitignore
├── LICENSE
├── flex_skeleton.py             # Early one-event toy model (placeholder values only)
└── src/
    ├── eirgrid_ingest.py        # Archive and tidy EirGrid data from grid.18for0.ie
    ├── test_eirgrid_ingest.py   # Offline unit tests for ingestion and wide-table build
    └── data/
        ├── raw/eirgrid/         # Original gzipped JSON responses (read-only)
        └── processed/           # Deduplicated CSV series per area
```

## Data source note

`src/eirgrid_ingest.py` currently collects trailing ~30-day data from `https://grid.18for0.ie`, a third-party wrapper over EirGrid's Smart Grid Dashboard. Always cite EirGrid's Smart Grid Dashboard (<https://www.smartgriddashboard.com>) as the original source with retrieval dates. EirGrid also publishes multi-year 15-minute `System Data Qtr Hourly` files at <https://www.eirgrid.ie/the-grid/system-and-renewable-data-reports>.

## Ways of working and AI use

- Work on branches and open a pull request so the other member can review changes before merging to `main`.
- AI tools may only be used to assist with debugging, explanation, formatting, and feedback