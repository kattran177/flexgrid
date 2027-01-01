"""
Offline unit, sanity, and integration tests for src/technical.py (T23, Steps A, B, and C).

Run from repo root:
    .venv/bin/python -m unittest discover -s src -p "test_*.py" -v
"""
import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

import make_all_figures
import params
import run_v0
import simulate
import technical as tech

REPO_ROOT = Path(__file__).resolve().parent.parent


class TechnicalFaultTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.headline_mw = 70.0
        self.delivered = np.clip(rng.normal(loc=20.0, scale=3.5, size=5000), 0.0, self.headline_mw)

    def test_perfect_technical_layer_leaves_delivery_unchanged(self):
        cfg = tech.config_from_params(regime="none")
        res = tech.apply_faults(self.delivered, self.headline_mw, cfg, seed=7)
        np.testing.assert_allclose(res.delivered_mw, self.delivered)
        np.testing.assert_allclose(res.tech_factor, 1.0)
        self.assertEqual(res.outage_event_rate, 0.0)
        self.assertAlmostEqual(res.summary["p90_drop_from_tech_pct"], 0.0)

    def test_zero_online_or_zero_partial_delivery_gives_zero(self):
        cfg_offline = tech.TechConfig(p_online=0.0, partial_delivery=1.0)
        res_offline = tech.apply_faults(self.delivered, self.headline_mw, cfg_offline, seed=7)
        np.testing.assert_array_equal(res_offline.delivered_mw, 0.0)
        self.assertEqual(res_offline.summary["dependable_p90_mw"], 0.0)

        cfg_zero_part = tech.TechConfig(p_online=1.0, partial_delivery=0.0)
        res_zero_part = tech.apply_faults(self.delivered, self.headline_mw, cfg_zero_part, seed=7)
        np.testing.assert_array_equal(res_zero_part.delivered_mw, 0.0)

    def test_seed_reproducibility(self):
        cfg = tech.config_from_params(regime="baseline")
        r1 = tech.apply_faults(self.delivered, self.headline_mw, cfg, seed=123)
        r2 = tech.apply_faults(self.delivered, self.headline_mw, cfg, seed=123)
        np.testing.assert_array_equal(r1.delivered_mw, r2.delivered_mw)
        np.testing.assert_array_equal(r1.tech_factor, r2.tech_factor)
        self.assertEqual(r1.summary, r2.summary)

    def test_hhi_validation_and_concentration_ordering(self):
        hhi_conc = tech.compute_hhi(tech.VENDOR_SHARES_CONCENTRATED)
        hhi_div = tech.compute_hhi(tech.VENDOR_SHARES_DIVERSIFIED)
        self.assertGreater(hhi_conc, hhi_div)
        self.assertAlmostEqual(hhi_conc, 0.435, places=6)
        self.assertAlmostEqual(hhi_div, 0.210, places=6)

        with self.assertRaises(ValueError):
            tech.compute_hhi(())
        with self.assertRaises(ValueError):
            tech.compute_hhi((0.5, 0.2))  # does not sum to 1.0
        with self.assertRaises(ValueError):
            tech.compute_hhi((1.2, -0.2))

    def test_local_failsafe_removes_ccf_loss(self):
        cfg = tech.TechConfig(
            p_online=0.95,
            partial_delivery=0.96,
            p_cloud_outage=0.50,
            p_telecom_outage=0.50,
            telecom_affected_share=0.40,
            local_failsafe=1.0,
        )
        res = tech.apply_faults(self.delivered, self.headline_mw, cfg, seed=9)
        self.assertGreater(res.outage_event_rate, 0.5)
        np.testing.assert_allclose(res.tech_factor, 0.95 * 0.96)
        np.testing.assert_allclose(res.delivered_mw, self.delivered * 0.95 * 0.96)

    def test_design_rules_outperform_concentrated_baseline(self):
        res_none, res_base, res_rules = tech.compare_regimes(
            self.delivered, self.headline_mw, seed=1001
        )
        self.assertLess(res_base.summary["dependable_p90_mw"], res_none.summary["dependable_p90_mw"])
        self.assertGreater(res_rules.summary["dependable_p90_mw"], res_base.summary["dependable_p90_mw"])
        self.assertGreater(res_rules.summary["tech_factor_p90"], res_base.summary["tech_factor_p90"])
        self.assertGreater(res_base.hhi, res_rules.hhi)

    def test_responders_binomial_handles_zero_and_positive_counts(self):
        responders = np.array([0, 10, 500, 2000], dtype=int)
        delivered = responders * 7.0 / 1000.0
        cfg = tech.TechConfig(p_online=0.95, partial_delivery=0.96, p_cloud_outage=0.0, p_telecom_outage=0.0)
        res = tech.apply_faults(delivered, headline_mw=14.0, cfg=cfg, seed=5, responders=responders)
        self.assertFalse(np.any(np.isnan(res.delivered_mw)))
        self.assertEqual(res.delivered_mw[0], 0.0)
        self.assertTrue(np.all((res.tech_factor >= 0.0) & (res.tech_factor <= 1.0)))

    def test_config_from_params_tracks_defaults_and_reads_csv_rows(self):
        # Empty CSV should flag all technical parameters in defaults_used.
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "params_test.csv"
            with p.open("w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerow(["Param ID", "Low", "Central", "High", "Unit", "Status", "Description"])
                w.writerow(["p_online", "0.91", "0.97", "0.99", "share", "Verified", "checked online rate"])
            ps = params.load_params(p)
            cfg = tech.config_from_params(ps=ps, regime="baseline", case="central")
            self.assertAlmostEqual(cfg.p_online, 0.97)
            self.assertNotIn("p_online", cfg.defaults_used)
            self.assertIn("p_cloud_outage", cfg.defaults_used)
            self.assertIn("local_failsafe_base", cfg.defaults_used)


class TechnicalReboundTests(unittest.TestCase):
    def test_zero_shed_gives_flat_profile_and_zero_ramp(self):
        prof = tech.simulate_rebound_profile(baseline_ev_mw=30.0, shed_mw=0.0, stagger_window_min=0)
        np.testing.assert_allclose(prof.load_mw, 30.0)
        self.assertEqual(prof.overshoot_mw, 0.0)
        self.assertEqual(prof.max_ramp_mw_per_min, 0.0)

    def test_staggered_restart_cuts_ramp_and_shaves_peak_monotonically(self):
        profiles = tech.compare_rebound_windows(
            baseline_ev_mw=30.0, shed_mw=18.0, windows=(0, 10, 30, 60, 120), payback_duration_min=45
        )
        for prev, curr in zip(profiles, profiles[1:]):
            self.assertLessEqual(curr.peak_mw, prev.peak_mw + 1e-9)
            self.assertLessEqual(curr.overshoot_mw, prev.overshoot_mw + 1e-9)
            self.assertLessEqual(curr.max_ramp_mw_per_min, prev.max_ramp_mw_per_min + 1e-9)
            self.assertLessEqual(curr.max_ramp_mw_per_10min, prev.max_ramp_mw_per_10min + 1e-9)

        # W = 10 min should cut the 1-minute ramp rate by exactly 10x vs W = 0.
        self.assertAlmostEqual(profiles[1].max_ramp_mw_per_min * 10.0, profiles[0].max_ramp_mw_per_min, places=6)
        # W = 60 and W = 120 (> payback 45 min) must strictly reduce the secondary rebound peak.
        self.assertLess(profiles[3].peak_mw, profiles[0].peak_mw)
        self.assertLess(profiles[4].peak_mw, profiles[3].peak_mw)

    def test_analytical_rebound_matches_monte_carlo_uniform_offsets(self):
        # Cross-check the exact formula against 20,000 random uniform restart delays.
        baseline, shed, w, payback, amb_frac = 30.0, 18.0, 60, 45, 0.80
        prof = tech.simulate_rebound_profile(
            baseline, shed, stagger_window_min=w, event_minutes=120,
            recovery_minutes=120, payback_duration_min=payback, ambient_return_fraction=amb_frac,
        )
        rng = np.random.default_rng(123)
        offsets = rng.uniform(0.0, float(w), size=20000)
        unpaused = baseline - shed
        post_elapsed = np.arange(0, 121, dtype=float)[:, None]
        mc_amb = (post_elapsed >= offsets[None, :]).mean(axis=1)
        mc_pay = ((post_elapsed >= offsets[None, :]) & (post_elapsed < offsets[None, :] + payback)).mean(axis=1)
        mc_load = unpaused + (amb_frac * shed) * mc_amb + shed * mc_pay

        analytical_post = prof.load_mw[prof.minutes >= 120]
        max_err = float(np.max(np.abs(analytical_post - mc_load)))
        self.assertLess(max_err, 0.35)  # well under ~1% of peak load

    def test_tariff_cliff_stagger_reduces_ramp_and_caps_peak(self):
        p0 = tech.simulate_tariff_cliff_profile(scheduled_ev_mw=100.0, stagger_window_min=0, charge_duration_min=90)
        p10 = tech.simulate_tariff_cliff_profile(scheduled_ev_mw=100.0, stagger_window_min=10, charge_duration_min=90)
        p120 = tech.simulate_tariff_cliff_profile(scheduled_ev_mw=100.0, stagger_window_min=120, charge_duration_min=90)
        self.assertAlmostEqual(p0.max_ramp_mw_per_min, 100.0)
        self.assertAlmostEqual(p10.max_ramp_mw_per_min, 10.0)
        self.assertAlmostEqual(p10.peak_mw, 100.0)
        self.assertAlmostEqual(p120.peak_mw, 75.0)  # 90 / 120 of scheduled load active at once
        self.assertLess(p120.max_ramp_mw_per_min, p10.max_ramp_mw_per_min)

    def test_rebound_rejects_invalid_inputs(self):
        with self.assertRaises(ValueError):
            tech.simulate_rebound_profile(baseline_ev_mw=10.0, shed_mw=15.0)
        with self.assertRaises(ValueError):
            tech.simulate_rebound_profile(baseline_ev_mw=10.0, shed_mw=5.0, stagger_window_min=-1)
        with self.assertRaises(ValueError):
            tech.simulate_tariff_cliff_profile(scheduled_ev_mw=-5.0, stagger_window_min=10)


class TechnicalIntegrationTests(unittest.TestCase):
    def test_simulate_default_matches_none_and_preserves_v0_behaviour(self):
        ps = params.load_params(REPO_ROOT / "params.csv")
        r_default = simulate.run_scenario(ps, "B", "peak", portfolios=40, events=20, seed=11)
        r_none = simulate.run_scenario(ps, "B", "peak", portfolios=40, events=20, seed=11, technical="none")
        np.testing.assert_array_equal(r_default.delivered_mw, r_none.delivered_mw)
        self.assertEqual(r_default.summary, r_none.summary)
        self.assertIsNone(r_default.tech_result)
        self.assertIsNone(r_none.tech_result)

    def test_simulate_technical_regimes_with_real_params_csv(self):
        ps = params.load_params(REPO_ROOT / "params.csv")
        kw = dict(portfolios=100, events=30, seed=17)
        r_behav = simulate.run_scenario(ps, "B", "surplus_overnight", **kw)
        r_base = simulate.run_scenario(ps, "B", "surplus_overnight", technical="baseline", **kw)
        r_rules = simulate.run_scenario(ps, "B", "surplus_overnight", technical="design_rules", **kw)
        r_base_repeat = simulate.run_scenario(ps, "B", "surplus_overnight", technical="baseline", **kw)

        np.testing.assert_array_equal(r_base.delivered_mw, r_base_repeat.delivered_mw)
        self.assertIsNotNone(r_base.tech_result)
        self.assertIsNotNone(r_rules.tech_result)
        self.assertLess(r_base.summary["dependable_p90_mw"], r_behav.summary["dependable_p90_mw"])
        self.assertGreater(r_rules.summary["dependable_p90_mw"], r_base.summary["dependable_p90_mw"])
        self.assertEqual(set(r_base.summary), set(r_behav.summary))

    def test_make_all_figures_writes_technical_tables(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "figs"
            rc = make_all_figures.main([
                "--params", str(REPO_ROOT / "params.csv"),
                "--windows", str(REPO_ROOT / "src" / "data" / "processed" / "event_windows.csv"),
                "--out", str(out_dir),
            ])
            self.assertEqual(rc, 0)
            tables = out_dir / "tables"
            for name in (
                "portfolio_sweep.csv",
                "scenario_compare.csv",
                "inclusion.csv",
                "peak_value.csv",
                "surplus_value.csv",
                "co2_value.csv",
                "sensitivity.csv",
                "technical_ccf.csv",
                "technical_rebound_summary.csv",
                "technical_rebound_timeseries.csv",
            ):
                self.assertTrue((tables / name).exists(), name)
            with (tables / "technical_ccf.csv").open(newline="", encoding="utf-8") as fh:
                ccf_rows = list(csv.DictReader(fh))
            # 3 events x 3 regimes = 9 rows
            self.assertEqual(len(ccf_rows), 9)
            by_key = {(r["event"], r["regime"]): float(r["D_factor"]) for r in ccf_rows}
            for ev in simulate.EVENTS:
                self.assertAlmostEqual(by_key[(ev, "none")], 1.0, places=4)
                self.assertLess(by_key[(ev, "baseline")], 1.0)
                self.assertGreater(by_key[(ev, "design_rules")], by_key[(ev, "baseline")])
            with (tables / "technical_rebound_summary.csv").open(newline="", encoding="utf-8") as fh:
                reb_rows = list(csv.DictReader(fh))
            self.assertEqual(len(reb_rows), len(tech.DEFAULT_STAGGER_WINDOWS))

    def test_params_csv_supplies_all_technical_rows_without_changing_behavioural_evidence(self):
        ps = params.load_params(REPO_ROOT / "params.csv")
        for reg in ("baseline", "design_rules"):
            cfg = tech.config_from_params(ps=ps, regime=reg, case="central")
            self.assertEqual(cfg.defaults_used, (), f"unexpected fallback defaults for {reg}")

        # Behavioural evidence count must stay unchanged when --technical is 'none'.
        v, u, a, d = run_v0.evidence_summary(
            ps, ["A", "B", "B_manual", "C"],
            windows=str(REPO_ROOT / "src" / "data" / "processed" / "event_windows.csv"),
            technical="none",
        )
        self.assertEqual((len(v), len(u), len(a), len(d)), (8, 0, 11, 0))

        # Enabling a technical regime adds its 6 technical parameters as Assumption, 0 defaults.
        vt, ut, at, dt = run_v0.evidence_summary(
            ps, ["A", "B", "B_manual", "C"],
            windows=str(REPO_ROOT / "src" / "data" / "processed" / "event_windows.csv"),
            technical="design_rules",
        )
        self.assertEqual((len(vt), len(ut), len(at), len(dt)), (8, 0, 17, 0))

    def test_run_v0_cli_supports_technical_regimes(self):
        win_path = str(REPO_ROOT / "src" / "data" / "processed" / "event_windows.csv")
        p90_by_regime = {}
        with tempfile.TemporaryDirectory() as tmp:
            for reg in tech.REGIMES:
                out_dir = Path(tmp) / reg
                rc = run_v0.main([
                    "--params", str(REPO_ROOT / "params.csv"),
                    "--windows", win_path,
                    "--out", str(out_dir),
                    "--scenarios", "B",
                    "--Ns", "10000",
                    "--portfolios", "60",
                    "--events", "25",
                    "--no-plots",
                    "--technical", reg,
                ])
                self.assertEqual(rc, 0)
                with (out_dir / "results_v0.csv").open(newline="", encoding="utf-8") as fh:
                    rows = list(csv.DictReader(fh))
                peak_corr = [r for r in rows if r["event"] == "peak" and r["responses"] == "correlated"][0]
                p90_by_regime[reg] = float(peak_corr["dependable_p90_mw"])
        self.assertLess(p90_by_regime["baseline"], p90_by_regime["none"])
        self.assertGreater(p90_by_regime["design_rules"], p90_by_regime["baseline"])

    def test_make_all_figures_technical_flag_keeps_d_factor_anchored_to_none(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "figs_base"
            rc = make_all_figures.main([
                "--params", str(REPO_ROOT / "params.csv"),
                "--windows", str(REPO_ROOT / "src" / "data" / "processed" / "event_windows.csv"),
                "--out", str(out_dir),
                "--technical", "baseline",
            ])
            self.assertEqual(rc, 0)
            with (out_dir / "tables" / "technical_ccf.csv").open(newline="", encoding="utf-8") as fh:
                ccf_rows = list(csv.DictReader(fh))
            by_key = {(r["event"], r["regime"]): float(r["D_factor"]) for r in ccf_rows}
            for ev in simulate.EVENTS:
                self.assertAlmostEqual(by_key[(ev, "none")], 1.0, places=4)
                self.assertGreater(by_key[(ev, "design_rules")], by_key[(ev, "baseline")])


if __name__ == "__main__":
    unittest.main()
