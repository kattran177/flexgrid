"""
Offline unit and sanity tests for src/technical.py (T23, Step A).

Run from repo root:
    .venv/bin/python -m unittest discover -s src -p "test_*.py" -v
"""
import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

import params
import technical as tech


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


if __name__ == "__main__":
    unittest.main()
