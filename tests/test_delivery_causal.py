import random
import unittest

from delivery_causal import (
    EDGE_ORDER,
    adjusted_risks,
    fit_graph,
    haversine_km,
    make_features,
    run_demo,
)


class FeaturesTest(unittest.TestCase):
    def test_trip_and_driver_features(self):
        orders = [
            {
                "trip_id": "trip-1",
                "trip_start_time": "2024-01-06T09:00:00",
                "trip_end_time": "2024-01-06T09:10:00",
                "trip_origin_lat": "0",
                "trip_origin_long": "0",
                "trip_destn_lat": "0",
                "trip_destn_long": "0.04",
            }
        ]
        drivers = [
            {
                "order_id": "missing",
                "lat": "0",
                "lng": "0",
                "driver_action": "accepted",
            },
            {
                "order_id": "trip-1",
                "lat": "0",
                "lng": "0.005",
                "driver_action": "accepted",
            },
        ]
        rows = make_features(orders, drivers)
        self.assertEqual(len(rows), 1)
        self.assertAlmostEqual(haversine_km(0, 0, 0, 1), 111.195, places=3)
        self.assertEqual(rows[0]["duration_minutes"], 10)
        for field in ("weekend", "peak", "long_trip", "nearby", "fulfilled"):
            self.assertEqual(rows[0][field], 1, field)


class ModelTest(unittest.TestCase):
    def test_constraints_and_strong_relationship(self):
        rng = random.Random(3)
        rows = []
        for _ in range(1024):
            row = {node: rng.randrange(2) for node in EDGE_ORDER}
            row["fulfilled"] = row["nearby"]
            rows.append(row)
        edges = fit_graph(rows)
        self.assertIn(("nearby", "fulfilled"), edges)
        self.assertTrue(
            all(EDGE_ORDER.index(a) < EDGE_ORDER.index(b) for a, b in edges)
        )

    def test_adjusts_for_observed_confounder(self):
        rows = []
        for stratum, counts in [(0, (20, 80)), (1, (80, 20))]:
            for exposure, count in enumerate(counts):
                rows.extend(
                    {
                        "weekend": stratum,
                        "peak": 0,
                        "long_trip": 0,
                        "nearby": exposure,
                        "fulfilled": stratum,
                    }
                    for _ in range(count)
                )
        self.assertEqual(adjusted_risks(rows)["risk_difference"], 0)

    def test_no_overlap_fails(self):
        with self.assertRaisesRegex(ValueError, "overlap"):
            adjusted_risks(
                [{"weekend": 0, "peak": 0, "long_trip": 0, "nearby": 0, "fulfilled": 0}]
            )

    def test_demo_is_reproducible_and_labeled(self):
        first = run_demo(800, 19)
        self.assertEqual(first, run_demo(800, 19))
        self.assertEqual(first["data_kind"], "synthetic")
        self.assertEqual(first["rows"], 800)
        self.assertEqual(len(first["edge_stability"]), 3)
        self.assertGreater(first["intervention"]["risk_difference"], 0.05)


if __name__ == "__main__":
    unittest.main()
