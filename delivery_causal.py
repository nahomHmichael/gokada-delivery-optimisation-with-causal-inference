"""Feature engineering and an assumption-explicit causal demo for delivery requests."""

import argparse
import csv
import itertools
import json
import math
import random
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path

EDGE_ORDER = ("weekend", "peak", "long_trip", "nearby", "fulfilled")
ADJUSTMENT = ("weekend", "peak", "long_trip")
ALLOWED_PARENTS = {
    "weekend": (),
    "peak": (),  # Both are calendar features, not causes of one another.
    "long_trip": ("weekend", "peak"),
    "nearby": ADJUSTMENT,
    "fulfilled": (*ADJUSTMENT, "nearby"),
}


def haversine_km(lat1, lon1, lat2, lon2):
    if not all(math.isfinite(x) for x in (lat1, lon1, lat2, lon2)):
        raise ValueError("Coordinates must be finite")
    if max(abs(lat1), abs(lat2)) > 90 or max(abs(lon1), abs(lon2)) > 180:
        raise ValueError("Coordinates are out of range")
    a, b = map(math.radians, (lat1, lat2))
    dlon = math.radians(lon2 - lon1)
    h = math.sin((b - a) / 2) ** 2 + math.cos(a) * math.cos(b) * math.sin(dlon / 2) ** 2
    return 6371.0088 * 2 * math.asin(math.sqrt(min(1.0, max(0.0, h))))


def make_features(orders, drivers):
    """Join order IDs to driver opportunities and derive features without retaining coordinates."""
    trips = {}
    for order in orders:
        trip = order["trip_id"]
        if not trip or trip in trips:
            raise ValueError("Orders require unique nonempty trip IDs")
        trips[trip] = order
    rows = []
    for driver in drivers:
        order = trips.get(driver["order_id"])
        if order is None:
            continue
        start = datetime.fromisoformat(order["trip_start_time"])
        end = (
            datetime.fromisoformat(order["trip_end_time"])
            if order["trip_end_time"]
            else None
        )
        duration = (end - start).total_seconds() / 60 if end else None
        if duration is not None and duration < 0:
            raise ValueError("Trip end precedes trip start")
        origin = float(order["trip_origin_lat"]), float(order["trip_origin_long"])
        destination = float(order["trip_destn_lat"]), float(order["trip_destn_long"])
        trip_km = haversine_km(*origin, *destination)
        driver_km = haversine_km(*origin, float(driver["lat"]), float(driver["lng"]))
        rows.append(
            {
                "weekend": int(start.weekday() >= 5),
                "peak": int(start.hour in {7, 8, 9, 16, 17, 18}),
                "long_trip": int(trip_km >= 3),
                "nearby": int(driver_km <= 1),
                "fulfilled": int(
                    driver["driver_action"].strip().lower() == "accepted"
                    and duration is not None
                    and duration >= 10
                ),
                "trip_km": trip_km,
                "driver_km": driver_km,
                "duration_minutes": duration,
                "speed_kmh": trip_km * 60 / duration if duration else None,
            }
        )
    if not rows:
        raise ValueError("There are no matched driver opportunities")
    return rows


def fit_graph(rows):
    """Score parent sets with binary BIC under a predeclared acyclic ordering."""
    if not rows:
        raise ValueError("Graph fitting requires observations")
    edges = []
    for child in EDGE_ORDER:
        allowed = ALLOWED_PARENTS[child]
        best_score = -math.inf
        best_parents = ()
        for size in range(len(allowed) + 1):
            for parents in itertools.combinations(allowed, size):
                groups = defaultdict(Counter)
                for row in rows:
                    groups[tuple(row[p] for p in parents)][row[child]] += 1
                log_likelihood = sum(
                    count * math.log(count / counts.total())
                    for counts in groups.values()
                    for count in counts.values()
                )
                # Each binary parent configuration adds one Bernoulli parameter.
                bic = 2 * log_likelihood - (2**size) * math.log(len(rows))
                if bic > best_score:
                    best_score, best_parents = bic, parents
        edges.extend((parent, child) for parent in best_parents)
    return edges


def adjusted_risks(rows):
    """Standardize risk over the empirical distribution of the prespecified covariates."""
    if not rows:
        raise ValueError("Standardization requires observations")
    strata = defaultdict(lambda: [Counter(), Counter()])
    for row in rows:
        key = tuple(row[node] for node in ADJUSTMENT)
        strata[key][row["nearby"]][row["fulfilled"]] += 1
    risks = [0.0, 0.0]
    min_cell_count = len(rows)
    for key, arms in strata.items():
        counts = [arm.total() for arm in arms]
        if not all(counts):
            raise ValueError(f"No treatment overlap in adjustment stratum {key}")
        min_cell_count = min(min_cell_count, *counts)
        weight = sum(counts) / len(rows)
        for exposure in (0, 1):
            risks[exposure] += weight * arms[exposure][1] / counts[exposure]
    return {
        "risk_all_far": risks[0],
        "risk_all_nearby": risks[1],
        "risk_difference": risks[1] - risks[0],
        "adjustment": list(ADJUSTMENT),
        "strata": len(strata),
        "smallest_exposure_stratum": min_cell_count,
    }


def edge_stability(rows, reference, seed, repeats=12):
    """Refit on repeated subsets and compare edge sets against the full fit."""
    reference = set(reference)
    rng = random.Random(seed)
    results = []
    for fraction in (0.5, 0.7, 0.9):
        count = max(1, int(len(rows) * fraction))
        similarities = []
        inclusion = Counter()
        for _ in range(repeats):
            edges = set(fit_graph(rng.sample(rows, count)))
            union = reference | edges
            similarities.append(len(reference & edges) / len(union) if union else 1.0)
            inclusion.update(edges)
        results.append(
            {
                "fraction": fraction,
                "rows": count,
                "repeats": repeats,
                "mean_jaccard": sum(similarities) / repeats,
                "edge_selection_rate": {
                    f"{source}->{target}": times / repeats
                    for (source, target), times in sorted(inclusion.items())
                },
            }
        )
    return results


def synthetic_inputs(count, seed):
    """Generate deliveries from a known assignment and outcome mechanism."""
    rng = random.Random(seed)
    orders, drivers = [], []
    for i in range(count):
        days = rng.randrange(28)
        start = datetime(2024, 1, 1, rng.choice((8, 12, 17, 21))) + timedelta(days=days)
        weekend = int(start.weekday() >= 5)
        peak = int(start.hour in {8, 17})
        long = int(rng.random() < 0.30 + 0.25 * peak)
        nearby = int(rng.random() < 0.70 - 0.25 * peak - 0.15 * long + 0.10 * weekend)
        success = (
            rng.random()
            < 0.50 + 0.22 * nearby - 0.13 * peak - 0.10 * long + 0.04 * weekend
        )
        orders.append(
            {
                "trip_id": f"synthetic-{i:05}",
                "trip_start_time": start.isoformat(),
                "trip_end_time": (start + timedelta(minutes=14 + 10 * long)).isoformat()
                if success
                else "",
                "trip_origin_lat": 0,
                "trip_origin_long": 0,
                "trip_destn_lat": 0,
                "trip_destn_long": 0.035 if long else 0.015,
            }
        )
        drivers.append(
            {
                "order_id": orders[-1]["trip_id"],
                "lat": 0,
                "lng": 0.006 if nearby else 0.018,
                "driver_action": "accepted" if success else "rejected",
            }
        )
    return orders, drivers


def analyze(rows, seed, synthetic=False):
    edges = fit_graph(rows)
    report = {
        "data_kind": "synthetic" if synthetic else "user_provided",
        "rows": len(rows),
        "seed": seed,
        "allowed_parents": {
            node: list(parents) for node, parents in ALLOWED_PARENTS.items()
        },
        "learned_edges": [list(edge) for edge in edges],
        "edge_stability": edge_stability(rows, edges, seed),
        "intervention": adjusted_risks(rows),
    }
    if synthetic:
        report["generator_treatment_effect"] = 0.22
    return report


def run_demo(count, seed):
    return analyze(make_features(*synthetic_inputs(count, seed)), seed, synthetic=True)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=19)
    parser.add_argument(
        "--rows", type=int, default=1500, help="Synthetic opportunity count"
    )
    parser.add_argument("--orders", type=Path)
    parser.add_argument("--drivers", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    if bool(args.orders) != bool(args.drivers):
        parser.error("Provide both --orders and --drivers")
    if not args.orders and args.rows < 1:
        parser.error("--rows must be positive")
    synthetic = args.orders is None
    try:
        inputs = (
            synthetic_inputs(args.rows, args.seed)
            if synthetic
            else (read_csv(args.orders), read_csv(args.drivers))
        )
        rows = make_features(*inputs)
        report = analyze(rows, args.seed, synthetic)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(2, f"Analysis failed: {exc}\n")
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "features.csv", rows)
    if synthetic:
        write_csv(args.output / "synthetic_orders.csv", inputs[0])
        write_csv(args.output / "synthetic_drivers.csv", inputs[1])
    (args.output / "report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    dot = ["digraph delivery {", *(f"  {node};" for node in EDGE_ORDER)]
    dot.extend(f"  {source} -> {target};" for source, target in report["learned_edges"])
    (args.output / "graph.dot").write_text("\n".join([*dot, "}", ""]), encoding="utf-8")
    print(
        f"Wrote {report['data_kind']} analysis for {len(rows)} opportunities to {args.output}"
    )


if __name__ == "__main__":
    main()
