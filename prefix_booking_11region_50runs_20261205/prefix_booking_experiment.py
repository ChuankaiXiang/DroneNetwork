"""Compare reservation delays for nested path prefixes on the same table snapshot.

All ten background flows operate together. Prefix searches are rolled back
before the original full-path reservation is committed. Confidence intervals
are calculated across independent replicate means.
"""

import argparse
import json
import logging
import math
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Both experiment scripts share the support modules in simulation/.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "simulation"))

import od_delay_experiment as experiment
from paired_od_experiment import mean_ci, write_rows


RATE = 8
LINKS = 10


def prefix_delays(source, target_slot, packet_id, route):
    edges = [node for node in route if isinstance(node, experiment.model.EdgeRouter)]
    if len(edges) != LINKS + 1 or edges[0] is not source.region.edge_router:
        raise RuntimeError(f"Unexpected test route for {packet_id}")
    first_edge = edges[0]
    delays = [0.0]
    for k in range(1, LINKS + 1):
        bookings = first_edge.book_multi_hop_slot(edges[k].region, target_slot,
                                                  packet_id, edges[:k + 1])
        if bookings is None:
            raise RuntimeError(f"No feasible prefix of length {k} for {packet_id}")
        try:
            delays.append(bookings[0]["slot"] - target_slot)
        finally:
            first_edge._rollback_bookings(bookings, packet_id)
        if delays[-1] < delays[-2] - 1e-8:
            raise RuntimeError(f"Non-monotone prefix delay for {packet_id} at {k}")
    return delays


def run_one(replicate, seed, duration):
    experiment.model.logger.setLevel(logging.WARNING)
    prefixes = {}

    def setup(network):
        original = network.try_book_with_rerouting

        def reserve(source, destination, target_slot, packet_id, route):
            if source.node_id != "n11":
                return original(source, destination, target_slot, packet_id, route)
            if packet_id in prefixes:
                raise RuntimeError(f"Unexpected repeated test reservation: {packet_id}")
            delays = prefix_delays(source, target_slot, packet_id, route)
            bookings, selected_route = original(source, destination, target_slot, packet_id, route)
            if not bookings or not math.isclose(bookings[0]["slot"] - target_slot,
                                                delays[-1], abs_tol=1e-8):
                raise RuntimeError(f"Full-path reservation differs from prefix 10 for {packet_id}")
            prefixes[packet_id] = delays
            return bookings, selected_route

        network.try_book_with_rerouting = reserve

    samples, counts = experiment.run_trial(RATE, LINKS, duration, seed,
                                           region_count=LINKS + 1, network_setup=setup)
    rows = []
    for sample in samples:
        delays = prefixes.pop(sample["packet_id"])
        if not math.isclose(delays[-1], sample["delay_seconds"], abs_tol=1e-8):
            raise RuntimeError(f"Actual departure wait differs from prefix 10 for {sample['packet_id']}")
        for k, delay in enumerate(delays):
            rows.append({"replicate": replicate, "seed": seed, "packet_id": sample["packet_id"],
                         "creation_seconds": sample["creation_seconds"], "k": k,
                         "delay_seconds": delay,
                         "increased": int(k > 0 and delay > delays[k - 1] + 1e-8)})
    if prefixes:
        raise RuntimeError("Unexpected unmatched test reservations")
    return rows, counts


def run_experiments(output_dir, duration=60, replicates=50, seed=42, workers=2):
    if not math.isfinite(duration) or duration <= 0 or replicates < 2 or workers < 1:
        raise ValueError("Duration must be positive, replicates >= 2, and workers >= 1")
    output_dir.mkdir(parents=True, exist_ok=False)
    with (output_dir / "config.json").open("x", encoding="utf-8") as file:
        json.dump({"duration_minutes": duration, "replicates": replicates, "seed": seed,
                   "workers": workers, "background_rate_per_minute_per_link": RATE,
                   "background_links": LINKS, "test_route": "n11 to n111",
                   "test_interval_seconds": experiment.TEST_INTERVAL,
                   "step_seconds": experiment.STEP}, file, indent=2)
    samples = []
    trial_rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(run_one, rep, seed + rep - 1, duration): rep
                   for rep in range(1, replicates + 1)}
        for future in as_completed(futures):
            rep = futures[future]
            rows, counts = future.result()
            samples.extend(rows)
            for k in range(LINKS + 1):
                values = [row for row in rows if row["k"] == k]
                trial_rows.append({"replicate": rep, "seed": seed + rep - 1, "k": k,
                                   "test_drones": len(values),
                                   "mean_delay_seconds": mean(row["delay_seconds"] for row in values),
                                   "increased_drones": sum(row["increased"] for row in values),
                                   **{f"background_flow_{i + 1}_count": count
                                      for i, count in enumerate(counts)}})
            print(f"Completed replicate {rep}/{replicates}", flush=True)
    trial_rows.sort(key=lambda row: (row["replicate"], row["k"]))
    samples.sort(key=lambda row: (row["replicate"], row["creation_seconds"], row["k"]))
    summary = []
    for k in range(LINKS + 1):
        rows = [row for row in trial_rows if row["k"] == k]
        avg, low, high = mean_ci([row["mean_delay_seconds"] for row in rows])
        total = sum(row["test_drones"] for row in rows)
        increased = sum(row["increased_drones"] for row in rows)
        summary.append({"k": k, "replicates": replicates, "test_drones": total,
                        "mean_delay_seconds": avg, "ci95_low_seconds": low,
                        "ci95_high_seconds": high,
                        "increased_drones": increased,
                        "increased_percent": 100 * increased / total if k else ""})
    write_rows(output_dir / "drone_prefix_delays.csv", samples)
    write_rows(output_dir / "trial_results.csv", trial_rows)
    write_rows(output_dir / "summary.csv", summary)

    fig, ax = plt.subplots(figsize=(8, 6))
    y = [row["mean_delay_seconds"] for row in summary]
    ax.errorbar(range(LINKS + 1), y,
                yerr=[[v - row["ci95_low_seconds"] for v, row in zip(y, summary)],
                      [row["ci95_high_seconds"] - v for v, row in zip(y, summary)]],
                marker="o", capsize=4)
    ax.set_xticks(range(LINKS + 1))
    ax.set_xlabel("Number of links considered (k)", fontsize=16)
    ax.set_ylabel("Average delay (seconds)", fontsize=16)
    ax.tick_params(axis="both", labelsize=16)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "average_prefix_delay.png", dpi=300)
    plt.close(fig)
    return output_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration-minutes", type=float, default=60)
    parser.add_argument("--replicates", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output_dir = args.output_dir or Path(f"prefix_booking_{datetime.now():%Y%m%d_%H%M%S_%f}")
    result = run_experiments(output_dir, args.duration_minutes, args.replicates,
                             args.seed, args.workers)
    print(f"Results saved in {result.resolve()}")


if __name__ == "__main__":
    main()
