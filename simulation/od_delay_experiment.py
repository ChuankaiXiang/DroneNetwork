"""Run the fixed-node OD demand and endpoint-delay experiment.

The simulation uses the original network and booking logic with a deterministic
0.1-second simulation clock. Results are written to a new output directory.
"""

import argparse
import csv
import heapq
import logging
import math
import random
from datetime import datetime
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import New_drone_network_BP2_yitiaoxian_bookingaware_shizhongjiashu_dangewurenji as model


BACKGROUND_FLOWS = (
    ("n12", "n22"),
    ("n22", "n32"),
    ("n32", "n42"),
    ("n42", "n52"),
)
RATES = (2, 4, 8)
TEST_INTERVAL = 300.0
STEP = 0.1
MAX_DRAIN_SECONDS = 24 * 60 * 60


class ExperimentClock:
    def __init__(self):
        self.current_time = 0.0

    def time(self):
        return self.current_time


def first_departure(packet):
    """Return the actual first departure, not the scheduled departure_time."""
    for timestamp, location_type, _ in packet.location_history:
        if location_type == "transit":
            return timestamp
    return None


def run_trial(rate, active_links, duration_minutes, seed, booking_events=None,
              background_events=None, region_count=5, network_setup=None):
    if (region_count not in (5, 10, 11) or rate <= 0
            or active_links not in range(region_count) or duration_minutes <= 0):
        raise ValueError("Invalid experiment parameters")

    background_flows = tuple((f"n{i}2", f"n{i + 1}2")
                             for i in range(1, region_count))
    previous_clock = model.simulation_clock
    clock = ExperimentClock()
    model.simulation_clock = clock
    try:
        random.seed(seed)
        network = model.create_test_network(region_count)
        network.set_routing_policy("latency")
        if booking_events is not None:
            def observe_booking(packet_id, router_id, destination_region, slot, status):
                if packet_id.startswith("Pn11_"):
                    booking_events.append({
                        "packet_id": packet_id,
                        "router_id": router_id,
                        "destination_region": destination_region,
                        "slot_seconds": slot,
                        "status": status,
                    })
            network.booking_observer = observe_booking
        if network_setup is not None:
            network_setup(network)
        nodes = network.all_nodes
        generation_end = duration_minutes * 60
        # Independent streams keep each background flow reproducible.
        generators = [random.Random(seed * 10 + i) for i in range(active_links)]
        events = [(0.0, -1)]
        for i, generator in enumerate(generators):
            heapq.heappush(events, (generator.expovariate(rate / 60), i))

        test_packets = []
        background_counts = [0] * len(background_flows)
        tick = 0
        while clock.current_time <= generation_end + MAX_DRAIN_SECONDS:
            clock.current_time = tick * STEP
            while events and events[0][0] <= clock.current_time:
                scheduled, flow = heapq.heappop(events)
                if scheduled >= generation_end:
                    continue
                if flow == -1:
                    source, destination = "n11", f"n{region_count}1"
                    next_time = scheduled + TEST_INTERVAL
                else:
                    source, destination = background_flows[flow]
                    next_time = scheduled + generators[flow].expovariate(rate / 60)
                    if background_events is not None:
                        background_events.append((flow, scheduled))
                heapq.heappush(events, (next_time, flow))
                node = nodes[source]
                node.generate_packet(nodes[destination], network)
                packet = node.queue[-1]
                if flow == -1:
                    test_packets.append(packet)
                else:
                    background_counts[flow] += 1

            network.update_network()
            if clock.current_time >= generation_end:
                if all(first_departure(packet) is not None for packet in test_packets):
                    break
                for packet in test_packets:
                    if first_departure(packet) is None and packet not in nodes["n11"].queue:
                        raise RuntimeError(f"Test drone {packet.packet_id} left its queue without departing")
            tick += 1
        else:
            raise RuntimeError("Test drones did not all depart within the 24-hour drain limit")

        expected = math.ceil(generation_end / TEST_INTERVAL)
        if len(test_packets) != expected:
            raise RuntimeError(f"Expected {expected} test drones, got {len(test_packets)}")
        samples = []
        for packet in test_packets:
            departure = first_departure(packet)
            if departure is None or departure < packet.creation_time:
                raise RuntimeError(f"Invalid departure time for {packet.packet_id}")
            samples.append({
                "packet_id": packet.packet_id,
                "creation_seconds": packet.creation_time,
                "departure_seconds": departure,
                "delay_seconds": departure - packet.creation_time,
                "booking_attempts": packet.booking_attempts,
            })
        return samples, background_counts
    finally:
        model.simulation_clock = previous_clock


def write_csv(path, rows):
    with path.open("x", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_experiments(output_dir, duration_minutes=60, replicates=10, seed=42):
    if duration_minutes <= 0 or replicates <= 0:
        raise ValueError("Duration and replicates must be positive")
    output_dir.mkdir(parents=True, exist_ok=False)
    model.logger.setLevel(logging.WARNING)
    samples = []
    trials = []
    summary = []
    for rate in RATES:
        for active_links in range(5):
            delays = []
            for replicate in range(1, replicates + 1):
                trial_seed = seed + rate * 10000 + active_links * 100 + replicate
                trial_samples, counts = run_trial(rate, active_links, duration_minutes, trial_seed)
                metadata = {
                    "background_rate_per_minute": rate,
                    "active_links": active_links,
                    "replicate": replicate,
                    "seed": trial_seed,
                }
                for sample in trial_samples:
                    samples.append({**metadata, **sample})
                    delays.append(sample["delay_seconds"])
                trials.append({
                    **metadata,
                    "test_drones": len(trial_samples),
                    "mean_delay_seconds": mean(sample["delay_seconds"] for sample in trial_samples),
                    **{f"background_flow_{i + 1}_count": count for i, count in enumerate(counts)},
                })
                print(f"rate={rate}, links={active_links}, replicate={replicate}/{replicates}: "
                      f"{trials[-1]['mean_delay_seconds']:.2f} s", flush=True)
            summary.append({
                "background_rate_per_minute": rate,
                "active_links": active_links,
                "replicates": replicates,
                "test_drones": len(delays),
                "mean_delay_seconds": mean(delays),
            })

    write_csv(output_dir / "test_drone_delays.csv", samples)
    write_csv(output_dir / "trial_results.csv", trials)
    write_csv(output_dir / "summary.csv", summary)
    for rate in RATES:
        rate_rows = [row for row in summary if row["background_rate_per_minute"] == rate]
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.plot([row["active_links"] for row in rate_rows],
                [row["mean_delay_seconds"] for row in rate_rows], marker="o")
        ax.set_xticks(range(5))
        ax.set_xlabel("Number of links with background traffic")
        ax.set_ylabel("Average delay of test drones at n11 (seconds)")
        ax.set_title(f"Background rate: {rate} drones/min per active link")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(output_dir / f"average_delay_rate_{rate}.png", dpi=300)
        plt.close(fig)
    return output_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration-minutes", type=float, default=60)
    parser.add_argument("--replicates", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output_dir = args.output_dir or Path(f"od_delay_results_{datetime.now():%Y%m%d_%H%M%S_%f}")
    result = run_experiments(output_dir, args.duration_minutes, args.replicates, args.seed)
    print(f"Results saved in {result.resolve()}")


if __name__ == "__main__":
    main()
