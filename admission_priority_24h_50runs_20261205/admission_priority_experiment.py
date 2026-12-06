"""Compare eight Poisson OD flows under the existing admission control.

Each replicate has 60 minutes of warm-up and 240 minutes of measurement by
default. Arrivals continue after measurement until all measured drones depart.
Waits are measured from creation to actual first transit. Confidence intervals
use replicate means; flow comparisons use within-replicate paired differences.
Booking events include final-path search attempts, not speculative route probes.
"""

import argparse
import csv
import heapq
import json
import logging
import math
import random
import sys
from collections import Counter, defaultdict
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


FLOWS = (
    ("A", "n11", "n51", 1.0),
    ("B", "n21", "n51", 1.0),
    ("C", "n31", "n51", 1.0),
    ("D", "n41", "n51", 1.0),
    ("E", "n12", "n22", 6.6),
    ("F", "n22", "n32", 5.6),
    ("G", "n32", "n42", 4.6),
    ("H", "n42", "n52", 3.6),
)
COMPARISONS = (("B", "A"), ("C", "B"), ("D", "C"),
               ("A", "E"), ("B", "F"), ("C", "G"), ("D", "H"))


def run_trial(replicate, seed, warmup_minutes, measurement_minutes):
    model = experiment.model
    previous_clock = model.simulation_clock
    clock = experiment.ExperimentClock()
    model.simulation_clock = clock
    try:
        random.seed(seed)
        model.logger.setLevel(logging.WARNING)
        network = model.create_test_network()
        network.set_routing_policy("latency")
        warmup = warmup_minutes * 60
        end = warmup + measurement_minutes * 60
        generators = [random.Random(seed * len(FLOWS) + i) for i in range(len(FLOWS))]
        arrivals = [(rng.expovariate(flow[3] / 60), i)
                    for i, (rng, flow) in enumerate(zip(generators, FLOWS))]
        heapq.heapify(arrivals)
        metadata = {}
        committed_at = {}
        measured = []
        events = []

        def observer(packet_id, router_id, destination_region, slot, status):
            requester = metadata[packet_id]
            key = (packet_id, router_id, destination_region, slot)
            if status == "committed":
                committed_at[key] = clock.time()
            if not requester["measured"]:
                return
            owner_id = ""
            owner_flow = ""
            owner_created = ""
            owner_booking_time = ""
            if status == "occupied":
                router = network.all_nodes[router_id]
                region = network.regions[destination_region]
                owner_id = router.booking_tables[region][slot]
                owner = metadata[owner_id]
                owner_flow = owner["flow"]
                owner_created = owner["creation_seconds"]
                owner_booking_time = committed_at[(owner_id, router_id, destination_region, slot)]
            events.append({
                "replicate": replicate, "seed": seed, "packet_id": packet_id,
                "flow": requester["flow"], "creation_seconds": requester["creation_seconds"],
                "event_seconds": clock.time(), "router_id": router_id,
                "destination_region": destination_region, "slot_seconds": slot,
                "status": status, "owner_packet_id": owner_id, "owner_flow": owner_flow,
                "owner_creation_seconds": owner_created, "owner_booking_seconds": owner_booking_time,
            })

        network.booking_observer = observer
        tick = 0
        while True:
            clock.current_time = tick * experiment.STEP
            if clock.current_time > end + experiment.MAX_DRAIN_SECONDS:
                raise RuntimeError("Measured drones did not all depart within the 24-hour drain limit")
            while arrivals[0][0] <= clock.current_time:
                scheduled, index = heapq.heappop(arrivals)
                flow, source, destination, rate = FLOWS[index]
                heapq.heappush(arrivals, (scheduled + generators[index].expovariate(rate / 60), index))
                node = network.all_nodes[source]
                packet_id = f"P{source}_{int(clock.time())}_{node.packet_counter + 1}"
                is_measured = warmup <= clock.time() < end
                metadata[packet_id] = {"flow": flow, "creation_seconds": clock.time(),
                                       "measured": is_measured}
                node.generate_packet(network.all_nodes[destination], network)
                packet = node.queue[-1]
                if packet.packet_id != packet_id:
                    raise RuntimeError("Generated packet ID does not match registered metadata")
                if is_measured:
                    measured.append((flow, packet))
            network.update_network()
            if clock.time() >= end and tick % round(1 / experiment.STEP) == 0:
                pending = [(flow, packet) for flow, packet in measured
                           if experiment.first_departure(packet) is None]
                if not pending:
                    break
                for flow, packet in pending:
                    if packet not in network.all_nodes[packet.source.node_id].queue:
                        raise RuntimeError(f"Measured drone {packet.packet_id} left its queue without departing")
            tick += 1

        samples = []
        for flow, packet in measured:
            departure = experiment.first_departure(packet)
            if departure is None or departure < packet.creation_time:
                raise RuntimeError(f"Invalid departure time for {packet.packet_id}")
            samples.append({
                "replicate": replicate, "seed": seed, "flow": flow, "packet_id": packet.packet_id,
                "creation_seconds": packet.creation_time, "departure_seconds": departure,
                "delay_seconds": departure - packet.creation_time,
                "booking_attempts": packet.booking_attempts,
            })
        return samples, events
    finally:
        model.simulation_clock = previous_clock


def plot_average_wait(summary, output_dir):
    fig, ax = plt.subplots(figsize=(9, 6))
    y = [row["mean_delay_seconds"] for row in summary]
    positions = [0, 1, 2, 3, 5, 6, 7, 8]
    ax.bar(positions, y,
           yerr=[[v - row["ci95_low_seconds"] for v, row in zip(y, summary)],
                 [row["ci95_high_seconds"] - v for v, row in zip(y, summary)]],
           capsize=4)
    ax.set_xticks(positions, [row["flow"] for row in summary])
    ax.text(1.5, -0.11, "To region 5", transform=ax.get_xaxis_transform(),
            ha="center", va="top", fontsize=16)
    ax.text(6.5, -0.11, "Single link", transform=ax.get_xaxis_transform(),
            ha="center", va="top", fontsize=16)
    ax.set_xlabel("Flow", fontsize=16, labelpad=40)
    ax.set_ylabel("Average delay (seconds)", fontsize=16)
    ax.tick_params(axis="both", labelsize=16)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "flow_average_wait.png", dpi=300)
    plt.close(fig)


def plot_results(summary, windows, output_dir):
    plot_average_wait(summary, output_dir)
    fig, ax = plt.subplots(figsize=(10, 6))
    for flow, *_ in FLOWS:
        rows = [row for row in windows if row["flow"] == flow]
        ax.plot([row["window_start_minutes"] for row in rows],
                [row["mean_delay_seconds"] for row in rows], marker="o", label=flow)
    ax.set_xlabel("Measurement window start (simulation minutes)")
    ax.set_ylabel("Average departure wait (seconds)")
    ax.set_title("Departure wait over measurement windows")
    ax.legend(ncol=2)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "wait_over_time.png", dpi=300)
    plt.close(fig)


def run_experiments(output_dir, warmup=60, measurement=240, window=30,
                    replicates=10, seed=42, workers=2):
    if (not all(math.isfinite(x) for x in (warmup, measurement, window))
            or warmup < 0 or measurement <= 0 or window <= 0
            or replicates < 2 or workers < 1):
        raise ValueError("Invalid warm-up, measurement, window, replicate, or worker count")
    output_dir.mkdir(parents=True, exist_ok=False)
    with (output_dir / "config.json").open("x", encoding="utf-8") as file:
        json.dump({"warmup_minutes": warmup, "measurement_minutes": measurement,
                   "window_minutes": window, "replicates": replicates, "seed": seed,
                   "workers": workers, "flows": FLOWS, "step_seconds": experiment.STEP},
                  file, indent=2)
    groups = defaultdict(list)
    window_groups = defaultdict(list)
    conflicts = Counter()
    sample_fields = ["replicate", "seed", "flow", "packet_id", "creation_seconds",
                     "departure_seconds", "delay_seconds", "booking_attempts"]
    event_fields = ["replicate", "seed", "packet_id", "flow", "creation_seconds",
                    "event_seconds", "router_id", "destination_region", "slot_seconds",
                    "status", "owner_packet_id", "owner_flow", "owner_creation_seconds",
                    "owner_booking_seconds"]
    with (output_dir / "drone_delays.csv").open("x", encoding="utf-8", newline="") as sample_file, \
            (output_dir / "booking_events.csv").open("x", encoding="utf-8", newline="") as event_file, \
            ProcessPoolExecutor(max_workers=workers) as pool:
        sample_writer = csv.DictWriter(sample_file, fieldnames=sample_fields)
        event_writer = csv.DictWriter(event_file, fieldnames=event_fields)
        sample_writer.writeheader()
        event_writer.writeheader()
        futures = {pool.submit(run_trial, rep, seed + rep - 1, warmup, measurement): rep
                   for rep in range(1, replicates + 1)}
        for future in as_completed(futures):
            rep = futures.pop(future)
            run_samples, run_events = future.result()
            sample_writer.writerows(run_samples)
            event_writer.writerows(run_events)
            sample_file.flush()
            event_file.flush()
            for sample in run_samples:
                flow = sample["flow"]
                groups[(flow, rep)].append(sample["delay_seconds"])
                index = int((sample["creation_seconds"] / 60 - warmup) // window)
                window_groups[(flow, rep, index)].append(sample["delay_seconds"])
            conflicts.update((event["flow"], event["router_id"], event["destination_region"],
                              event["owner_flow"]) for event in run_events
                             if event["status"] == "occupied")
            print(f"Completed replicate {rep}/{replicates}: "
                  f"{len(run_samples)} measured drones", flush=True)
            del run_samples, run_events, future

    trials = []
    for rep in range(1, replicates + 1):
        for flow, *_ in FLOWS:
            values = groups[(flow, rep)]
            if not values:
                raise RuntimeError(f"No measured drones for flow {flow} in replicate {rep}")
            trials.append({"replicate": rep, "seed": seed + rep - 1, "flow": flow,
                           "drones": len(values), "mean_delay_seconds": mean(values)})
    run_means = {(row["flow"], row["replicate"]): row["mean_delay_seconds"] for row in trials}
    summary = []
    for flow, source, destination, rate in FLOWS:
        avg, low, high = mean_ci([run_means[(flow, rep)] for rep in range(1, replicates + 1)])
        summary.append({"flow": flow, "source": source, "destination": destination,
                        "rate_per_minute": rate, "replicates": replicates,
                        "drones": sum(len(groups[(flow, rep)]) for rep in range(1, replicates + 1)),
                        "mean_delay_seconds": avg, "ci95_low_seconds": low, "ci95_high_seconds": high})
    differences = []
    for first, second in COMPARISONS:
        avg, low, high = mean_ci([run_means[(first, rep)] - run_means[(second, rep)]
                                  for rep in range(1, replicates + 1)])
        differences.append({"flow_a": first, "flow_b": second, "replicates": replicates,
                            "mean_difference_seconds": avg, "ci95_low_seconds": low,
                            "ci95_high_seconds": high})
    windows = []
    for flow, *_ in FLOWS:
        for index in range(math.ceil(measurement / window)):
            values = [mean(window_groups[(flow, rep, index)]) for rep in range(1, replicates + 1)
                      if window_groups[(flow, rep, index)]]
            if len(values) != replicates:
                raise RuntimeError(f"Empty window {index} for flow {flow} in at least one replicate")
            avg, low, high = mean_ci(values)
            windows.append({"flow": flow, "window_start_minutes": warmup + index * window,
                            "window_end_minutes": min(warmup + (index + 1) * window, warmup + measurement),
                            "replicates": len(values), "mean_delay_seconds": avg,
                            "ci95_low_seconds": low, "ci95_high_seconds": high})
    conflict_rows = [{"flow": flow, "router_id": router, "destination_region": dest,
                      "owner_flow": owner, "occupied_attempts": count}
                     for (flow, router, dest, owner), count in sorted(conflicts.items())]
    write_rows(output_dir / "trial_results.csv", trials)
    write_rows(output_dir / "summary.csv", summary)
    write_rows(output_dir / "paired_differences.csv", differences)
    write_rows(output_dir / "window_results.csv", windows)
    if conflict_rows:
        write_rows(output_dir / "conflict_summary.csv", conflict_rows)
    plot_results(summary, windows, output_dir)
    return output_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--warmup-minutes", type=float, default=60)
    parser.add_argument("--measurement-minutes", type=float, default=240)
    parser.add_argument("--window-minutes", type=float, default=30)
    parser.add_argument("--replicates", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output_dir = args.output_dir or Path(f"admission_priority_{datetime.now():%Y%m%d_%H%M%S_%f}")
    result = run_experiments(output_dir, args.warmup_minutes, args.measurement_minutes,
                             args.window_minutes, args.replicates, args.seed, args.workers)
    print(f"Results saved in {result.resolve()}")


if __name__ == "__main__":
    main()
