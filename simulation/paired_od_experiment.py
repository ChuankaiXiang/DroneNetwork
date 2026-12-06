"""OD experiment with run-level confidence intervals and booking traces.

Run ``python paired_od_experiment.py`` for 60 minutes and 50 paired replicates.
Each rate/replicate shares the same independently generated arrivals for each
background flow across link counts; other simulation randomness can diverge.
Use ``--independent`` to generate independent arrivals for every scenario and
calculate independent-sample Welch confidence intervals for differences.
Use ``--regions 10`` for n11-to-n101 and 0 through 9 background links;
use ``--regions 11`` for n11-to-n111 and 0 through 10 background links.
the default is the original five-region experiment.
The clock starts at zero and advances in 0.1-second steps.

Booking events record occupied or unaligned candidate slots from the final
selected path only; speculative route comparisons are excluded. Candidates may
be rolled back if a later hop fails, so occupied events count search attempts,
not distinct slots or drones. Committed events record the selected reservations.
Intervals use a t distribution over run means, paired differences, or Welch
independent-sample differences, as appropriate.
"""

import argparse
import csv
import logging
import math
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from statistics import mean, stdev

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import t

import od_delay_experiment as experiment


def mean_ci(values):
    if len(values) < 2:
        raise ValueError("At least two independent trials are required")
    average = mean(values)
    margin = t.ppf(0.975, len(values) - 1) * stdev(values) / math.sqrt(len(values))
    return average, average - margin, average + margin


def independent_difference_ci(values_a, values_b):
    if len(values_a) < 2 or len(values_b) < 2:
        raise ValueError("At least two independent trials per scenario are required")
    difference = mean(values_a) - mean(values_b)
    var_a = stdev(values_a) ** 2 / len(values_a)
    var_b = stdev(values_b) ** 2 / len(values_b)
    if var_a + var_b == 0:
        return difference, difference, difference
    degrees = (var_a + var_b) ** 2 / (
        var_a ** 2 / (len(values_a) - 1) + var_b ** 2 / (len(values_b) - 1)
    )
    margin = t.ppf(0.975, degrees) * math.sqrt(var_a + var_b)
    return difference, difference - margin, difference + margin


def trial_seed(seed, rate, links, replicate, replicates, independent, region_count=5):
    if independent:
        return seed + (rate * region_count + links) * (replicates + 1) + replicate
    return seed + rate * 10000 + replicate


def run_one(rate, active_links, replicate, seed, duration, region_count):
    experiment.model.logger.setLevel(logging.WARNING)
    events = []
    samples, counts = experiment.run_trial(rate, active_links, duration, seed, events,
                                           region_count=region_count)
    meta = {
        "background_rate_per_minute": rate,
        "active_links": active_links,
        "replicate": replicate,
        "seed": seed,
    }
    return meta, samples, counts, events


def output_writer(path, fields):
    file = path.open("x", encoding="utf-8", newline="")
    writer = csv.DictWriter(file, fieldnames=fields)
    writer.writeheader()
    return file, writer


def write_rows(path, rows):
    with path.open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_combined_delays(summary, output_path):
    fig, ax = plt.subplots(figsize=(8, 6))
    for rate in experiment.RATES:
        rows = sorted(
            (row for row in summary if int(row["background_rate_per_minute"]) == rate),
            key=lambda row: int(row["active_links"]),
        )
        x = [int(row["active_links"]) for row in rows]
        y = [float(row["mean_delay_seconds"]) for row in rows]
        low = [float(row["ci95_low_seconds"]) for row in rows]
        high = [float(row["ci95_high_seconds"]) for row in rows]
        ax.errorbar(x, y, yerr=[[v - bound for v, bound in zip(y, low)],
                                 [bound - v for v, bound in zip(y, high)]],
                    marker="o", capsize=4, label=f"{rate} drones/min per link")
    ax.set_xticks(sorted({int(row["active_links"]) for row in summary}))
    ax.set_xlabel("Number of links with background traffic")
    ax.set_ylabel("Average delay at n11 (seconds)")
    ax.set_title("Test drone delay by background traffic rate (95% CI)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def run_experiments(output_dir, duration=60, replicates=50, seed=42, workers=2,
                    independent=False, region_count=5):
    if (not math.isfinite(duration) or duration <= 0 or replicates < 2 or workers < 1
            or region_count not in (5, 10, 11)):
        raise ValueError("Duration must be positive, replicates >= 2, workers >= 1, and regions 5, 10, or 11")
    output_dir.mkdir(parents=True, exist_ok=False)
    meta_fields = ["background_rate_per_minute", "active_links", "replicate", "seed"]
    sample_fields = ["packet_id", "creation_seconds", "departure_seconds",
                     "delay_seconds", "booking_attempts"]
    event_fields = ["packet_id", "router_id", "destination_region", "slot_seconds", "status"]
    trial_fields = ["test_drones", "mean_delay_seconds"] + [
        f"background_flow_{i}_count" for i in range(1, region_count)
    ]
    samples_file, samples_writer = output_writer(output_dir / "test_drone_delays.csv",
                                                   meta_fields + sample_fields)
    events_file, events_writer = output_writer(output_dir / "booking_events.csv",
                                                meta_fields + event_fields)
    trials_file, trials_writer = output_writer(output_dir / "trial_results.csv",
                                                meta_fields + trial_fields)
    trial_means = {}
    delay_by_time = {}
    conflict_counts = {}
    tasks = [
        (rate, links, replicate,
         trial_seed(seed, rate, links, replicate, replicates, independent, region_count),
         duration, region_count)
        for rate in experiment.RATES
        for replicate in range(1, replicates + 1)
        for links in range(region_count)
    ]
    try:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(run_one, *task) for task in tasks]
            for completed, future in enumerate(as_completed(futures), 1):
                meta, samples, counts, events = future.result()
                key = (meta["background_rate_per_minute"], meta["active_links"], meta["replicate"])
                trial_means[key] = mean(sample["delay_seconds"] for sample in samples)
                for sample in samples:
                    samples_writer.writerow({**meta, **sample})
                    time_key = (*key[:2], sample["creation_seconds"])
                    delay_by_time.setdefault(time_key, []).append(sample["delay_seconds"])
                for event in events:
                    events_writer.writerow({**meta, **event})
                    if event["status"] in ("occupied", "unaligned", "no_feasible_path"):
                        event_key = (*key[:2], event["router_id"],
                                     event["destination_region"], event["status"])
                        conflict_counts[event_key] = conflict_counts.get(event_key, 0) + 1
                trials_writer.writerow({
                    **meta,
                    "test_drones": len(samples),
                    "mean_delay_seconds": trial_means[key],
                    **{f"background_flow_{i + 1}_count": count for i, count in enumerate(counts)},
                })
                samples_file.flush()
                events_file.flush()
                trials_file.flush()
                print(f"{completed}/{len(tasks)}: rate={key[0]}, links={key[1]}, "
                      f"replicate={key[2]}, mean={trial_means[key]:.2f}s", flush=True)
    finally:
        samples_file.close()
        events_file.close()
        trials_file.close()

    summary = []
    differences = []
    for rate in experiment.RATES:
        for links in range(region_count):
            values = [trial_means[(rate, links, rep)] for rep in range(1, replicates + 1)]
            avg, low, high = mean_ci(values)
            summary.append({"background_rate_per_minute": rate, "active_links": links,
                            "replicates": replicates, "mean_delay_seconds": avg,
                            "ci95_low_seconds": low, "ci95_high_seconds": high})
        for links in (link for link in range(region_count) if link != 2):
            values_a = [trial_means[(rate, 2, rep)] for rep in range(1, replicates + 1)]
            values_b = [trial_means[(rate, links, rep)] for rep in range(1, replicates + 1)]
            if independent:
                avg, low, high = independent_difference_ci(values_a, values_b)
            else:
                avg, low, high = mean_ci([a - b for a, b in zip(values_a, values_b)])
            differences.append({"background_rate_per_minute": rate, "links_a": 2, "links_b": links,
                                "replicates": replicates, "mean_difference_seconds": avg,
                                "ci95_low_seconds": low, "ci95_high_seconds": high})
    write_rows(output_dir / "summary.csv", summary)
    difference_file = "independent_differences.csv" if independent else "paired_differences.csv"
    write_rows(output_dir / difference_file, differences)
    time_rows = [
        {"background_rate_per_minute": rate, "active_links": links,
         "creation_seconds": timestamp, "test_drones": len(values),
         "mean_delay_seconds": mean(values)}
        for (rate, links, timestamp), values in sorted(delay_by_time.items())
    ]
    write_rows(output_dir / "delay_by_generation_time.csv", time_rows)
    conflict_rows = [
        {"background_rate_per_minute": rate, "active_links": links, "router_id": router,
         "destination_region": destination, "status": status, "count": count}
        for (rate, links, router, destination, status), count in sorted(conflict_counts.items())
    ]
    if conflict_rows:
        write_rows(output_dir / "booking_conflict_summary.csv", conflict_rows)
    for rate in experiment.RATES:
        rows = [row for row in summary if row["background_rate_per_minute"] == rate]
        fig, ax = plt.subplots(figsize=(8, 6))
        y = [row["mean_delay_seconds"] for row in rows]
        ax.errorbar(range(region_count), y, yerr=[[v - row["ci95_low_seconds"] for v, row in zip(y, rows)],
                                      [row["ci95_high_seconds"] - v for v, row in zip(y, rows)]],
                    marker="o", capsize=4)
        ax.set_xticks(range(region_count))
        ax.set_xlabel("Number of links with background traffic")
        ax.set_ylabel("Average delay at n11 (seconds)")
        ax.set_title(f"Background rate: {rate} drones/min per active link (95% CI)")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(output_dir / f"average_delay_rate_{rate}.png", dpi=300)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(8, 6))
        for links in range(region_count):
            series = [row for row in time_rows
                      if row["background_rate_per_minute"] == rate and row["active_links"] == links]
            ax.plot([row["creation_seconds"] / 60 for row in series],
                    [row["mean_delay_seconds"] for row in series], marker="o", label=f"{links} links")
        ax.set_xlabel("Test drone generation time (minutes)")
        ax.set_ylabel("Average delay at n11 (seconds)")
        ax.set_title(f"Delay over time: {rate} drones/min per active link")
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(output_dir / f"delay_over_time_rate_{rate}.png", dpi=300)
        plt.close(fig)
    plot_combined_delays(summary, output_dir / "average_delay_all_rates.png")
    return output_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration-minutes", type=float, default=60)
    parser.add_argument("--replicates", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--independent", action="store_true",
                        help="Use independent random arrivals across all scenarios")
    parser.add_argument("--regions", type=int, choices=(5, 10, 11), default=5)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    prefix = "independent" if args.independent else "paired"
    output_dir = args.output_dir or Path(f"{prefix}_od_results_{datetime.now():%Y%m%d_%H%M%S_%f}")
    result = run_experiments(output_dir, args.duration_minutes, args.replicates, args.seed,
                             args.workers, args.independent, args.regions)
    print(f"Results saved in {result.resolve()}")


if __name__ == "__main__":
    main()
