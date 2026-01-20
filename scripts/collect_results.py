import csv
import glob
import json
import os
from collections import defaultdict

import matplotlib.pyplot as plt


def load_summaries(root):
    summaries = []
    for path in glob.glob(os.path.join(root, "**", "summary.json"), recursive=True):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        data["summary_path"] = path
        if "method" not in data:
            parts = path.split(os.sep)
            if "runs" in parts:
                idx = parts.index("runs")
                if idx + 1 < len(parts):
                    data["method"] = parts[idx + 1]
        summaries.append(data)
    return summaries


def write_aggregate_csv(rows, out_path):
    if not rows:
        return
    keys = sorted({k for row in rows for k in row.keys()})
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_aggregate_json(rows, out_path):
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2, sort_keys=True)


def _group_stats(rows, metric):
    groups = defaultdict(list)
    for row in rows:
        if metric not in row:
            continue
        method = row.get("method", "unknown")
        path_id = row.get("path_id", -1)
        try:
            value = float(row[metric])
        except Exception:
            continue
        groups[(method, path_id)].append(value)
    stats = {}
    for key, values in groups.items():
        if values:
            mean = sum(values) / len(values)
            var = sum((v - mean) ** 2 for v in values) / len(values)
            stats[key] = (mean, var ** 0.5)
    return stats


def plot_metric(rows, metric, out_path, title):
    stats = _group_stats(rows, metric)
    if not stats:
        return False
    methods = sorted({m for (m, _) in stats.keys()})
    path_ids = sorted({p for (_, p) in stats.keys()})
    width = 0.35
    x = range(len(path_ids))
    fig, ax = plt.subplots(figsize=(8, 4))
    for i, method in enumerate(methods):
        means = [stats.get((method, pid), (0.0, 0.0))[0] for pid in path_ids]
        offset = (i - (len(methods) - 1) / 2) * width
        ax.bar([xi + offset for xi in x], means, width=width, label=method)
    ax.set_xticks(list(x))
    ax.set_xticklabels([str(pid) for pid in path_ids])
    ax.set_title(title)
    ax.set_xlabel("path_id")
    ax.set_ylabel(metric)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return True


def plot_action_freq(rows, out_path):
    sph_rows = [r for r in rows if "freq_hold" in r]
    if not sph_rows:
        return False
    stats_hold = _group_stats(sph_rows, "freq_hold")
    stats_eco = _group_stats(sph_rows, "freq_eco")
    stats_pro = _group_stats(sph_rows, "freq_pro")
    methods = sorted({m for (m, _) in stats_hold.keys()})
    path_ids = sorted({p for (_, p) in stats_hold.keys()})
    if not methods or not path_ids:
        return False
    fig, ax = plt.subplots(figsize=(8, 4))
    x = range(len(path_ids))
    width = 0.35
    for i, method in enumerate(methods):
        hold = [stats_hold.get((method, pid), (0.0, 0.0))[0] for pid in path_ids]
        eco = [stats_eco.get((method, pid), (0.0, 0.0))[0] for pid in path_ids]
        pro = [stats_pro.get((method, pid), (0.0, 0.0))[0] for pid in path_ids]
        offset = (i - (len(methods) - 1) / 2) * width
        bottoms = [0.0] * len(path_ids)
        ax.bar([xi + offset for xi in x], hold, width=width, label=f"{method}-hold")
        ax.bar([xi + offset for xi in x], eco, width=width, bottom=hold, label=f"{method}-eco")
        ax.bar([xi + offset for xi in x], pro, width=width,
               bottom=[h + e for h, e in zip(hold, eco)], label=f"{method}-pro")
    ax.set_xticks(list(x))
    ax.set_xticklabels([str(pid) for pid in path_ids])
    ax.set_title("Action Frequencies (SPH)")
    ax.set_xlabel("path_id")
    ax.set_ylabel("frequency")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return True


def main():
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    runs_root = os.path.join(repo_root, "results", "paper", "runs")
    out_root = os.path.join(repo_root, "results", "paper")
    os.makedirs(out_root, exist_ok=True)

    summaries = load_summaries(runs_root)
    write_aggregate_csv(summaries, os.path.join(out_root, "aggregate.csv"))
    write_aggregate_json(summaries, os.path.join(out_root, "aggregate.json"))

    plot_metric(summaries, "Empc", os.path.join(out_root, "fig_empc.png"), "Empc")
    plot_metric(summaries, "tracking_rmse", os.path.join(out_root, "fig_rmse.png"), "Tracking RMSE")
    plot_metric(summaries, "action_freq", os.path.join(out_root, "fig_actionfreq.png"), "Action Frequency")
    plot_action_freq(summaries, os.path.join(out_root, "fig_actionfreq_sph.png"))

    if any("mean_solve_time_ms" in row for row in summaries):
        plot_metric(summaries, "mean_solve_time_ms",
                    os.path.join(out_root, "fig_solve_time.png"), "Mean Solve Time (ms)")


if __name__ == "__main__":
    main()
