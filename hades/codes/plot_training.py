"""
Plot HADES training curves from a result/{hash}/running.log file.

Produces a 4-panel figure:
  1. Training loss
  2. F1 (train + test + best-test-so-far)
  3. Precision and Recall (train + test)
  4. Epoch wall-clock time

A dashed vertical line marks the Phase 1 → Phase 2 transition (when
pseudo-labeling kicks in).

Usage:
    python plot_training.py path/to/running.log
    python plot_training.py path/to/running.log --save out.png
    python plot_training.py path/to/running.log --show
"""

import re
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


PATTERN_LOSS = re.compile(
    r"Epoch (\d+)/(\d+), training loss( with real & pseudo labels)?: "
    r"([\d.]+) \[([\d.]+)s\]"
)
PATTERN_METRIC = re.compile(
    r"(Train|Test) -- f1:([\d.]+),rc:([\d.]+),pc:([\d.]+)"
)
PATTERN_HASH = re.compile(r"Current Model:\w+, (\w+)")
PATTERN_PID = re.compile(r"\sP(\d+)\sINFO")


def parse_log(log_path, run_index=-1):
    """Parse running.log → (records, phase2_start_epoch, hash_id).

    A single log file can contain multiple concatenated training runs (one
    per process invocation). Each run has its own PID. By default we return
    only the LAST run (run_index=-1). Pass run_index=0 for the first, etc.

    records: list of dicts with keys epoch, phase, loss, time, and
             train_/test_ {f1,pc,rc}. Missing metrics are None.
    phase2_start_epoch: global epoch index where Phase 2 begins, or None.
    hash_id: run hash from the log header, or None.
    """
    runs = []
    current_run = None
    current_pid = None
    current = None
    hash_id = None

    def close_record():
        if current is not None:
            current_run["records"].append(current)

    def close_run():
        close_record()
        if current_run is not None and current_run["records"]:
            runs.append(current_run)

    with open(log_path) as f:
        for line in f:
            mp = PATTERN_PID.search(line)
            pid = mp.group(1) if mp else None

            if pid is not None and pid != current_pid:
                close_run()
                current_run = {"records": [], "phase2_start": None, "hash_id": None}
                current_pid = pid
                current = None

            if current_run is not None and current_run["hash_id"] is None:
                mh = PATTERN_HASH.search(line)
                if mh:
                    current_run["hash_id"] = mh.group(1)
                    if hash_id is None:
                        hash_id = mh.group(1)

            ml = PATTERN_LOSS.search(line)
            if ml:
                if current_run is None:
                    current_run = {"records": [], "phase2_start": None, "hash_id": None}
                close_record()
                run_epoch = len(current_run["records"]) + 1
                is_phase2 = bool(ml.group(3))
                if is_phase2 and current_run["phase2_start"] is None:
                    current_run["phase2_start"] = run_epoch
                current = {
                    "epoch": run_epoch,
                    "phase": 2 if is_phase2 else 1,
                    "loss": float(ml.group(4)),
                    "time": float(ml.group(5)),
                    "train_f1": None, "train_pc": None, "train_rc": None,
                    "test_f1":  None, "test_pc":  None, "test_rc":  None,
                }
                continue

            mm = PATTERN_METRIC.search(line)
            if mm and current is not None:
                split = mm.group(1).lower()
                current[f"{split}_f1"] = float(mm.group(2))
                current[f"{split}_rc"] = float(mm.group(3))
                current[f"{split}_pc"] = float(mm.group(4))

    close_run()

    if not runs:
        return [], None, hash_id

    chosen = runs[run_index]
    return chosen["records"], chosen["phase2_start"], chosen["hash_id"] or hash_id


def _col(records, key):
    return np.array(
        [r[key] if r[key] is not None else np.nan for r in records],
        dtype=float,
    )


def plot_run(records, phase2_start, hash_id, save_path=None):
    epochs = _col(records, "epoch")

    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    title = f"HADES training run — {hash_id}" if hash_id else "HADES training run"
    fig.suptitle(title, fontsize=14, fontweight="bold")

    def phase_line(ax):
        if phase2_start is not None:
            ax.axvline(
                phase2_start - 0.5, color="gray",
                linestyle="--", alpha=0.6, label="Phase 1 → 2",
            )

    # ── Panel 1: Loss ────────────────────────────────────────────────
    ax = axes[0, 0]
    ax.plot(epochs, _col(records, "loss"), color="#dc2626", linewidth=2)
    ax.set_title("Training loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.grid(alpha=0.3)
    phase_line(ax)
    if phase2_start is not None:
        ax.legend(loc="best", fontsize=9)

    # ── Panel 2: F1 (train, test, best-so-far) ──────────────────────
    ax = axes[0, 1]
    train_f1 = _col(records, "train_f1")
    test_f1  = _col(records, "test_f1")
    best = np.fmax.accumulate(np.where(np.isnan(test_f1), -np.inf, test_f1))
    best = np.where(np.isinf(best), np.nan, best)

    ax.plot(epochs, train_f1, color="#2563eb", linewidth=1.5, alpha=0.7,
            label="Train F1")
    ax.plot(epochs, test_f1, color="#ea580c", linewidth=2,
            label="Test F1")
    ax.plot(epochs, best, color="#16a34a", linewidth=1.5, linestyle=":",
            label="Best test so far")
    ax.set_title("F1 score")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("F1")
    ax.set_ylim(-0.02, 1.02)
    ax.grid(alpha=0.3)
    phase_line(ax)
    ax.legend(loc="lower right", fontsize=9)

    # ── Panel 3: Precision and Recall (train + test) ────────────────
    ax = axes[1, 0]
    ax.plot(epochs, _col(records, "train_pc"), color="#2563eb",
            linewidth=1.3, alpha=0.6, linestyle="-", label="Train PC")
    ax.plot(epochs, _col(records, "train_rc"), color="#2563eb",
            linewidth=1.3, alpha=0.6, linestyle="--", label="Train RC")
    ax.plot(epochs, _col(records, "test_pc"), color="#ea580c",
            linewidth=2, linestyle="-", label="Test PC")
    ax.plot(epochs, _col(records, "test_rc"), color="#ea580c",
            linewidth=2, linestyle="--", label="Test RC")
    ax.set_title("Precision & Recall")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Score")
    ax.set_ylim(-0.02, 1.02)
    ax.grid(alpha=0.3)
    phase_line(ax)
    ax.legend(loc="lower right", fontsize=9)

    # ── Panel 4: Epoch time ─────────────────────────────────────────
    ax = axes[1, 1]
    ax.bar(epochs, _col(records, "time"), color="#7c3aed", alpha=0.75)
    ax.set_title("Epoch wall-clock time")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Seconds")
    ax.grid(alpha=0.3, axis="y")
    phase_line(ax)
    if phase2_start is not None:
        ax.legend(loc="best", fontsize=9)

    plt.tight_layout(rect=[0, 0, 1, 0.96])

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved figure to {save_path}")
    else:
        plt.show()


def summarize(records):
    test_f1 = _col(records, "test_f1")
    if np.all(np.isnan(test_f1)):
        return
    idx = int(np.nanargmax(test_f1))
    r = records[idx]
    print(
        f"Best test F1: {test_f1[idx]:.4f} at epoch {r['epoch']} "
        f"(phase {r['phase']}, PC={r['test_pc']:.4f}, RC={r['test_rc']:.4f})"
    )


def main():
    p = argparse.ArgumentParser(description="Plot HADES training curves")
    p.add_argument("log_path", type=Path, help="Path to running.log")
    p.add_argument("--save", type=Path, default=None,
                   help="Save path. Default: training_curves.png next to log_path")
    p.add_argument("--show", action="store_true",
                   help="Display interactively instead of saving")
    p.add_argument("--run-index", type=int, default=-1,
                   help="Which run to plot if log has multiple (default: -1 = last)")
    args = p.parse_args()

    records, phase2_start, hash_id = parse_log(args.log_path, run_index=args.run_index)
    if not records:
        print(f"No epoch records found in {args.log_path}")
        return

    print(
        f"Parsed {len(records)} epoch records "
        f"(Phase 2 starts at epoch {phase2_start})"
    )
    if hash_id:
        print(f"Run hash: {hash_id}")
    summarize(records)

    if args.show:
        plot_run(records, phase2_start, hash_id, save_path=None)
    else:
        save = args.save or (args.log_path.parent / "training_curves.png")
        plot_run(records, phase2_start, hash_id, save_path=save)


if __name__ == "__main__":
    main()
