#!/usr/bin/env python3
"""Plot training curves from run directories made by train.py.

Reads train_log.jsonl and eval_log.jsonl and saves one figure with four plots:
average training reward, training loss, evaluation mean against each opponent,
and fold/call/raise frequencies.

Usage:
    python plot.py runs/leduc_dqn_vs_rule
    python plot.py runs/leduc_dqn_vs_self runs/leduc_dqn_vs_pool --out compare.png
"""

import argparse
import json
import os

import matplotlib.pyplot as plt


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+", help="Run directories")
    parser.add_argument("--out", default="curves.png", help="Output PNG path")
    args = parser.parse_args()

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    ax_reward, ax_loss, ax_eval, ax_actions = axes.flat

    for run in args.runs:
        name = os.path.basename(os.path.normpath(run))
        train_log = read_jsonl(os.path.join(run, "train_log.jsonl"))
        eval_log = read_jsonl(os.path.join(run, "eval_log.jsonl"))
        episodes = [r["episode"] for r in train_log]

        ax_reward.plot(episodes, [r["avg_reward"] for r in train_log], label=name)

        # The loss is None before training starts.
        losses = [r for r in train_log if r["loss"] is not None]
        ax_loss.plot([r["episode"] for r in losses], [r["loss"] for r in losses], label=name)

        for opp in sorted({r["opponent"] for r in eval_log}):
            rows = [r for r in eval_log if r["opponent"] == opp]
            ax_eval.plot([r["episode"] for r in rows], [r["mean"] for r in rows], label=f"{name} vs {opp}")

        for k, action in enumerate(["fold", "call", "raise"]):
            ax_actions.plot(episodes, [r["action_freq"][k] for r in train_log], label=f"{name} {action}")

    ax_reward.set_title("Average training reward per hand")
    ax_loss.set_title("Training loss")
    ax_eval.set_title("Evaluation mean net gain per hand")
    ax_actions.set_title("Action frequencies during training")
    for ax in axes.flat:
        ax.set_xlabel("training hands")
        ax.legend()

    fig.tight_layout()
    fig.savefig(args.out)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
