#!/usr/bin/env python3
"""Evaluate bot A against bot B.

A stays in seat 0 and B stays in seat 1, with the button alternating.
Report win rate, mean net gain, variance, and overall action frequencies.
Optionally save the first few hand histories.
"""

import argparse
import json
import os
import time

import numpy as np

from baseline_bots import BASELINE_BOTS
from env import ACTION_NAMES, GAME_CONFIGS, NUM_ACTIONS, EnvAgent


def make_bot(spec, game, device="cpu"):
    """create a bot with spec 'random', 'call', 'rule', or a checkpoint path (.pt)."""
    if spec in BASELINE_BOTS:
        return BASELINE_BOTS[spec](game)
    from bot import load_dqn_bot
    bot = load_dqn_bot(spec, device=device)
    if bot.game != game:
        raise ValueError(f"model {spec} was trained on {bot.game}, not {game}")
    return bot


def evaluate(bot_a, bot_b, game, num_hands=10000, seed=0, record_hands=0):
    """Play num_hands with A in seat 0 and B in seat 1.
    Hand i uses seed + i, and the button alternates between seats.
    """
    unit = GAME_CONFIGS[game]["unit"]
    agent = EnvAgent([bot_a, bot_b], game=game)

    rewards = []                                          # Track A's net gain in each hand.
    action_counts = np.zeros(NUM_ACTIONS, dtype=np.int64)  # Count how often A takes each action.
    hands_log = []

    for i in range(num_hands):
        _, reward = agent.run_episode(seed=seed + i, button=i % 2, record=False)
        rewards.append(reward[0] / unit)
        for h in agent.env.history:
            if h["player"] == 0:
                action_counts[h["action"]] += 1
        if len(hands_log) < record_hands:
            hands_log.append(agent.env.hand_record())

    rewards = np.asarray(rewards)
    total = action_counts.sum()
    return {
        "hands": num_hands,
        "mean": float(rewards.mean()),                # Mean net gain per hand
        "variance": float(rewards.var()),             # Variance of net gains, in squared game units.
        "win_rate": float((rewards > 0).mean()),
        "action_freq": {ACTION_NAMES[a]: (float(action_counts[a] / total) if total else 0.0)
                        for a in range(NUM_ACTIONS)},
        "hands_log": hands_log,
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--game", type=str, default="limit_holdem", choices=list(GAME_CONFIGS))
    parser.add_argument("--a", type=str, required=True, help="random / call / rule / model checkpoint path")
    parser.add_argument("--b", type=str, default="rule", help="random / call / rule / model checkpoint path")
    parser.add_argument("--hands", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--record_hands", type=int, default=50, help="Save full hand histories for the first N hands")
    parser.add_argument("--out", type=str, default=None, help="Output JSON path, defaults to an automatically generated name under results")
    args = parser.parse_args()

    np.random.seed(args.seed)
    bot_a = make_bot(args.a, args.game)
    bot_b = make_bot(args.b, args.game)

    t0 = time.time()
    stats = evaluate(bot_a, bot_b, args.game, num_hands=args.hands, seed=args.seed,
                     record_hands=args.record_hands)
    elapsed = time.time() - t0

    unit_name = "BB" if args.game == "limit_holdem" else "ante"
    print(f"[EVAL] game={args.game} A={args.a} B={args.b} hands={stats['hands']} time={elapsed:.1f}s")
    print(f"  A mean = {stats['mean']:+.4f} {unit_name}/hand  variance = {stats['variance']:.4f}")
    print(f"  A win_rate = {stats['win_rate']:.3f}")
    print("  A action freq: " + " ".join(f"{k}={v:.3f}" for k, v in stats["action_freq"].items()))

    out = args.out
    if out is None:
        os.makedirs("results", exist_ok=True)
        name = lambda s: os.path.splitext(os.path.basename(s))[0] if s.endswith(".pt") else s
        out = os.path.join("results", f"eval_{args.game}_{name(args.a)}_vs_{name(args.b)}.json")
    summary = {"game": args.game, "a": args.a, "b": args.b, "seed": args.seed, "time_sec": elapsed,
               "timestamp": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())}
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "stats": stats}, f, ensure_ascii=False, indent=2)
    print(f"  saved {out}")


if __name__ == "__main__":
    main()
