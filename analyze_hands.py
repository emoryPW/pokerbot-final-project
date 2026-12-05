#!/usr/bin/env python3
"""How trained agents bet: actions by hand strength, bluffs, and where chips are won or lost.

Hand strength uses RuleBot's heuristic: weak / medium / strong.

Usage:
    python analyze_hands.py runs/limit_holdem_20261110_184645/train_*/qnet_final.pt --opponent rule
"""

import argparse

import numpy as np

from baseline_bots import BASELINE_BOTS, RuleBot
from bot import load_dqn_bot
from env import ACTION_NAMES, FOLD, GAME_CONFIGS, NUM_ACTIONS, RAISE, EnvAgent

STRENGTH_NAMES = ["weak", "medium", "strong"]


def hand_strength(request, game):
    if game == "leduc":
        return RuleBot._leduc_strength(request)
    if request["round"] == 0:
        return RuleBot._preflop_strength(request["hole_cards"])
    return RuleBot._postflop_strength(request["hole_cards"], request["board"])


class Recorder:
    """Wraps a bot and records its decisions."""

    def __init__(self, bot):
        self.bot = bot
        self.decisions = []   # (strength, action, facing a bet)

    def handle_request(self, request):
        action = self.bot.handle_request(request)
        if request["stage"] == "play":
            self.decisions.append((hand_strength(request, self.bot.game), action, request["to_call"] > 0))
        return action


def analyze(path, opponent, num_hands, seed, num_examples):
    recorder = Recorder(load_dqn_bot(path))
    game = recorder.bot.game
    unit = GAME_CONFIGS[game]["unit"]
    agent = EnvAgent([recorder, BASELINE_BOTS[opponent](game)], game=game)   # agent is seat 0

    endings = {"showdown": [], "agent folded": [], "opponent folded": []}
    bluffs = []   # hands where the agent raised with a weak hand
    for i in range(num_hands):
        start = len(recorder.decisions)
        _, reward = agent.run_episode(seed=seed + i, button=i % 2, record=False)
        r = reward[0] / unit
        env = agent.env
        ending = "showdown" if env.showdown else ("agent folded" if env.folded == 0 else "opponent folded")
        endings[ending].append(r)
        if any(s == 0 and a == RAISE for s, a, _ in recorder.decisions[start:]):
            bluffs.append((env.hand_record(), r))

    print(f"\n=== {path} vs {opponent} ({num_hands} hands) ===")
    d = np.array(recorder.decisions, dtype=int)
    print("Actions by hand strength:")
    for s, name in enumerate(STRENGTH_NAMES):
        acts = d[d[:, 0] == s, 1]
        freq = " ".join(f"{ACTION_NAMES[a]}={np.mean(acts == a):.2f}" for a in range(NUM_ACTIONS))
        print(f"  {name:6s} ({len(acts):5d} decisions): {freq}")
    facing = d[d[:, 2] == 1, 1]
    print(f"Folds when facing a bet: {np.mean(facing == FOLD):.2f}")
    print(f"Hands with a weak-hand raise (possible bluff): {len(bluffs)} "
          f"({len(bluffs) / num_hands:.2f} of hands), mean result {np.mean([r for _, r in bluffs]):+.2f}"
          if bluffs else "Hands with a weak-hand raise (possible bluff): 0")
    print("Where the chips come from:")
    for name, rs in endings.items():
        if rs:
            print(f"  {name:15s} {len(rs):5d} hands, mean {np.mean(rs):+.2f}, total {np.sum(rs):+.1f}")
    for rec, r in bluffs[:num_examples]:
        print(f"  Bluff example: agent {rec['hole_cards'][0]} vs {rec['hole_cards'][1]}, "
              f"board {rec['board'] or '-'}, betting {rec['betting']}, result {r:+g}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="+", help="Checkpoint paths (.pt)")
    parser.add_argument("--opponent", default="rule", choices=list(BASELINE_BOTS))
    parser.add_argument("--hands", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--examples", type=int, default=3, help="Bluff examples to print per model")
    args = parser.parse_args()

    np.random.seed(args.seed)
    for path in args.models:
        analyze(path, args.opponent, args.hands, args.seed, args.examples)


if __name__ == "__main__":
    main()
