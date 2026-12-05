#!/usr/bin/env python3
"""Play against a saved DQN agent in the terminal.

Usage:
    python play.py --model runs/limit_holdem_20261110_184645/train_pool/qnet_final.pt
"""

import argparse

from bot import BaseBot, load_dqn_bot
from env import ACTION_NAMES, CALL, FOLD, GAME_CONFIGS, RAISE, EnvAgent
from utils import card_to_str

KEYS = {"f": FOLD, "c": CALL, "r": RAISE}
ROUND_NAMES = {"limit_holdem": ["preflop", "flop", "turn", "river"], "leduc": ["round 1", "round 2"]}


def show(cards):
    return " ".join(card_to_str(c) for c in cards) or "-"


class HumanBot(BaseBot):
    """Reads actions from the keyboard."""

    def _handle_deal(self, request):
        self.shown = 0  # actions already printed this hand
        return super()._handle_deal(request)

    def show_actions(self, history):
        for h in history[self.shown:]:
            who = "You" if h["player"] == self.my_id else "Bot"
            print(f"  [{ROUND_NAMES[self.game][h['round']]}] {who}: {ACTION_NAMES[h['action']]}")
        self.shown = len(history)

    def _handle_play(self, request):
        self.show_actions(request["history"])
        me = request["your_id"]
        print(f"Your cards: {show(request['hole_cards'])}  Board: {show(request['board'])}  "
              f"Pot: {request['pot']}  You put in: {request['contrib'][me]}  To call: {request['to_call']}")
        legal = request["legal_actions"]
        options = " ".join(f"{k}={ACTION_NAMES[a]}" for k, a in KEYS.items() if a in legal)
        while True:
            key = input(f"Your action ({options}): ").strip().lower()
            if key in KEYS and KEYS[key] in legal:
                return KEYS[key]
            print("Not a legal action, try again.")


def main():
    parser = argparse.ArgumentParser(description="Play against a saved DQN agent")
    parser.add_argument("--model", required=True, help="Checkpoint path (.pt)")
    args = parser.parse_args()

    bot = load_dqn_bot(args.model)
    game = bot.game
    unit = GAME_CONFIGS[game]["unit"]
    unit_name = "BB" if game == "limit_holdem" else "ante"
    human = HumanBot(game)
    agent = EnvAgent([human, bot], game=game)   # you are seat 0
    print(f"Game: {game}. Actions: f = fold, c = call/check, r = raise/bet.")

    total, hand = 0.0, 0
    while True:
        hand += 1
        button = hand % 2   # alternate the button
        print(f"\n=== Hand {hand} ({'you' if button == 0 else 'bot'} on the button) ===")
        _, reward = agent.run_episode(button=button, record=False)
        human.show_actions(agent.env.history)

        env = agent.env
        result = reward[0] / unit
        total += result
        print(f"Your cards: {show(env.hole_cards[0])}  Bot cards: {show(env.hole_cards[1])}  Board: {show(env.board)}")
        print(f"You {'won' if result > 0 else 'lost' if result < 0 else 'tied'} {abs(result):g} {unit_name}. "
              f"Total: {total:+g} {unit_name} over {hand} hands.")
        if input("Enter for the next hand, q to quit: ").strip().lower() == "q":
            break


if __name__ == "__main__":
    main()
