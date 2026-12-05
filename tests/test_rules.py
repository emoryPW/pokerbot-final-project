"""Unit tests for the game rules: hand ranking, betting limits, ties, and payoffs.

Run from the project directory:  python -m pytest -q tests
"""

import itertools
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from baseline_bots import RandomBot, RuleBot
from env import CALL, FOLD, RAISE, EnvAgent, LimitPokerEnv
from hand_eval import (FLUSH, FULL_HOUSE, PAIR, STRAIGHT, STRAIGHT_FLUSH, TRIPS,
                       TWO_PAIR, evaluate_holdem, evaluate_leduc)
from utils import str_to_card


def C(s):
    """"AsKd" -> [card, card]"""
    return [str_to_card(s[i:i + 2]) for i in range(0, len(s), 2)]


def scripted_env(game, hole, board, button=0):
    """An environment with fixed hole cards and board cards instead of a random deal."""
    env = LimitPokerEnv(game)
    env.reset({"seed": 0, "button": button})
    env.hole_cards = hole
    used = set(hole[0] + hole[1] + board)
    env._deck_rest = board + [c for c in env.cfg["deck"] if c not in used]
    env.board = []
    env._deal_board()
    return env


def play(env, actions):
    for a in actions:
        env.step({"player": env.current_player, "action": a})


# Hand ranking

def test_hand_categories():
    assert evaluate_holdem(C("AsKsQsJsTs2d3c"))[0] == STRAIGHT_FLUSH
    assert evaluate_holdem(C("As2d3c4h5s9dKc")) == (STRAIGHT, 3)          # A2345 counts as 5 high
    assert evaluate_holdem(C("AhKhQh2h9hAdAc"))[0] == FLUSH                # A flush beats trips
    assert evaluate_holdem(C("AhAdAcKsKdKh2c")) == (FULL_HOUSE, 12, 11)    # Two sets of trips
    assert evaluate_holdem(C("AhAd2c2d3c3h9s")) == (TWO_PAIR, 12, 1, 7)    # Best two of three pairs + kicker
    assert evaluate_holdem(C("AsKd") + C("AhAc9s8d2c")) == (TRIPS, 12, 11, 7)


def test_kickers_and_ties():
    board = C("Ah7d7c4s2h")
    assert evaluate_holdem(C("Ks3d") + board) > evaluate_holdem(C("QsJd") + board)
    # Both players play the straight on the board -> tie
    board = C("9h8d7c6s5h")
    assert evaluate_holdem(C("2c3d") + board) == evaluate_holdem(C("2h3s") + board)


def test_seven_cards_equals_best_five():
    rng = random.Random(0)
    for _ in range(2000):
        cards = rng.sample(range(52), 7)
        best5 = max(evaluate_holdem(list(c)) for c in itertools.combinations(cards, 5))
        assert evaluate_holdem(cards) == best5, cards


def test_leduc_hands():
    assert evaluate_leduc(C("Jh"), C("Js")) == (PAIR, 9)
    assert evaluate_leduc(C("Kh"), C("Js")) < evaluate_leduc(C("Qh"), C("Qs"))
    assert evaluate_leduc(C("Kh"), C("Js")) == evaluate_leduc(C("Ks"), C("Jh"))


# Betting rules and payoffs

def test_preflop_limp_check_closes_round():
    env = scripted_env("limit_holdem", [C("AsAd"), C("2c7d")], C("KhQh3s4d9c"), button=0)
    assert env.current_player == 0 and env.bets == [1, 2]       # The button is the SB and acts first.
    assert env.legal_actions() == [FOLD, CALL, RAISE]
    play(env, [CALL])                                           # SB completes the blind.
    assert env.round == 0 and env.current_player == 1          # BB still has the option.
    assert env.legal_actions() == [CALL, RAISE]                 # No folding when checking is free.
    play(env, [CALL])                                           # BB checks.
    assert env.round == 1 and len(env.board) == 3
    assert env.current_player == 1                              # BB acts first after the flop.


def test_raise_limits():
    env = scripted_env("limit_holdem", [C("AsAd"), C("KsKd")], C("2h3h4s9dTc"))
    play(env, [RAISE, RAISE, RAISE])                            # Big blind + 3 raises = cap
    assert env.legal_actions() == [FOLD, CALL]
    assert env.bets == [8, 6]
    play(env, [CALL])
    play(env, [RAISE] * 4)                                      # 4 raises on the flop = cap
    assert env.legal_actions() == [FOLD, CALL]
    play(env, [CALL])
    assert env.round == 2 and env.contrib == [16, 16]


def test_fold_payoff():
    env = scripted_env("limit_holdem", [C("AsAd"), C("2c7d")], C("KhQh3s4d9c"), button=0)
    play(env, [RAISE, FOLD])                                    # Small Blind raises to 4, BB folds
    assert env.done and env.folded == 1
    assert env.reward == {0: 2, 1: -2}


def test_showdown_and_tie():
    env = scripted_env("limit_holdem", [C("AsAd"), C("2c7d")], C("KhQh3s4d9c"))
    play(env, [CALL, CALL] + [CALL, CALL] * 3)
    assert env.done and env.showdown
    assert env.reward == {0: 2, 1: -2}
    # Tie: both players play the board straight, so the pot is split.
    env = scripted_env("limit_holdem", [C("2c3d"), C("2h3s")], C("9h8d7c6s5h"))
    play(env, [CALL, CALL] + [RAISE, CALL] + [CALL, CALL] * 2)
    assert env.contrib == [4, 4]
    assert env.reward == {0: 0, 1: 0}


def test_leduc_flow():
    env = scripted_env("leduc", [C("Kh"), C("Jh")], C("Js"), button=1)
    assert env.contrib == [1, 1] and env.current_player == 1
    play(env, [RAISE, RAISE, CALL])                             # 2 raises = cap in round 1
    assert env.round == 1 and env.board == C("Js") and env.contrib == [5, 5]
    play(env, [RAISE, CALL])                                    # Round 2 raises are 4 chips.
    assert env.done and env.reward == {0: -9, 1: 9}            # Player 1 pairs the board.


def test_random_games_are_zero_sum():
    for game in ("leduc", "limit_holdem"):
        agent = EnvAgent([RandomBot(game), RuleBot(game)], game=game)
        for seed in range(300):
            _, reward = agent.run_episode(seed=seed, button=seed % 2, record=False)
            assert reward[0] + reward[1] == 0
