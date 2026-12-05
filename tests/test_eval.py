"""Unit tests for the evaluation function on examples with known results.

Run from the project directory:  python -m pytest -q tests
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from baseline_bots import CallBot
from bot import BaseBot
from env import CALL, FOLD, RAISE
from eval import evaluate


class RaiseBot(BaseBot):
    """Raise whenever allowed; otherwise, call."""
    def _handle_play(self, request):
        return RAISE if RAISE in request["legal_actions"] else CALL


class FoldBot(BaseBot):
    """Fold whenever facing a bet; otherwise, check."""
    def _handle_play(self, request):
        return FOLD if FOLD in request["legal_actions"] else CALL


def test_leduc_raise_vs_fold():
    # A always raises and B always folds to it, so A wins B's 1-chip ante every hand.
    stats = evaluate(RaiseBot("leduc"), FoldBot("leduc"), "leduc", num_hands=100)
    assert stats["hands"] == 100
    assert stats["mean"] == 1.0
    assert stats["variance"] == 0.0
    assert stats["win_rate"] == 1.0
    assert stats["action_freq"] == {"fold": 0.0, "call": 0.0, "raise": 1.0}


def test_holdem_raise_vs_fold_units_and_button():
    # Even hands: A is the button/SB, raises, and B folds -> A wins B's big blind (2 chips = 1 BB).
    # Odd hands: B is the button/SB and folds before A acts -> A wins B's small blind (1 chip = 0.5 BB).
    stats = evaluate(RaiseBot("limit_holdem"), FoldBot("limit_holdem"), "limit_holdem", num_hands=100)
    assert stats["mean"] == pytest.approx(0.75)
    assert stats["variance"] == pytest.approx(0.0625)             # mean of (±0.25)^2
    assert stats["win_rate"] == 1.0
    assert stats["action_freq"]["raise"] == 1.0                     # A only acts in the even hands.


def test_ties_do_not_count_as_wins():
    # Two always-check bots reach a showdown every hand: A wins 1 chip, loses 1, or splits the pot (0).
    stats = evaluate(CallBot("leduc"), CallBot("leduc"), "leduc", num_hands=400, record_hands=400)
    rewards = np.array([h["reward"][0] for h in stats["hands_log"]])
    assert set(rewards.tolist()) <= {-1, 0, 1} and (rewards == 0).any()
    assert stats["win_rate"] == (rewards > 0).mean()                # Split pots are not wins.
    assert stats["mean"] == pytest.approx(rewards.mean())
