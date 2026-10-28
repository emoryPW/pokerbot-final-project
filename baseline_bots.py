"""Baseline players: RandomBot, CallBot, and RuleBot."""

import numpy as np

from bot import BaseBot
from env import CALL, FOLD, RAISE
from utils import card_rank


class RandomBot(BaseBot):
    """Choose uniformly at random from the legal actions."""

    def _handle_play(self, request):
        return int(np.random.choice(request["legal_actions"]))


class CallBot(BaseBot):
    """Always check or call.

    Used to test whether DQN can learn to value bet against
    an opponent that never folds.
    """

    def _handle_play(self, request):
        return CALL


class RuleBot(BaseBot):
    """Choose actions using a simple hand-strength heuristic.

    Strength 2: Raise if allowed; otherwise, check or call.
    Strength 1: Check or call.
    Strength 0: Check if possible; otherwise, fold.
    """

    def _handle_play(self, request):
        if self.game == "leduc":
            strength = self._leduc_strength(request)
        else:
            # TODO
            pass
        legal = request["legal_actions"]
        if strength >= 2 and RAISE in legal:
            return RAISE
        if strength >= 1 or FOLD not in legal:
            return CALL
        return FOLD

    @staticmethod
    def _leduc_strength(request):
        # Rank indices: J=9, Q=10, K=11.
        h = card_rank(request["hole_cards"][0])
        board = request["board"]

        if not board:
            return 2 if h == 11 else (1 if h == 10 else 0)

        if card_rank(board[0]) == h:
            return 2

        return 1 if h == 11 else 0

BASELINE_BOTS = {
    "random": RandomBot,
    "call": CallBot,
    "rule": RuleBot,
}