"""Baseline players: RandomBot, CallBot, and RuleBot."""

import numpy as np

from bot import BaseBot
from env import CALL, FOLD, RAISE
from hand_eval import TWO_PAIR, evaluate_holdem
from utils import card_rank, card_suit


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
            if request["round"] == 0:
                strength = self._preflop_strength(request["hole_cards"])
            else:
                strength = self._postflop_strength(request["hole_cards"], request["board"])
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

    @staticmethod
    def _preflop_strength(hole):
        """Hold'em before the flop, using only the two hole cards.
        Rank indices: 2=0, ..., T=8, J=9, Q=10, K=11, A=12.
        """
        r1, r2 = sorted((card_rank(c) for c in hole), reverse=True)
        suited = card_suit(hole[0]) == card_suit(hole[1])
        if r1 == r2:
            return 2 if r1 >= 5 else 1                 # 77 or better is strong, smaller pairs are medium.
        if r1 == 12 and r2 >= 9:                       # AJ or better
            return 2
        if r2 >= 8 or r1 == 12:                        # Both cards T or higher, or any ace
            return 1
        if suited and r1 - r2 <= 2 and r2 >= 3:        # Suited connectors or one-gappers, 5 or higher
            return 1
        return 0

    @staticmethod
    def _postflop_strength(hole, board):
        """Hold'em after the flop: compare the best hand with the board alone.
        If the hole cards do not improve the board's hand category, the hand is weak.
        """
        cat_all = evaluate_holdem(list(hole) + list(board))[0]
        cat_board = evaluate_holdem(list(board))[0]
        if cat_all <= cat_board:
            return 0
        if cat_all >= TWO_PAIR:
            return 2
        return 1

BASELINE_BOTS = {
    "random": RandomBot,
    "call": CallBot,
    "rule": RuleBot,
}