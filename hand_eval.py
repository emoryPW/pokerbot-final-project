"""Evaluate poker hands.

evaluate_holdem(cards): Evaluate the best five-card hand from the available
    cards. Return a tuple that can be compared directly:
    (hand category, ranks used to break ties...).
    Larger tuples represent stronger hands. Equal tuples mean a tie.
    This function is not implemented yet.

evaluate_leduc(hole, board): A pair with the board beats an unpaired hand.
    Otherwise, compare the players' hole card ranks.
"""

from collections import Counter

from utils import card_rank, card_suit

# Hand category higher means stronger.
HIGH_CARD, PAIR, TWO_PAIR, TRIPS, STRAIGHT, FLUSH, FULL_HOUSE, QUADS, STRAIGHT_FLUSH = range(9)
CATEGORY_NAMES = ["high_card", "pair", "two_pair", "trips", "straight",
                  "flush", "full_house", "quads", "straight_flush"]

ACE = 12


def _straight_high(rank_set):
    """Return the top rank index of the highest straight, or -1 if none exists.
    An ace can also count as low in an A2345 straight.
    """
    for high in range(ACE, 3, -1):
        if all((high - k) in rank_set for k in range(5)):
            return high
    if {ACE, 0, 1, 2, 3} <= rank_set:
        return 3  # 5 high flush
    return -1


def evaluate_holdem(cards):
    # TODO
    pass


def evaluate_leduc(hole, board):
    """Evaluate a Leduc hand: one hole card and zero or one board card.
    A pair beats an unpaired hand. Otherwise, compare hole card ranks.
    """
    h = card_rank(hole[0])
    if board and card_rank(board[0]) == h:
        return (PAIR, h)
    return (HIGH_CARD, h)


def evaluate(game_evaluator: str, hole, board):
    if game_evaluator == "holdem":
        return evaluate_holdem(list(hole) + list(board))
    if game_evaluator == "leduc":
        return evaluate_leduc(hole, board)
    raise ValueError(f"unknown evaluator {game_evaluator}")
