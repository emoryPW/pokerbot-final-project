"""Evaluate poker hands.

evaluate_holdem(cards): Evaluate the best five-card hand from the available
    cards. Return a tuple that can be compared directly:
    (hand category, ranks used to break ties...).
    Larger tuples represent stronger hands. Equal tuples mean a tie.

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
    ranks = [card_rank(c) for c in cards]

    # Flush and straight flush
    flush = None
    suit_counts = Counter(card_suit(c) for c in cards)
    for suit, cnt in suit_counts.items():
        if cnt >= 5:
            suited_ranks = sorted((card_rank(c) for c in cards if card_suit(c) == suit), reverse=True)
            sf_high = _straight_high(set(suited_ranks))
            if sf_high >= 0:
                return (STRAIGHT_FLUSH, sf_high)
            flush = (FLUSH,) + tuple(suited_ranks[:5])

    # Group the cards by rank.
    counts = Counter(ranks)
    quads = sorted((r for r, c in counts.items() if c == 4), reverse=True)
    trips = sorted((r for r, c in counts.items() if c == 3), reverse=True)
    pairs = sorted((r for r, c in counts.items() if c == 2), reverse=True)

    def kickers(exclude, n):
        """The n highest ranks that are not in exclude."""
        return tuple(sorted((r for r in ranks if r not in exclude), reverse=True)[:n])

    if quads:
        q = quads[0]
        return (QUADS, q) + kickers({q}, 1)

    if trips and (len(trips) >= 2 or pairs):
        t = trips[0]
        # A second set of trips can also be used as the pair.
        p = max(trips[1:] + pairs)
        return (FULL_HOUSE, t, p)

    if flush is not None:
        return flush

    st_high = _straight_high(set(ranks))
    if st_high >= 0:
        return (STRAIGHT, st_high)

    if trips:
        t = trips[0]
        return (TRIPS, t) + kickers({t}, 2)

    if len(pairs) >= 2:
        p1, p2 = pairs[0], pairs[1]
        return (TWO_PAIR, p1, p2) + kickers({p1, p2}, 1)

    if pairs:
        p = pairs[0]
        return (PAIR, p) + kickers({p}, 3)

    return (HIGH_CARD,) + kickers(set(), 5)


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
