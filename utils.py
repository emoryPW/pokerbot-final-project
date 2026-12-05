"""Convert between card IDs and card strings.

Each card has an ID from 0 to 51, which means that card = rank_idx * 4 + suit_idx

Ranks: 2 3 4 5 6 7 8 9 T J Q K A -> indices 0 to 12
Suits: c d h s -> indices 0 to 3 (clubs, diamonds, hearts, spades)

Card strings use the usual rank + suit notation, like "As" means the ace of spades, and "Td" means the ten of diamonds.
"""

RANKS = "23456789TJQKA"
SUITS = "cdhs"


def card_rank(card: int) -> int:
    return card // 4


def card_suit(card: int) -> int:
    return card % 4


def card_to_str(card: int) -> str:
    return RANKS[card // 4] + SUITS[card % 4]


def str_to_card(s: str) -> int:
    return RANKS.index(s[0]) * 4 + SUITS.index(s[1])


def cards_to_str(cards) -> str:
    return "".join(card_to_str(c) for c in cards)


class Error(Exception):
    def __init__(self, ErrorInfo):
        self.ErrorInfo = ErrorInfo

    def __str__(self):
        return self.ErrorInfo
