"""Turn a play request into a fixed-length vector.

Only include information the player can see.

The vector has four parts:
    [cards | betting history | game details | legal action mask]

1. Cards:
   Use separate channels for hole cards, each batch of board cards,
   all board cards, and all known cards.
   Each channel is a 0/1 vector with one entry per card in the deck:
   52 entries for Hold'em or 6 for Leduc.

2. Betting history:
   Reserve num_rounds * slots * 6 entries.
   Store actions in order within each round. Each action uses a one-hot
   vector: [my fold/call/raise, opponent's fold/call/raise].

3. Game details:
   Include whether I have the button, a one-hot round indicator,
   and scaled values for the pot, both players' contributions,
   the amount to call, and the number of raises this round.

4. Legal action mask:
   Three entries showing whether fold, call, and raise are allowed.
"""

import numpy as np

from env import GAME_CONFIGS, NUM_ACTIONS


class StateEncoder:
    def __init__(self, game):
        cfg = GAME_CONFIGS[game]
        self.cfg = cfg
        self.deck_index = {c: i for i, c in enumerate(cfg["deck"])}
        self.deck_size = len(cfg["deck"])
        self.num_rounds = len(cfg["raise_sizes"])
        # Number of cards in each batch of board cards.
        self.board_counts = [n for n in cfg["board_cards"] if n > 0]
        self.num_card_channels = 1 + len(self.board_counts) + 2

        # Leave room for an opening check/call, all raises, and a final call.
        self.slots = max(cfg["max_raises"]) + 2

        # Use a conservative upper bound on one player's contribution for scaling.
        self.max_contrib = cfg["ante"] + cfg["big_blind"] + sum(
            size * (n + 1) for size, n in zip(cfg["raise_sizes"], cfg["max_raises"]))
        self.max_raise_size = max(cfg["raise_sizes"])

        self.card_dim = self.num_card_channels * self.deck_size
        self.history_dim = self.num_rounds * self.slots * 2 * NUM_ACTIONS
        self.scalar_dim = 1 + self.num_rounds + 5
        self.state_dim = self.card_dim + self.history_dim + self.scalar_dim + NUM_ACTIONS

    @staticmethod
    def legal_mask(request):
        mask = np.zeros(NUM_ACTIONS, dtype=bool)
        mask[request["legal_actions"]] = True
        return mask

    def encode(self, request):
        me = request["your_id"]
        cfg = self.cfg
        x = np.zeros(self.state_dim, dtype=np.float32)

        # Part 1: Mark the cards in each channel.
        def put_cards(channel, cards):
            base = channel * self.deck_size
            for c in cards:
                x[base + self.deck_index[c]] = 1.0

        hole, board = request["hole_cards"], request["board"]
        put_cards(0, hole)
        offset = 0
        for k, n in enumerate(self.board_counts):
            put_cards(1 + k, board[offset:offset + n])
            offset += n
        put_cards(1 + len(self.board_counts), board)
        put_cards(2 + len(self.board_counts), list(hole) + list(board))

        # Part 2: Record who took each action in order.
        base = self.card_dim
        slot_used = [0] * self.num_rounds
        for h in request["history"]:
            r = h["round"]
            k = slot_used[r]
            if k >= self.slots:
                continue
            slot_used[r] += 1
            who = 0 if h["player"] == me else 1
            x[base + ((r * self.slots + k) * 2 + who) * NUM_ACTIONS + h["action"]] = 1.0

        # Part 3: Add position, round, and scaled betting amounts.
        base = self.card_dim + self.history_dim
        r = request["round"]
        opp = 1 - me
        x[base] = 1.0 if request["button"] == me else 0.0
        x[base + 1 + r] = 1.0
        s = base + 1 + self.num_rounds
        x[s] = request["pot"] / (2 * self.max_contrib)
        x[s + 1] = request["contrib"][me] / self.max_contrib
        x[s + 2] = request["contrib"][opp] / self.max_contrib
        x[s + 3] = request["to_call"] / self.max_raise_size
        x[s + 4] = request["raises_this_round"] / max(1, cfg["max_raises"][r])

        # Part 4: Mark which actions are currently allowed.
        x[base + self.scalar_dim:] = self.legal_mask(request)
        return x