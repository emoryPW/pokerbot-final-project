"""Two player limit poker environment and referee.

LimitPokerEnv: Handles dealing, betting, hand evaluation, payoffs, and
    hand histories. Supports both heads-up Limit Hold'em (limit_holdem)
    and Leduc Hold'em (leduc) through GAME_CONFIGS.
EnvAgent: Sends requests to two bots, advances the environment, and
    collects trajectories for training.

Both games use three actions:
    0 = fold   (only legal when facing a bet)
    1 = call   (call when facing a bet; otherwise, check)
    2 = raise  (bet if no bet is outstanding; otherwise, raise.
                Not allowed once the round's raise limit is reached.)
"""

import copy
import random
from typing import List

from hand_eval import evaluate
from utils import Error, cards_to_str, str_to_card

FOLD, CALL, RAISE = 0, 1, 2
NUM_ACTIONS = 3
ACTION_NAMES = ["fold", "call", "raise"]
ACTION_CHARS = "fcr" 


GAME_CONFIGS = {
    # Leduc: six cards (two each of J, Q, K), one hole card per player,
    # and one board card dealt before the second round.
    "leduc": {
        "name": "leduc",
        "deck": [str_to_card(s) for s in ("Jh", "Js", "Qh", "Qs", "Kh", "Ks")],
        "num_hole": 1,
        "board_cards": [0, 1],             # Board cards dealt at the start of each round.
        "ante": 1,
        "small_blind": 0,
        "big_blind": 0,
        "raise_sizes": [2, 4],             # Fixed raise increment for each round.
        "max_raises": [2, 2],              
        "first_to_act": ["button", "button"],
        "evaluator": "leduc",
        "unit": 1,                         # Normalize rewards
    },

    # Heads-up Limit Hold'em, Chip amounts are scaled to SB=1 and BB=2.
    "limit_holdem": {
        "name": "limit_holdem",
        "deck": list(range(52)),
        "num_hole": 2,
        "board_cards": [0, 3, 1, 1],       # preflop / flop / turn / river
        "ante": 0,
        "small_blind": 1,
        "big_blind": 2,
        "raise_sizes": [2, 2, 4, 4],       # small bet b = 1BB, big bet = 2BB
        "max_raises": [3, 4, 4, 4],         
        "evaluator": "holdem",
         # The button which is the small bet acts first preflop; the other player acts first afterward.
        "first_to_act": ["button", "other", "other", "other"],  
        "unit": 2,                  # Normalize rewards by one big blind
    },
}


class LimitPokerEnv():
    '''
    Usage:
    Step1 Call LimitPokerEnv(game) to create an instance
    Step2 Call reset(config) to start a hand, config = {"seed": int, "button": 0/1}
    Step3 Call step({"player": pid, "action": a}) until env.done
    At the end, env.reward contains each player's net chip gain: {0: net_gain_0, 1: net_gain_1}
    The two rewards sum to zero.
    '''
    def __init__(self, game="limit_holdem"):
        if game not in GAME_CONFIGS:
            raise ValueError(f"unknown game {game}")
        self.game = game
        self.cfg = GAME_CONFIGS[game]
        self.num_rounds = len(self.cfg["raise_sizes"])
        self.rng = random.Random()
        self.done = True
        self.game_state_info = "Init"

    def reset(self, config={}):
        cfg = self.cfg
        if config.get("seed") is not None:
            self.rng.seed(config["seed"])
        self.button = int(config.get("button", 0))

        deck = list(cfg["deck"])
        self.rng.shuffle(deck)
        nh = cfg["num_hole"]
        self.hole_cards = [deck[0:nh], deck[nh:2 * nh]]   # Indexed by player ID
        self._deck_rest = deck[2 * nh:]
        self.board = []

        self.round = 0
        self.contrib = [cfg["ante"], cfg["ante"]]         # Total chips contributed this hand
        self.bets = [0, 0]                                # Chips bet this round, including blinds
        self._post(self.button, cfg["small_blind"])       # The button is the SB in heads-up play.
        self._post(1 - self.button, cfg["big_blind"])
        self.raises = 0                                   # Number of RAISE actions this round.
        self.acted = [False, False]                       # Whether each player has acted

        self.history = []        # [{"player", "round", "action"}]
        self.folded = None
        self.showdown = False
        self.reward = None
        self.done = False
        self.game_state_info = "Running"

        self._deal_board()
        self.current_player = self._first_to_act()
        return self._get_obs(self.current_player)

    def step(self, response):
        if self.done:
            raise Error("Game Fault: hand already finished")
        pid = response["player"]
        action = response["action"]
        if pid != self.current_player:
            raise Error(f"Player {pid}: NOT YOUR TURN (current={self.current_player})")
        if action not in self.legal_actions():
            raise Error(f"Player {pid}: ILLEGAL ACTION {action}, legal={self.legal_actions()}")

        self.history.append({"player": pid, "round": self.round, "action": int(action)})
        opp = 1 - pid

        if action == FOLD:
            self.folded = pid
            self._end_hand(winner=opp)
            return {}

        to_call = self.bets[opp] - self.bets[pid]
        if action == CALL:
            self._post(pid, to_call)
            self.acted[pid] = True
            if self.acted[opp]:          # Both players have acted and their bets are equal.
                self._next_round()
            else:
                self.current_player = opp
        else:  # RAISE
            self._post(pid, to_call + self.cfg["raise_sizes"][self.round])
            self.raises += 1
            self.acted[pid] = True
            self.acted[opp] = False      # The opponent must respond to the raise.
            self.current_player = opp

        if self.done:
            return {}
        return self._get_obs(self.current_player)

    def legal_actions(self):
        if self.done:
            return []
        pid = self.current_player
        to_call = self.bets[1 - pid] - self.bets[pid]
        actions = []
        if to_call > 0:
            actions.append(FOLD)
        actions.append(CALL)
        if self.raises < self.cfg["max_raises"][self.round]:
            actions.append(RAISE)
        return actions

    def _get_obs(self, pid):
        """Return what player pid can see, excluding the opponent's hole cards."""
        return {
            pid: {
                "your_id": pid,
                "button": self.button,
                "round": self.round,
                "hole_cards": list(self.hole_cards[pid]),
                "board": list(self.board),
                "history": copy.deepcopy(self.history),
                "bets": list(self.bets),
                "contrib": list(self.contrib),
                "pot": sum(self.contrib),
                "to_call": self.bets[1 - pid] - self.bets[pid],
                "raises_this_round": self.raises,
                "legal_actions": self.legal_actions() if pid == self.current_player else [],
            }
        }

    def hand_record(self):
        """Return a full hand record, including both players' hole cards.
        Used for logging and debugging. 
        """
        rounds = [""] * (self.round + 1)
        for h in self.history:
            rounds[h["round"]] += ACTION_CHARS[h["action"]]
        return {
            "game": self.game,
            "button": self.button,
            "hole_cards": [cards_to_str(h) for h in self.hole_cards],
            "board": cards_to_str(self.board),
            "betting": "/".join(rounds),
            "contrib": list(self.contrib),
            "folded": self.folded,
            "showdown": self.showdown,
            "reward": dict(self.reward) if self.reward is not None else None,
        }

    # internal helpers
    def _post(self, pid, amount):
        self.bets[pid] += amount
        self.contrib[pid] += amount

    def _first_to_act(self):
        who = self.cfg["first_to_act"][self.round]
        return self.button if who == "button" else 1 - self.button

    def _deal_board(self):
        n = self.cfg["board_cards"][self.round]
        self.board += self._deck_rest[:n]
        self._deck_rest = self._deck_rest[n:]

    def _next_round(self):
        if self.round == self.num_rounds - 1:
            self._showdown()
            return
        self.round += 1
        self.bets = [0, 0]
        self.raises = 0
        self.acted = [False, False]
        self._deal_board()
        self.current_player = self._first_to_act()

    def _showdown(self):
        self.showdown = True
        ev = self.cfg["evaluator"]
        s0 = evaluate(ev, self.hole_cards[0], self.board)
        s1 = evaluate(ev, self.hole_cards[1], self.board)
        if s0 > s1:
            self._end_hand(winner=0)
        elif s1 > s0:
            self._end_hand(winner=1)
        else:
            self._end_hand(winner=None)

    def _end_hand(self, winner):
        pot = sum(self.contrib)
        if winner is None:            # Split the pot equally on a tie.
            gains = [pot / 2, pot / 2]
        else:
            gains = [0, 0]
            gains[winner] = pot
        self.reward = {p: gains[p] - self.contrib[p] for p in (0, 1)}
        self.done = True
        self.game_state_info = "Finished"


class EnvAgent:
    """Act as the referee between two bots and advance LimitPokerEnv.

    Each request contains only information visible to the receiving player.
    """

    def __init__(self, bots: List, game="limit_holdem"):
        if len(bots) != 2:
            raise ValueError("Need exactly 2 bots.")
        self.bots = bots
        self.game = game
        self.env = LimitPokerEnv(game)

    # play one hand
    def run_episode(self, seed=None, button=0, record=True, verbose=False):
        """
        Returns:
            trajectories: [traj_p0, traj_p1], where each step contains
                {"state", "legal_mask", "action"}.
                Both lists stay empty when record=False, which speeds up evaluation.
            reward: {0: net_chip_gain_0, 1: net_chip_gain_1}
        """
        self.env.reset({"seed": seed, "button": button})

        # 1. dealing
        self._simulate_deal_phase()

        # 2. betting rounds
        trajectories = [[], []]
        while not self.env.done:
            pid = self.env.current_player
            bot = self.bots[pid]

            request = self._build_play_request(pid)
            action = bot.handle_request(request)

            if record:
                # Store copies so later changes by the bot do not affect the record.
                trajectories[pid].append({
                    "state": bot.get_state().copy(),
                    "legal_mask": bot.get_legal_mask().copy(),
                    "action": int(action),
                })

            self.env.step({"player": pid, "action": action})

        if verbose:
            print(f"[hand done] {self.env.hand_record()}")
        return trajectories, dict(self.env.reward)

    def _simulate_deal_phase(self):
        for pid, bot in enumerate(self.bots):
            request = {
                "stage": "deal",
                "your_id": pid,
                "hole_cards": list(self.env.hole_cards[pid]),
                "global": {"game": self.game, "button": self.env.button},
            }
            response = bot.handle_request(request)
            if response is not None:
                print(f"Warning: Bot {pid} should return None in 'deal' stage.")

    def _build_play_request(self, pid):
        req = {"stage": "play", "global": {"game": self.game, "button": self.env.button}}
        req.update(self.env._get_obs(pid)[pid])
        return req