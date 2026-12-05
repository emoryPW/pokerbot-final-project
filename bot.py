"""Bot interface and DQN-based player.

The referee sends requests to each bot through handle_request(request):
    stage == "deal": Store the hole cards and return None.
    stage == "play": Return an action (0 = fold, 1 = call, 2 = raise).

When recording trajectories, the referee also calls get_state() and
get_legal_mask() after the bot chooses an action.
"""

import numpy as np
import torch

from encoder import StateEncoder


class BaseBot:
    def __init__(self, game="limit_holdem"):
        self.game = game
        self.encoder = StateEncoder(game)
        self.my_id = None
        self.hole_cards = []
        self._request = None
        self._state = None
        self._mask = None

    # Main request interface: process a request and return a response.
    def handle_request(self, request: dict):
        stage = request["stage"]
        if stage == "deal":
            return self._handle_deal(request)
        elif stage == "play":
            self._request = request
            self._state = None
            self._mask = None
            return int(self._handle_play(request))
        else:
            return None

    def _handle_deal(self, request):
        self.my_id = request["your_id"]
        self.hole_cards = list(request["hole_cards"])
        return None

    def _handle_play(self, request):
        raise NotImplementedError

    # Encode only when needed, then cache the result for this request.
    def get_state(self):
        if self._state is None:
            self._state = self.encoder.encode(self._request)
        return self._state

    def get_legal_mask(self):
        if self._mask is None:
            self._mask = StateEncoder.legal_mask(self._request)
        return self._mask


class DQNBot(BaseBot):
    """Choose actions using a Q-network.
    Use e-greedy exploration during training and greedy selection
    during evaluation. Only legal actions can be selected.
    """

    def __init__(self, game="limit_holdem", q_net=None, device=None, epsilon=0.1, train=True):
        super().__init__(game)
        self.q_net = q_net
        self.device = torch.device(device) if device is not None else torch.device("cpu")
        self.epsilon = epsilon
        self.train = train

    def set_q_net(self, q_net):
        self.q_net = q_net

    def set_device(self, device):
        self.device = device if isinstance(device, torch.device) else torch.device(device)

    def _handle_play(self, request):
        mask = self.get_legal_mask()
        if self.train and np.random.rand() < self.epsilon:
            return int(np.random.choice(np.flatnonzero(mask)))
        return self.get_best_action()

    def q_values(self):
        state = torch.as_tensor(self.get_state(), device=self.device).unsqueeze(0)
        with torch.no_grad():
            return self.q_net(state)[0].cpu().numpy()

    def get_best_action(self):
        q = self.q_values()
        q[~self.get_legal_mask()] = -np.inf # never select all the illegal actions
        return int(np.argmax(q))


def load_dqn_bot(ckpt_path, device="cpu"):
    """Load a checkpoint and return a DQNBot in evaluation mode."""
    from dqn import QNet
    ckpt = torch.load(ckpt_path, map_location=device)
    cfg = ckpt["config"]
    q_net = QNet(cfg["state_dim"], cfg["num_actions"], tuple(cfg["hidden_sizes"])).to(device)
    q_net.load_state_dict(ckpt["model_state_dict"])
    q_net.eval()
    return DQNBot(game=cfg["game"], q_net=q_net, device=device, epsilon=0.0, train=False)
