"""Local, single-player browser demo. Run python web.py."""
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from bot import load_dqn_bot
from env import LimitPokerEnv, ACTION_NAMES, GAME_CONFIGS
from utils import card_to_str

ROOT = Path(__file__).resolve().parent
RUNS = {'leduc': 'leduc_20261028_132446', 'limit_holdem': 'limit_holdem_20261110_184645'}
MODELS = {f'{game}:{p.parent.name.removeprefix("train_")}': p
          for game, run in RUNS.items()
          for p in sorted((ROOT / 'runs' / run).glob('train_*/qnet_final.pt'))}
ROUNDS = {'leduc': ['Round 1', 'Round 2'], 'limit_holdem': ['Preflop', 'Flop', 'Turn', 'River']}

class Game:
    def __init__(self):
        self.bot = None
        self.model = None
        self.hand = 0
        self.total = 0
        self.env = None
        self.decisions = []
        self.completed = []

    def start(self, model):
        if model not in MODELS:
            raise ValueError('Unknown model')
        self.bot = load_dqn_bot(str(MODELS[model]))
        self.model = model
        self.env = LimitPokerEnv(self.bot.game)
        self.hand = 0
        self.total = 0
        self.completed = []
        self.next_hand()

    def next_hand(self):
        if self.env is None or not self.env.done:
            raise ValueError('Finish the current hand first')
        self.hand += 1
        self.decisions = []
        self.env.reset({'button': self.hand % 2})
        self.bot.handle_request({'stage': 'deal', 'your_id': 1, 'hole_cards': list(self.env.hole_cards[1]), 'global': {'game': self.bot.game, 'button': self.env.button}})
        self.advance()

    def advance(self):
        e = self.env
        while not e.done and e.current_player == 1:
            req = {'stage': 'play', 'global': {'game': self.bot.game, 'button': e.button}, **e._get_obs(1)[1]}
            action = self.bot.handle_request(req)
            self.decisions.append({'round': ROUNDS[e.game][e.round], 'action': ACTION_NAMES[action], 'q': self.bot.q_values().tolist(), 'legal': list(req['legal_actions'])})
            e.step({'player': 1, 'action': action})
        if e.done:
            self.total += e.reward[0] / e.cfg['unit']
            self.completed.append({'hand': self.hand, 'reward': e.reward[0] / e.cfg['unit'], 'total': self.total, 'actions': [sum(h['player'] == 1 and h['action'] == a for h in e.history) for a in range(3)]})

    def act(self, action):
        if self.env is None or self.env.done or self.env.current_player != 0 or type(action) is not int or action not in self.env.legal_actions():
            raise ValueError('Illegal action')
        self.env.step({'player': 0, 'action': action})
        self.advance()

    def state(self):
        e = self.env
        if e is None:
            return {'models': list(MODELS), 'started': False}
        unit = e.cfg['unit']
        cards = lambda cs: [card_to_str(c) for c in cs]
        return {'models': list(MODELS), 'started': True, 'model': self.model, 'game': e.game, 'unit_name': 'BB' if e.game == 'limit_holdem' else 'ante', 'num_hole': e.cfg['num_hole'], 'num_board': sum(e.cfg['board_cards']), 'raise_count': e.raises, 'raise_cap': e.cfg['max_raises'][e.round], 'hand': self.hand, 'total': self.total, 'button': e.button, 'round': ROUNDS[e.game][e.round], 'player': cards(e.hole_cards[0]), 'opponent': cards(e.hole_cards[1]) if e.done else [], 'board': cards(e.board), 'pot': sum(e.contrib)/unit, 'contrib': [x/unit for x in e.contrib], 'to_call': (e.bets[1]-e.bets[0])/unit if not e.done else 0, 'raise_by': e.cfg['raise_sizes'][e.round]/unit, 'legal': e.legal_actions(), 'done': e.done, 'reward': e.reward[0]/unit if e.done else None, 'showdown': e.showdown, 'history': [{'who': 'You' if h['player']==0 else 'AI', 'round': ROUNDS[e.game][h['round']], 'action': ACTION_NAMES[h['action']]} for h in e.history], 'decisions': self.decisions if e.done else [], 'state_dim': self.bot.encoder.state_dim, 'completed': self.completed}

game = Game()
lock = Lock()
class Handler(BaseHTTPRequestHandler):
    def send(self, status, data, mime='application/json'):
        if mime == 'application/json': data = json.dumps(data).encode()
        self.send_response(status)
        self.send_header('Content-Type', mime)
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(data)
    def do_GET(self):
        if self.path == '/':
            self.send(200, (ROOT/'web_demo.html').read_bytes(), 'text/html; charset=utf-8')
        elif self.path == '/api/research':
            data = {}
            for variant, run in RUNS.items():
                rows = []
                for model in ('random', 'rule', 'self', 'pool'):
                    row = {'model': model}
                    for opponent in ('random', 'rule'):
                        p = ROOT / 'runs' / run / 'results' / f'train_{model}_test_{opponent}.json'
                        if p.exists():
                            stats = json.loads(p.read_text())['stats']
                            row[opponent] = {k: stats[k] for k in ('mean', 'win_rate', 'hands')}
                    if len(row) > 1: rows.append(row)
                data[variant] = rows
            self.send(200, data)
        elif self.path == '/api/state':
            with lock: self.send(200, game.state())
        else: self.send(404, {'error':'Not found'})
    def do_POST(self):
        try:
            size = int(self.headers.get('Content-Length', '0'))
            if not 0 <= size <= 4096: raise ValueError('Invalid request size')
            data = json.loads(self.rfile.read(size) or b'{}')
            with lock:
                if self.path == '/api/start': game.start(data.get('model'))
                elif self.path == '/api/next': game.next_hand()
                elif self.path == '/api/action': game.act(data.get('action'))
                else: self.send(404, {'error':'Not found'}); return
                self.send(200, game.state())
        except (ValueError, TypeError, KeyError) as exc:
            self.send(400, {'error':str(exc)})

if __name__ == '__main__':
    if not MODELS: raise SystemExit('No poker checkpoints found in runs/')
    print('Play poker at the http://127.0.0.1:8000')
    ThreadingHTTPServer(('127.0.0.1', 8000), Handler).serve_forever()
