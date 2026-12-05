# A Poker Bot for Limit Texas Hold'em Trained with DQN

We wrote a two-player Limit Texas Hold'em environment and a DQN agent from scratch in Python (PyTorch for the network only, no poker or RL libraries). The question we wanted to answer: **does DQN learn to play well in general, or does it only learn to exploit the opponent it trained against?**

Following our instructor's advice, we first built and trained on **Leduc Hold'em**, a small poker game, to debug the environment, encoding and training. Once that worked, we ran the main experiments on **heads-up Limit Hold'em**.

## Files

| File | What it does |
|---|---|
| `env.py` | Game rules (dealing, betting, showdown, payoffs, hand history) for Leduc and Limit Hold'em, and the referee `EnvAgent` that runs a hand between two bots |
| `hand_eval.py` | Hand ranking (best five of seven cards for Hold'em; pairs and high card for Leduc) |
| `encoder.py` | Turns what a player can see into a fixed-length vector, with a legal-action mask |
| `bot.py` | Player interface (`BaseBot`) and the DQN player |
| `baseline_bots.py` | Random, always-call and rule-based players |
| `dqn.py` | Q-network, replay buffer, target network and DQN update |
| `train.py` | Training against a baseline, naive self-play, or an opponent pool |
| `eval.py` | Plays two bots against each other: win rate, mean and variance of the net gain per hand, action frequencies, hand histories |
| `plot.py` | Training curves from the training logs |
| `analyze_hands.py` | How an agent bets by hand strength, possible bluffs, and where chips are won or lost |
| `play.py` | Play against a saved agent in the terminal |
| `tests/` | Unit tests for the rules, hand ranking, evaluation, encoding and DQN (29 tests) |
| `runs/` | Training logs, checkpoints, curves and evaluation results of our experiments |

## Setup

Python 3.10 or newer (we used 3.12), plus:

```bash
pip install numpy torch matplotlib pytest
```

Everything runs on a CPU. Run the commands below from the project folder.

## Usage

Run the tests:

```bash
python -m pytest -q tests
```

Train (outputs go to `--work_dir`, by default `runs/<game>_dqn_vs_<opponent>`):

```bash
python train.py --game leduc --opponent rule --episodes 20000
python train.py --game limit_holdem --opponent random --episodes 500000
python train.py --game limit_holdem --opponent self --episodes 500000
python train.py --game limit_holdem --opponent pool --episodes 500000
```

`--opponent` can be `random`, `call` or `rule` (a baseline), `self` (naive self-play against a frozen copy of the learner, synced every `--sync_interval` hands) or `pool` (a pool of the learner's previous versions; a snapshot is added every `--pool_interval` hands and each hand uses a random one).

Evaluate a model against a baseline, plot training curves, look at its betting, or play against it:

```bash
python eval.py --game limit_holdem --a runs/limit_holdem_20261110_184645/train_pool/qnet_final.pt --b rule
python plot.py runs/limit_holdem_20261110_184645/train_self runs/limit_holdem_20261110_184645/train_pool --out compare.png
python analyze_hands.py runs/limit_holdem_20261110_184645/train_rule/qnet_final.pt --opponent random
python play.py --model runs/limit_holdem_20261110_184645/train_pool/qnet_final.pt
```

## Design

- **Games.** Leduc: six cards (J, Q, K in two suits), one hole card each, one board card, ante 1, bets of 2 then 4, at most 2 raises per round. Limit Hold'em: small blind 1, big blind 2, bets of 2 (preflop, flop) and 4 (turn, river), at most 3 raises preflop and 4 after. The button alternates every hand.
- **Actions.** Fold, call (check when nothing is owed) and raise (bet when nothing is owed). Illegal actions are masked out when the agent picks an action and in the DQN target.
- **State.** Only what the player can see: its hole cards, the board, both players' actions in each round, position, pot, contributions, the amount to call and the raise count (83 numbers for Leduc, 469 for Hold'em).
- **DQN.** A 128x128 MLP outputs one Q-value per action. Replay buffer of 200,000 transitions, batch size 128, Adam with learning rate 1e-4, MSE loss, discount 1, target network copied every 1,000 updates, fixed epsilon 0.1. The reward is the net chips won in the hand (in antes for Leduc, big blinds for Hold'em), given at the end of the hand.

## Results

All values are the mean net gain per hand of the row agent, over 10,000 evaluation hands. Each setting was trained once with one random seed.

### Leduc Hold'em (20,000 training hands, in antes)

| Agent | vs Random | vs Rule-Based |
|---|---:|---:|
| DQN trained against Random | +1.93 | -1.03 |
| DQN trained against Rule-Based | -0.50 | +0.63 |

The rule-based bot wins +0.80 per hand against the random bot.

### Limit Hold'em (500,000 training hands, in big blinds)

| Agent | vs Random | vs Rule-Based |
|---|---:|---:|
| DQN trained against Random | +3.19 | -1.05 |
| DQN trained against Rule-Based | -0.08 | +0.55 |
| DQN with naive self-play | +0.60 | -0.10 |
| DQN with opponent pool | +0.87 | -0.03 |

The rule-based bot wins +0.10 per hand against the random bot. Training curves are in `runs/limit_holdem_20261110_184645/curves_baselines.png` and `curves_self_vs_pool.png`; on our laptop each Hold'em run took about 20 to 30 minutes (two runs at a time).

### What we found

- **Agents trained against one baseline only learn to exploit that baseline.** In both games, the agent beats the opponent it trained against and does badly against the other one.
- **Self-play and the opponent pool give more balanced agents.** Both beat the random bot and roughly break even against the rule-based bot. The pool agent is slightly better against both, but with one seed per setting this gap may be noise.
- **Self-play vs pool during training.** The pool agent's result against the rule-based bot improved steadily from about -0.6 to about 0 big blinds per hand; the self-play agent stayed around 0 and moved up and down. Both gave up part of their early edge against the random bot.
- **Agents trained against a baseline stop improving early** (the rule-trained agent after about 50,000 hands).
- **Win rate can be misleading.** The random-trained agent wins 80.5% of Hold'em hands against the rule-based bot but still loses 1.05 big blinds per hand: it wins many small pots and loses big ones.

### Hand analysis

`analyze_hands.py` labels each decision with the rule-based bot's hand-strength heuristic (weak, medium, strong) and counts a raise with a weak hand as a possible bluff. Outputs are in `runs/limit_holdem_20261110_184645/results/hand_analysis_vs_rule.txt` and `hand_analysis_vs_random.txt` (2,000 hands per matchup).

- **Random-trained agent:** it never folds to a bet and raises 60-76% of the time with any hand. Against the random bot this works, because the random bot often folds (it gave up in 1,708 of 2,000 hands). The rule-based bot keeps playing with good hands, and the agent loses 6.6 big blinds per showdown (513 showdowns, -3,392 big blinds in total).
- **Rule-trained agent:** it raises a lot and folds when the opponent raises back, which is right against the rule-based bot, since that bot only raises with strong hands. The random bot raises with anything, so the agent folds far more often against it (685 of 2,000 hands, -2,079 big blinds in total).
- **Self-play and pool agents:** they raise more often with stronger hands (23-33% with weak hands, 49-56% with medium ones) and still bluff in 26-29% of hands. Against the rule-based bot they lose at showdowns but win when it folds, which roughly cancels out.

So the baseline-trained agents did not learn to play poker in general: each learned a shortcut that only works against the opponent it saw.

## Limitations

- DQN always picks the action with the highest Q-value, so the agent's strategy is deterministic and can be exploited by an opponent that learns its patterns.
- We only evaluate against two simple baselines; we do not measure how close the agents are to an optimal strategy.
- The "bluff" count uses a simple hand-strength heuristic, not the hand's real chance of winning.

## Contributions

- **Partner J:** game environment (Leduc and Limit Hold'em rules, dealing, betting, hand ranking, payoffs, hand history), state encoding and illegal-action masking, the opponent-pool training experiment, and unit tests for the game rules.
- **Partner X:** Random and Rule-Based players, the evaluation function, the Q-network, replay buffer, target network and DQN update, the naive self-play experiment, the terminal play mode, and unit tests for the evaluation calculations.
- **Together:** the player interface and game state format, the training setup, the cross-play experiments, the interpretation of results, this README and the demo video.
