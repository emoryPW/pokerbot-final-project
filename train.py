#!/usr/bin/env python3
"""Train a DQN bot against a chosen baseline bot.

--opponent can also be:
    self: naive self-play against a frozen copy of the learner,
          synced to the latest weights every --sync_interval hands.
    pool: play against a pool of the learner's previous versions. A snapshot
          is added every --pool_interval hands (all are kept), and each hand
          uses one snapshot chosen uniformly at random.
In both cases the opponent plays greedily, and evaluation is run against
both the random and rule baselines.
"""

import argparse
import copy
import json
import os
import random
import time
from collections import deque

import numpy as np
import torch

from baseline_bots import BASELINE_BOTS
from bot import DQNBot
from dqn import DQNLearner, QNet, ReplayBuffer, trajectory_to_transitions
from encoder import StateEncoder
from env import GAME_CONFIGS, NUM_ACTIONS, EnvAgent
from eval import evaluate

LEARNER_PID = 0
SELF_PLAY_OPPONENTS = ["self", "pool"]
SELF_PLAY_EVAL_OPPONENTS = ["random", "rule"]   # Baselines used for evaluation in self-play and pool training.


def log(path, message):
    print(message, flush=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(message + "\n")


def train(args):
    game = args.game
    unit = GAME_CONFIGS[game]["unit"]
    work_dir = args.work_dir or os.path.join("runs", f"{game}_dqn_vs_{args.opponent}")
    ckpt_dir = os.path.join(work_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    stdout_path = os.path.join(work_dir, "stdout.log")
    train_log = os.path.join(work_dir, "train_log.jsonl")
    eval_log = os.path.join(work_dir, "eval_log.jsonl")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)

    encoder = StateEncoder(game)
    config = vars(args).copy()
    config.update(work_dir=work_dir, state_dim=encoder.state_dim,
                  num_actions=NUM_ACTIONS, hidden_sizes=list(args.hidden_sizes),
                  start_time=time.strftime("%Y-%m-%d %H:%M:%S"))
    with open(os.path.join(work_dir, "train_config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)

    q_net = QNet(encoder.state_dim, NUM_ACTIONS, tuple(args.hidden_sizes)).to(device)
    learner = DQNLearner(q_net, lr=args.lr, gamma=args.gamma,
                         target_update=args.target_update, device=device)
    buffer = ReplayBuffer(args.buffer_capacity, encoder.state_dim, NUM_ACTIONS)
    learner_bot = DQNBot(game, q_net=q_net, device=device,
                         epsilon=args.epsilon, train=True)
    eval_bot = DQNBot(game, q_net=q_net, device=device, epsilon=0, train=False)

    def snapshot():
        """A greedy copy of the learner with its current weights."""
        net = copy.deepcopy(q_net)
        net.eval()
        return DQNBot(game, q_net=net, device=device, epsilon=0, train=False)

    pool = []
    if args.opponent == "self":
        opponent_bot = snapshot()
        eval_opponents = SELF_PLAY_EVAL_OPPONENTS
    elif args.opponent == "pool":
        pool.append(snapshot())          # Start with the untrained network.
        opponent_bot = pool[0]
        eval_opponents = SELF_PLAY_EVAL_OPPONENTS
    else:
        opponent_bot = BASELINE_BOTS[args.opponent](game)
        eval_opponents = [args.opponent]
    env = EnvAgent([learner_bot, opponent_bot], game=game)
    log(stdout_path, f"[INIT] dir={work_dir} game={game} opponent={args.opponent} device={device}")

    def save(path, ep):
        torch.save({"episode": ep, "model_state_dict": q_net.state_dict(),
                    "optimizer_state_dict": learner.optimizer.state_dict(),
                    "config": config}, path)

    def evaluate_baseline(ep):
        for name in eval_opponents:
            stats = evaluate(eval_bot, BASELINE_BOTS[name](game), game,
                             num_hands=args.eval_hands, seed=10**7)
            log(stdout_path, f"[EVAL][ep={ep}] opponent={name} mean={stats['mean']:+.4f} unit/hand "
                             f"var={stats['variance']:.4f} win_rate={stats['win_rate']:.3f}")
            record = {"episode": ep, "opponent": name,
                      **{k: v for k, v in stats.items() if k != "hands_log"}}
            with open(eval_log, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

    rewards = deque(maxlen=args.print_interval)
    actions = np.zeros(NUM_ACTIONS, dtype=np.int64)
    losses, q_values = [], []
    last_print = time.time()

    for ep in range(1, args.episodes + 1):
        if ep % args.eval_interval == 0:
            evaluate_baseline(ep)

        if args.opponent == "pool":
            env.bots[1] = pool[np.random.randint(len(pool))]

        trajectories, returns = env.run_episode(
            seed=args.seed * 10**6 + ep, button=ep % 2)
        reward = returns[LEARNER_PID] / unit
        for transition in trajectory_to_transitions(trajectories[LEARNER_PID], reward):
            buffer.add(*transition)
        rewards.append(reward)
        for step in trajectories[LEARNER_PID]:
            actions[step["action"]] += 1

        if len(buffer) >= args.learning_starts and ep % args.train_freq == 0:
            for _ in range(args.updates_per_train):
                loss, q = learner.update(buffer.sample(args.batch_size))
                losses.append(loss)
                q_values.append(q)

        if args.opponent == "self" and ep % args.sync_interval == 0:
            opponent_bot.q_net.load_state_dict(q_net.state_dict())
        if args.opponent == "pool" and ep % args.pool_interval == 0:
            pool.append(snapshot())
            log(stdout_path, f"[POOL][ep={ep}] added a snapshot, pool size={len(pool)}")

        if ep % args.print_interval == 0:
            speed = args.print_interval / max(1e-9, time.time() - last_print)
            last_print = time.time()
            freq = actions / max(1, actions.sum())
            mean_loss = float(np.mean(losses)) if losses else None
            mean_q = float(np.mean(q_values)) if q_values else None
            log(stdout_path, f"[TRAIN][ep={ep}] eps={learner_bot.epsilon:.3f} "
                f"avg_r={np.mean(rewards):+.4f} buffer={len(buffer)} "
                f"updates={learner.num_updates} loss={mean_loss} q_mean={mean_q} "
                f"f/c/r={freq[0]:.2f}/{freq[1]:.2f}/{freq[2]:.2f} hands/s={speed:.0f}")
            record = {"episode": ep, "epsilon": learner_bot.epsilon,
                      "avg_reward": float(np.mean(rewards)), "buffer": len(buffer),
                      "updates": learner.num_updates, "loss": mean_loss, "q_mean": mean_q,
                      "action_freq": freq.tolist(), "hands_per_sec": speed,
                      "time": time.strftime("%Y-%m-%d %H:%M:%S")}
            with open(train_log, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            actions[:] = 0
            losses.clear()
            q_values.clear()

        if ep % args.save_interval == 0:
            path = os.path.join(ckpt_dir, f"qnet_ep{ep}.pt")
            save(path, ep)
            log(stdout_path, f"[CKPT] saved {path}")

    if args.episodes % args.eval_interval:
        evaluate_baseline(args.episodes)
    final_path = os.path.join(work_dir, "qnet_final.pt")
    save(final_path, args.episodes)
    log(stdout_path, f"[DONE] saved {final_path}")
    return q_net


def main():
    p = argparse.ArgumentParser(description="Train a DQN bot against a baseline opponent, "
                                            "itself (naive self-play), or a pool of its previous versions")
    p.add_argument("--game", default="limit_holdem", choices=list(GAME_CONFIGS))
    p.add_argument("--opponent", default="rule", choices=list(BASELINE_BOTS) + SELF_PLAY_OPPONENTS)
    p.add_argument("--episodes", type=int, default=200000)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--work_dir")
    p.add_argument("--hidden_sizes", type=int, nargs="+", default=[128, 128])
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--gamma", type=float, default=1.0)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--buffer_capacity", type=int, default=200000)
    p.add_argument("--learning_starts", type=int, default=5000)
    p.add_argument("--train_freq", type=int, default=4)
    p.add_argument("--updates_per_train", type=int, default=1)
    p.add_argument("--target_update", type=int, default=1000)
    p.add_argument("--print_interval", type=int, default=1000)
    p.add_argument("--eval_interval", type=int, default=10000)
    p.add_argument("--eval_hands", type=int, default=2000)
    p.add_argument("--save_interval", type=int, default=50000)
    p.add_argument("--epsilon", type=float, default=0.1, help="Keep the exploration rate fixed during training")
    p.add_argument("--sync_interval", type=int, default=1000,
                   help="--opponent self: copy the latest weights to the opponent every N hands")
    p.add_argument("--pool_interval", type=int, default=5000,
                   help="--opponent pool: add a snapshot of the learner to the pool every N hands")
    train(p.parse_args())


if __name__ == "__main__":
    main()

