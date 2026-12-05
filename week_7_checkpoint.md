# Week 7 Checkpoint

## Progress

Since Week 5, we have finished the Hold'em hand evaluator and the Hold'em part of the rule based bot. We also added unit tests for the game rules, evaluation functions, DQN, state encoding, and illegal actions. All 29 tests are currently passing.

For the reinforcement learning part, we have trained two DQN agents in Leduc Hold'em, one against the random bot and the other against the rule based bot. Both agents were trained for 20,000 hands. Training logs, model checkpoints, and evaluation results all are avaliable in the /runs folder in the repo.

## Training and Evaluation Results

We evaluated both of the trained agents against both baseline opponents, using 10,000 hands for each matchup.

| Agent | vs Random | vs Rule-Based |
|---|---:|---:|
| DQN trained against Random | +1.9285 | -1.0345 |
| DQN trained against Rule-Based | -0.5022 | +0.6271 |

The values represent the mean net reward per hand, measured in antes.

Both agents performed well against the opponents they were trained against, but performed worse against the other baseline.

From the training curves, we can see that the agent trained against rule based bot improved from negative average rewards to positive rewards. Its training loss also decreased considerably.

The agent trained against random bot maintained positive average rewards, but its actions were heavily focused on raising. By the end of training, raising accounted for around 77% of its actions.

## Limit Hold'em Experiments

After the Leduc experiments, we trained four DQN agents on heads-up Limit Hold'em for 500,000 hands each: one against the random bot, one against the rule based bot, one with naive self-play (against a frozen copy of itself, updated every 1,000 hands), and one against a pool of its previous versions (a new snapshot every 5,000 hands). We evaluated each final agent against both baselines for 10,000 hands.

| Agent | vs Random | vs Rule-Based |
|---|---:|---:|
| DQN trained against Random | +3.1888 | -1.0494 |
| DQN trained against Rule-Based | -0.0825 | +0.5523 |
| DQN with naive self-play | +0.6018 | -0.0988 |
| DQN with opponent pool | +0.8741 | -0.0263 |

The values represent the mean net reward per hand, measured in big blinds. For comparison, the rule based bot wins +0.1036 per hand against the random bot.

The results show the same pattern as in Leduc: the agents trained against one baseline beat that baseline but do poorly against the other one. The random trained agent wins 80.5% of hands against the rule based bot but still loses 1.05 big blinds per hand.

The self-play and opponent pool agents are more balanced. Both beat the random bot and roughly break even against the rule based bot, and the pool agent is slightly better against both.

From the training curves, the agents trained against a baseline stopped improving early (the rule trained agent after about 50,000 hands). During training, the pool agent's result against the rule based bot improved steadily from about -0.6 to about 0, while the self-play agent stayed around 0 and moved up and down. The self-play and pool agents also call more (about 55% of their actions) and raise less (about 33-40%) than the agents trained against a baseline (64-74% raises).

Each setting was trained with a single random seed, so small differences such as -0.03 vs -0.10 against the rule based bot may be noise.

## Problems and Observations

One interesting result that we found is that the random trained agent had a win rate of ~66.6% against the rule based bot, but still had a negative average reward. From reviewing about the hand histories, this appears to happen because it wins many small pots but loses larger amounts when its aggressive strategy does not work.

We think reasons for this is that the agent may have learned to exploit the random bot by raising frequently, rather than learning a strategy that works well against different opponents.

## Changes From Our Original Plan

Our original plan focused on Limit Hold'em, with Leduc Hold'em as a smaller alternative if full-game training became too expensive.

We decided to start DQN training with Leduc because it's less complex in terms of game structure, which made it easier to test and debug. We continued working on the Limit Hold'em environment separately and completed the hand evaluator and rule based bot that were missing at Week 5.

We also spent more time on unit tests after the Week 5 feedback. We now have a bunch of pytests covering the main components of the project.

## Next Steps

Before the final deadline, we plan try to research on the agents' limited performance against opponents they were not trained against. We also want to examine hand histories more closely to better understand how the agents make betting decisions.