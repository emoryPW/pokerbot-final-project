# Week 5 Checkpoint

So far, we have built most of the basic pieces for our two-player Limit Hold'em poker bot. We have the game environment, a way to turn game states into inputs for the network, three baseline bots, and a DQN training and evaluation setup. Right now, we're keeping training simple by having the DQN play against one baseline at a time with a fixed exploration rate.

Overall, it's been going pretty well, but connecting the game logic with the training code has taken longer than we expected. We've been able to run short training and evaluation tests with the simpler Leduc poker game, so the basic setup seems to be working. The main things we're still missing are the full Hold'em hand evaluator and the Hold'em part of the rule-based bot.

Next, we're going to finish those pieces, test the game rules more carefully, and run longer training sessions against the random, always-call, and rule-based bots. We also need to regenerate and save our results, and if we have time, we'd like to experiment with self-play.