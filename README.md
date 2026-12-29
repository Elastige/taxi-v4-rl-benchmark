# Taxi-v4 Reinforcement Learning

Course project of Principles and Applications of Reinforcement Learning (ISEE3115M, 2026Winter) at Zhejiang University.

This project compares tabular and neural reinforcement learning algorithms on Gymnasium's Taxi-v4.

## Getting started

Use Python 3.11. From the `code/` directory, install the dependencies and run an experiment:

```powershell
python -m pip install .
python -m experiment.dqn
```

Replace the module name in the last command to run any other experiment.

| Experiment | Module (after `experiment.`) |
| --- | --- |
| Q-learning | `q_learning_std` |
| Q-learning (decaying exploration rate) | `q_learning_decay_controlled` |
| SARSA | `sarsa` |
| Expected SARSA | `expected_sarsa` |
| DQN | `dqn` |
| A2C | `A2C` |
| Multi-step A2C with entropy regularization | `n-step_A2C_with_entropy_regularization` |
| PPO | `PPO` |

Each experiment trains for 10,000 episodes with seed 19 and evaluates the fixed greedy policy over 50,000 complete episodes with seed 119.

## Project structure

- `agent.py`: agent implementations, action selection, and update rules.
- `train.py`, `evaluate.py`: shared training and evaluation loops.
- `experiment/`: experiment configurations and entry points.
- `results/<module>/`: reward curves, evaluation metrics, and recorded training and evaluation trajectories.
