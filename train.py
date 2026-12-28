import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import gymnasium as gym
from gymnasium.wrappers import RecordVideo, RecordEpisodeStatistics
from tqdm import tqdm

gym.logger.min_level = gym.logger.ERROR

def train(env, agent_cls, episode, video_period, seed, exp_name, **kwargs) :
    video_path = Path(".") / "results" / exp_name
    video_path.mkdir(parents=True, exist_ok=True)
    env = RecordVideo(env, video_folder=video_path / "train_videos", name_prefix="training", episode_trigger=lambda x: x % video_period == 0, disable_logger=True)
    env = RecordEpisodeStatistics(env)
    env.reset(seed=seed)
    np.random.seed(seed=seed)
    agent = agent_cls(env, seed, **kwargs)
    reward_list = []

    pbar = tqdm(range(episode), desc="Training")
    for _ in pbar :
        # Reset environment
        state, _ = env.reset()
        total_reward = 0
        step = 0
        action = None
        terminated = False
        truncated = False

        
        while not (terminated or truncated) :
            if action is None :
                action = agent.take_action(state, deterministic = False) # 兼容SARSA这种需要做出下一步状态的

            next_state, reward, terminated, truncated, _ = env.step(action)

            action = agent.update(state, action, reward, next_state, terminated)

            state = next_state
            total_reward += reward

            step += 1

        agent.end_episode()
        reward_list.append(total_reward)

        pbar.set_postfix(
            {
                "reward" : f"{np.mean(env.return_queue):.2f}",
                "length" : f"{np.mean(env.length_queue):.2f}",
            }
        )
    env.close()

    # train-reward-curve
    path = Path(".") / "results" / exp_name / "train_reward_curve.png"
    plt.figure(figsize=(12,6))
    plt.plot(np.arange(episode), reward_list, linewidth=0.8)
    plt.xlabel("episode")
    plt.ylabel("reward")
    plt.savefig(path, bbox_inches="tight")

    return agent
