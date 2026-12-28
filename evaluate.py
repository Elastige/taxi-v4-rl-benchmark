import numpy as np
from inspect import signature
from pathlib import Path
from gymnasium.wrappers import RecordVideo, RecordEpisodeStatistics
from tqdm import tqdm

def evaluate(env, agent, episode, seed, exp_name, video_period) :
    video_path = Path(".") / "results" / exp_name
    video_path.mkdir(parents=True, exist_ok=True)
    env = RecordVideo(env, video_folder=video_path / "evaluate_videos", name_prefix="evaluate", episode_trigger=lambda x: x % video_period == 0, disable_logger=True)
    env = RecordEpisodeStatistics(env)
    env.reset(seed=seed)
    reward_list = []
    episode_lenths = []
    success_count = 0

    # 让agent的rng相同。否则，即使同一个agent的两次评估也会出现不同结果
    agent.rng = np.random.default_rng(seed)

    pbar = tqdm(range(episode), desc="Evaluating")
    for _ in pbar :
        # Reset environment
        state, _ = env.reset()
        total_reward = 0
        step = 0
        terminated = False
        truncated = False

        while not (terminated or truncated) :

            action = agent.take_action(state, deterministic = True)
            next_state, reward, terminated, truncated, _ = env.step(action)

            state = next_state
            total_reward += reward

            step += 1

        reward_list.append(total_reward)

        if(terminated) :
            success_count += 1
        episode_lenths.append(step)

        pbar.set_postfix(
                {
                    "reward" : f"{np.mean(env.return_queue):.2f}",
                    "length" : f"{np.mean(env.length_queue):.2f}",
                }
            )
    env.close()

    # report results

    params = signature(type(agent).__init__).parameters
    config = {
        k: getattr(agent, k)
        for k in params
        if k not in ("self", "env") and hasattr(agent, k)
    }
    if hasattr(agent, "initial_regularize_weight"):
        config["regularize_weight"] = agent.initial_regularize_weight
        config["final_regularize_weight"] = round(agent.regularize_weight, 12)

    success_rate = success_count / episode

    result = (
        f"Algorithm: {exp_name}\n"
        + "\n".join(f"{k}: {v}" for k, v in config.items())
        + f"\nEvaluation seed: {seed}\n"
        + f"Evaluation episodes: {episode}\n"
        + f"\nSuccess rate: {success_rate:.2%}\n"
        + f"Average reward: {np.mean(reward_list):.3f} ± {np.std(reward_list):.3f}\n" 
        + f"Average episode length: {np.mean(episode_lenths):.2f}\n"
    )

    print(result)

    path = Path(".") / "results" / exp_name / "results.txt"
    with path.open("w", encoding="utf-8") as f:
        f.write(result + "\n")
