import gymnasium as gym
import torch
from torch import nn
from train import train
import agent
from evaluate import evaluate

def main() :
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    env = gym.make('Taxi-v4', is_rainy=True, rainy_probability=0.8, fickle_passenger=True, fickle_probability=0.3, render_mode="rgb_array")
    exp_name = "PPO"

    exp_agent = train(
        env=env,
        agent_cls=agent.PPO,
        episode=10000,
        video_period=1000,
        seed=19,
        exp_name=exp_name,
        alpha_actor=0.001,
        alpha_critic=0.001,
        gamma=0.999,

        actor_layers=(64,64,),
        critic_layers=(32,32,),
        activator=nn.GELU,

        allow_entropy_regularize=True,
        regularize_weight=8.0,
        allow_entropy_decay=True,
        entropy_hold_episodes=300,
        entropy_decay_episodes=2500,
        min_regularize_weight=0.01,

        update_step=64,
        gae_lambda=1.0,
        clip_ratio=0.2,
        update_epochs=4,
        batch_size=64
    )

    exp_agent.actor_model.eval()
    exp_agent.critic_model.eval()

    evaluate(
        env=env,
        agent=exp_agent,
        episode=50000,
        seed=119,
        exp_name=exp_name,
        video_period=10000
    )

if __name__ == "__main__" :
    main()
