import gymnasium as gym
from train import train
import agent
from evaluate import evaluate

def main() :
    env = gym.make('Taxi-v4', is_rainy=True, rainy_probability=0.8, fickle_passenger = True, fickle_probability=0.3, render_mode="rgb_array")
    exp_name = "expected_sarsa"

    exp_agent = train(
        env=env,
        agent_cls=agent.Expected_SARSA, 
        episode=10000, 
        video_period=1000, 
        seed=19, 
        exp_name=exp_name, 
        epsilon=0.003, 
        alpha=0.1, 
        gamma=0.99, 
        allow_epsilon_decay=False
    )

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