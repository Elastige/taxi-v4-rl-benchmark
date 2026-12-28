import gymnasium as gym
from train import train
import agent
from evaluate import evaluate

def main() :
    env = gym.make('Taxi-v4', is_rainy=True, rainy_probability=0.8, fickle_passenger = True, fickle_probability=0.3, render_mode="rgb_array")
    exp_name = "dqn"

    exp_agent = train(
        env=env,
        agent_cls=agent.DeepQLearning, 
        episode=10000, 
        video_period=1000, 
        seed=19, 
        exp_name=exp_name, 
        epsilon=0.3, 
        alpha=0.001, 
        gamma=0.99, 
        allow_epsilon_decay=True,
        decay_episodes = 8000,
        min_epsilon = 0.0,

        target_update_period=100,
        batch_size=200,
        replay_buffer_size=1000000,
        layers=(128,32,),
        update_period=4
    )

    exp_agent.model.eval()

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
