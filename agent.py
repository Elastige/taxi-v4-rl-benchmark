import gymnasium as gym
import numpy as np
import torch
from torch import nn
from torch.nn.functional import one_hot
from torch.distributions import Categorical
from copy import deepcopy
from collections import deque

class QLearning : # Q-Learning
    def __init__(
            self,
            env : gym.envs,
            seed : int,
            epsilon : float,
            alpha : float,
            gamma : float,
            allow_epsilon_decay : bool = False,
            decay_episodes : int = 1, #多少步后减到min_epsilon
            min_epsilon : float = 0,
    ) :
        self.env = env
        self.n_states = env.observation_space.n
        self.n_actions = env.action_space.n
        self.q_table = np.zeros((self.n_states, self.n_actions))
        self.epsilon = epsilon
        self.alpha = alpha
        self.gamma = gamma
        self.seed = seed
        self.rng = np.random.default_rng(seed=seed)
        self.allow_epsilon_decay = allow_epsilon_decay
        self.decay_episodes = decay_episodes
        self.min_epsilon = min_epsilon
        self.decay_step = (epsilon - min_epsilon) / decay_episodes
        self.curr_epsilon = self.epsilon

    def take_action(self, state, deterministic = False) :
        if deterministic:
            return int(self.q_table[state].argmax())
        if self.rng.random() < self.curr_epsilon and deterministic is False:
            return self.rng.integers(self.n_actions)
        else :
            return self.rng.choice(np.flatnonzero(self.q_table[state] == self.q_table[state].max()))

    def update(self, state, action, reward, next_state, terminated) :
        td_target = reward + (self.gamma * np.max(self.q_table[next_state]) if not terminated else 0)
        td_error = self.q_table[state, action] - td_target
        self.q_table[state, action] = self.q_table[state, action] - self.alpha * td_error

    def end_episode(self) :
        self.epsilon_decay()

    def epsilon_decay(self) :
        if(self.allow_epsilon_decay) :
            self.curr_epsilon = max(self.min_epsilon, self.curr_epsilon - self.decay_step)


class SARSA : # SARSA
    def __init__(
            self,
            env : gym.envs,
            seed : int,
            epsilon : float,
            alpha : float,
            gamma : float,
            allow_epsilon_decay : bool = False,
            decay_episodes : int = 1, #多少步后减到min_epsilon
            min_epsilon : float = 0,
    ) :
        self.env = env
        self.n_states = env.observation_space.n
        self.n_actions = env.action_space.n
        self.q_table = np.zeros((self.n_states, self.n_actions))
        self.epsilon = epsilon
        self.alpha = alpha
        self.gamma = gamma
        self.seed = seed
        self.rng = np.random.default_rng(seed=seed)
        self.allow_epsilon_decay = allow_epsilon_decay
        self.decay_episodes = decay_episodes
        self.min_epsilon = min_epsilon
        self.decay_step = (epsilon - min_epsilon) / decay_episodes
        self.curr_epsilon = self.epsilon

    def take_action(self, state, deterministic = False) :
        if deterministic:
            return int(self.q_table[state].argmax())
        if self.rng.random() < self.curr_epsilon and deterministic is False:
            return self.rng.integers(self.n_actions)
        else :
            return self.rng.choice(np.flatnonzero(self.q_table[state] == self.q_table[state].max()))

    def update(self, state, action, reward, next_state, terminated) :
        next_action = self.take_action(next_state)
        td_target = reward + (self.gamma * self.q_table[next_state, next_action] if not terminated else 0)
        td_error = self.q_table[state, action] - td_target
        self.q_table[state, action] = self.q_table[state, action] - self.alpha * td_error
        return next_action if not terminated else None

    def end_episode(self) :
        self.epsilon_decay()

    def epsilon_decay(self) :
        if(self.allow_epsilon_decay) :
            self.curr_epsilon = max(self.min_epsilon, self.curr_epsilon - self.decay_step)


class Expected_SARSA : # Expected_SARSA
    def __init__(
            self,
            env : gym.envs,
            seed : int,
            epsilon : float,
            alpha : float,
            gamma : float,
            allow_epsilon_decay : bool = False,
            decay_episodes : int = 1, #多少步后减到min_epsilon
            min_epsilon : float = 0,
    ) :
        self.env = env
        self.n_states = env.observation_space.n
        self.n_actions = env.action_space.n
        self.q_table = np.zeros((self.n_states, self.n_actions))
        self.epsilon = epsilon
        self.alpha = alpha
        self.gamma = gamma
        self.seed = seed
        self.rng = np.random.default_rng(seed=seed)
        self.allow_epsilon_decay = allow_epsilon_decay
        self.decay_episodes = decay_episodes
        self.min_epsilon = min_epsilon
        self.decay_step = (epsilon - min_epsilon) / decay_episodes
        self.curr_epsilon = self.epsilon

    def take_action(self, state, deterministic = False) :
        if deterministic:
            return int(self.q_table[state].argmax())
        if self.rng.random() < self.curr_epsilon and deterministic is False:
            return self.rng.integers(self.n_actions)
        else :
            return self.rng.choice(np.flatnonzero(self.q_table[state] == self.q_table[state].max()))

    def update(self, state, action, reward, next_state, terminated) :
        td_target = reward + (self.gamma * (self.curr_epsilon * self.q_table[next_state].mean() + (1.0-self.curr_epsilon) * np.max(self.q_table[next_state])) if not terminated else 0)
        td_error = self.q_table[state, action] - td_target
        self.q_table[state, action] = self.q_table[state, action] - self.alpha * td_error

    def end_episode(self) :
        self.epsilon_decay()

    def epsilon_decay(self) :
        if(self.allow_epsilon_decay) :
            self.curr_epsilon = max(self.min_epsilon, self.curr_epsilon - self.decay_step)


class DeepQLearning : # Off-policy DQN
    def __init__(
            self,
            env : gym.envs,
            seed : int,
            epsilon : float,
            alpha : float,
            gamma : float,
            target_update_period : int,
            update_period : int,
            batch_size : int,
            replay_buffer_size : int,
            layers : tuple,
            activator: type[nn.Module] = nn.ReLU,
            allow_epsilon_decay : bool = False,
            decay_episodes : int = 1, #多少步后减到min_epsilon
            min_epsilon : float = 0,
    ) :
        self.env = env
        self.n_states = env.observation_space.n
        self.n_actions = env.action_space.n
        self.epsilon = epsilon
        self.alpha = alpha
        self.gamma = gamma
        self.seed = seed
        self.rng = np.random.default_rng(seed=seed)
        self.allow_epsilon_decay = allow_epsilon_decay
        self.decay_episodes = decay_episodes
        self.min_epsilon = min_epsilon
        self.decay_step = (epsilon - min_epsilon) / decay_episodes
        self.curr_epsilon = self.epsilon

        self.update_count = 0
        self.step_count = 0
        self.target_update_period = target_update_period
        self.update_period = update_period
        self.batch_size = batch_size
        self.replay_buffer_size = replay_buffer_size
        self.layers = layers
        self.activator = activator.__name__
        self.replay_buffer = deque(maxlen=replay_buffer_size)
        # self.state_features = torch.stack([self.encoder_pre_calc(s) for s in range(500)])

        # neurl network
        torch.manual_seed(seed)
        self.model = nn.Sequential()
        sizes = (self.n_states,) + layers + (self.n_actions,) 
        # sizes = (7,) + layers + (self.n_actions,) 
        for i in range(len(sizes)-1) :
            if i > 0 :
                self.model.append(activator())
            self.model.append(nn.Linear(sizes[i], sizes[i+1]))
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr = alpha)
        self.loss_fn = nn.MSELoss()
        self.model.train()
        self.target_model = deepcopy(self.model)

    def take_action(self, state, deterministic = False) :
        if self.rng.random() < self.curr_epsilon and deterministic is False:
            return self.rng.integers(self.n_actions)
        else :
            with torch.no_grad():
                return self.model(self.encoder(state)).argmax().item()

    def update(self, state, action, reward, next_state, terminated) :
        self.replay_buffer.append((state, action, reward, next_state, terminated,))
        self.step_count += 1

        if(len(self.replay_buffer) < self.batch_size or self.step_count % self.update_period != 0) :
            return
        
        sample_indices = self.rng.choice(len(self.replay_buffer), self.batch_size, replace=False)
        sample = [self.replay_buffer[i] for i in sample_indices]

        s_state, s_action, s_reward, s_next_state, s_terminated = zip(*sample)
        s_action = torch.as_tensor(s_action, dtype=torch.long)
        s_reward = torch.as_tensor(s_reward, dtype=torch.float32)
        s_terminated = torch.as_tensor(s_terminated, dtype=torch.float32)

        with torch.no_grad() :
            td_target = s_reward + (self.gamma * self.target_model(self.encoder(s_next_state)).max(dim=1).values * (1 - s_terminated))
        q_values = self.model(self.encoder(s_state))
        q_selected = q_values[np.arange(len(s_action)), s_action]
        loss = self.loss_fn(td_target, q_selected)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        self.update_count += 1

        # 同步目标网络
        if self.update_count % self.target_update_period == 0 :
            self.target_model.load_state_dict(self.model.state_dict())

    def end_episode(self) :
        self.epsilon_decay()

    def epsilon_decay(self) :
        if(self.allow_epsilon_decay) :
            self.curr_epsilon = max(self.min_epsilon, self.curr_epsilon - self.decay_step)

    def encoder(self, state) :
        indices = torch.as_tensor(state, dtype=torch.long)
        return one_hot(indices, num_classes=self.n_states).float()
        # return self.state_features[torch.as_tensor(state)]

    # def encoder_pre_calc(self, state) :
    #     r, c, p, d = self.env.unwrapped.decode(state)
    #     locs = self.env.unwrapped.locs

    #     taxi = (r, c)
    #     passenger = taxi if p == 4 else locs[p]
    #     destination = locs[d]

    #     return torch.tensor([
    #         *taxi, *passenger, *destination, 4 * (p == 4)
    #     ], dtype=torch.float32) / 4

class A2C : # On-policy (n-step) Advantage Actor-Critic Algorithm (with entropy-regularize)
    def __init__(
            self,
            env : gym.envs,
            seed : int,
            alpha_actor : float,
            alpha_critic : float,
            gamma : float,
            actor_layers : tuple,
            critic_layers : tuple,
            activator: type[nn.Module] = nn.ReLU,
            allow_entropy_regularize : bool = False,
            regularize_weight : float = 0,
            update_step : int = 1,
            allow_entropy_decay : bool = False,
            entropy_hold_episodes : int = 0,
            entropy_decay_episodes : int = 1,
            min_regularize_weight : float = 0
    ) :
        self.env = env
        self.n_states = env.observation_space.n
        self.n_actions = env.action_space.n
        self.alpha_actor = alpha_actor
        self.alpha_critic = alpha_critic
        self.gamma = gamma
        self.seed = seed
        self.actor_layers = actor_layers
        self.critic_layers = critic_layers
        self.activator = activator.__name__
        self.allow_entropy_regularize = allow_entropy_regularize
        self.regularize_weight = regularize_weight
        self.initial_regularize_weight = regularize_weight
        self.allow_entropy_decay = allow_entropy_decay
        self.entropy_hold_episodes = entropy_hold_episodes
        self.entropy_decay_episodes = entropy_decay_episodes
        self.min_regularize_weight = min_regularize_weight
        self.completed_episodes = 0
        self.rng = np.random.default_rng(seed=seed)

        self.buffer = []
        self.update_step = update_step

        torch.manual_seed(seed)
        # actor neurl network
        self.actor_model = nn.Sequential()
        sizes = (self.n_states,) + actor_layers + (self.n_actions,) 
        for i in range(len(sizes)-1) :
            if i > 0 :
                self.actor_model.append(activator())
            self.actor_model.append(nn.Linear(sizes[i], sizes[i+1], bias=False))
        self.actor_model.append(nn.Softmax(dim=-1))
        self.actor_optimizer = torch.optim.Adam(self.actor_model.parameters(), lr = self.alpha_actor)
        self.actor_model.train()

        #critic neurl network
        self.critic_model = nn.Sequential()
        sizes = (self.n_states,) + critic_layers + (1,) 
        for i in range(len(sizes)-1) :
            if i > 0 :
                self.critic_model.append(activator())
            self.critic_model.append(nn.Linear(sizes[i], sizes[i+1]))
        self.critic_optimizer = torch.optim.Adam(self.critic_model.parameters(), lr = self.alpha_critic)
        self.critic_model.train()
        

    def take_action(self, state, deterministic = False) :
        if deterministic is False:
            probs = self.actor_model(self.encoder(state))
            return torch.multinomial(probs, 1).item()
        else :
            with torch.no_grad():
                return self.actor_model(self.encoder(state)).argmax().item()

    def update(self, state, action, reward, next_state, terminated):
        self.buffer.append((state, action, reward, next_state, terminated))
        if len(self.buffer) >= self.update_step or terminated:
            self.learn()

    def learn(self):
        if not self.buffer:
            return

        states, actions, rewards, next_states, terminated = zip(*self.buffer)

        with torch.no_grad():
            G = 0.0 if terminated[-1] else self.critic_model(self.encoder(next_states[-1])).item()
            returns = []
            for r in reversed(rewards):
                G = r + self.gamma * G
                returns.append(G)
            returns = torch.tensor(returns[::-1], dtype=torch.float32)

        # 批量计算优势函数
        values = self.critic_model(self.encoder(states)).squeeze(-1)
        advantage = returns - values.detach()

        # Actor
        dist = Categorical(probs=self.actor_model(self.encoder(states)))
        actor_loss = -(advantage * dist.log_prob(torch.tensor(actions))).mean()

        if self.allow_entropy_regularize:
            actor_loss -= self.regularize_weight * dist.entropy().mean()
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        # Critic
        critic_loss = -(advantage * values).mean()

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        self.buffer.clear()

    def end_episode(self) :
        self.learn()
        self.entropy_decay()

    def entropy_decay(self) :
        self.completed_episodes += 1
        if self.allow_entropy_decay:
            progress = min(1.0, max(0.0, (self.completed_episodes - self.entropy_hold_episodes) / max(1, self.entropy_decay_episodes)))
            self.regularize_weight = self.initial_regularize_weight + (self.min_regularize_weight - self.initial_regularize_weight) * progress

    def encoder(self, state) :
        indices = torch.as_tensor(state, dtype=torch.long)
        return one_hot(indices, num_classes=self.n_states).float()


class PPO : # Proximal Policy Optimization
    def __init__(
            self,
            env : gym.envs,
            seed : int,
            alpha_actor : float,
            alpha_critic : float,
            gamma : float,
            actor_layers : tuple,
            critic_layers : tuple,
            activator: type[nn.Module] = nn.ReLU,
            allow_entropy_regularize : bool = False,
            regularize_weight : float = 0,
            update_step : int = 64,
            allow_entropy_decay : bool = False,
            entropy_hold_episodes : int = 0,
            entropy_decay_episodes : int = 1,
            min_regularize_weight : float = 0,
            gae_lambda : float = 0.95,
            clip_ratio : float = 0.2,
            update_epochs : int = 4,
            batch_size : int = 64
    ) :
        self.env = env
        self.n_states = env.observation_space.n
        self.n_actions = env.action_space.n
        self.alpha_actor = alpha_actor
        self.alpha_critic = alpha_critic
        self.gamma = gamma
        self.seed = seed
        self.actor_layers = actor_layers
        self.critic_layers = critic_layers
        self.activator = activator.__name__
        self.allow_entropy_regularize = allow_entropy_regularize
        self.regularize_weight = regularize_weight
        self.initial_regularize_weight = regularize_weight
        self.allow_entropy_decay = allow_entropy_decay
        self.entropy_hold_episodes = entropy_hold_episodes
        self.entropy_decay_episodes = entropy_decay_episodes
        self.min_regularize_weight = min_regularize_weight
        self.completed_episodes = 0
        self.rng = np.random.default_rng(seed=seed)

        self.buffer = []
        self.update_step = update_step
        self.gae_lambda = gae_lambda
        self.clip_ratio = clip_ratio
        self.update_epochs = update_epochs
        self.batch_size = batch_size

        torch.manual_seed(seed)
        # actor neurl network
        self.actor_model = nn.Sequential()
        sizes = (self.n_states,) + actor_layers + (self.n_actions,) 
        for i in range(len(sizes)-1) :
            if i > 0 :
                self.actor_model.append(activator())
            self.actor_model.append(nn.Linear(sizes[i], sizes[i+1], bias=False))
        self.actor_model.append(nn.Softmax(dim=-1))
        self.actor_optimizer = torch.optim.Adam(self.actor_model.parameters(), lr = self.alpha_actor)
        self.actor_model.train()

        #critic neurl network
        self.critic_model = nn.Sequential()
        sizes = (self.n_states,) + critic_layers + (1,) 
        for i in range(len(sizes)-1) :
            if i > 0 :
                self.critic_model.append(activator())
            self.critic_model.append(nn.Linear(sizes[i], sizes[i+1]))
        self.critic_optimizer = torch.optim.Adam(self.critic_model.parameters(), lr = self.alpha_critic)
        self.critic_model.train()
        

    def take_action(self, state, deterministic = False) :
        if deterministic is False:
            probs = self.actor_model(self.encoder(state))
            return torch.multinomial(probs, 1).item()
        else :
            with torch.no_grad():
                return self.actor_model(self.encoder(state)).argmax().item()

    def update(self, state, action, reward, next_state, terminated):
        self.buffer.append((state, action, reward, next_state, terminated))
        if len(self.buffer) >= self.update_step or terminated:
            self.learn()

    def learn(self):
        if not self.buffer:
            return

        states, actions, rewards, next_states, terminated = zip(*self.buffer)
        states = self.encoder(states)
        actions = torch.tensor(actions)

        with torch.no_grad():
            values = self.critic_model(states).squeeze(-1)
            next_values = self.critic_model(self.encoder(next_states)).squeeze(-1)
            deltas = torch.tensor(rewards, dtype=torch.float32) + self.gamma * next_values * (1 - torch.tensor(terminated, dtype=torch.float32)) - values

            # GAE
            advantage = []
            G = 0.0
            for delta in reversed(deltas):
                G = delta + self.gamma * self.gae_lambda * G
                advantage.append(G)
            advantage = torch.stack(advantage[::-1])
            returns = advantage + values

            old_log_probs = Categorical(probs=self.actor_model(states)).log_prob(actions)

        for _ in range(self.update_epochs):
            for batch in torch.randperm(len(actions)).split(self.batch_size):
                # Actor
                dist = Categorical(probs=self.actor_model(states[batch]))
                ratio = torch.exp(dist.log_prob(actions[batch]) - old_log_probs[batch])
                surr1 = ratio * advantage[batch]
                surr2 = ratio.clamp(1 - self.clip_ratio, 1 + self.clip_ratio) * advantage[batch]
                actor_loss = -torch.minimum(surr1, surr2).mean()

                if self.allow_entropy_regularize:
                    actor_loss -= self.regularize_weight * dist.entropy().mean()
                self.actor_optimizer.zero_grad()
                actor_loss.backward()
                self.actor_optimizer.step()

                # Critic
                values = self.critic_model(states[batch]).squeeze(-1)
                critic_loss = 0.5 * (returns[batch] - values).square().mean()
                self.critic_optimizer.zero_grad()
                critic_loss.backward()
                self.critic_optimizer.step()

        self.buffer.clear()

    def end_episode(self) :
        self.learn()
        self.entropy_decay()

    def entropy_decay(self) :
        self.completed_episodes += 1
        if self.allow_entropy_decay:
            progress = min(1.0, max(0.0, (self.completed_episodes - self.entropy_hold_episodes) / max(1, self.entropy_decay_episodes)))
            self.regularize_weight = self.initial_regularize_weight + (self.min_regularize_weight - self.initial_regularize_weight) * progress

    def encoder(self, state) :
        indices = torch.as_tensor(state, dtype=torch.long)
        return one_hot(indices, num_classes=self.n_states).float()
