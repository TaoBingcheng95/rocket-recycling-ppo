"""PPO-Clip with GAE, normalized physical inputs and independent value/policy nets."""
from collections import deque
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical
from src.rocket import Rocket  # Only for PPOCollector environment creation



def calculate_gae(rewards, values, terminated, truncated, timeout_values, last_values, gamma=.99, gae_lambda=.95):
    """Compute GAE advantages and returns.
    
    Returns:
        advantages: GAE advantage estimates
        returns: advantages + values (target for critic)
    """
    zeros = torch.zeros_like(last_values)
    advantages = torch.empty_like(rewards)
    running = zeros.clone()
    for t in reversed(range(len(rewards))):
        # --- Determine V(s_{t+1}) for the TD target ---
        # Case 1: final step of rollout, use critic's bootstrap estimate
        next_value = last_values if t == len(rewards)-1 else values[t+1]
        # Case 2: truncated (timeout), use critic's value at the timeout state
        next_value = torch.where(truncated[t], timeout_values[t], next_value)
        # Case 3: terminated (true end), no future value
        next_value = torch.where(terminated[t], zeros, next_value)
        # --- TD error and GAE recursion ---
        # Reset running advantage on episode boundaries (terminated or truncated)
        delta = rewards[t] + gamma * next_value - values[t]
        continuation = ~(terminated[t] | truncated[t])
        running = delta + gamma * gae_lambda * continuation * running
        advantages[t] = running
    return advantages, advantages + values


def update_ppo(net, batch, epochs=4, minibatch_size=256, clip_ratio=.2,
               entropy_coef=.01, value_coef=.5, target_kl=.02, max_grad_norm=0.5):
    """Perform PPO-Clip update on the policy network.
    
    Args:
        net: PPOActorCritic network with optimizer
        batch: Tuple of (states, actions, old_log_probs, advantages, returns, _)
        epochs: Number of optimization epochs over the same batch
        minibatch_size: Size of each mini-batch
        clip_ratio: PPO clipping parameter ε
        entropy_coef: Entropy bonus coefficient
        value_coef: Value loss coefficient
        target_kl: KL divergence threshold for early stopping
    
    Returns:
        Tuple of (last_actor_loss, last_critic_loss) for logging
    """
    states, actions, old_log_probs, advantages, returns, _ = batch
    # Normalize advantages (once, before any epochs)
    advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)
    
    last_actor = last_critic = 0.
    for epoch in range(epochs):
        # --- KL early stopping: measure divergence before each epoch ---
        with torch.no_grad():
            probs, _ = net(states)
            log_ratio = Categorical(probs=probs).log_prob(actions) - old_log_probs
            kl = ((log_ratio.exp() - 1) - log_ratio).mean().item()
        if kl > target_kl:
            break
        
        # --- Mini-batch SGD ---
        for indices in torch.randperm(len(states)).split(minibatch_size):
            probs, values = net(states[indices])
            distribution = Categorical(probs=probs)
            
            # PPO-Clip objective
            ratio = (distribution.log_prob(actions[indices]) - old_log_probs[indices]).exp()
            unclipped = ratio * advantages[indices]
            clipped = ratio.clamp(1 - clip_ratio, 1 + clip_ratio) * advantages[indices]
            actor_loss = -torch.minimum(unclipped, clipped).mean()
            
            # Value function loss
            critic_loss = .5 * (returns[indices] - values.squeeze(-1)).square().mean()
            
            # Combined loss with entropy bonus
            loss = actor_loss + value_coef * critic_loss - entropy_coef * distribution.entropy().mean()
            
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite PPO loss')
            
            net.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            # Optional: gradient clipping for stability
            grad_norm = nn.utils.clip_grad_norm_(net.parameters(), 
                                                max_norm=max_grad_norm, 
                                                error_if_nonfinite=True,)
            net.optimizer.step()
            
            last_actor, last_critic = actor_loss.item(), critic_loss.item()
    
    return last_actor, last_critic


class PhysicalMLP(nn.Module):
    def __init__(self, output_dim):
        super().__init__()
        self.output_dim = output_dim
        self.layers = nn.Sequential(nn.Linear(9, 64), 
                                    nn.Tanh(), 
                                    nn.Linear(64, 64), 
                                    nn.Tanh(), 
                                    nn.Linear(64, output_dim))
        self.init_weights()

    def init_weights(self):
        for layer in self.layers:
            if isinstance(layer, nn.Linear):
                nn.init.orthogonal_(layer.weight, gain=np.sqrt(2))
                nn.init.zeros_(layer.bias)
        nn.init.orthogonal_(self.layers[-1].weight, gain=.01 if self.output_dim > 1 else 1.)

    def forward(self, features):
        return self.layers(features)


class PPOActorCritic(nn.Module):
    def __init__(self, task='hover', learning_rate=3e-4):
        super().__init__()
        self.actor = PhysicalMLP(output_dim=9)
        self.critic = PhysicalMLP(output_dim=1)
        self.softmax = nn.Softmax(dim=-1)
        self.optimizer = torch.optim.Adam(self.parameters(), lr=learning_rate, eps=1e-5)
        self.scheduler = None
        # self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda=lambda epoch: 0.99 ** epoch)

    def forward(self, features):
        x = self.actor(features)
        probs = self.softmax(x)
        value = self.critic(features)
        return probs, value

    def get_action(self, features, deterministic=False):
        """Get action from pre-processed features (9-dim)."""
        features = torch.as_tensor(features, dtype=torch.float32, device=next(self.parameters()).device)
        if features.dim() == 1:
            features = features.unsqueeze(0)
        probs, value = self.forward(features)
        probs = probs.squeeze() # probs = probs[0, :]
        value = value.squeeze() # value = value[0]
        distribution = Categorical(probs=probs)
        if deterministic:
            action_id = probs.argmax(-1)
            return action_id.item(), distribution.log_prob(action_id).detach(), value.detach()
        else:
            action_id = distribution.sample()
            return action_id.item(), distribution.log_prob(action_id), value


class PPOCollector:
    """Parallel rollout collector for PPO training.

    Manages multiple Rocket environments, runs policy rollouts, and
    assembles training batches with GAE-computed advantages.
    """

    def __init__(self, task, num_envs, max_steps, 
                    render_every=0, 
                    landing_reward="legacy",
                    drag_model="quadratic", 
                    drag_coefficient=.004, 
                    hover_reward="legacy"):
        
        # Create parallel envs; only env 0 renders (for preview)
        self.envs = [Rocket(max_steps, task,
                            landing_reward=landing_reward,
                            drag_model=drag_model, 
                            drag_coefficient=drag_coefficient, 
                            hover_reward=hover_reward)
                     for _ in range(num_envs)]
        self.num_envs = num_envs
        self.task = task
        # Current observations for all envs (9-dim features)
        self.states = np.stack([env.reset() for env in self.envs])
        # Per-env cumulative reward within the current episode
        self.episode_rewards = np.zeros(num_envs)
        # Total number of completed episodes
        self.completed = 0
        # Total environment steps taken
        self.steps = 0
        # Render env 0 every N episodes (0 = disabled)
        self.render_every = render_every
        self.preview_episodes = 0
        # Sliding window for hover stability detection (per env)
        self.hover_windows = [deque(maxlen=100) for _ in self.envs]

    def _check_success(self, env, i):
        """Task-specific success check for the current episode."""
        if env.task == 'landing':
            return env.already_landing
        # hover: window must be full with >= 80% stable frames
        return len(self.hover_windows[i]) == 100 and sum(self.hover_windows[i]) >= 80

    def _step_envs(self, t, actions_t, rewards, terminated, truncated,
                   finished_rewards, timeout_values, net):
        """Step all envs, handle episode lifecycle, return timeout info.

        For each env: step with the given action, record reward/termination
        flags, track episode progress, and reset if the episode ends.
        Also computes critic bootstrap values for truncated (timeout) states.
        """
        next_states, timeouts, timeout_states = [], [], []
        for i, (env, action) in enumerate(zip(self.envs, actions_t)):
            state, reward, done = env.step(action)
            # Timeout: max steps reached without a terminal event
            timeout = env.step_id >= env.max_steps and not done
            rewards[t, i] = reward
            # Deadline failure: shaped_v1 landing treats timeout as termination
            deadline_failure = (timeout and env.task == 'landing'
                                and env.landing_reward == 'shaped_v1')
            terminated[t, i] = done or deadline_failure
            truncated[t, i] = timeout and not deadline_failure
            # Accumulate episode reward
            self.episode_rewards[i] += reward
            # Track hover stability for success detection
            if env.task == "hover":
                self.hover_windows[i].append(env.is_stable_hover(env.state))
            # Render preview from env 0
            if i == 0 and self.render_every and self.preview_episodes % self.render_every == 0:
                env.render(window_name='Rocket recycling - training', wait_time=1)
            # Collect timeout states for critic bootstrap
            if timeout and not deadline_failure:
                timeouts.append(i)
                timeout_states.append(state)
            # Episode finished: record stats and reset
            if done or timeout:
                finished_rewards.append(float(self.episode_rewards[i]))
                self.finished_successes.append(self._check_success(env, i))
                # Capture terminal state info for CSV logging
                self.finished_episode_info.append({
                    'state': env.state.copy(),
                    'crash': bool(env.already_crash),
                    'landing': bool(env.already_landing),
                })
                self.hover_windows[i].clear()
                self.episode_rewards[i] = 0
                self.completed += 1
                if i == 0:
                    self.preview_episodes += 1
                state = env.reset()
            next_states.append(state)
        self.states = np.stack(next_states)
        # Bootstrap value for truncated (timeout) states so GAE is unbiased
        if timeouts:
            timeout_features = torch.from_numpy(np.stack(timeout_states))
            timeout_values[t, timeouts] = net.critic(timeout_features).squeeze(-1)
        return timeouts

    @torch.no_grad()
    def collect(self, net, horizon, gamma=.99, gae_lambda=.95):
        """Run `horizon` rollout steps across all envs and return a training batch.

        Returns:
            Tuple of (states, actions, old_log_probs, advantages, returns,
            finished_rewards) with shape (horizon*num_envs, ...) for the
            first five elements.
        """
        # --- Allocate rollout buffers ---
        observations = np.empty((horizon, self.num_envs, 9), dtype=np.float32)
        actions = torch.empty((horizon, self.num_envs), dtype=torch.long)
        rewards = torch.empty((horizon, self.num_envs))
        terminated = torch.zeros((horizon, self.num_envs), dtype=torch.bool)
        truncated = torch.zeros_like(terminated)
        timeout_values = torch.zeros((horizon, self.num_envs))
        finished_rewards = []
        self.finished_successes = []
        self.finished_episode_info = []  # Terminal state info for CSV logging
        old_values = torch.empty((horizon, self.num_envs))
        old_log_probs = torch.empty((horizon, self.num_envs))

        # --- Rollout: act, step, record ---
        for t in range(horizon):
            observations[t] = self.states
            features = torch.from_numpy(self.states)
            probs, value = net(features)
            distribution = Categorical(probs=probs)
            actions[t] = distribution.sample()
            old_log_probs[t] = distribution.log_prob(actions[t])
            old_values[t] = value.squeeze(-1)
            self._step_envs(t, actions[t].tolist(), rewards, terminated, truncated,
                            finished_rewards, timeout_values, net)

        # --- Compute GAE advantages and returns, then flatten into batch ---
        last_values = net.critic(torch.from_numpy(self.states)).squeeze(-1)
        advantages, returns = calculate_gae(
            rewards, old_values, terminated, truncated,
            timeout_values, last_values, gamma, gae_lambda)
        self.steps += horizon * self.num_envs
        batch = (torch.from_numpy(observations.reshape(-1, 9)), 
                 actions.reshape(-1), 
                 old_log_probs.reshape(-1), 
                 advantages.reshape(-1), 
                 returns.reshape(-1), 
                 finished_rewards)
        return batch
