import math
import torch
import torch.nn as nn
import torch.nn.functional as f
from torch import distributions
from torch.utils.data import DataLoader, TensorDataset


def _orthogonal_init(layer: nn.Linear, gain: float = math.sqrt(2.0), bias_const: float = 0.0) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.constant_(layer.bias, bias_const)
    return layer


class BackboneNetwork(nn.Module):
    def __init__(self, in_features, hidden_dimensions, out_features, output_gain: float = 0.01):
        super().__init__()
        self.layer1 = _orthogonal_init(nn.Linear(in_features, hidden_dimensions), gain=math.sqrt(2.0))
        self.layer2 = _orthogonal_init(nn.Linear(hidden_dimensions, hidden_dimensions), gain=math.sqrt(2.0))
        self.layer3 = _orthogonal_init(nn.Linear(hidden_dimensions, out_features), gain=output_gain)

    def forward(self, x):
        x = torch.tanh(self.layer1(x))
        x = torch.tanh(self.layer2(x))
        return self.layer3(x)


class ActorCritic(nn.Module):
    def __init__(self, actor, critic, action_dim: int = 2, init_log_std: float = -0.35):
        super().__init__()
        self.actor = actor
        self.critic = critic
        # State-independent learnable log_std (chuẩn CleanRL / SB3 cho continuous PPO)
        self.log_std = nn.Parameter(torch.full((action_dim,), float(init_log_std)))

    def forward(self, state):
        # Giữ output shape (B, 4) = [mu_raw(2), log_std(2)] để tương thích ngược 100%
        # với cross_play.py, elo_tournament.py và test_PPO.py
        mu_raw = self.actor(state)
        log_std = self.log_std.expand_as(mu_raw)
        action_params = torch.cat([mu_raw, log_std], dim=-1)
        value_pred = self.critic(state)
        return action_params, value_pred


def create_agent(input_features, hidden_dimensions):
    # Actor xuất 2 giá trị mu_raw; ActorCritic ghép thêm 2 log_std -> tổng 4 chiều
    actor = BackboneNetwork(input_features, hidden_dimensions, 2, output_gain=0.01)
    critic = BackboneNetwork(input_features, hidden_dimensions, 1, output_gain=1.0)
    return ActorCritic(actor, critic, action_dim=2, init_log_std=-0.35)


def get_distribution(action_params):
    mu_raw, raw_log_std = torch.chunk(action_params, 2, dim=-1)
    mu = torch.tanh(mu_raw)
    log_std = torch.clamp(raw_log_std, -2.0, 0.3)
    sigma = torch.exp(log_std)
    return distributions.Normal(mu, sigma)


def calculate_returns(rewards, discount_factor, last_value, masks):
    returns = torch.zeros(len(rewards), dtype=torch.float32)
    R = float(last_value)
    for t in reversed(range(len(rewards))):
        R = float(rewards[t]) + discount_factor * R * float(masks[t])
        returns[t] = R
    return returns


def calculate_gae(rewards, values, masks, last_value, gamma: float = 0.99, gae_lambda: float = 0.95):
    """Generalized Advantage Estimation (GAE-Lambda)."""
    n = len(rewards)
    advantages = torch.zeros(n, dtype=torch.float32)
    returns = torch.zeros(n, dtype=torch.float32)

    if isinstance(values, torch.Tensor):
        vals = values.detach().cpu().reshape(-1).tolist()
    else:
        vals = [float(v) for v in values]

    gae = 0.0
    next_val = float(last_value)
    for t in reversed(range(n)):
        mask = float(masks[t])
        val = float(vals[t])
        delta = float(rewards[t]) + gamma * next_val * mask - val
        gae = delta + gamma * gae_lambda * mask * gae
        advantages[t] = gae
        returns[t] = gae + val
        next_val = val

    return advantages, returns


def calculate_surrogate_loss(old_log_probs, new_log_probs, epsilon, advantages):
    advantages = advantages.detach()
    policy_ratio = (new_log_probs - old_log_probs).exp()

    surr1 = policy_ratio * advantages
    surr2 = torch.clamp(policy_ratio, 1.0 - epsilon, 1.0 + epsilon) * advantages
    return torch.min(surr1, surr2)


def calculate_losses(surr_loss, entropy, entropy_coeff, returns, value_pred, old_values=None, clip_eps=0.2):
    entropy_bonus = entropy_coeff * entropy
    policy_loss = -(surr_loss + entropy_bonus).mean()

    if old_values is not None:
        v_clipped = old_values + torch.clamp(value_pred - old_values, -clip_eps, clip_eps)
        v_loss_unclipped = (value_pred - returns) ** 2
        v_loss_clipped = (v_clipped - returns) ** 2
        value_loss = 0.5 * torch.max(v_loss_unclipped, v_loss_clipped).mean()
    else:
        value_loss = 0.5 * f.mse_loss(value_pred, returns)

    return policy_loss, value_loss


def collect_trajectories(env, agent, discount_factor, device, opponent_agent=None, reward_fn=None, max_steps=1000, gae_lambda=0.95):
    states, actions, log_probs, values, rewards, masks = [], [], [], [], [], []
    state_vecs = env.reset()
    if isinstance(state_vecs, tuple):
        state_vecs = state_vecs[0]

    done = False
    episode_reward = 0.0
    steps = 0

    while not done and steps < max_steps:
        state_tensor = torch.as_tensor(state_vecs[0], dtype=torch.float32, device=device).unsqueeze(0)
        states.append(state_tensor)

        with torch.no_grad():
            action_params, value_pred = agent(state_tensor)
            dist = get_distribution(action_params)
            action = dist.sample()
            log_prob = dist.log_prob(action).sum(dim=-1)

        action_clipped = torch.clamp(action, -1.0, 1.0).cpu().numpy()[0]
        opp_action = opponent_agent.select_action(state_vecs[1]) if opponent_agent is not None else [0.0, 0.0]

        next_state_vecs, env_rewards, env_done, info = env.step(action_clipped, opp_action)
        if isinstance(next_state_vecs, tuple):
            next_state_vecs = next_state_vecs[0]

        steps += 1
        if env_done:
            done = True
        elif steps >= max_steps:
            done = True
            info["winner"] = 0

        if reward_fn is not None:
            reward = float(reward_fn(env, info, done, next_state_vecs[0], info.get("is_collision", False)))
        else:
            reward = float(env_rewards[0]) if isinstance(env_rewards, (list, tuple)) else float(env_rewards)

        actions.append(action)
        log_probs.append(log_prob)
        values.append(value_pred)
        rewards.append(reward)
        masks.append(1.0 - float(done))

        state_vecs = next_state_vecs
        episode_reward += reward

    states = torch.cat(states)
    actions = torch.cat(actions)
    log_probs = torch.cat(log_probs).detach()
    values_t = torch.cat(values).squeeze(-1).detach()

    with torch.no_grad():
        _, last_value = agent(torch.as_tensor(state_vecs[0], dtype=torch.float32, device=device).unsqueeze(0))
        last_value = last_value.item()

    advantages, returns = calculate_gae(
        rewards, values_t, masks, last_value, gamma=discount_factor, gae_lambda=gae_lambda
    )
    advantages = advantages.to(device)
    returns = returns.to(device)
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

    return episode_reward, states, actions, log_probs, advantages, returns


def update_policy(
    agent,
    optimizer,
    states,
    actions,
    old_log_probs,
    advantages,
    returns,
    ppo_steps,
    epsilon,
    entropy_coeff,
    old_values=None,
    batch_size: int = 256,
    value_coef: float = 0.5,
    target_kl: float = 0.03,
    max_grad_norm: float = 0.5,
):
    tensors = [states, actions, old_log_probs, advantages, returns]
    has_old_values = old_values is not None
    if has_old_values:
        tensors.append(old_values)

    dataset = DataLoader(
        TensorDataset(*tensors),
        batch_size=min(batch_size, len(states)),
        shuffle=True,
    )

    total_pg_loss = 0.0
    total_v_loss = 0.0
    total_entropy = 0.0
    total_kl = 0.0
    total_clip = 0.0
    n_batches = 0
    epochs_run = 0

    for _ in range(ppo_steps):
        epoch_kl_sum = 0.0
        epoch_batches = 0

        for batch in dataset:
            if has_old_values:
                b_states, b_actions, b_old_probs, b_adv, b_ret, b_old_val = batch
            else:
                b_states, b_actions, b_old_probs, b_adv, b_ret = batch
                b_old_val = None

            action_params, value_pred = agent(b_states)
            value_pred = value_pred.squeeze(-1)

            dist = get_distribution(action_params)
            new_log_probs = dist.log_prob(b_actions).sum(dim=-1)
            entropy = dist.entropy().sum(dim=-1)

            log_ratio = new_log_probs - b_old_probs
            ratio = log_ratio.exp()

            surr_loss = calculate_surrogate_loss(
                b_old_probs, new_log_probs, epsilon, b_adv
            )
            policy_loss, value_loss = calculate_losses(
                surr_loss,
                entropy,
                entropy_coeff,
                b_ret,
                value_pred,
                old_values=b_old_val,
                clip_eps=epsilon,
            )

            loss = policy_loss + value_coef * value_loss

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(agent.parameters(), max_grad_norm)
            optimizer.step()

            with torch.no_grad():
                approx_kl = ((ratio - 1.0) - log_ratio).mean().item()
                clip_frac = ((ratio - 1.0).abs() > epsilon).float().mean().item()

            total_pg_loss += policy_loss.item()
            total_v_loss += value_loss.item()
            total_entropy += entropy.mean().item()
            total_kl += approx_kl
            total_clip += clip_frac
            n_batches += 1
            epoch_kl_sum += approx_kl
            epoch_batches += 1

        epochs_run += 1
        if target_kl is not None and epoch_batches > 0:
            if (epoch_kl_sum / epoch_batches) > target_kl:
                break

    denom = max(1, n_batches)
    return {
        "policy_loss": total_pg_loss / denom,
        "value_loss": total_v_loss / denom,
        "entropy": total_entropy / denom,
        "approx_kl": total_kl / denom,
        "clip_frac": total_clip / denom,
        "epochs_run": epochs_run,
    }
