"""
Soft Actor-Critic (SAC) with Squashed Gaussian Policy, Twin Critics,
Automatic Entropy Tuning, Replay Buffer, and BC-Anchor Support.

Thiết kế gọn nhẹ, chạy cực nhanh trên GPU RTX 3050 Ti, hỗ trợ:
  1. Pre-training Behavior Cloning (Supervised Learning) từ FSMAgent
  2. Critic Warmup (đóng băng Actor để Q1/Q2 hội tụ trước khi fine-tune)
  3. Off-policy Replay Buffer 300,000 bước (tận dụng lại mọi trận thắng hiếm)
"""

import copy
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

LOG_STD_MIN = -5.0
LOG_STD_MAX = 1.0


def _orthogonal_init(layer: nn.Linear, gain: float = math.sqrt(2.0), bias_const: float = 0.0):
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.constant_(layer.bias, bias_const)
    return layer


class GaussianActor(nn.Module):
    def __init__(self, state_dim: int, action_dim: int = 2, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            _orthogonal_init(nn.Linear(state_dim, hidden_dim)),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            _orthogonal_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.mean_head = _orthogonal_init(nn.Linear(hidden_dim, action_dim), gain=0.05)
        self.log_std_head = _orthogonal_init(nn.Linear(hidden_dim, action_dim), gain=0.05)
        # Khởi tạo log_std thấp vừa phải (~0.20) để khi fine-tune từ BC không bị rung loạn
        nn.init.constant_(self.log_std_head.bias, -1.6)

    def forward(self, state: torch.Tensor):
        h = self.net(state)
        mean = self.mean_head(h)
        log_std = torch.clamp(self.log_std_head(h), LOG_STD_MIN, LOG_STD_MAX)
        return mean, log_std

    def deterministic_action(self, state: torch.Tensor) -> torch.Tensor:
        mean, _ = self.forward(state)
        return torch.tanh(mean)

    def sample(self, state: torch.Tensor):
        mean, log_std = self.forward(state)
        std = log_std.exp()
        normal = Normal(mean, std)
        z = normal.rsample()
        action = torch.tanh(z)
        # Jacobian correction cho biến đổi tanh
        log_prob = normal.log_prob(z) - torch.log(1.0 - action.pow(2) + 1e-6)
        log_prob = log_prob.sum(dim=-1, keepdim=True)
        det_action = torch.tanh(mean)
        return action, log_prob, det_action, std


class TwinQCritic(nn.Module):
    def __init__(self, state_dim: int, action_dim: int = 2, hidden_dim: int = 256):
        super().__init__()
        in_dim = state_dim + action_dim
        self.q1 = nn.Sequential(
            _orthogonal_init(nn.Linear(in_dim, hidden_dim)),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            _orthogonal_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            _orthogonal_init(nn.Linear(hidden_dim, 1), gain=1.0),
        )
        self.q2 = nn.Sequential(
            _orthogonal_init(nn.Linear(in_dim, hidden_dim)),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            _orthogonal_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            _orthogonal_init(nn.Linear(hidden_dim, 1), gain=1.0),
        )

    def forward(self, state: torch.Tensor, action: torch.Tensor):
        x = torch.cat([state, action], dim=-1)
        return self.q1(x), self.q2(x)


class ReplayBuffer:
    """Ring-buffer hiệu năng cao lưu trên RAM (NumPy float32) và đẩy batch lên GPU khi update."""

    def __init__(self, state_dim: int, action_dim: int = 2, capacity: int = 300_000):
        self.capacity = int(capacity)
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.ptr = 0
        self.size = 0

        self.states = np.zeros((self.capacity, self.state_dim), dtype=np.float32)
        self.actions = np.zeros((self.capacity, self.action_dim), dtype=np.float32)
        self.rewards = np.zeros((self.capacity, 1), dtype=np.float32)
        self.next_states = np.zeros((self.capacity, self.state_dim), dtype=np.float32)
        self.dones = np.zeros((self.capacity, 1), dtype=np.float32)

    def add(self, s, a, r, ns, done):
        self.states[self.ptr] = s
        self.actions[self.ptr] = a
        self.rewards[self.ptr, 0] = float(r)
        self.next_states[self.ptr] = ns
        self.dones[self.ptr, 0] = 1.0 if done else 0.0
        self.ptr = (self.ptr + 1) % self.capacity
        if self.size < self.capacity:
            self.size += 1

    def sample(self, batch_size: int, device: torch.device):
        idx = np.random.randint(0, self.size, size=batch_size)
        return (
            torch.as_tensor(self.states[idx], dtype=torch.float32, device=device),
            torch.as_tensor(self.actions[idx], dtype=torch.float32, device=device),
            torch.as_tensor(self.rewards[idx], dtype=torch.float32, device=device),
            torch.as_tensor(self.next_states[idx], dtype=torch.float32, device=device),
            torch.as_tensor(self.dones[idx], dtype=torch.float32, device=device),
        )

    def __len__(self):
        return self.size


class SACAgent:
    def __init__(
        self,
        state_dim: int,
        action_dim: int = 2,
        hidden_dim: int = 256,
        device: torch.device | str = "cuda",
        actor_lr: float = 1e-4,
        critic_lr: float = 3e-4,
        alpha_lr: float = 1e-4,
        gamma: float = 0.99,
        tau: float = 0.005,
        init_alpha: float = 0.05,
        target_entropy: float = -2.0,
        bc_anchor_coef: float = 0.0,
    ):
        self.device = torch.device(device)
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.hidden_dim = int(hidden_dim)
        self.gamma = float(gamma)
        self.tau = float(tau)
        self.target_entropy = float(target_entropy)
        self.bc_anchor_coef = float(bc_anchor_coef)

        self.actor = GaussianActor(state_dim, action_dim, hidden_dim).to(self.device)
        self.critic = TwinQCritic(state_dim, action_dim, hidden_dim).to(self.device)
        self.critic_target = copy.deepcopy(self.critic).to(self.device)
        self.critic_target.eval()

        # Bản sao Actor trên CPU cho single-step inference không tốn overhead PCIe
        self.rollout_actor = GaussianActor(state_dim, action_dim, hidden_dim).to("cpu")
        self.rollout_actor.eval()
        self.sync_rollout_actor()

        # Bản tham chiếu BC đóng băng (nếu bật bc_anchor_coef > 0 để chống quên kỹ năng nền)
        self.bc_ref_actor = None

        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=actor_lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=critic_lr)

        self.log_alpha = torch.tensor(
            [math.log(max(1e-4, init_alpha))], dtype=torch.float32, device=self.device, requires_grad=True
        )
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=alpha_lr)

    @property
    def alpha(self) -> float:
        return float(self.log_alpha.exp().item())

    def sync_rollout_actor(self):
        self.rollout_actor.load_state_dict(
            {k: v.detach().cpu() for k, v in self.actor.state_dict().items()}
        )

    def freeze_bc_reference(self):
        self.bc_ref_actor = copy.deepcopy(self.actor).to(self.device)
        self.bc_ref_actor.eval()
        for p in self.bc_ref_actor.parameters():
            p.requires_grad_(False)

    def select_action(self, stacked_obs: np.ndarray, deterministic: bool = False) -> np.ndarray:
        with torch.no_grad():
            s_t = torch.as_tensor(stacked_obs, dtype=torch.float32).unsqueeze(0)
            if deterministic:
                act = self.rollout_actor.deterministic_action(s_t)
            else:
                act, _, _, _ = self.rollout_actor.sample(s_t)
            return act.numpy()[0].astype(np.float32)

    def update(self, buffer: ReplayBuffer, batch_size: int = 256, update_actor: bool = True) -> dict:
        s, a, r, ns, d = buffer.sample(batch_size, self.device)
        alpha_t = self.log_alpha.exp().detach()

        # --- 1. Cập nhật Twin Critics ---
        with torch.no_grad():
            next_a, next_lp, _, _ = self.actor.sample(ns)
            q1_next, q2_next = self.critic_target(ns, next_a)
            q_next = torch.min(q1_next, q2_next) - alpha_t * next_lp
            q_target = r + self.gamma * (1.0 - d) * q_next

        q1_pred, q2_pred = self.critic(s, a)
        critic_loss = F.smooth_l1_loss(q1_pred, q_target) + F.smooth_l1_loss(q2_pred, q_target)

        self.critic_opt.zero_grad()
        critic_loss.backward()
        nn.utils.clip_grad_norm_(self.critic.parameters(), 5.0)
        self.critic_opt.step()

        # Soft update target networks
        with torch.no_grad():
            for p, pt in zip(self.critic.parameters(), self.critic_target.parameters()):
                pt.data.mul_(1.0 - self.tau).add_(p.data, alpha=self.tau)

        actor_loss_val = 0.0
        bc_loss_val = 0.0
        mean_std = 0.0

        # --- 2. Cập nhật Actor & Alpha (bỏ qua trong giai đoạn Critic Warmup) ---
        if update_actor:
            new_a, lp, det_a, std = self.actor.sample(s)
            q1_new, q2_new = self.critic(s, new_a)
            q_new = torch.min(q1_new, q2_new)
            actor_loss = (alpha_t * lp - q_new).mean()

            if self.bc_anchor_coef > 0.0 and self.bc_ref_actor is not None:
                with torch.no_grad():
                    ref_a = self.bc_ref_actor.deterministic_action(s)
                bc_reg = F.mse_loss(det_a, ref_a)
                actor_loss = actor_loss + self.bc_anchor_coef * bc_reg
                bc_loss_val = float(bc_reg.item())

            self.actor_opt.zero_grad()
            actor_loss.backward()
            nn.utils.clip_grad_norm_(self.actor.parameters(), 2.0)
            self.actor_opt.step()

            # Tự động điều chỉnh entropy temperature alpha
            alpha_loss = -(self.log_alpha * (lp.detach() + self.target_entropy)).mean()
            self.alpha_opt.zero_grad()
            alpha_loss.backward()
            self.alpha_opt.step()
            with torch.no_grad():
                # Giữ alpha trong khoảng lành mạnh [0.005, 0.30] để không sụp hoặc nổ nhiễu
                self.log_alpha.clamp_(math.log(0.005), math.log(0.30))

            actor_loss_val = float(actor_loss.item())
            mean_std = float(std.mean().item())

        return {
            "critic_loss": float(critic_loss.item()),
            "actor_loss": actor_loss_val,
            "bc_loss": bc_loss_val,
            "alpha": self.alpha,
            "q_mean": float(q1_pred.mean().item()),
            "std": mean_std,
        }

    def save_actor(self, path: str, extra_meta: dict | None = None):
        payload = {
            "arch": "sac_multiscale",
            "state_dim": self.state_dim,
            "action_dim": self.action_dim,
            "hidden_dim": self.hidden_dim,
            "actor": self.actor.state_dict(),
        }
        if extra_meta:
            payload.update(extra_meta)
        tmp = path + ".tmp"
        torch.save(payload, tmp)
        import os
        if os.path.exists(tmp):
            os.replace(tmp, path)

    def save_full(self, path: str, extra_meta: dict | None = None):
        payload = {
            "arch": "sac_multiscale",
            "state_dim": self.state_dim,
            "action_dim": self.action_dim,
            "hidden_dim": self.hidden_dim,
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "critic_target": self.critic_target.state_dict(),
            "log_alpha": self.log_alpha.detach().cpu(),
            "actor_opt": self.actor_opt.state_dict(),
            "critic_opt": self.critic_opt.state_dict(),
            "alpha_opt": self.alpha_opt.state_dict(),
        }
        if extra_meta:
            payload.update(extra_meta)
        tmp = path + ".tmp"
        torch.save(payload, tmp)
        import os
        if os.path.exists(tmp):
            os.replace(tmp, path)

    def load_checkpoint(self, path: str, load_critics: bool = True, load_optimizers: bool = False):
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.actor.load_state_dict(ckpt["actor"])
        if load_critics and "critic" in ckpt:
            self.critic.load_state_dict(ckpt["critic"])
            if "critic_target" in ckpt:
                self.critic_target.load_state_dict(ckpt["critic_target"])
            else:
                self.critic_target.load_state_dict(ckpt["critic"])
        if load_critics and "log_alpha" in ckpt:
            with torch.no_grad():
                self.log_alpha.copy_(ckpt["log_alpha"].to(self.device))
        if load_optimizers:
            if "actor_opt" in ckpt:
                self.actor_opt.load_state_dict(ckpt["actor_opt"])
            if "critic_opt" in ckpt:
                self.critic_opt.load_state_dict(ckpt["critic_opt"])
            if "alpha_opt" in ckpt:
                self.alpha_opt.load_state_dict(ckpt["alpha_opt"])
        self.sync_rollout_actor()
        return ckpt
