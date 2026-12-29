"""
SAC Self-Play League Trainer (PFSP + Past Snapshots + FSM Anchors + 7 UTC Motor Pool)
=====================================================================================
Huấn luyện nâng cao từ bản vô địch SAC (model_best.pt) bằng cơ chế Mini-League:
  - 45% Self-Play với các phiên bản quá khứ trong League (PFSP: ưu tiên đấu nhiều hơn
        với những bản quá khứ khó nhằn nhất, kết hợp cả Mirror EqualHW lẫn Pool 7 động cơ UTC)
  - 25% FSM Anchor (EqualHW & UTC Pool) -> giữ phong độ bất bại trước FSM C++
  - 20% Tanker Boss Focus (JGB37-24V, 36GP-Planet, JGY370-Worm) -> luyện né trực diện / đánh sườn
  - 10% General UTC Dummy Pool (32GP+BTS, 32GP+L298N, Speeder-330, Dummy 55%)

Lưu toàn bộ checkpoint vào models/checkpoints/SAC_League/ (KHÔNG ghi đè SAC/model_best.pt),
để có thể đấu trực tiếp SAC_League vs SAC cũ trong Control Center UI!
"""

import argparse
import io
import json
import os
import random
import shutil
import sys
import time
from collections import deque

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
elif sys.stdout.encoding != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", line_buffering=True)
elif sys.stderr.encoding != "utf-8":
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", line_buffering=True)

import numpy as np
import torch

from src.env.sumo_env import SumoEnv
from src.env.config import OBS_SIZE
from src.env.opponent_profiles import (
    UTC_PROFILE_ORDER,
    get_opponent_profile,
    sample_utc_opponent_profile,
)
from src.agents.FSM_Agent.fsm_agent import FSMAgent
from src.agents.dummy_agent import DummyAgent
from src.agents.PPO.rewards import get_reward
from src.common.cross_play import ROBOT_1_STATS, apply_robot_stats
from src.agents.SAC.frame_stack import MultiScaleFrameStack, DEFAULT_STACK_OFFSETS
from src.agents.SAC.agent import GaussianActor, SACAgent, ReplayBuffer


TANKER_LIST = ["utc_jgy370_worm", "utc_jgb37_24v", "utc_36gp_planetary"]
TANKER_SET = set(TANKER_LIST)


class FrozenSACOpponent:
    """Bản sao đóng băng của 1 thành viên trong League (chạy CPU inference kèm FrameStack riêng)."""

    def __init__(self, state_dict: dict, state_dim: int, hidden_dim: int, name: str, stochastic_std: float = 0.05):
        self.name = name
        self.stochastic_std = float(stochastic_std)
        self.actor = GaussianActor(state_dim=state_dim, action_dim=2, hidden_dim=hidden_dim).to("cpu")
        self.actor.load_state_dict(state_dict)
        self.actor.eval()
        self.stacker = MultiScaleFrameStack(obs_dim=OBS_SIZE, act_dim=2, offsets=DEFAULT_STACK_OFFSETS)
        self._init = False
        self._last_act = np.zeros(2, dtype=np.float32)

    def reset(self):
        self._init = False
        self._last_act = np.zeros(2, dtype=np.float32)

    def select_action(self, obs_vec: np.ndarray) -> np.ndarray:
        if not self._init:
            st = self.stacker.reset(obs_vec)
            self._init = True
        else:
            st = self.stacker.push(obs_vec, self._last_act)
        with torch.no_grad():
            s_t = torch.as_tensor(st, dtype=torch.float32).unsqueeze(0)
            act = self.actor.deterministic_action(s_t).numpy()[0]
        if self.stochastic_std > 0.0:
            act = np.clip(act + np.random.normal(0.0, self.stochastic_std, size=2), -1.0, 1.0)
        self._last_act = act.astype(np.float32)
        return self._last_act


class LeaguePool:
    """Quản lý tập snapshot quá khứ + PFSP (Prioritized Fictitious Self-Play)."""

    def __init__(self, league_dir: str, state_dim: int, hidden_dim: int, max_members: int = 20):
        self.league_dir = league_dir
        self.state_dim = state_dim
        self.hidden_dim = hidden_dim
        self.max_members = max_members
        os.makedirs(self.league_dir, exist_ok=True)
        # Mỗi phần tử: {"name": str, "path": str, "state_dict": dict, "wins": float, "games": float}
        self.members: list[dict] = []

    def add_snapshot(self, name: str, actor_state_dict: dict, save_disk: bool = True):
        cpu_sd = {k: v.detach().cpu().clone() for k, v in actor_state_dict.items()}
        path = os.path.join(self.league_dir, f"{name}.pt")
        if save_disk:
            torch.save({
                "arch": "sac_multiscale",
                "state_dim": self.state_dim,
                "action_dim": 2,
                "hidden_dim": self.hidden_dim,
                "stack_offsets": list(DEFAULT_STACK_OFFSETS),
                "obs_dim": OBS_SIZE,
                "actor": cpu_sd,
            }, path)
        self.members.append({
            "name": name,
            "path": path,
            "state_dict": cpu_sd,
            "wins": 1.0,   # Laplace prior 0.50 WR
            "games": 2.0,
        })
        # Giữ lại thành viên seed (index 0) + (max_members - 1) bản mới nhất/khó nhất
        if len(self.members) > self.max_members:
            # Loại bỏ bản cũ (trừ index 0 = seed) có WR của ta cao nhất (dễ thắng nhất)
            removable = list(range(1, len(self.members) - 2))
            if removable:
                easiest = max(removable, key=lambda i: self.members[i]["wins"] / max(1.0, self.members[i]["games"]))
                self.members.pop(easiest)

    def sample_pfsp(self) -> tuple[int, FrozenSACOpponent]:
        """PFSP: ưu tiên chọn đối thủ quá khứ mà ta có tỷ lệ thắng thấp hơn: p ∝ (1 - wr)^2 + 0.15."""
        weights = []
        for m in self.members:
            wr = m["wins"] / max(1.0, m["games"])
            weights.append((1.0 - wr) ** 2 + 0.15)
        idx = random.choices(range(len(self.members)), weights=weights, k=1)[0]
        m = self.members[idx]
        opp = FrozenSACOpponent(
            m["state_dict"],
            state_dim=self.state_dim,
            hidden_dim=self.hidden_dim,
            name=m["name"],
            stochastic_std=0.04,
        )
        return idx, opp

    def record_result(self, idx: int, won: bool):
        if 0 <= idx < len(self.members):
            m = self.members[idx]
            # Exponential moving average để phản ánh phong độ hiện tại thay vì quá khứ quá xa
            m["games"] = m["games"] * 0.96 + 1.0
            m["wins"] = m["wins"] * 0.96 + (1.0 if won else 0.0)


def parse_args():
    parser = argparse.ArgumentParser(description="SAC Self-Play League Trainer (PFSP + FSM + UTC 7-Motor Pool)")
    parser.add_argument("--episodes", type=int, default=3000, help="Total league training episodes")
    parser.add_argument("--max-steps", type=int, default=1200, help="Max steps per episode (120Hz; 1200 = 10s)")
    parser.add_argument("--init-from", type=str, default="models/checkpoints/SAC/model_best.pt", help="Seed champion checkpoint")
    parser.add_argument("--actor-lr", type=float, default=5e-5, help="Actor learning rate (gentle for league fine-tuning)")
    parser.add_argument("--critic-lr", type=float, default=3e-4, help="Critic learning rate")
    parser.add_argument("--init-alpha", type=float, default=0.025, help="Initial SAC entropy temperature alpha")
    parser.add_argument("--anchor-coef", type=float, default=0.05, help="Small anti-forgetting anchor to seed champion (decays to 0)")
    parser.add_argument("--anchor-decay-eps", type=int, default=300, help="Episodes over which seed anchor decays to 0")
    parser.add_argument("--warmup-steps", type=int, default=8000, help="Initial league buffer steps before critic warmup")
    parser.add_argument("--critic-warmup-updates", type=int, default=350, help="Critic-only updates before Actor unfreezes")
    parser.add_argument("--batch-size", type=int, default=256, help="SAC minibatch size")
    parser.add_argument("--updates-per-ep", type=int, default=150, help="Max GPU updates per episode")
    parser.add_argument("--snapshot-every", type=int, default=60, help="Add current actor to League every N episodes")
    parser.add_argument("--eval-every", type=int, default=25, help="Deterministic 20-match League Eval interval")
    parser.add_argument("--hidden-dim", type=int, default=256, help="Hidden layer size")
    parser.add_argument("--model-dir", type=str, default="models/checkpoints/SAC_League", help="Output directory")
    parser.add_argument("--seed", type=int, default=123)
    return parser.parse_args()


def sample_league_match(league: LeaguePool):
    """
    45% Past Self-Play League (PFSP: 50% Mirror EqualHW + 50% UTC Motor Pool)
    25% FSM Anchor (60% EqualHW + 40% UTC Motor Pool)
    20% Tanker Boss Focus (JGY370 / JGB37-24V / 36GP-Planet — Dummy 100% hoặc FSM)
    10% General UTC Dummy Pool (100% & 55%)
    """
    roll = random.random()
    if roll < 0.45:
        idx, opp = league.sample_pfsp()
        if random.random() < 0.55:
            stats2 = ROBOT_1_STATS
            hw_tag = "Mir"
        else:
            stats2 = sample_utc_opponent_profile()
            hw_tag = stats2["short_label"][:5]
        return opp, stats2, f"SP:{opp.name[-4:]}/{hw_tag}", idx

    if roll < 0.70:
        opp = FSMAgent()
        if random.random() < 0.65:
            stats2 = ROBOT_1_STATS
            hw_tag = "Mir"
        else:
            stats2 = sample_utc_opponent_profile()
            hw_tag = stats2["short_label"][:5]
        return opp, stats2, f"FSM/{hw_tag}", -1

    if roll < 0.90:
        pid = random.choice(TANKER_LIST)
        stats2 = get_opponent_profile(pid)
        if random.random() < 0.65:
            opp = DummyAgent(power_scale=1.0)
            tag = "TD100"
        else:
            opp = FSMAgent()
            tag = "TFSM"
        return opp, stats2, f"{tag}/{stats2['short_label'][:6]}", -1

    stats2 = sample_utc_opponent_profile()
    pwr = 1.0 if random.random() < 0.6 else 0.55
    opp = DummyAgent(power_scale=pwr)
    return opp, stats2, f"D{int(pwr*100)}/{stats2['short_label'][:6]}", -1


def evaluate_league(agent: SACAgent, seed_actor_sd: dict, state_dim: int, hidden_dim: int, max_steps: int = 1200):
    """
    Bộ đánh giá League cố định 20 trận (deterministic, std=0):
      - 6 trận vs Seed SAC cũ (EqualHW)       -> đo tiến bộ Self-Play thực sự (vsSeed)
      - 7 trận vs FSM (6 EqualHW + 1 32GP)    -> đo phong độ khắc chế FSM (vsFSM)
      - 7 trận vs Dummy(100%) đủ 7 động cơ UTC -> đo sức mạnh đa phần cứng (vsUTC + Tankers)
    """
    stacker = MultiScaleFrameStack(obs_dim=OBS_SIZE, act_dim=2, offsets=DEFAULT_STACK_OFFSETS)
    wins = losses = draws = 0
    seed_w = seed_l = 0
    fsm_w = fsm_l = 0
    utc_w = tanker_w = 0
    total_rew = 0.0

    # --- A. 6 trận vs Seed SAC (EqualHW) ---
    env_s = SumoEnv(render_mode=False, domain_randomization=False)
    env_s.scenario_index = 0
    seed_opp = FrozenSACOpponent(seed_actor_sd, state_dim=state_dim, hidden_dim=hidden_dim, name="seed", stochastic_std=0.0)
    for _ in range(6):
        env_s.reset(randPositions=False)
        apply_robot_stats(env_s, ROBOT_1_STATS, ROBOT_1_STATS)
        obs = env_s._get_all_state_vecs()
        st = stacker.reset(obs[0])
        seed_opp.reset()
        ep_rew = 0.0
        for step in range(1, max_steps + 1):
            a1 = agent.select_action(st, deterministic=True)
            a2 = seed_opp.select_action(obs[1])
            obs, _, env_done, info = env_s.step(a1, a2)
            done = env_done or (step >= max_steps)
            if done and not env_done:
                info["winner"] = 0
            ep_rew += get_reward(None, info, done, obs[0], info.get("is_collision", False), max_steps=float(max_steps))
            if done:
                w = info.get("winner", 0)
                if w == 1:
                    wins += 1
                    seed_w += 1
                elif w == 2:
                    losses += 1
                    seed_l += 1
                else:
                    draws += 1
                break
            st = stacker.push(obs[0], a1)
        total_rew += ep_rew

    # --- B. 7 trận vs FSM (6 EqualHW + 1 32GP+BTS) ---
    env_f = SumoEnv(render_mode=False, domain_randomization=False)
    env_f.scenario_index = 0
    for r in range(7):
        env_f.reset(randPositions=False)
        stats2 = ROBOT_1_STATS if r < 6 else get_opponent_profile("utc_32gp_bts")
        apply_robot_stats(env_f, ROBOT_1_STATS, stats2)
        obs = env_f._get_all_state_vecs()
        st = stacker.reset(obs[0])
        opp = FSMAgent()
        ep_rew = 0.0
        for step in range(1, max_steps + 1):
            a1 = agent.select_action(st, deterministic=True)
            a2 = opp.select_action(obs[1])
            obs, _, env_done, info = env_f.step(a1, a2)
            done = env_done or (step >= max_steps)
            if done and not env_done:
                info["winner"] = 0
            ep_rew += get_reward(None, info, done, obs[0], info.get("is_collision", False), max_steps=float(max_steps))
            if done:
                w = info.get("winner", 0)
                if w == 1:
                    wins += 1
                    fsm_w += 1
                elif w == 2:
                    losses += 1
                    fsm_l += 1
                else:
                    draws += 1
                break
            st = stacker.push(obs[0], a1)
        total_rew += ep_rew

    # --- C. 7 trận vs Dummy(100%) trên 7 động cơ UTC ---
    env_u = SumoEnv(render_mode=False, domain_randomization=False)
    env_u.scenario_index = 0
    for pid in UTC_PROFILE_ORDER:
        env_u.reset(randPositions=False)
        apply_robot_stats(env_u, ROBOT_1_STATS, get_opponent_profile(pid))
        obs = env_u._get_all_state_vecs()
        st = stacker.reset(obs[0])
        opp = DummyAgent(1.0)
        ep_rew = 0.0
        for step in range(1, max_steps + 1):
            a1 = agent.select_action(st, deterministic=True)
            a2 = opp.select_action(obs[1])
            obs, _, env_done, info = env_u.step(a1, a2)
            done = env_done or (step >= max_steps)
            if done and not env_done:
                info["winner"] = 0
            ep_rew += get_reward(None, info, done, obs[0], info.get("is_collision", False), max_steps=float(max_steps))
            if done:
                w = info.get("winner", 0)
                if w == 1:
                    wins += 1
                    utc_w += 1
                    if pid in TANKER_SET:
                        tanker_w += 1
                elif w == 2:
                    losses += 1
                else:
                    draws += 1
                break
            st = stacker.push(obs[0], a1)
        total_rew += ep_rew

    rounds = 20
    return {
        "wr": wins / rounds,
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "seed_w": seed_w,
        "seed_l": seed_l,
        "fsm_w": fsm_w,
        "fsm_l": fsm_l,
        "utc_w": utc_w,
        "tanker_w": tanker_w,
        "avg_rew": total_rew / rounds,
    }


def _league_score(ev: dict) -> float:
    return (
        ev["wr"] * 100.0
        + ev["avg_rew"]
        + ev["seed_w"] * 3.0
        + ev["fsm_w"] * 2.5
        + ev["tanker_w"] * 6.0
        - ev["fsm_l"] * 2.0
    )


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    os.makedirs(args.model_dir, exist_ok=True)
    league_dir = os.path.join(args.model_dir, "league")
    os.makedirs(league_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"

    stacker = MultiScaleFrameStack(obs_dim=OBS_SIZE, act_dim=2, offsets=DEFAULT_STACK_OFFSETS)
    state_dim = stacker.stacked_dim

    agent = SACAgent(
        state_dim=state_dim,
        action_dim=2,
        hidden_dim=args.hidden_dim,
        device=device,
        actor_lr=args.actor_lr,
        critic_lr=args.critic_lr,
        alpha_lr=8e-5,
        gamma=0.99,
        tau=0.005,
        init_alpha=args.init_alpha,
        target_entropy=-2.0,
        bc_anchor_coef=args.anchor_coef,
    )

    if not os.path.exists(args.init_from):
        raise FileNotFoundError(f"Seed checkpoint not found: {args.init_from}")

    agent.load_checkpoint(args.init_from, load_critics=True, load_optimizers=False)
    agent.freeze_bc_reference()
    seed_actor_sd = {k: v.detach().cpu().clone() for k, v in agent.actor.state_dict().items()}

    league = LeaguePool(league_dir=league_dir, state_dim=state_dim, hidden_dim=args.hidden_dim, max_members=20)
    league.add_snapshot("snap_0000_seed", seed_actor_sd, save_disk=True)

    # Nạp thêm bản BC cũ (nếu có) vào League làm đối thủ đa dạng phong cách giống FSM
    bc_path = "models/checkpoints/SAC/model_bc.pt"
    if os.path.exists(bc_path) and os.path.abspath(bc_path) != os.path.abspath(args.init_from):
        try:
            bc_ckpt = torch.load(bc_path, map_location="cpu", weights_only=False)
            if "actor" in bc_ckpt and bc_ckpt.get("state_dim", state_dim) == state_dim:
                league.add_snapshot("snap_0001_bc", bc_ckpt["actor"], save_disk=False)
        except Exception:
            pass

    buffer = ReplayBuffer(state_dim=state_dim, action_dim=2, capacity=350_000)
    env = SumoEnv(render_mode=False, domain_randomization=True)

    print(f"[LEAGUE] Seed Champion: {args.init_from} | Initial League Size: {len(league.members)}")
    print(f"[LEAGUE] Device: {device.type.upper()} ({gpu_name}) | Mix: 45% Self-Play PFSP + 25% FSM + 20% Tankers + 10% UTC Dummy")

    ev0 = evaluate_league(agent, seed_actor_sd, state_dim, args.hidden_dim, max_steps=args.max_steps)
    best_score = _league_score(ev0)
    print(
        f"[BASELINE @Ep0000] Det-WR={ev0['wr']:.1%} ({ev0['wins']}W-{ev0['losses']}L-{ev0['draws']}D) "
        f"| vsSeed={ev0['seed_w']}W-{ev0['seed_l']}L/6 | vsFSM={ev0['fsm_w']}W-{ev0['fsm_l']}L/7 "
        f"| vsUTC={ev0['utc_w']}/7 (Tankers={ev0['tanker_w']}/3) | EvalRew={ev0['avg_rew']:+.1f}"
    )

    best_path = os.path.join(args.model_dir, "model_best.pt")
    if not os.path.exists(best_path):
        agent.save_actor(best_path, extra_meta={
            "stack_offsets": list(DEFAULT_STACK_OFFSETS),
            "obs_dim": OBS_SIZE,
            "league_seed": args.init_from,
            "eval": ev0,
        })

    win_hist = deque(maxlen=50)
    rew_hist = deque(maxlen=50)
    total_steps = 0
    critic_warmed = False
    t_start = time.time()
    last_metrics = None

    try:
        for ep in range(1, args.episodes + 1):
            if args.anchor_coef > 0.0 and args.anchor_decay_eps > 0:
                frac = max(0.0, 1.0 - (ep - 1) / float(args.anchor_decay_eps))
                agent.bc_anchor_coef = args.anchor_coef * frac

            opp, stats2, opp_label, league_idx = sample_league_match(league)
            env.reset(randPositions=True)
            apply_robot_stats(env, ROBOT_1_STATS, stats2)
            obs = env._get_all_state_vecs()
            st = stacker.reset(obs[0])
            if hasattr(opp, "reset"):
                opp.reset()

            ep_rew = 0.0
            ep_steps = 0
            winner = 0
            for step in range(1, args.max_steps + 1):
                if not critic_warmed:
                    det_a = agent.select_action(st, deterministic=True)
                    a1 = np.clip(det_a + np.random.normal(0.0, 0.10, size=2).astype(np.float32), -1.0, 1.0)
                else:
                    a1 = agent.select_action(st, deterministic=False)

                a2 = opp.select_action(obs[1])
                next_obs, _, env_done, info = env.step(a1, a2)
                done = env_done or (step >= args.max_steps)
                if done and not env_done:
                    info["winner"] = 0

                rew = get_reward(
                    None,
                    info,
                    done,
                    next_obs[0],
                    info.get("is_collision", False),
                    max_steps=float(args.max_steps),
                )
                next_st = stacker.push(next_obs[0], a1)
                buffer.add(st, a1, rew, next_st, env_done)

                obs = next_obs
                st = next_st
                ep_rew += rew
                ep_steps += 1
                total_steps += 1
                if done:
                    winner = info.get("winner", 0)
                    break

            win_hist.append(1.0 if winner == 1 else 0.0)
            rew_hist.append(ep_rew)
            if league_idx >= 0:
                league.record_result(league_idx, won=(winner == 1))

            # --- Critic Warmup trên dữ liệu League trước khi mở khóa Actor ---
            if not critic_warmed and len(buffer) >= args.warmup_steps:
                print(f"\n[LEAGUE] Du {len(buffer):,} mau buffer -> Critic Warmup ({args.critic_warmup_updates} buoc)...")
                for _ in range(args.critic_warmup_updates):
                    last_metrics = agent.update(buffer, batch_size=args.batch_size, update_actor=False)
                critic_warmed = True
                print(f"[LEAGUE] Critic Warmup xong! critic_loss={last_metrics['critic_loss']:.3f} | q_mean={last_metrics['q_mean']:+.2f}\n")

            elif critic_warmed and len(buffer) >= max(args.batch_size * 4, 2048):
                n_updates = min(args.updates_per_ep, max(32, ep_steps // 3))
                for _ in range(n_updates):
                    last_metrics = agent.update(buffer, batch_size=args.batch_size, update_actor=True)
                agent.sync_rollout_actor()

            if ep == 1 or ep % 5 == 0 or winner == 1:
                wr50 = sum(win_hist) / len(win_hist)
                avg_r50 = sum(rew_hist) / len(rew_hist)
                sps = total_steps / max(1e-3, time.time() - t_start)
                st_str = "WIN " if winner == 1 else ("LOSE" if winner == 2 else "DRAW")
                m_str = (
                    f"q={last_metrics['q_mean']:+.1f} a={last_metrics['alpha']:.3f} std={last_metrics['std']:.2f}"
                    if last_metrics is not None
                    else f"buf={len(buffer)}/{args.warmup_steps}"
                )
                print(
                    f"Ep {ep:04d} [{opp_label:13s}] | {st_str} | St:{ep_steps:4d} | Rew:{ep_rew:6.1f} | "
                    f"WR(50):{wr50:5.1%} | AvgR:{avg_r50:6.1f} | {m_str} | L={len(league.members)} | {sps:4.0f} sps"
                )

            # Định kỳ thêm bản sao mới vào League Pool
            if critic_warmed and ep % args.snapshot_every == 0:
                snap_name = f"snap_{ep:04d}"
                league.add_snapshot(snap_name, agent.actor.state_dict(), save_disk=True)
                print(f"[LEAGUE+] Da them thanh vien moi '{snap_name}' vao League (tong: {len(league.members)} thanh vien)")

            if ep % 15 == 0:
                agent.save_full(
                    os.path.join(args.model_dir, "model_temp.pt"),
                    extra_meta={"stack_offsets": list(DEFAULT_STACK_OFFSETS), "obs_dim": OBS_SIZE, "episode": ep},
                )

            if ep % args.eval_every == 0:
                ev = evaluate_league(agent, seed_actor_sd, state_dim, args.hidden_dim, max_steps=args.max_steps)
                score = _league_score(ev)
                print(
                    f"[EVAL @Ep{ep:04d}] Det-WR={ev['wr']:.1%} ({ev['wins']}W-{ev['losses']}L-{ev['draws']}D) "
                    f"| vsSeed={ev['seed_w']}W-{ev['seed_l']}L/6 | vsFSM={ev['fsm_w']}W-{ev['fsm_l']}L/7 "
                    f"| vsUTC={ev['utc_w']}/7 (Tankers={ev['tanker_w']}/3) | EvalRew={ev['avg_rew']:+.1f}"
                )
                if score > best_score:
                    best_score = score
                    agent.save_actor(best_path, extra_meta={
                        "stack_offsets": list(DEFAULT_STACK_OFFSETS),
                        "obs_dim": OBS_SIZE,
                        "episode": ep,
                        "eval": ev,
                    })
                    league.add_snapshot(f"snap_{ep:04d}_best", agent.actor.state_dict(), save_disk=True)
                    print(
                        f"[BEST] Cap nhat {best_path} (Det-WR={ev['wr']:.1%}, "
                        f"vsSeed={ev['seed_w']}/6, vsFSM={ev['fsm_w']}/7, Tankers={ev['tanker_w']}/3)"
                    )

            stop_flag = os.path.join(args.model_dir, "STOP_TRAIN")
            if os.path.exists(stop_flag):
                try:
                    os.remove(stop_flag)
                except OSError:
                    pass
                print("\n[!] Phat hien co STOP_TRAIN — dang dung League an toan va luu checkpoint...")
                raise KeyboardInterrupt

    except KeyboardInterrupt:
        print("\n[!] Dung train SAC League — dang luu checkpoint phut chot...")
    finally:
        final_path = os.path.join(args.model_dir, "model_final_interrupt.pt")
        agent.save_full(final_path, extra_meta={
            "stack_offsets": list(DEFAULT_STACK_OFFSETS),
            "obs_dim": OBS_SIZE,
            "total_steps": total_steps,
            "league_size": len(league.members),
        })
        print(f"[INFO] Da luu SAC League checkpoint tai: {final_path}")


if __name__ == "__main__":
    main()
