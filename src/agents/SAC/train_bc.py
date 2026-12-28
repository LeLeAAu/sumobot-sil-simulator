"""
Phase 1: Behavior Cloning (Imitation Learning) from FSMAgent.

Thu thập nhanh ~100-150 trận đấu mẫu của FSMAgent (chạy xác xe CAD thật ROBOT_1_STATS)
đấu với Pool 7 động cơ UTC (Dummy 100%, Dummy 55%, và FSM), sau đó huấn luyện
GaussianActor (Multi-Scale 5-frame stack = 90 dims, 0 chân GPIO thêm) bắt chước FSM
trong ~1 phút trên GPU RTX 3050 Ti -> lưu ra models/checkpoints/SAC/model_bc.pt.
"""

import argparse
import io
import os
import random
import sys
import time

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
elif sys.stdout.encoding != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from src.env.sumo_env import SumoEnv
from src.env.config import OBS_SIZE
from src.env.opponent_profiles import (
    UTC_PROFILE_ORDER,
    get_opponent_profile,
    sample_utc_opponent_profile,
)
from src.agents.FSM_Agent.fsm_agent import FSMAgent
from src.agents.dummy_agent import DummyAgent
from src.common.cross_play import ROBOT_1_STATS, apply_robot_stats
from src.agents.SAC.frame_stack import MultiScaleFrameStack, DEFAULT_STACK_OFFSETS
from src.agents.SAC.agent import SACAgent


def collect_fsm_demos(episodes: int = 120, max_steps: int = 1000, seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)

    env = SumoEnv(render_mode=False, domain_randomization=True)
    stacker = MultiScaleFrameStack(obs_dim=OBS_SIZE, act_dim=2, offsets=DEFAULT_STACK_OFFSETS)

    states_list = []
    actions_list = []
    wins = 0
    total_steps = 0
    t0 = time.time()

    print(f"[BC] Bat dau thu thap {episodes} tran mau tu FSMAgent tren Pool 7 dong co UTC...")
    for ep in range(1, episodes + 1):
        # Đa dạng đối thủ & phần cứng để BC học đủ mọi trạng thái (STRIKE, BRAKE, EDGE_AVOID, SIDE_GUARD, FLANK)
        roll = random.random()
        if roll < 0.45:
            opp = FSMAgent()
            stats2 = ROBOT_1_STATS if random.random() < 0.6 else sample_utc_opponent_profile()
        elif roll < 0.80:
            opp = DummyAgent(power_scale=1.0)
            stats2 = sample_utc_opponent_profile()
        else:
            opp = DummyAgent(power_scale=0.55)
            stats2 = sample_utc_opponent_profile()

        expert = FSMAgent()
        env.reset(randPositions=True)
        apply_robot_stats(env, ROBOT_1_STATS, stats2)
        obs = env._get_all_state_vecs()
        stacked = stacker.reset(obs[0])

        # 20% trận trộn nhiễu nhỏ vào lệnh thực thi (DAgger-lite) để học kỹ năng tự sửa lái khi bị lệch góc
        inject_noise = (random.random() < 0.20)

        for step in range(1, max_steps + 1):
            exp_act = np.asarray(expert.select_action(obs[0]), dtype=np.float32)
            states_list.append(stacked.copy())
            actions_list.append(exp_act.copy())

            if inject_noise:
                exec_act = np.clip(exp_act + np.random.normal(0.0, 0.08, size=2).astype(np.float32), -1.0, 1.0)
            else:
                exec_act = exp_act

            opp_act = opp.select_action(obs[1])
            next_obs, _, done, info = env.step(exec_act, opp_act)
            total_steps += 1
            if done:
                if info.get("winner") == 1:
                    wins += 1
                break
            obs = next_obs
            stacked = stacker.push(obs[0], exec_act)

        if ep % 30 == 0 or ep == episodes:
            dt = time.time() - t0
            print(f"  [Collect {ep:3d}/{episodes}] samples={total_steps:6d} | expert_wins={wins}/{ep} | {dt:.1f}s")

    states_arr = np.asarray(states_list, dtype=np.float32)
    actions_arr = np.asarray(actions_list, dtype=np.float32)
    return states_arr, actions_arr


def evaluate_bc_actor(agent: SACAgent, max_steps: int = 900):
    stacker = MultiScaleFrameStack(obs_dim=OBS_SIZE, act_dim=2, offsets=DEFAULT_STACK_OFFSETS)
    results = {}

    # 1. Đánh 6 trận vs FSM (EqualHW)
    env = SumoEnv(render_mode=False, domain_randomization=False)
    env.scenario_index = 0
    sc_fsm = [0, 0, 0]
    for _ in range(6):
        env.reset(randPositions=False)
        apply_robot_stats(env, ROBOT_1_STATS, ROBOT_1_STATS)
        obs = env._get_all_state_vecs()
        st = stacker.reset(obs[0])
        opp = FSMAgent()
        for _ in range(max_steps):
            a1 = agent.select_action(st, deterministic=True)
            a2 = opp.select_action(obs[1])
            obs, _, done, info = env.step(a1, a2)
            if done:
                w = info.get("winner", 0)
                if w == 1: sc_fsm[0] += 1
                elif w == 2: sc_fsm[1] += 1
                else: sc_fsm[2] += 1
                break
            st = stacker.push(obs[0], a1)
        else:
            sc_fsm[2] += 1
    results["vs_fsm_equal"] = tuple(sc_fsm)

    # 2. Đánh 7 trận vs Dummy(100%) trên đủ 7 động cơ UTC
    env = SumoEnv(render_mode=False, domain_randomization=False)
    env.scenario_index = 0
    sc_utc = [0, 0, 0]
    for pid in UTC_PROFILE_ORDER:
        env.reset(randPositions=False)
        apply_robot_stats(env, ROBOT_1_STATS, get_opponent_profile(pid))
        obs = env._get_all_state_vecs()
        st = stacker.reset(obs[0])
        opp = DummyAgent(1.0)
        for _ in range(max_steps):
            a1 = agent.select_action(st, deterministic=True)
            a2 = opp.select_action(obs[1])
            obs, _, done, info = env.step(a1, a2)
            if done:
                w = info.get("winner", 0)
                if w == 1: sc_utc[0] += 1
                elif w == 2: sc_utc[1] += 1
                else: sc_utc[2] += 1
                break
            st = stacker.push(obs[0], a1)
        else:
            sc_utc[2] += 1
    results["vs_dummy_utc7"] = tuple(sc_utc)
    return results


def main():
    parser = argparse.ArgumentParser(description="Behavior Cloning Pretraining from FSMAgent for Multi-Scale SAC")
    parser.add_argument("--episodes", type=int, default=120, help="Number of expert FSM episodes to collect")
    parser.add_argument("--max-steps", type=int, default=900, help="Max steps per demo episode")
    parser.add_argument("--epochs", type=int, default=40, help="Supervised BC training epochs")
    parser.add_argument("--batch-size", type=int, default=512, help="BC batch size")
    parser.add_argument("--lr", type=float, default=1.5e-3, help="BC learning rate")
    parser.add_argument("--hidden-dim", type=int, default=256, help="Actor/Critic hidden layer width")
    parser.add_argument("--out-dir", type=str, default="models/checkpoints/SAC", help="Checkpoint output dir")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"

    states, actions = collect_fsm_demos(episodes=args.episodes, max_steps=args.max_steps, seed=args.seed)
    state_dim = states.shape[1]

    # Chia 90% train / 10% val
    n = len(states)
    perm = np.random.permutation(n)
    split = int(n * 0.90)
    tr_idx, va_idx = perm[:split], perm[split:]

    train_ds = TensorDataset(torch.from_numpy(states[tr_idx]), torch.from_numpy(actions[tr_idx]))
    val_s = torch.from_numpy(states[va_idx]).to(device)
    val_a = torch.from_numpy(actions[va_idx]).to(device)
    loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=False)

    agent = SACAgent(state_dim=state_dim, action_dim=2, hidden_dim=args.hidden_dim, device=device)
    opt = torch.optim.AdamW(agent.actor.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-4)

    print(f"\n[BC] Huan luyen Actor ({state_dim} -> {args.hidden_dim} -> {args.hidden_dim} -> 2) tren {device.type.upper()} ({gpu_name})")
    print(f"[BC] Train samples: {len(tr_idx):,} | Val samples: {len(va_idx):,} | Epochs: {args.epochs}")

    best_val = float("inf")
    best_state = None
    t0 = time.time()

    for ep in range(1, args.epochs + 1):
        agent.actor.train()
        tr_loss_sum = 0.0
        for bs, ba in loader:
            bs = bs.to(device)
            ba = ba.to(device)
            mean, log_std = agent.actor(bs)
            pred = torch.tanh(mean)
            # Kết hợp MSE + SmoothL1 + giữ log_std gọn quanh -1.8 (std ≈ 0.16) để sẵn sàng vào SAC
            loss_act = 0.7 * F.mse_loss(pred, ba) + 0.3 * F.smooth_l1_loss(pred, ba, beta=0.1)
            loss_std = 0.01 * F.mse_loss(log_std, torch.full_like(log_std, -1.8))
            loss = loss_act + loss_std

            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(agent.actor.parameters(), 2.0)
            opt.step()
            tr_loss_sum += float(loss_act.item()) * len(bs)

        sched.step()
        tr_loss = tr_loss_sum / max(1, len(tr_idx))

        agent.actor.eval()
        with torch.no_grad():
            va_pred = agent.actor.deterministic_action(val_s)
            va_mse = float(F.mse_loss(va_pred, val_a).item())
            va_mae = float(F.l1_loss(va_pred, val_a).item())

        if va_mse < best_val:
            best_val = va_mse
            best_state = {k: v.detach().cpu().clone() for k, v in agent.actor.state_dict().items()}

        if ep == 1 or ep % 10 == 0 or ep == args.epochs:
            print(f"  Epoch {ep:2d}/{args.epochs} | train_loss={tr_loss:.5f} | val_mse={va_mse:.5f} | val_mae={va_mae:.4f} | {time.time()-t0:.1f}s")

    if best_state is not None:
        agent.actor.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    agent.sync_rollout_actor()

    bc_path = os.path.join(args.out_dir, "model_bc.pt")
    agent.save_actor(bc_path, extra_meta={
        "stack_offsets": list(DEFAULT_STACK_OFFSETS),
        "obs_dim": OBS_SIZE,
        "val_mse": best_val,
    })
    print(f"\n[BC] Da luu model clone FSM tai: {bc_path} (best val_mse={best_val:.5f})")

    # Kiểm chứng nhanh bản clone ngay lập tức
    ev = evaluate_bc_actor(agent, max_steps=900)
    f_w, f_l, f_d = ev["vs_fsm_equal"]
    u_w, u_l, u_d = ev["vs_dummy_utc7"]
    print(f"[BC EVAL] vs FSM (EqualHW, 6 rounds):     {f_w}W - {f_l}L - {f_d}D")
    print(f"[BC EVAL] vs Dummy (7 UTC motors):        {u_w}W - {u_l}L - {u_d}D")


if __name__ == "__main__":
    main()
