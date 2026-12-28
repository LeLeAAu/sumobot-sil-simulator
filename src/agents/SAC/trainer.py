"""
Phase 2: Off-Policy SAC Fine-Tuning with Multi-Scale Frame Stacking (0 extra GPIO pins)
         on the 7-Profile UTC Opponent Hardware Pool + FSM.

Các cơ chế đảm bảo học vượt trội hơn FSM mà không bị sập policy lúc mới nạp BC:
  1. Warm-start Replay Buffer: thu thập sẵn ~12,000 bước từ chính model BC / FSM.
  2. Critic Warmup: cập nhật riêng Twin Q1/Q2 trong 400 bước (đóng băng Actor) để Critic
     hội tụ chuẩn trước khi bắt đầu tối ưu Actor.
  3. Decaying BC-Anchor: neo nhẹ Actor vào bản BC trong giai đoạn đầu rồi giảm dần về 0
     để SAC tự do tiến hóa chiến thuật né trực diện JGB37-24V & phá deadlock.
  4. Off-Policy Replay Buffer 300,000 bước: học lại nhiều lần mọi trận thắng hiếm trước
     FSM và 3 trùm Tanker (JGY370, JGB37-24V, 36GP-Planet).
  5. Hỗ trợ dừng an toàn từ xa qua file cờ models/checkpoints/SAC/STOP_TRAIN.
"""

import argparse
import io
import json
import os
import random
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
from src.agents.SAC.agent import SACAgent, ReplayBuffer


TANKER_IDS = {"utc_jgy370_worm", "utc_jgb37_24v", "utc_36gp_planetary"}


def parse_args():
    parser = argparse.ArgumentParser(description="Multi-Scale Frame-Stacked SAC Trainer (BC -> RL on UTC Pool)")
    parser.add_argument("--episodes", type=int, default=5000, help="Total training episodes")
    parser.add_argument("--max-steps", type=int, default=1200, help="Max steps per episode (120Hz; 1200 = 10s)")
    parser.add_argument("--init-from", type=str, default="models/checkpoints/SAC/model_bc.pt", help="Initial BC/SAC checkpoint")
    parser.add_argument("--fresh", action="store_true", help="Train SAC from scratch without loading BC")
    parser.add_argument("--equal-hw", action="store_true", help="Train only on equal ROBOT_1_STATS (disable UTC pool)")
    parser.add_argument("--actor-lr", type=float, default=8e-5, help="Actor learning rate")
    parser.add_argument("--critic-lr", type=float, default=3e-4, help="Critic learning rate")
    parser.add_argument("--init-alpha", type=float, default=0.05, help="Initial SAC entropy temperature alpha")
    parser.add_argument("--bc-anchor", type=float, default=0.25, help="Initial BC anchor regularization weight (decays to 0)")
    parser.add_argument("--bc-decay-eps", type=int, default=400, help="Episodes over which BC anchor decays to 0")
    parser.add_argument("--warmup-steps", type=int, default=12000, help="Replay transitions collected before updates")
    parser.add_argument("--critic-warmup-updates", type=int, default=400, help="Critic-only updates before Actor unfreezes")
    parser.add_argument("--batch-size", type=int, default=256, help="SAC minibatch size")
    parser.add_argument("--updates-per-ep", type=int, default=160, help="Max GPU gradient updates per episode")
    parser.add_argument("--eval-every", type=int, default=25, help="Deterministic eval interval (episodes)")
    parser.add_argument("--hidden-dim", type=int, default=256, help="Hidden layer size")
    parser.add_argument("--model-dir", type=str, default="models/checkpoints/SAC", help="Checkpoint directory")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def sample_training_opponent(use_utc_pool: bool):
    roll = random.random()
    if roll < 0.45:
        opp = FSMAgent()
        if use_utc_pool and random.random() < 0.40:
            stats2 = sample_utc_opponent_profile()
            label = f"FSM/{stats2['short_label'][:7]}"
        else:
            stats2 = ROBOT_1_STATS
            label = "FSM/Mirror"
    elif roll < 0.85:
        opp = DummyAgent(power_scale=1.0)
        if use_utc_pool:
            stats2 = sample_utc_opponent_profile()
            label = f"D100/{stats2['short_label'][:7]}"
        else:
            stats2 = ROBOT_1_STATS
            label = "D100/Mirror"
    else:
        opp = DummyAgent(power_scale=0.55)
        if use_utc_pool:
            stats2 = sample_utc_opponent_profile()
            label = f"D55/{stats2['short_label'][:7]}"
        else:
            stats2 = ROBOT_1_STATS
            label = "D55/Mirror"
    return opp, stats2, label


def evaluate_sac_deterministic(agent: SACAgent, max_steps: int = 1200):
    """
    Bộ benchmark chuẩn cố định 14 trận (deterministic, std=0):
      - 7 trận vs Dummy(100%) trên ĐỦ 7 cấu hình động cơ/driver UTC (theo dõi riêng 3 Tanker!)
      - 7 trận vs FSM (6 trận EqualHW 6 góc UTC + 1 trận FSM cầm 32GP+BTS)
    """
    stacker = MultiScaleFrameStack(obs_dim=OBS_SIZE, act_dim=2, offsets=DEFAULT_STACK_OFFSETS)
    wins = losses = draws = 0
    fsm_wins = fsm_losses = 0
    utc_wins = tanker_wins = 0
    total_rew = 0.0

    # --- A. 7 trận vs Dummy(100%) trên 7 động cơ UTC ---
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
                    utc_wins += 1
                    if pid in TANKER_IDS:
                        tanker_wins += 1
                elif w == 2:
                    losses += 1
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
                    fsm_wins += 1
                elif w == 2:
                    losses += 1
                    fsm_losses += 1
                else:
                    draws += 1
                break
            st = stacker.push(obs[0], a1)
        total_rew += ep_rew

    rounds = 14
    return {
        "wr": wins / rounds,
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "utc_wins": utc_wins,
        "tanker_wins": tanker_wins,
        "fsm_wins": fsm_wins,
        "fsm_losses": fsm_losses,
        "avg_rew": total_rew / rounds,
    }


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    os.makedirs(args.model_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    use_utc_pool = not args.equal_hw

    stacker = MultiScaleFrameStack(obs_dim=OBS_SIZE, act_dim=2, offsets=DEFAULT_STACK_OFFSETS)
    state_dim = stacker.stacked_dim

    agent = SACAgent(
        state_dim=state_dim,
        action_dim=2,
        hidden_dim=args.hidden_dim,
        device=device,
        actor_lr=args.actor_lr,
        critic_lr=args.critic_lr,
        alpha_lr=1e-4,
        gamma=0.99,
        tau=0.005,
        init_alpha=args.init_alpha,
        target_entropy=-2.0,
        bc_anchor_coef=args.bc_anchor if (not args.fresh) else 0.0,
    )

    loaded_bc = False
    if not args.fresh and args.init_from and os.path.exists(args.init_from):
        agent.load_checkpoint(args.init_from, load_critics=True, load_optimizers=False)
        agent.freeze_bc_reference()
        loaded_bc = True
        print(f"[SAC] Da nap khoi tao tu: {args.init_from} (bc_anchor={args.bc_anchor:.2f} -> 0 sau {args.bc_decay_eps} ep)")
    else:
        print("[SAC] Che do --fresh: train moi hoan toan tu dau.")

    buffer = ReplayBuffer(state_dim=state_dim, action_dim=2, capacity=300_000)
    env = SumoEnv(render_mode=False, domain_randomization=True)

    print(f"[SAC] Device: {device.type.upper()} ({gpu_name}) | StateDim: {state_dim} (5-scale stack, 0 GPIO them)")
    print(f"[SAC] Opponent Pool: {'7 UTC Motor/Driver Profiles + FSM' if use_utc_pool else 'EqualHW Mirror + FSM'} | max_steps={args.max_steps}")

    # Đo baseline @Ep00000 để chỉ ghi đè model_best.pt khi thật sự vượt kỷ lục
    ev0 = evaluate_sac_deterministic(agent, max_steps=args.max_steps)
    best_score = ev0["wr"] * 100.0 + ev0["avg_rew"] + ev0["tanker_wins"] * 4.0 + ev0["fsm_wins"] * 2.0
    print(
        f"[BASELINE @Ep00000] Det-WR={ev0['wr']:.1%} ({ev0['wins']}W-{ev0['losses']}L-{ev0['draws']}D) "
        f"| vsUTC={ev0['utc_wins']}/7 (Tankers={ev0['tanker_wins']}/3) | vsFSM={ev0['fsm_wins']}W-{ev0['fsm_losses']}L/7 "
        f"| EvalRew={ev0['avg_rew']:+.1f}"
    )

    best_path = os.path.join(args.model_dir, "model_best.pt")
    if not os.path.exists(best_path):
        agent.save_actor(best_path, extra_meta={"stack_offsets": list(DEFAULT_STACK_OFFSETS), "obs_dim": OBS_SIZE})

    win_hist = deque(maxlen=50)
    rew_hist = deque(maxlen=50)
    total_steps = 0
    critic_warmed = not loaded_bc
    t_start = time.time()
    last_metrics = None

    try:
        for ep in range(1, args.episodes + 1):
            # Giảm dần neo BC theo lịch trình tuyến tính
            if loaded_bc and args.bc_anchor > 0.0 and args.bc_decay_eps > 0:
                frac = max(0.0, 1.0 - (ep - 1) / float(args.bc_decay_eps))
                agent.bc_anchor_coef = args.bc_anchor * frac

            opp, stats2, opp_label = sample_training_opponent(use_utc_pool)
            env.reset(randPositions=True)
            apply_robot_stats(env, ROBOT_1_STATS, stats2)
            obs = env._get_all_state_vecs()
            st = stacker.reset(obs[0])
            if hasattr(opp, "reset"):
                opp.reset()

            ep_rew = 0.0
            ep_steps = 0
            winner = 0
            # Trong pha thu thập buffer đầu tiên, dùng chính sách có nhiễu nhẹ của BC
            for step in range(1, args.max_steps + 1):
                if not critic_warmed and loaded_bc:
                    det_a = agent.select_action(st, deterministic=True)
                    a1 = np.clip(det_a + np.random.normal(0.0, 0.12, size=2).astype(np.float32), -1.0, 1.0)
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
                # Chỉ set terminal=True khi thật sự kết thúc trận (không phải cắt timeout) để Q bootstrap chuẩn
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

            # --- Critic Warmup ngay khi đủ buffer lần đầu ---
            if not critic_warmed and len(buffer) >= args.warmup_steps:
                print(f"\n[SAC] Du {len(buffer):,} mau buffer -> Chay Critic Warmup ({args.critic_warmup_updates} buoc, dong bang Actor)...")
                for _ in range(args.critic_warmup_updates):
                    last_metrics = agent.update(buffer, batch_size=args.batch_size, update_actor=False)
                critic_warmed = True
                print(f"[SAC] Critic Warmup xong! critic_loss={last_metrics['critic_loss']:.3f} | q_mean={last_metrics['q_mean']:+.2f}\n")

            # --- Off-Policy SAC Updates trên GPU RTX 3050 Ti ---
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
                    f"Ep {ep:04d} [{opp_label:12s}] | {st_str} | St:{ep_steps:4d} | Rew:{ep_rew:6.1f} | "
                    f"WR(50):{wr50:5.1%} | AvgR:{avg_r50:6.1f} | {m_str} | {sps:4.0f} sps"
                )

            # Lưu tạm mỗi 15 tập
            if ep % 15 == 0:
                agent.save_full(
                    os.path.join(args.model_dir, "model_temp.pt"),
                    extra_meta={"stack_offsets": list(DEFAULT_STACK_OFFSETS), "obs_dim": OBS_SIZE, "episode": ep},
                )

            # Đánh giá Deterministic mỗi eval_every tập
            if ep % args.eval_every == 0:
                ev = evaluate_sac_deterministic(agent, max_steps=args.max_steps)
                score = ev["wr"] * 100.0 + ev["avg_rew"] + ev["tanker_wins"] * 4.0 + ev["fsm_wins"] * 2.0
                print(
                    f"[EVAL @Ep{ep:04d}] Det-WR={ev['wr']:.1%} ({ev['wins']}W-{ev['losses']}L-{ev['draws']}D) "
                    f"| vsUTC={ev['utc_wins']}/7 (Tankers={ev['tanker_wins']}/3) | vsFSM={ev['fsm_wins']}W-{ev['fsm_losses']}L/7 "
                    f"| EvalRew={ev['avg_rew']:+.1f} | bc_w={agent.bc_anchor_coef:.3f}"
                )
                if score > best_score:
                    best_score = score
                    agent.save_actor(best_path, extra_meta={
                        "stack_offsets": list(DEFAULT_STACK_OFFSETS),
                        "obs_dim": OBS_SIZE,
                        "episode": ep,
                        "eval": ev,
                    })
                    print(f"[BEST] Cap nhat {best_path} (Det-WR={ev['wr']:.1%}, Tankers={ev['tanker_wins']}/3, vsFSM={ev['fsm_wins']}/7)")

            # Kiểm tra cờ dừng từ xa STOP_TRAIN
            stop_flag = os.path.join(args.model_dir, "STOP_TRAIN")
            if os.path.exists(stop_flag):
                try:
                    os.remove(stop_flag)
                except OSError:
                    pass
                print("\n[!] Phat hien co STOP_TRAIN — dang dung an toan va luu checkpoint...")
                raise KeyboardInterrupt

    except KeyboardInterrupt:
        print("\n[!] Dung train SAC — dang luu checkpoint phut chot...")
    finally:
        final_path = os.path.join(args.model_dir, "model_final_interrupt.pt")
        agent.save_full(final_path, extra_meta={
            "stack_offsets": list(DEFAULT_STACK_OFFSETS),
            "obs_dim": OBS_SIZE,
            "total_steps": total_steps,
        })
        print(f"[INFO] Da luu SAC checkpoint tai: {final_path}")


if __name__ == "__main__":
    main()
