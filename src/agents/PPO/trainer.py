import argparse
import io
import json
import math
import os
import random
import shutil
import sys
import time
from collections import deque

# Force UTF-8 + line-buffered output so logs stream immediately on Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
elif sys.stdout.encoding != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", line_buffering=True)
elif sys.stderr.encoding != "utf-8":
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", line_buffering=True)

import pygame
import torch
import torch.optim as optim

from src.agents.PPO.agent import (
    calculate_gae,
    create_agent,
    get_distribution,
    update_policy,
)
from src.agents.PPO.rewards import get_reward
from src.env.sumo_env import SumoEnv
from src.env.config import OBS_SIZE
from src.agents.FSM_Agent.fsm_agent import FSMAgent
from src.agents.dummy_agent import DummyAgent
from src.agents.real_dummy_agent import RealDummyAgent
from src.common.mlflow_utils import MLflowManager
from src.common.cross_play import ROBOT_1_STATS, ROBOT_2_STATS, apply_robot_stats
from src.env.opponent_profiles import (
    UTC_PROFILE_ORDER,
    get_opponent_profile,
    sample_utc_opponent_profile,
)


DEFAULT_CFG = {
    "lr": 3e-4,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "ppo_epochs": 8,
    "batch_size": 256,
    "eps_clip": 0.2,
    "entropy_coef": 0.001,
    "value_coef": 0.5,
    "target_kl": 0.03,
    "update_every_steps": 2048,
    "max_steps": 800,
    "episodes": 50000,
    "render": False,
    "model_dir": "models/checkpoints/PPO/",
}

# 4 giai đoạn huấn luyện Curriculum tự động tăng độ khó
CURRICULUM_STAGES = {
    0: {
        "name": "Stage0_RealDummy",
        "desc": "RealDummy đứng yên — học xoay radar, lao húc và giữ sân",
        "min_eps": 50,
        "promote_wr": 0.80,
        "domain_rand": False,
    },
    1: {
        "name": "Stage1_DummyEasy",
        "desc": "DummyAgent hạng nhẹ (0.85kg, 50% ga) — học đuổi bám, chống phản công & giữ nhiệt",
        "min_eps": 60,
        "promote_wr": 0.75,
        "domain_rand": False,
        "opp_mass": 0.85,
    },
    2: {
        "name": "Stage2_DummyFull",
        "desc": "DummyAgent đồng cân (65-100% ga) + Domain Randomization",
        "min_eps": 80,
        "promote_wr": 0.65,
        "domain_rand": True,
        "opp_mass": None,
    },
    3: {
        "name": "Stage3_MixedFSM",
        "desc": "Tổng hợp FSM (55%) + Dummy (45%) + Domain Randomization",
        "min_eps": 999999,
        "promote_wr": 1.01,
        "domain_rand": True,
    },
}


def sample_opponent_for_stage(stage: int):
    if stage == 0:
        return RealDummyAgent(), "RealDummy"
    if stage == 1:
        return DummyAgent(power_scale=0.50), "Dummy(50%)"
    if stage == 2:
        p = random.uniform(0.65, 1.00)
        return DummyAgent(power_scale=p), f"Dummy({int(round(p*100))}%)"
    # Stage 3: Pool đa dạng chống overfitting
    roll = random.random()
    if roll < 0.55:
        return FSMAgent(), "FSM"
    if roll < 0.85:
        return DummyAgent(power_scale=1.0), "Dummy(100%)"
    return DummyAgent(power_scale=0.55), "Dummy(55%)"


def parse_args():
    parser = argparse.ArgumentParser(description="SumoBot Curriculum PPO Trainer")
    parser.add_argument("--episodes", type=int, default=DEFAULT_CFG["episodes"], help="Total training episodes")
    parser.add_argument("--max-steps", type=int, default=DEFAULT_CFG["max_steps"], help="Max steps per episode (120Hz)")
    parser.add_argument("--update-steps", type=int, default=DEFAULT_CFG["update_every_steps"], help="Rollout steps per PPO update")
    parser.add_argument("--lr", type=float, default=DEFAULT_CFG["lr"], help="Learning rate")
    parser.add_argument("--entropy-coef", type=float, default=DEFAULT_CFG["entropy_coef"], help="Entropy bonus coefficient")
    parser.add_argument("--max-std", type=float, default=0.33, help="Upper cap on action std at Stage >= 2 (default 0.33)")
    parser.add_argument("--render", action="store_true", help="Enable live Pygame rendering (slower)")
    parser.add_argument("--fresh", action="store_true", help="Ignore existing checkpoints and train from scratch")
    parser.add_argument("--init-from", type=str, default="", help="Load initial model weights from a specific .pt file")
    parser.add_argument("--stage", type=int, default=None, choices=[0, 1, 2, 3], help="Start directly at curriculum stage N")
    parser.add_argument("--lock-stage", action="store_true", help="Stay at the selected stage without auto-promoting")
    parser.add_argument("--equal-hw", action="store_true", help="Use identical ROBOT_1_STATS for both robots in all stages")
    parser.add_argument("--utc-pool", action="store_true", help="Sample diverse UTC opponent motor/driver/battery hardware in Stage 3")
    parser.add_argument("--no-mlflow", action="store_true", help="Disable MLflow logging for fast smoke runs")
    parser.add_argument("--model-dir", type=str, default=DEFAULT_CFG["model_dir"], help="Directory for saving checkpoints")
    return parser.parse_args()


def _atomic_save(obj, path: str):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    if os.path.exists(tmp):
        os.replace(tmp, path)


def evaluate_stage_deterministic(
    rollout_model,
    stage: int,
    equal_hw: bool,
    max_steps: int,
    rounds: int = 12,
    utc_pool: bool = False,
):
    """Đánh giá thực lực thật (deterministic tanh(mu), std=0) trên đủ 12 góc đặt chuẩn UTC."""
    eval_env = SumoEnv(render_mode=False, domain_randomization=False)
    eval_env.scenario_index = 0
    wins, losses, draws = 0, 0, 0
    fsm_wins, fsm_total = 0, 0
    total_rew = 0.0

    for r in range(rounds):
        if stage == 3:
            # Cố định tỷ lệ đối thủ trong Eval Stage 3 (6 FSM + 4 Dummy 100% + 2 Dummy 55%) để so sánh công bằng tuyệt đối
            if r % 2 == 0:
                opp_agent, is_fsm = FSMAgent(), True
            elif r % 6 == 1:
                opp_agent, is_fsm = DummyAgent(power_scale=0.55), False
            else:
                opp_agent, is_fsm = DummyAgent(power_scale=1.00), False
        elif stage == 2:
            opp_agent, is_fsm = DummyAgent(power_scale=0.85 if r % 2 == 0 else 1.00), False
        else:
            opp_agent, _ = sample_opponent_for_stage(stage)
            is_fsm = False

        eval_env.reset(randPositions=False)
        if utc_pool and stage >= 3:
            prof_name = UTC_PROFILE_ORDER[r % len(UTC_PROFILE_ORDER)]
            base_stats2 = get_opponent_profile(prof_name)
        else:
            base_stats2 = ROBOT_1_STATS if (equal_hw or stage < 3) else ROBOT_2_STATS
        opp_mass = CURRICULUM_STAGES[stage].get("opp_mass")
        if opp_mass is not None:
            stats2 = dict(base_stats2)
            stats2["mass"] = opp_mass
        else:
            stats2 = base_stats2
        apply_robot_stats(eval_env, ROBOT_1_STATS, stats2)
        obs = eval_env._get_all_state_vecs()
        if hasattr(opp_agent, "reset"):
            opp_agent.reset()

        if is_fsm:
            fsm_total += 1
        ep_rew = 0.0
        for step in range(1, max_steps + 1):
            with torch.no_grad():
                s_t = torch.as_tensor(obs[0], dtype=torch.float32).unsqueeze(0)
                a_p, _ = rollout_model(s_t)
                mu, _ = torch.chunk(a_p, 2, dim=-1)
                act1 = torch.tanh(mu).numpy()[0]
            act2 = opp_agent.select_action(obs[1])
            obs, _, env_done, info = eval_env.step(act1, act2)
            done = env_done or (step >= max_steps)
            if done and not env_done:
                info["winner"] = 0
            ep_rew += get_reward(None, info, done, obs[0], info.get("is_collision", False), max_steps=float(max_steps))
            if done:
                w = info.get("winner", 0)
                if w == 1:
                    wins += 1
                    if is_fsm:
                        fsm_wins += 1
                elif w == 2:
                    losses += 1
                else:
                    draws += 1
                break
        total_rew += ep_rew

    return {
        "wr": wins / max(1, rounds),
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "fsm_wins": fsm_wins,
        "fsm_total": fsm_total,
        "avg_rew": total_rew / max(1, rounds),
    }


def train(args=None):
    if args is None:
        args = parse_args()

    cfg = dict(DEFAULT_CFG)
    cfg.update({
        "episodes": args.episodes,
        "max_steps": args.max_steps,
        "update_every_steps": args.update_steps,
        "lr": args.lr,
        "entropy_coef": args.entropy_coef,
        "max_std": max(0.09, min(1.0, float(args.max_std))),
        "render": args.render,
        "model_dir": args.model_dir,
        "equal_hw": args.equal_hw,
        "utc_pool": args.utc_pool,
    })
    max_log_std_s2 = math.log(cfg["max_std"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(cfg["model_dir"], exist_ok=True)

    mlflow_mgr = None
    if not args.no_mlflow:
        try:
            mlflow_mgr = MLflowManager(experiment_name="SumoBot_Training")
            mlflow_mgr.start_run(run_name="PPO_Curriculum_v2", config=cfg)
        except Exception as e:
            print(f"[WARNING] Khong the khoi tao MLflow ({e}), tiep tuc khong log MLflow.")
            mlflow_mgr = None

    model = create_agent(OBS_SIZE, 128).to(device)
    optimizer = optim.Adam(model.parameters(), lr=cfg["lr"], eps=1e-5)
    # Bản sao nhẹ trên CPU cho single-step rollout (tránh overhead PCIe mỗi tick 120Hz),
    # còn toàn bộ batch PPO backprop (2048 samples x 8 epochs) chạy trên GPU RTX.
    rollout_model = create_agent(OBS_SIZE, 128).to("cpu")
    rollout_model.eval()

    stage = 0 if args.stage is None else args.stage
    curriculum_meta_path = os.path.join(cfg["model_dir"], "curriculum_state.json")

    if args.init_from and os.path.exists(args.init_from):
        model.load_state_dict(torch.load(args.init_from, map_location=device, weights_only=True))
        print(f"[INFO] Da nap trong so khoi tao tu --init-from: {args.init_from}")
    elif not args.fresh:
        checkpoint_candidates = [
            os.path.join(cfg["model_dir"], "model_final_interrupt.pt"),
            os.path.join(cfg["model_dir"], "model_best.pt"),
            os.path.join(cfg["model_dir"], "model_temp.pt"),
        ]
        loaded = False
        for path in checkpoint_candidates:
            if os.path.exists(path):
                try:
                    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
                    print(f"[INFO] Da nap model tu: {path}")
                    loaded = True
                    break
                except Exception as e:
                    print(f"[WARNING] Bo qua checkpoint cu khong tuong thich ({path}): {e}")

        if loaded:
            for opt_path in [
                os.path.join(cfg["model_dir"], "optimizer_final_interrupt.pt"),
                os.path.join(cfg["model_dir"], "optimizer_temp.pt"),
            ]:
                if os.path.exists(opt_path):
                    try:
                        optimizer.load_state_dict(torch.load(opt_path, map_location=device, weights_only=True))
                        print(f"[INFO] Da nap optimizer tu: {opt_path}")
                        break
                    except Exception:
                        pass

            if args.stage is None and os.path.exists(curriculum_meta_path):
                try:
                    with open(curriculum_meta_path, "r", encoding="utf-8") as f:
                        meta = json.load(f)
                        stage = int(meta.get("stage", 0))
                        print(f"[INFO] Tiep tuc Curriculum tai Stage {stage} ({CURRICULUM_STAGES[stage]['name']})")
                except Exception:
                    pass
        else:
            print("[INFO] Khong co checkpoint tuong thich — bat dau train moi tu dau.")
    else:
        print("[INFO] Che do --fresh: train moi hoan toan tu dau.")

    # Giữ trần độ nhiễu std hợp lý ở Stage >= 2 để tay lái 120Hz không rung lệch trục
    if stage >= 2:
        with torch.no_grad():
            model.log_std.clamp_(max=max_log_std_s2)

    rollout_model.load_state_dict({k: v.detach().cpu() for k, v in model.state_dict().items()})
    env = SumoEnv(render_mode=cfg["render"], domain_randomization=CURRICULUM_STAGES[stage]["domain_rand"])

    win_history = deque(maxlen=50)
    reward_history = deque(maxlen=50)
    stage_eps = 0
    best_stage_seen = stage
    best_eval_score = float("-inf")
    last_eval_wr = 0.0

    # Nếu khởi tạo từ checkpoint sẵn có (--init-from), đo mốc baseline @Ep00000 để không ghi đè model_best.pt bởi bản kém hơn
    if args.init_from and os.path.exists(args.init_from):
        ev0 = evaluate_stage_deterministic(
            rollout_model, stage, cfg["equal_hw"], cfg["max_steps"], rounds=12, utc_pool=cfg["utc_pool"]
        )
        best_eval_score = ev0["wr"] * 100.0 + ev0["avg_rew"]
        last_eval_wr = ev0["wr"]
        fsm_str0 = f" | vsFSM={ev0['fsm_wins']}/{ev0['fsm_total']}" if ev0["fsm_total"] > 0 else ""
        print(
            f"[BASELINE S{stage} @Ep00000] Det-WR={ev0['wr']:.1%} "
            f"({ev0['wins']}W-{ev0['losses']}L-{ev0['draws']}D){fsm_str0} | EvalRew={ev0['avg_rew']:+.1f} "
            f"(max_std={cfg['max_std']:.2f}, lr={cfg['lr']:.1e})"
        )

    buffer_steps = 0
    total_steps = 0
    update_count = 0
    storage = {"s": [], "a": [], "lp": [], "v": [], "adv": [], "ret": []}
    last_metrics = None
    t_start = time.time()

    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"[INFO] Bat dau huan luyen Curriculum PPO tren {device.type.upper()} ({gpu_name})")
    print(f"[INFO] Stage {stage}: {CURRICULUM_STAGES[stage]['name']} — {CURRICULUM_STAGES[stage]['desc']}")

    try:
        for ep in range(1, cfg["episodes"] + 1):
            env.domain_randomization = CURRICULUM_STAGES[stage]["domain_rand"]
            opp_agent, opp_label = sample_opponent_for_stage(stage)

            env.reset(randPositions=True)
            if cfg["utc_pool"] and stage >= 3:
                base_stats2 = sample_utc_opponent_profile()
                opp_label = f"{opp_label[:5]}/{base_stats2['short_label'][:6]}"
            else:
                base_stats2 = ROBOT_1_STATS if (cfg["equal_hw"] or stage < 3) else ROBOT_2_STATS
            opp_mass = CURRICULUM_STAGES[stage].get("opp_mass")
            if opp_mass is not None:
                stats2 = dict(base_stats2)
                stats2["mass"] = opp_mass
            else:
                stats2 = base_stats2
            apply_robot_stats(env, ROBOT_1_STATS, stats2)
            state_vecs = env._get_all_state_vecs()
            env.last_state_vecs = state_vecs
            if hasattr(opp_agent, "reset"):
                opp_agent.reset()

            done, ep_rew, ep_steps = False, 0.0, 0
            ep_data = {"s": [], "a": [], "lp": [], "v": [], "r": [], "m": []}

            while not done:
                if cfg["render"]:
                    for event in pygame.event.get():
                        if event.type == pygame.QUIT:
                            print("\n[!] Phat hien dong cua so. Dang luu progress...")
                            raise KeyboardInterrupt
                    env.render(
                        names=["PPO", opp_label],
                        archs=["PPO", opp_label],
                        agents=[None, opp_agent],
                    )

                s_t = torch.as_tensor(state_vecs[0], dtype=torch.float32).unsqueeze(0)

                with torch.no_grad():
                    a_p, v_p = rollout_model(s_t)
                    dist = get_distribution(a_p)
                    act = dist.sample()
                    lp = dist.log_prob(act).sum(-1)
                act_np = torch.clamp(act, -1.0, 1.0).numpy()[0]

                o_act_np = opp_agent.select_action(state_vecs[1])
                next_state_vecs, _, env_done, info = env.step(act_np, o_act_np)

                ep_steps += 1
                if env_done:
                    done = True
                elif ep_steps >= cfg["max_steps"]:
                    done = True
                    info["winner"] = 0
                else:
                    done = False

                rew = get_reward(
                    None,
                    info,
                    done,
                    next_state_vecs[0],
                    info.get("is_collision", False),
                    max_steps=float(cfg["max_steps"]),
                )

                ep_data["s"].append(s_t)
                ep_data["a"].append(act)
                ep_data["lp"].append(lp)
                ep_data["v"].append(v_p.squeeze(-1))
                ep_data["r"].append(rew)
                ep_data["m"].append(0.0 if done else 1.0)

                state_vecs = next_state_vecs
                ep_rew += rew
                buffer_steps += 1
                total_steps += 1

            # --- GAE-Lambda Advantages & Returns ---
            with torch.no_grad():
                _, last_v = rollout_model(torch.as_tensor(state_vecs[0], dtype=torch.float32).unsqueeze(0))

            v_cat = torch.cat(ep_data["v"]).detach()
            advs, rets = calculate_gae(
                ep_data["r"],
                v_cat,
                ep_data["m"],
                last_v.item(),
                gamma=cfg["gamma"],
                gae_lambda=cfg["gae_lambda"],
            )

            storage["s"].append(torch.cat(ep_data["s"]))
            storage["a"].append(torch.cat(ep_data["a"]))
            storage["lp"].append(torch.cat(ep_data["lp"]).detach())
            storage["v"].append(v_cat)
            storage["adv"].append(advs)
            storage["ret"].append(rets)

            # --- Thống kê kết quả ---
            winner = info.get("winner", 0)
            win_history.append(1.0 if winner == 1 else 0.0)
            reward_history.append(ep_rew)
            stage_eps += 1

            wr_50 = sum(win_history) / len(win_history)
            avg_rew_50 = sum(reward_history) / len(reward_history)
            status = "WIN " if winner == 1 else ("LOSE" if winner == 2 else "DRAW")

            if ep == 1 or ep % 5 == 0 or winner == 1:
                elapsed = max(1e-3, time.time() - t_start)
                sps = total_steps / elapsed
                sigma_now = torch.exp(torch.clamp(model.log_std.detach(), -2.5, 0.3)).mean().item()
                print(
                    f"Ep {ep:05d} [S{stage}:{opp_label:10s}] | {status} | Steps:{ep_steps:4d} | "
                    f"Rew:{ep_rew:6.1f} | WR(50):{wr_50:5.1%} | AvgRew:{avg_rew_50:6.1f} | "
                    f"std:{sigma_now:.2f} | {sps:5.0f} sps"
                )

            if mlflow_mgr is not None:
                mlflow_mgr.log_episode_metrics(ep, ep_rew, ep_steps, {
                    "curriculum_stage": float(stage),
                    "win_rate_50": wr_50,
                    "avg_reward_50": avg_rew_50,
                })

            # --- Lưu checkpoint thông minh ---
            temp_model_path = os.path.join(cfg["model_dir"], "model_temp.pt")
            temp_opt_path = os.path.join(cfg["model_dir"], "optimizer_temp.pt")
            if ep % 10 == 0:
                _atomic_save(model.state_dict(), temp_model_path)
                _atomic_save(optimizer.state_dict(), temp_opt_path)
                with open(curriculum_meta_path, "w", encoding="utf-8") as f:
                    json.dump({
                        "stage": stage,
                        "episode": ep,
                        "wr_50": wr_50,
                        "eval_wr": last_eval_wr,
                        "avg_rew_50": avg_rew_50,
                    }, f, indent=2)

            if ep % 500 == 0:
                ckpt_path = os.path.join(cfg["model_dir"], f"model_ep{ep}.pt")
                _atomic_save(model.state_dict(), ckpt_path)
                print(f"[INFO] Da luu checkpoint dinh ky: {ckpt_path}")

            # --- Cập nhật PPO Policy trên GPU ---
            if buffer_steps >= cfg["update_every_steps"]:
                adv_b = torch.cat(storage["adv"]).to(device).detach()
                adv_norm = (adv_b - adv_b.mean()) / (adv_b.std() + 1e-8)

                last_metrics = update_policy(
                    model,
                    optimizer,
                    torch.cat(storage["s"]).to(device),
                    torch.cat(storage["a"]).to(device),
                    torch.cat(storage["lp"]).to(device),
                    adv_norm,
                    torch.cat(storage["ret"]).to(device).detach(),
                    cfg["ppo_epochs"],
                    cfg["eps_clip"],
                    cfg["entropy_coef"],
                    old_values=torch.cat(storage["v"]).to(device).detach(),
                    batch_size=cfg["batch_size"],
                    value_coef=cfg["value_coef"],
                    target_kl=cfg["target_kl"],
                )
                # Ở Stage >= 2, giữ trần std <= max_std để tránh rung tay lái 120Hz làm lệch góc đâm
                if stage >= 2:
                    with torch.no_grad():
                        model.log_std.clamp_(max=max_log_std_s2)
                # Đồng bộ trọng số mới về CPU rollout actor
                rollout_model.load_state_dict({k: v.detach().cpu() for k, v in model.state_dict().items()})
                update_count += 1
                storage = {k: [] for k in storage}
                buffer_steps = 0

                print(
                    f"[PPO #{update_count:04d}] pg={last_metrics['policy_loss']:+.4f} "
                    f"vf={last_metrics['value_loss']:.3f} ent={last_metrics['entropy']:.3f} "
                    f"kl={last_metrics['approx_kl']:.4f} clip={last_metrics['clip_frac']:.2%} "
                    f"ep={last_metrics['epochs_run']}/{cfg['ppo_epochs']}"
                )
                if mlflow_mgr is not None:
                    mlflow_mgr.log_metrics(ep, {
                        "policy_loss": last_metrics["policy_loss"],
                        "value_loss": last_metrics["value_loss"],
                        "entropy": last_metrics["entropy"],
                        "approx_kl": last_metrics["approx_kl"],
                        "clip_frac": last_metrics["clip_frac"],
                    })

            # --- Đánh giá Deterministic (std=0, đủ 12 góc UTC) mỗi 40 tập & Tự động lên cấp ---
            st_cfg = CURRICULUM_STAGES[stage]
            if stage_eps > 0 and stage_eps % 40 == 0:
                ev = evaluate_stage_deterministic(
                    rollout_model, stage, cfg["equal_hw"], cfg["max_steps"], rounds=12, utc_pool=cfg["utc_pool"]
                )
                last_eval_wr = ev["wr"]
                fsm_str = f" | vsFSM={ev['fsm_wins']}/{ev['fsm_total']}" if ev["fsm_total"] > 0 else ""
                print(
                    f"[EVAL S{stage} @Ep{ep:05d}] Det-WR={ev['wr']:.1%} "
                    f"({ev['wins']}W-{ev['losses']}L-{ev['draws']}D){fsm_str} | EvalRew={ev['avg_rew']:+.1f}"
                )
                if mlflow_mgr is not None:
                    mlflow_mgr.log_metrics(ep, {
                        "eval_win_rate": ev["wr"],
                        "eval_avg_reward": ev["avg_rew"],
                    })

                eval_score = ev["wr"] * 100.0 + ev["avg_rew"]
                is_new_best = (stage > best_stage_seen) or (stage == best_stage_seen and eval_score > best_eval_score)
                if is_new_best:
                    best_stage_seen = stage
                    best_eval_score = eval_score
                    best_path = os.path.join(cfg["model_dir"], "model_best.pt")
                    _atomic_save(model.state_dict(), best_path)
                    print(f"[BEST] Cap nhat model_best.pt (S{stage}: Det-WR={ev['wr']:.1%}, EvalRew={ev['avg_rew']:+.1f})")
                    if mlflow_mgr is not None:
                        mlflow_mgr.log_model_if_best(ep, eval_score + stage * 200.0, best_path)

                if (not args.lock_stage) and stage < 3 and stage_eps >= st_cfg["min_eps"] and ev["wr"] >= st_cfg["promote_wr"]:
                    stage_ckpt = os.path.join(cfg["model_dir"], f"model_stage{stage}_master.pt")
                    _atomic_save(model.state_dict(), stage_ckpt)
                    print(
                        f"\n>>> [CURRICULUM PROMOTE] Vuot qua {st_cfg['name']} (Det-WR={ev['wr']:.1%})! "
                        f"Da luu {stage_ckpt}"
                    )
                    stage += 1
                    stage_eps = 0
                    win_history.clear()
                    reward_history.clear()
                    best_stage_seen = stage
                    best_eval_score = float("-inf")
                    last_eval_wr = 0.0
                    if stage >= 2:
                        with torch.no_grad():
                            model.log_std.clamp_(max=max_log_std_s2)
                        rollout_model.load_state_dict({k: v.detach().cpu() for k, v in model.state_dict().items()})
                    _atomic_save(model.state_dict(), os.path.join(cfg["model_dir"], "model_best.pt"))
                    print(f">>> Chuyen sang Stage {stage}: {CURRICULUM_STAGES[stage]['name']} — {CURRICULUM_STAGES[stage]['desc']}\n")

            # Cho phép lên cấp sớm nếu ngay cả bản có nhiễu WR(50) cũng đã vượt ngưỡng
            elif (not args.lock_stage) and stage < 3 and stage_eps >= st_cfg["min_eps"] and len(win_history) == 50 and wr_50 >= st_cfg["promote_wr"]:
                stage_ckpt = os.path.join(cfg["model_dir"], f"model_stage{stage}_master.pt")
                _atomic_save(model.state_dict(), stage_ckpt)
                print(
                    f"\n>>> [CURRICULUM PROMOTE] Vuot qua {st_cfg['name']} (WR50={wr_50:.1%})! "
                    f"Da luu {stage_ckpt}"
                )
                stage += 1
                stage_eps = 0
                win_history.clear()
                reward_history.clear()
                best_stage_seen = stage
                best_eval_score = float("-inf")
                last_eval_wr = 0.0
                if stage >= 2:
                    with torch.no_grad():
                        model.log_std.clamp_(max=max_log_std_s2)
                    rollout_model.load_state_dict({k: v.detach().cpu() for k, v in model.state_dict().items()})
                _atomic_save(model.state_dict(), os.path.join(cfg["model_dir"], "model_best.pt"))
                print(f">>> Chuyen sang Stage {stage}: {CURRICULUM_STAGES[stage]['name']} — {CURRICULUM_STAGES[stage]['desc']}\n")

            # --- Hỗ trợ dừng an toàn từ xa qua file cờ STOP_TRAIN ---
            stop_flag = os.path.join(cfg["model_dir"], "STOP_TRAIN")
            if os.path.exists(stop_flag):
                try:
                    os.remove(stop_flag)
                except OSError:
                    pass
                print("\n[!] Phat hien co STOP_TRAIN — dang dung an toan va luu checkpoint...")
                raise KeyboardInterrupt

    except KeyboardInterrupt:
        print("\n[!] Nhan lenh ngat tu ban phim. Dang luu trang thai va don dep...")
    finally:
        final_path = os.path.join(cfg["model_dir"], "model_final_interrupt.pt")
        opt_final_path = os.path.join(cfg["model_dir"], "optimizer_final_interrupt.pt")
        try:
            _atomic_save(model.state_dict(), final_path)
            _atomic_save(optimizer.state_dict(), opt_final_path)
            with open(curriculum_meta_path, "w", encoding="utf-8") as f:
                json.dump({"stage": stage, "total_steps": total_steps}, f, indent=2)
            print(f"[INFO] Da luu model tai: {final_path}")
        except Exception as e:
            print(f"[ERROR] Khong the ghi checkpoint phut chot: {e}")

        if mlflow_mgr is not None:
            mlflow_mgr.end_run()
        if cfg["render"]:
            pygame.quit()


if __name__ == "__main__":
    train()
