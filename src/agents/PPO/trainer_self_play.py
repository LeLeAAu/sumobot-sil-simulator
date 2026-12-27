import argparse
import glob
import io
import os
import random
import sys
from collections import deque

# Force UTF-8 encoding for standard output and error to avoid UnicodeEncodeError on Windows
if sys.stdout.encoding != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
if sys.stderr.encoding != "utf-8":
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8")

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
from src.common.mlflow_utils import MLflowManager
from src.common.cross_play import ROBOT_1_STATS, ROBOT_2_STATS, apply_robot_stats

DEFAULT_CFG = {
    "lr": 2e-4,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "ppo_epochs": 8,
    "batch_size": 256,
    "eps_clip": 0.2,
    "entropy_coef": 0.005,
    "value_coef": 0.5,
    "target_kl": 0.03,
    "update_every_steps": 2048,
    "max_steps": 800,
    "episodes": 100000,
    "render": False,
    "model_dir": "models/checkpoints/PPO_SelfPlay/",
    "master_path": "models/checkpoints/PPO_SelfPlay/ppo_master.pt",
    "init_from": "models/checkpoints/PPO/model_best.pt",
}


def get_history_models(dir_path):
    return glob.glob(os.path.join(dir_path, "model_v*.pt"))


def _atomic_save(obj, path: str):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    if os.path.exists(tmp):
        os.replace(tmp, path)


def parse_args():
    parser = argparse.ArgumentParser(description="SumoBot PPO Self-Play Trainer")
    parser.add_argument("--episodes", type=int, default=DEFAULT_CFG["episodes"])
    parser.add_argument("--max-steps", type=int, default=DEFAULT_CFG["max_steps"])
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--no-mlflow", action="store_true")
    parser.add_argument("--init-from", type=str, default=DEFAULT_CFG["init_from"])
    return parser.parse_args()


def train(args=None):
    if args is None:
        args = parse_args()

    cfg = dict(DEFAULT_CFG)
    cfg.update({
        "episodes": args.episodes,
        "max_steps": args.max_steps,
        "render": args.render,
        "init_from": args.init_from,
    })

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    history_dir = os.path.join(cfg["model_dir"], "history")
    os.makedirs(history_dir, exist_ok=True)

    mlflow_mgr = None
    if not args.no_mlflow:
        try:
            mlflow_mgr = MLflowManager(experiment_name="SumoBot_SelfPlay")
            mlflow_mgr.start_run(run_name="PPO_SelfPlay_v2", config=cfg)
        except Exception as e:
            print(f"[WARNING] Khong the khoi tao MLflow ({e}), tiep tuc khong log MLflow.")
            mlflow_mgr = None

    model = create_agent(OBS_SIZE, 128).to(device)
    optimizer = optim.Adam(model.parameters(), lr=cfg["lr"], eps=1e-5)

    opp_model = create_agent(OBS_SIZE, 128).to(device)
    opp_model.eval()

    loaded = False
    if not args.fresh:
        for path in [
            os.path.join(cfg["model_dir"], "model_final_interrupt.pt"),
            os.path.join(cfg["model_dir"], "model_temp.pt"),
            cfg["master_path"],
            cfg["init_from"],
        ]:
            if path and os.path.exists(path):
                try:
                    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
                    print(f"[INFO] Da nap model khoi tao cho Self-Play tu: {path}")
                    loaded = True
                    break
                except Exception as e:
                    print(f"[WARNING] Bo qua file khong tuong thich ({path}): {e}")

    if not os.path.exists(cfg["master_path"]) or args.fresh:
        _atomic_save(model.state_dict(), cfg["master_path"])
        _atomic_save(model.state_dict(), os.path.join(history_dir, "model_v0.pt"))
        print("[INFO] Da khoi tao Master Self-Play v0.")

    if loaded and not args.fresh:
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

    env = SumoEnv(render_mode=cfg["render"], domain_randomization=True)

    win_history = deque(maxlen=100)
    reward_history = deque(maxlen=100)

    buffer_steps = 0
    storage = {"s": [], "a": [], "lp": [], "v": [], "adv": [], "ret": []}
    last_update_ep = 0

    c_list = [(0.51, 40, 50), (0.55, 24, 46), (0.60, 5, 40)]

    print(f"[INFO] Bat dau huan luyen PPO Self-Play tren {device.type.upper()}...")

    try:
        for ep in range(1, cfg["episodes"] + 1):
            hist_files = get_history_models(history_dir)
            is_fighting_master = random.random() >= 0.20 or not hist_files

            opp_path = cfg["master_path"] if is_fighting_master else random.choice(hist_files)
            opp_name = "MASTER" if is_fighting_master else os.path.basename(opp_path)

            opp_model.load_state_dict(torch.load(opp_path, map_location=device, weights_only=True))

            env.reset(randPositions=True)
            apply_robot_stats(env, ROBOT_1_STATS, ROBOT_2_STATS)
            state_vecs = env._get_all_state_vecs()
            env.last_state_vecs = state_vecs
            done, ep_rew, ep_steps = False, 0.0, 0
            ep_data = {"s": [], "a": [], "lp": [], "v": [], "r": [], "m": []}

            while not done:
                if cfg["render"]:
                    env.render()
                    for event in pygame.event.get():
                        if event.type == pygame.QUIT:
                            raise KeyboardInterrupt

                s_t = torch.as_tensor(state_vecs[0], dtype=torch.float32, device=device).unsqueeze(0)

                with torch.no_grad():
                    a_p, v_p = model(s_t)
                    dist = get_distribution(a_p)
                    act = dist.sample()
                    lp = dist.log_prob(act).sum(-1)
                act_np = torch.clamp(act, -1.0, 1.0).cpu().numpy()[0]

                s_opp_t = torch.as_tensor(state_vecs[1], dtype=torch.float32, device=device).unsqueeze(0)
                with torch.no_grad():
                    a_p_opp, _ = opp_model(s_opp_t)
                    mu_opp, _ = torch.chunk(a_p_opp, 2, dim=-1)
                    opp_act_np = torch.tanh(mu_opp).cpu().numpy().flatten()

                next_state_vecs, _, env_done, info = env.step(act_np, opp_act_np)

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

            with torch.no_grad():
                _, last_v = model(torch.as_tensor(state_vecs[0], dtype=torch.float32, device=device).unsqueeze(0))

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
            storage["adv"].append(advs.to(device))
            storage["ret"].append(rets.to(device))

            winner = info.get("winner", 0)
            if is_fighting_master:
                score_val = 1.0 if winner == 1 else (0.0 if winner == 2 else 0.5)
                win_history.append(score_val)
            reward_history.append(ep_rew)

            wr_100 = (sum(1.0 for s in win_history if s == 1.0) / len(win_history)) if win_history else 0.0
            avg_rew_100 = sum(reward_history) / len(reward_history)
            status = "WIN " if winner == 1 else ("LOSE" if winner == 2 else "DRAW")

            if ep == 1 or ep % 5 == 0:
                print(
                    f"Ep {ep:05d} | {status} | vs {opp_name:12} | Steps: {ep_steps:4} | "
                    f"Rew: {ep_rew:7.2f} | WR_MASTER(100): {wr_100:.1%}"
                )

            if mlflow_mgr is not None:
                mlflow_mgr.log_episode_metrics(ep, ep_rew, ep_steps, {
                    "win_rate_master_100": wr_100,
                    "avg_reward_100": avg_rew_100,
                })

            if len(win_history) >= 40:
                draw_count = sum(1 for score in win_history if score == 0.5)
                update_triggered = False
                for threshold_wr, wait_ep, max_draws in c_list:
                    if wr_100 >= threshold_wr and (ep - last_update_ep) >= wait_ep and draw_count < max_draws:
                        update_triggered = True
                        break

                if update_triggered:
                    ver = len(get_history_models(history_dir))
                    _atomic_save(model.state_dict(), cfg["master_path"])
                    _atomic_save(model.state_dict(), os.path.join(history_dir, f"model_v{ver}.pt"))
                    last_update_ep = ep
                    win_history.clear()
                    print(f"\n[INFO] [NEW PPO MASTER] Da nang cap Master len v{ver}! WR: {wr_100:.1%}")

            if ep % 10 == 0:
                _atomic_save(model.state_dict(), os.path.join(cfg["model_dir"], "model_temp.pt"))
                _atomic_save(optimizer.state_dict(), os.path.join(cfg["model_dir"], "optimizer_temp.pt"))

            if buffer_steps >= cfg["update_every_steps"]:
                adv_b = torch.cat(storage["adv"]).detach()
                metrics = update_policy(
                    model,
                    optimizer,
                    torch.cat(storage["s"]),
                    torch.cat(storage["a"]),
                    torch.cat(storage["lp"]),
                    (adv_b - adv_b.mean()) / (adv_b.std() + 1e-8),
                    torch.cat(storage["ret"]).detach(),
                    cfg["ppo_epochs"],
                    cfg["eps_clip"],
                    cfg["entropy_coef"],
                    old_values=torch.cat(storage["v"]).detach(),
                    batch_size=cfg["batch_size"],
                    value_coef=cfg["value_coef"],
                    target_kl=cfg["target_kl"],
                )
                storage = {k: [] for k in storage}
                buffer_steps = 0
                print(
                    f"[PPO SelfPlay] pg={metrics['policy_loss']:+.4f} vf={metrics['value_loss']:.3f} "
                    f"ent={metrics['entropy']:.3f} kl={metrics['approx_kl']:.4f}"
                )

    except KeyboardInterrupt:
        print("\n[!] Nhan lenh ngat tu ban phim. Dang luu trang thai va don dep...")
    finally:
        try:
            _atomic_save(model.state_dict(), os.path.join(cfg["model_dir"], "model_final_interrupt.pt"))
            _atomic_save(optimizer.state_dict(), os.path.join(cfg["model_dir"], "optimizer_final_interrupt.pt"))
            print(f"[INFO] Da luu mo hinh phut chot tai: {cfg['model_dir']}")
        except Exception as e:
            print(f"[ERROR] Khong the ghi file checkpoint phut chot: {e}")

        if mlflow_mgr is not None:
            mlflow_mgr.end_run()
        if cfg["render"]:
            pygame.quit()


if __name__ == "__main__":
    train()
