import os
import random
import glob
import sys
import io
from collections import deque

# Force UTF-8 encoding for standard output and error to avoid UnicodeEncodeError on Windows
if sys.stdout.encoding != 'utf-8':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
if sys.stderr.encoding != 'utf-8':
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

import numpy as np
import pygame
import torch
import torch.optim as optim

from src.agents.PPO.agent import (
    calculate_returns,
    create_agent,
    get_distribution,
    update_policy,
)
from src.agents.PPO.rewards import get_reward
from src.env.sumo_env import SumoEnv
from src.env.config import OBS_SIZE

# Import MLflow Manager
from src.common.mlflow_utils import MLflowManager
from src.common.cross_play import ROBOT_1_STATS, ROBOT_2_STATS, apply_robot_stats

cfg = {
    "lr": 3e-4,
    "gamma": 0.99,
    "ppo_epochs": 10,
    "eps_clip": 0.2,
    "entropy_coef": 0.01,
    "update_every_steps": 2048,
    "max_steps": 1000,
    "episodes": 100000,
    "render": False,
    "model_dir": "models/checkpoints/PPO_SelfPlay/",
    "master_path": "models/checkpoints/PPO_SelfPlay/ppo_master.pt",
}

def get_history_models(dir_path):
    return glob.glob(os.path.join(dir_path, "model_v*.pt"))

def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    history_dir = os.path.join(cfg["model_dir"], "history")
    os.makedirs(history_dir, exist_ok=True)

    # 1. Khởi tạo MLflow
    mlflow_mgr = MLflowManager(experiment_name="SumoBot_SelfPlay")
    mlflow_mgr.start_run(run_name="PPO_SelfPlay_Stage2", config=cfg)

    # Khởi tạo mô hình PPO đang train
    model = create_agent(OBS_SIZE, 128).to(device)
    optimizer = optim.Adam(model.parameters(), lr=cfg["lr"])

    # Khởi tạo mô hình đối thủ PPO (Self-play)
    opp_model = create_agent(OBS_SIZE, 128).to(device)
    opp_model.eval()

    # Ưu tiên load checkpoint dang train dang dở trước, nếu không có mới load master model
    checkpoint_path = os.path.join(cfg["model_dir"], "model_final_interrupt.pt")
    temp_path = os.path.join(cfg["model_dir"], "model_temp.pt")
    
    loaded = False
    for path in [checkpoint_path, temp_path]:
        if os.path.exists(path):
            try:
                model.load_state_dict(torch.load(path, map_location=device))
                print(f"[INFO] Da tim thay va nap model dang train do tu: {path}")
                loaded = True
                break
            except Exception as e:
                print(f"[WARNING] Khong the nap model dang train do tu {path}: {e}")
                
    if not loaded:
        if os.path.exists(cfg["master_path"]):
            model.load_state_dict(torch.load(cfg["master_path"], map_location=device))
            print("[INFO] Loaded MASTER PPO model")
        else:
            print("Initializing new master model.")
            torch.save(model.state_dict(), cfg["master_path"])
            torch.save(model.state_dict(), os.path.join(history_dir, "model_v0.pt"))

    # Nạp lại trạng thái optimizer nếu có để tránh lệch hướng học (resets Adam moments)
    opt_checkpoint_path = os.path.join(cfg["model_dir"], "optimizer_final_interrupt.pt")
    opt_temp_path = os.path.join(cfg["model_dir"], "optimizer_temp.pt")
    for opt_path in [opt_checkpoint_path, opt_temp_path]:
        if os.path.exists(opt_path):
            try:
                optimizer.load_state_dict(torch.load(opt_path, map_location=device))
                print(f"[INFO] Da nap lai trang thai optimizer tu: {opt_path}")
                break
            except Exception as e:
                print(f"[WARNING] Khong the nap optimizer tu {opt_path}: {e}")

    env = SumoEnv(render_mode=cfg["render"])

    # Hàng đợi theo dõi phong độ đấu với Master/History
    win_history = deque(maxlen=100)
    reward_history = deque(maxlen=100)
    
    buffer_steps = 0
    storage = {"s": [], "a": [], "lp": [], "adv": [], "ret": []}
    last_update_ep = 0

    # Ngưỡng cập nhật Master: (WinRate, Đợi tối thiểu N episodes, Tỉ lệ hòa tối đa)
    c_list = [(0.51, 40, 50), (0.55, 24, 46), (0.60, 5, 40)]

    print(f"[INFO] Bat dau huan luyen PPO Self-Play tren {device.type.upper()}...")

    try:
        for ep in range(1, cfg["episodes"] + 1):
            # Lấy danh sách các model lịch sử
            hist_files = get_history_models(history_dir)
            is_fighting_master = random.random() >= 0.20 or not hist_files
            
            # Chọn đối thủ: 80% đấu với Master hiện tại, 20% đấu với các bản cũ ngẫu nhiên
            opp_path = cfg["master_path"] if is_fighting_master else random.choice(hist_files)
            opp_name = "MASTER" if is_fighting_master else os.path.basename(opp_path)
            
            # Load trọng số cho đối thủ
            opp_model.load_state_dict(torch.load(opp_path, map_location=device))
            
            env.reset(randPositions=True)
            apply_robot_stats(env, ROBOT_1_STATS, ROBOT_2_STATS)
            state_vecs = env._get_all_state_vecs()
            env.last_state_vecs = state_vecs
            done, ep_rew, ep_steps = False, 0, 0
            ep_data = {"s": [], "a": [], "lp": [], "v": [], "r": [], "m": []}

            while not done:
                if cfg["render"]:
                    env.render()
                    for event in pygame.event.get():
                        if event.type == pygame.QUIT:
                            return

                # Đẩy trạng thái của Robot 1 (đang học) lên GPU
                s_t = torch.as_tensor(state_vecs[0], dtype=torch.float32, device=device).unsqueeze(0)

                # --- LẤY HÀNH ĐỘNG ---
                # Robot 1 (PPO học việc) lấy hành động có khám phá
                with torch.no_grad():
                    a_p, v_p = model(s_t)
                    dist = get_distribution(a_p)
                    act = dist.sample()
                act_np = torch.clamp(act, -1.0, 1.0).cpu().numpy()[0]

                # Robot 2 (AI Đối thủ) lấy hành động tối ưu (Greedy - không khám phá)
                s_opp_t = torch.as_tensor(state_vecs[1], dtype=torch.float32, device=device).unsqueeze(0)
                with torch.no_grad():
                    a_p_opp, _ = opp_model(s_opp_t)
                    mu_opp, _ = torch.chunk(a_p_opp, 2, dim=-1)
                    opp_act_np = torch.tanh(mu_opp).cpu().numpy().flatten()

                # Môi trường chạy 1 step
                next_state_vecs, _, env_done, info = env.step(act_np, opp_act_np)

                ep_steps += 1
                if env_done:
                    done = True
                elif ep_steps >= cfg["max_steps"]:
                    done = True
                    info["winner"] = 0  # Hết giờ -> Hòa
                else:
                    done = False

                # Chấm điểm (Reward) cho Robot 1
                rew = get_reward(None, info, done, next_state_vecs[0], info.get("is_collision", False))

                # Thu thập dữ liệu vào Data Buffer
                ep_data["s"].append(s_t)
                ep_data["a"].append(act)
                ep_data["lp"].append(dist.log_prob(act).sum(-1))
                ep_data["v"].append(v_p)
                ep_data["r"].append(rew)
                ep_data["m"].append(1.0 - float(done))

                state_vecs = next_state_vecs
                ep_rew += rew
                buffer_steps += 1

            # --- TÍNH TOÁN LỢI THẾ (ADVANTAGES) CUỐI EPISODE ---
            with torch.no_grad():
                _, last_v = model(torch.as_tensor(state_vecs[0], dtype=torch.float32, device=device).unsqueeze(0))

            rets = calculate_returns(ep_data["r"], cfg["gamma"], last_v.item(), ep_data["m"]).to(device)
            advs = rets - torch.cat(ep_data["v"]).squeeze(-1)

            storage["s"].append(torch.cat(ep_data["s"]))
            storage["a"].append(torch.cat(ep_data["a"]))
            storage["lp"].append(torch.cat(ep_data["lp"]))
            storage["adv"].append(advs) 
            storage["ret"].append(rets) 

            # --- GHI NHẬN KẾT QUẢ & CẬP NHẬT MLFLOW ---
            winner = info.get("winner", 0)
            # Chỉ ghi phong độ vào win_history khi đánh với MASTER thực thụ (1.0=Thắng, 0.5=Hòa, 0.0=Thua)
            if is_fighting_master:
                score_val = 1.0 if winner == 1 else (0.0 if winner == 2 else 0.5)
                win_history.append(score_val)
            reward_history.append(ep_rew)

            wr_100 = (sum(1.0 for s in win_history if s == 1.0) / len(win_history)) if win_history else 0.0
            avg_rew_100 = sum(reward_history) / len(reward_history)
            status = "WIN " if winner == 1 else ("LOSE" if winner == 2 else "DRAW")

            print(f"Ep {ep:05d} | {status} | vs {opp_name:12} | Steps: {ep_steps:4} | Rew: {ep_rew:7.2f} | WR_MASTER(100): {wr_100:.1%}")

            # Đẩy telemetry toàn trận lên MLflow
            mlflow_mgr.log_episode_metrics(ep, ep_rew, ep_steps, {
                "win_rate_master_100": wr_100,
                "avg_reward_100": avg_rew_100
            })

            # --- CẬP NHẬT MASTER MODEL (KHI AI ĐỦ GIỎI ĐỂ ĐÁNH BẠI MASTER CŨ) ---
            if len(win_history) >= 40:
                draw_count = sum(1 for score in win_history if score == 0.5)
                update_triggered = False
                for threshold_wr, wait_ep, max_draws in c_list:
                    if (wr_100 >= threshold_wr and 
                        (ep - last_update_ep) >= wait_ep and 
                        draw_count < max_draws):
                        update_triggered = True
                        break
                
                if update_triggered:
                    ver = len(get_history_models(history_dir))
                    torch.save(model.state_dict(), cfg["master_path"])
                    torch.save(model.state_dict(), os.path.join(history_dir, f"model_v{ver}.pt"))
                    last_update_ep = ep
                    win_history.clear() # Reset phong độ để đánh giá với Master mới
                    print(f"\n[INFO] [NEW PPO MASTER] Da nang cap Master len v{ver}! WR: {wr_100:.1%}")

            # --- SAVE TEMP CHECKPOINT (Để đề phòng mất điện / tắt ngang) ---
            temp_model_path = os.path.join(cfg["model_dir"], "model_temp.pt")
            temp_opt_path = os.path.join(cfg["model_dir"], "optimizer_temp.pt")
            torch.save(model.state_dict(), temp_model_path)
            torch.save(optimizer.state_dict(), temp_opt_path)

            # --- CẬP NHẬT MẠNG NƠ-RON (BACKPROPAGATION) ---
            if buffer_steps >= cfg["update_every_steps"]:
                adv_b = torch.cat(storage["adv"]).detach()
                update_policy(
                    model,
                    optimizer,
                    torch.cat(storage["s"]),
                    torch.cat(storage["a"]),
                    torch.cat(storage["lp"]).detach(),
                    (adv_b - adv_b.mean()) / (adv_b.std() + 1e-8),  # Normalize advantages
                    torch.cat(storage["ret"]).detach(),
                    cfg["ppo_epochs"],
                    cfg["eps_clip"],
                    cfg["entropy_coef"],
                )
                storage = {k: [] for k in storage}
                buffer_steps = 0
                print("[INFO] --- [Policy Updated] ---")

    except KeyboardInterrupt:
        print("\n[!] Nhận lệnh ngắt từ bàn phím. Đang lưu trạng thái và dọn dẹp...")
    finally:
        # Lưu nốt mô hình lúc bị ngắt bằng cơ chế ghi an toàn (Atomic Save) tránh đứt gãy luồng ghi file
        final_path = os.path.join(cfg["model_dir"], "model_final_interrupt.pt")
        temp_final_path = final_path + ".tmp"
        
        opt_final_path = os.path.join(cfg["model_dir"], "optimizer_final_interrupt.pt")
        opt_temp_final_path = opt_final_path + ".tmp"
        
        try:
            torch.save(model.state_dict(), temp_final_path)
            if os.path.exists(temp_final_path):
                os.replace(temp_final_path, final_path)
                print(f"[INFO] Da luu mo hinh phut chot tai: {final_path}")
                
            torch.save(optimizer.state_dict(), opt_temp_final_path)
            if os.path.exists(opt_temp_final_path):
                os.replace(opt_temp_final_path, opt_final_path)
                print(f"[INFO] Da luu optimizer phut chot tai: {opt_final_path}")
        except Exception as e:
            print(f"[ERROR] Khong the ghi file checkpoint phut chot: {e}")
        
        mlflow_mgr.end_run()
        pygame.quit()

if __name__ == "__main__":
    train()
