import os
import random
import shutil
import sys
import io
from collections import deque

# Force UTF-8 encoding for standard output and error to avoid UnicodeEncodeError on Windows
if sys.stdout.encoding != 'utf-8':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
if sys.stderr.encoding != 'utf-8':
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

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
from src.agents.FSM_Agent.fsm_agent import FSMAgent
from src.agents.real_dummy_agent import RealDummyAgent

# Import MLflow Manager đã được nâng cấp
from src.common.mlflow_utils import MLflowManager
from src.common.cross_play import ROBOT_1_STATS, ROBOT_2_STATS, apply_robot_stats

cfg = {
    "lr": 3e-4,
    "gamma": 0.999,
    "ppo_epochs": 10,
    "eps_clip": 0.2,
    "entropy_coef": 0.01,
    "update_every_steps": 2048,
    "max_steps": 1000,
    "episodes": 100000,
    "render": True,
    "model_dir": "models/checkpoints/PPO/",
}

def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(cfg["model_dir"], exist_ok=True)

    # 1. Khởi tạo MLflow & Ghi danh
    mlflow_mgr = MLflowManager(experiment_name="SumoBot_Training")
    mlflow_mgr.start_run(run_name="PPO_vs_FSM_Stage1", config=cfg)

    # Khởi tạo não bộ PPO
    model = create_agent(OBS_SIZE, 128).to(device)
    
    # Tự động nạp lại checkpoint cũ nếu có để học tiếp (hỗ trợ dự phòng model_temp.pt)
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
                print(f"[WARNING] Khong the nap model tu {path}: {e}")
                
    if not loaded:
        print("[INFO] Khong tim thay checkpoint cu, se train lai tu dau.")
            
    optimizer = optim.Adam(model.parameters(), lr=cfg["lr"])

    # Nạp lại trạng thái optimizer nếu có để tránh hiện tượng mất hướng học (resets Adam moments)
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

    # 2. Khởi tạo Đối thủ cố định (Chọn 1 trong 2 dòng dưới)
    opp_agent = FSMAgent()          # Đấu với FSM Agent (Mặc định)
    # opp_agent = RealDummyAgent()   # Đấu với Real Dummy (Đứng im hoàn toàn để AI học đi)

    env = SumoEnv(render_mode=cfg["render"])

    # Khởi tạo một cửa sổ nhỏ điều khiển nếu đang ở chế độ không render
    if not cfg["render"]:
        pygame.init()
        pygame.font.init()
        control_screen = pygame.display.set_mode((450, 120))
        pygame.display.set_caption("SumoBot AI Trainer - Control Panel")
        control_screen.fill((25, 25, 25))
        
        font_header = pygame.font.SysFont("Consolas", 13, bold=True)
        font_text = pygame.font.SysFont("Consolas", 12, bold=False)
        
        txt1 = font_header.render("--- SUMOBOT AI TRAINER CONTROL ---", True, (0, 255, 100))
        txt2 = font_text.render("Click the [X] button on this window to stop", True, (220, 220, 220))
        txt3 = font_text.render("training gracefully and save progress.", True, (220, 220, 220))
        txt4 = font_text.render("Do NOT close the console directly!", True, (255, 80, 80))
        
        control_screen.blit(txt1, (20, 15))
        control_screen.blit(txt2, (20, 45))
        control_screen.blit(txt3, (20, 65))
        control_screen.blit(txt4, (20, 85))
        pygame.display.flip()

    # Hàng đợi theo dõi phong độ (100 trận gần nhất)
    win_history = deque(maxlen=100)
    reward_history = deque(maxlen=100)
    
    buffer_steps = 0
    storage = {"s": [], "a": [], "lp": [], "adv": [], "ret": []}

    print(f"[INFO] Bat dau huan luyen PPO vs FSM tren {device.type.upper()}...")

    try:
        for ep in range(1, cfg["episodes"] + 1):
            env.reset(randPositions=True)
            apply_robot_stats(env, ROBOT_1_STATS, ROBOT_2_STATS)
            state_vecs = env._get_all_state_vecs()
            env.last_state_vecs = state_vecs
            if hasattr(opp_agent, 'reset'):
                opp_agent.reset()

            done, ep_rew, ep_steps = False, 0, 0
            ep_data = {"s": [], "a": [], "lp": [], "v": [], "r": [], "m": []}

            while not done:
                # Kiểm tra sự kiện click nút [X] đóng cửa sổ (cửa sổ chính hoặc cửa sổ điều khiển)
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        print("\n[!] Phát hiện hành động đóng cửa sổ. Đang lưu progress...")
                        raise KeyboardInterrupt

                if cfg["render"]:
                    env.render(
                        names=["PPO", opp_agent.__class__.__name__],
                        archs=["PPO", opp_agent.__class__.__name__],
                        agents=[None, opp_agent]
                    )

                # Đẩy trạng thái của Robot 1 lên GPU
                s_t = torch.as_tensor(state_vecs[0], dtype=torch.float32, device=device).unsqueeze(0)

                # --- LẤY HÀNH ĐỘNG ---
                # Robot 1 (PPO) suy nghĩ
                with torch.no_grad():
                    a_p, v_p = model(s_t)
                    dist = get_distribution(a_p)
                    act = dist.sample()
                act_np = torch.clamp(act, -1.0, 1.0).cpu().numpy()[0]

                # Robot 2 (FSM) suy nghĩ dựa trên logic code cứng
                o_act_np = opp_agent.select_action(state_vecs[1])

                # Môi trường chạy 1 step
                next_state_vecs, _, env_done, info = env.step(act_np, o_act_np)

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
            win_history.append(1.0 if winner == 1 else 0.0)
            reward_history.append(ep_rew)

            wr_100 = sum(win_history) / len(win_history)
            avg_rew_100 = sum(reward_history) / len(reward_history)
            status = "WIN " if winner == 1 else ("LOSE" if winner == 2 else "DRAW")

            print(f"Ep {ep:05d} | {status} | Steps: {ep_steps:4} | Rew: {ep_rew:7.2f} | WR(100): {wr_100:.1%} | AvgRew(100): {avg_rew_100:6.1f}")

            # Đẩy telemetry toàn trận lên MLflow
            mlflow_mgr.log_episode_metrics(ep, ep_rew, ep_steps, {
                "win_rate_100": wr_100,
                "avg_reward_100": avg_rew_100
            })

            # --- CHECKPOINTING THÔNG MINH ---
            temp_model_path = os.path.join(cfg["model_dir"], "model_temp.pt")
            temp_opt_path = os.path.join(cfg["model_dir"], "optimizer_temp.pt")
            torch.save(model.state_dict(), temp_model_path)
            torch.save(optimizer.state_dict(), temp_opt_path)
            
            # Giao việc đánh giá kỷ lục cho MLflowManager (Dùng avg_rew_100 để loại bỏ yếu tố may mắn của 1 episode đơn lẻ)
            mlflow_mgr.log_model_if_best(ep, avg_rew_100, temp_model_path)
            
            # Lưu checkpoint định kỳ mỗi 500 tập (copy an toàn để tránh FileExistsError trên Windows)
            if ep % 500 == 0:
                ckpt_path = os.path.join(cfg["model_dir"], f"model_ep{ep}.pt")
                shutil.copy2(temp_model_path, ckpt_path)
                print(f"[INFO] Da luu checkpoint dinh ky: {ckpt_path}")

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
