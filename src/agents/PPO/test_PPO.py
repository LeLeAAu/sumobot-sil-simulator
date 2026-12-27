import os
import sys

import pygame
import torch

from src.agents.PPO.agent import create_agent
from src.agents.PPO.rewards import get_reward
from src.common.cross_play import ROBOT_1_STATS, ROBOT_2_STATS, apply_robot_stats
from src.env.sumo_env import SumoEnv
from src.env.config import OBS_SIZE

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

PLAYER_1_TYPE = "ai"
MODEL_1_PATH = "models/checkpoints/PPO/model_final_interrupt.pt"
PLAYER_2_TYPE = "ai"
MODEL_2_PATH = "models/checkpoints/PPO/model_final_interrupt.pt"

MAX_STEPS = 1000

def load_ai_model(path, device):
    if not os.path.exists(path):
        print(f"Không tìm thấy model tại: {path}")
        return None
    model = create_agent(OBS_SIZE, 128).to(device)
    try:
        model.load_state_dict(torch.load(path, map_location=device))
        model.eval()
        return model
    except Exception as e:
        print(f"Lỗi khi load model: {e}")
        return None


def get_action(p_type, robot_idx, state, model):
    if p_type == "dummy":
        return [0.0, 0.0]
        
    if p_type == "human":
        keys = pygame.key.get_pressed()
        v, omega = 0.0, 0.0
        if robot_idx == 0:
            if keys[pygame.K_UP]: v = 1.0
            if keys[pygame.K_DOWN]: v = -1.0
            if keys[pygame.K_LEFT]: omega = 1.0
            if keys[pygame.K_RIGHT]: omega = -1.0
        else:
            if keys[pygame.K_w]: v = 1.0
            if keys[pygame.K_s]: v = -1.0
            if keys[pygame.K_a]: omega = 1.0
            if keys[pygame.K_d]: omega = -1.0
        return [v, omega]

    if p_type == "ai" and model:
        obs = torch.FloatTensor(state[robot_idx]).to(DEVICE).unsqueeze(0)
        with torch.no_grad():
            action_params, _ = model(obs)
            mu, _ = torch.chunk(action_params, 2, dim=-1)
            return torch.tanh(mu).cpu().numpy().flatten()
            
    return [0.0, 0.0]


def main():
    env = SumoEnv(render_mode=True)
    model1 = load_ai_model(MODEL_1_PATH, DEVICE) if PLAYER_1_TYPE == "ai" else None
    model2 = load_ai_model(MODEL_2_PATH, DEVICE) if PLAYER_2_TYPE == "ai" else None

    scores = [0, 0]
    round_count = 0

    print("=== BẮT ĐẦU INFERENCE VIEWER ===")

    while True:
        env.reset(randPositions=True)
        apply_robot_stats(env, ROBOT_1_STATS, ROBOT_2_STATS)
        state = env._get_all_state_vecs()
        env.last_state_vecs = state

        done, step_count = False, 0
        total_r1, total_r2 = 0.0, 0.0

        while not done and step_count < MAX_STEPS:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    return

            act1 = get_action(PLAYER_1_TYPE, 0, state, model1)
            act2 = get_action(PLAYER_2_TYPE, 1, state, model2)

            state, _, env_done, info = env.step(act1, act2)
            if isinstance(state, tuple):
                state = state[0]

            done = env_done or (step_count + 1 >= MAX_STEPS)

            # --- Điều chỉnh thông tin win/lose cho góc nhìn của robot 2 ---
            actual_winner = info.get("winner")
            info_for_robot2 = info.copy()

            if actual_winner == 1:
                info_for_robot2["winner"] = 2
            elif actual_winner == 2:
                info_for_robot2["winner"] = 1
            else:
                info_for_robot2["winner"] = actual_winner

            # Lật ngược các thông số khoảng cách, trượt bánh, quá nhiệt cho góc nhìn của robot 2
            info_for_robot2["r1_dist"] = info.get("r2_dist")
            info_for_robot2["r2_dist"] = info.get("r1_dist")
            info_for_robot2["r1_dist_prev"] = info.get("r2_dist_prev")
            info_for_robot2["r2_dist_prev"] = info.get("r1_dist_prev")
            info_for_robot2["r1_stall_heat"] = info.get("r2_stall_heat")
            info_for_robot2["r2_stall_heat"] = info.get("r1_stall_heat")
            info_for_robot2["r1_slipping"] = info.get("r2_slipping")
            info_for_robot2["r2_slipping"] = info.get("r1_slipping")
            info_for_robot2["r1_action"] = info.get("r2_action")
            info_for_robot2["r2_action"] = info.get("r1_action")
            info_for_robot2["r1_action_prev"] = info.get("r2_action_prev")
            info_for_robot2["r2_action_prev"] = info.get("r1_action_prev")
            info_for_robot2["r1_lifted_front"] = info.get("r2_lifted_front")
            info_for_robot2["r2_lifted_front"] = info.get("r1_lifted_front")
            info_for_robot2["r1_lifted_rear"] = info.get("r2_lifted_rear")
            info_for_robot2["r2_lifted_rear"] = info.get("r1_lifted_rear")
            info_for_robot2["r1_dot"] = info.get("r2_dot")
            info_for_robot2["r2_dot"] = info.get("r1_dot")
            # ------------------------------------

            r1_s = get_reward(
                None, info, done, state[0], info.get("is_collision", False)
            )
            r2_s = get_reward(
                None, info_for_robot2, done, state[1], info.get("is_collision", False)
            )

            total_r1 += r1_s
            total_r2 += r2_s

            sys.stdout.write(
                f"\rStep: {step_count:4d} | Reward R1: {total_r1:7.1f} | Reward R2: {total_r2:7.1f}"
            )
            sys.stdout.flush()

            step_count += 1
            env.render()

        round_count += 1
        winner = info.get("winner")
        if winner == 1:
            scores[0] += 1
        elif winner == 2:
            scores[1] += 1

        print(f"\n--- Round {round_count} kết thúc. Winner: {winner} | Tỉ số: {scores[0]} - {scores[1]} ---")

        pygame.time.wait(2000)

        # Reload model sau mỗi ván để đảm bảo làm mới trạng thái nếu cần
        if PLAYER_1_TYPE == "ai":
            model1 = load_ai_model(MODEL_1_PATH, DEVICE)
        if PLAYER_2_TYPE == "ai":
            model2 = load_ai_model(MODEL_2_PATH, DEVICE)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nĐã ngắt bằng bàn phím. Thoát chương trình.")
        pygame.quit()