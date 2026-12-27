import os
import sys
import io

# Force UTF-8 encoding for standard output and error to avoid UnicodeEncodeError on Windows
if sys.stdout.encoding != 'utf-8':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
if sys.stderr.encoding != 'utf-8':
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

import pygame
import torch

from src.agents.PPO.rewards import get_reward
from src.agents.PPO.agent import create_agent as create_ppo_agent
from src.env.sumo_env import SumoEnv
from src.env.config import OBS_SIZE, STEPS_PER_AI, MotorConfig, DriverConfig, BatteryConfig
from src.agents.FSM_Agent.fsm_agent import FSMAgent
from src.agents.dummy_agent import DummyAgent
from src.agents.real_dummy_agent import RealDummyAgent

# Import MLflowManager đã có sẵn trong dự án
from src.common.mlflow_utils import MLflowManager

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --- PLAYER CONFIGURATION ---
# Types: "ai" / "human" / "dummy" / "fsm" / "real_dummy"
# Arch:  "a2c" / "ppo" / "sac" / fsm

# PLAYER_1_TYPE = "ai"
# PLAYER_1_ARCH = "sac"
# MODEL_1_PATH = "models/favourite/SAC/model_v23.pt"


# --- PLAYER CONFIGURATION ---
PLAYER_1_TYPE = "fsm"
PLAYER_1_ARCH = "fsm"
MODEL_1_PATH = ""

PLAYER_2_TYPE = "dummy"
PLAYER_2_ARCH = "dummy"
MODEL_2_PATH = ""

MAX_STEPS = 3600  # 30 giây mô phỏng ở 120Hz (đủ test các pha giằng co, Kamikaze & Stalemate)

# ==========================================
# --- ROBOT STATS / WEIGHT CLASSES CONFIG ---
# (Thông số thật từ test_fixed.step + my_sumobot_component.txt)
# ==========================================
ROBOT_1_STATS = {
    "mass": 1.33,
    "width_scale": 1.0,  # ROBOT_SIDE đã là 149.0 mm chuẩn CAD
    "friction": 0.003,
    "lateral_friction": 0.85,
    "motor_cfg": MotorConfig(
        nominal_voltage=12.0,
        no_load_rpm=260.0,
        rated_rpm=200.0,
        rated_torque_nm=0.49,
        stall_torque_nm=2.45,
        stall_current_a=6.5,
        rated_current_a=1.6,
        no_load_current_a=0.3,
        worm_gear=True,
        wheel_diameter_m=0.065,
        wheel_width_m=0.027,
        shore_A=33.0,
        starting_voltage_v=2.0,
        wheel_track_m=0.1186,
        wheel_pos_offset=-0.2225,
        com_height_m=0.052,
        com_fwd_from_axle_m=0.0097,
        wedge_angle_deg=45.75,
        wedge_clearance_mm=2.06,
        motor_lr_mismatch=0.03,   # Sai lệch thực tế ±3% giữa 2 motor 5840-31zy
        imu_noise_g=0.04,         # Rung nền hộp số trục vít lên IMU LSM6DS3
    ),
    "driver_cfg": DriverConfig(
        undervoltage_lockout_v=6.0,
        overvoltage_lockout_v=27.0,
        peak_current_a=43.0,
        bridge_resistance_ohm=0.016,
        pwm_resolution=255,
    ),
    "battery_cfg": BatteryConfig(
        nominal_voltage=12.2,     # Pin LiPo 3S 1500mAh 45C thực tế lúc thi đấu (11.4–12.6V)
        r_internal_ohm=0.05,
        max_discharge_a=45.0,
    ),
}

ROBOT_2_STATS = {
    "mass": 1.32,
    "width_scale": 0.95,
    "friction": 0.003,
    "lateral_friction": 0.85,
    "motor_cfg": MotorConfig(
        nominal_voltage=12.0,
        no_load_rpm=260.0,
        rated_rpm=200.0,
        rated_torque_nm=0.49,
        stall_torque_nm=2.45,
        stall_current_a=6.5,
        rated_current_a=1.6,
        no_load_current_a=0.3,
        worm_gear=True,
        wheel_diameter_m=0.065,
        wheel_width_m=0.027,
        shore_A=33.0,
        starting_voltage_v=2.0,
        wheel_track_m=0.115,
        wheel_pos_offset=-0.18,
        com_height_m=0.038,
        com_fwd_from_axle_m=0.015,
        wedge_angle_deg=30.0,     # Đối thủ lưỡi thấp/sắc hơn (30°, hở 1.5mm) để stress-test
        wedge_clearance_mm=1.5,
        motor_lr_mismatch=0.02,
        imu_noise_g=0.03,
    ),
    "driver_cfg": DriverConfig(
        undervoltage_lockout_v=6.0,
        overvoltage_lockout_v=27.0,
        peak_current_a=43.0,
        bridge_resistance_ohm=0.016,
        pwm_resolution=255,
    ),
    "battery_cfg": BatteryConfig(
        nominal_voltage=12.2,
        r_internal_ohm=0.05,
        max_discharge_a=45.0,
    ),
}

def load_ai_model(path, arch, device):
    if not os.path.exists(path):
        print(f"Model not found: {path}")
        return None

    try:
        sd = torch.load(path, map_location=device)

        if arch == "ppo":
            model = create_ppo_agent(OBS_SIZE, 128).to(device)
            model.load_state_dict(sd)
        else:
            return None

        model.eval()
        return model
    except Exception as e:
        print(f"Loading error {arch.upper()}: {e}")
        return None

def get_action(p_type, arch, state_vec, model):
    """
    Đã điều chỉnh để nhận state_vec trực tiếp của 1 xe thay vì toàn bộ list state.
    Phù hợp với kiến trúc Single-Agent logic.
    """
    if p_type == "dummy" and model:
        return model.select_action(state_vec)

    if p_type == "real_dummy" and model:
        return model.select_action(state_vec)
        
    if p_type == "human":
        # Human control logic giữ nguyên nhưng lược bỏ phần check robot_idx 
        # (Nếu muốn hỗ trợ 2 người chơi cục bộ, cần thiết kế lại cơ chế map phím)
        keys = pygame.key.get_pressed()
        v, omega = 0.0, 0.0
        if keys[pygame.K_UP]: v = 1.0
        if keys[pygame.K_DOWN]: v = -1.0
        if keys[pygame.K_LEFT]: omega = 1.0
        if keys[pygame.K_RIGHT]: omega = -1.0
        return [v, omega]

    if p_type == "fsm" and model:
        return model.select_action(state_vec)

    if p_type == "ai" and model:
        with torch.no_grad():
            if arch == "ppo":
                obs_t = torch.FloatTensor(state_vec).to(DEVICE).unsqueeze(0)
                action_params, _ = model(obs_t)
                mu, _ = torch.chunk(action_params, 2, dim=-1)
                return torch.tanh(mu).cpu().numpy().flatten()
                
    return [0.0, 0.0]

def apply_robot_stats(env, stats1, stats2):
    for robot, stats in zip(env.robots, [stats1, stats2]):
        if "width_scale" in stats:
            robot.width = int(robot.width * stats["width_scale"])
        if "mass" in stats:
            robot.mass = stats["mass"]
        # Luôn tính lại mô-men quán tính I SAU khi đã áp dụng cả mass và width_scale
        robot.I = (1.0 / 12.0) * robot.mass * (robot.width**2 + robot.width**2)
        if "motor_cfg" in stats:
            robot.motor_cfg = stats["motor_cfg"]
            robot._r_motor = robot.motor_cfg.get_r_motor()
            robot._ke      = robot.motor_cfg.get_ke()
            robot._update_motor_physics()
        if "friction" in stats:
            robot.friction = stats["friction"] * getattr(robot, "rolling_resist_multiplier", 1.0)
        if "lateral_friction" in stats:
            robot.lateral_friction = stats["lateral_friction"]
        if "driver_cfg" in stats:
            robot.driver_cfg = stats["driver_cfg"]
        if "battery_cfg" in stats:
            robot.battery = stats["battery_cfg"]

def main():
    # 1. Khởi tạo môi trường chuẩn UTC (có random bụi sàn nhẹ) & MLflow
    env = SumoEnv(render_mode=True, domain_randomization=True)
    mlflow_mgr = MLflowManager(experiment_name="Sumo_CrossPlay")
    
    run_name = f"{PLAYER_1_ARCH.upper()}_vs_{PLAYER_2_ARCH.upper()}"
    mlflow_mgr.start_run(run_name=run_name, config={
        "Player_1": PLAYER_1_ARCH,
        "Player_2": PLAYER_2_ARCH,
        "Max_Steps": MAX_STEPS
    })
    
    # 2. Khởi tạo Agent
    def init_agent(p_type, p_arch, p_path):
        if p_type == "ai": return load_ai_model(p_path, p_arch, DEVICE)
        if p_type == "fsm": return FSMAgent()
        if p_type == "dummy": return DummyAgent()
        if p_type == "real_dummy": return RealDummyAgent()
        return None

    m1 = init_agent(PLAYER_1_TYPE, PLAYER_1_ARCH, MODEL_1_PATH)
    m2 = init_agent(PLAYER_2_TYPE, PLAYER_2_ARCH, MODEL_2_PATH)

    scores = [0, 0]
    round_count = 0
    global_step = 0

    print(f"\nCROSS-PLAY: {PLAYER_1_ARCH.upper()} vs {PLAYER_2_ARCH.upper()}")

    try:
        while True:
            env.reset(randPositions=True)
            apply_robot_stats(env, ROBOT_1_STATS, ROBOT_2_STATS)
            raw_state = env._get_all_state_vecs()
            env.last_state_vecs = raw_state
            
            if hasattr(m1, 'reset'): m1.reset()
            if hasattr(m2, 'reset'): m2.reset()
            
            # Đồng bộ cấu trúc dữ liệu Gym tiêu chuẩn
            if isinstance(raw_state, tuple):
                raw_state = raw_state[0]
                
            done, step_count = False, 0
            total_r1, total_r2 = 0.0, 0.0

            while not done and step_count < MAX_STEPS:
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        pygame.quit()
                        mlflow_mgr.end_run()
                        return

                # Tách biệt state cho từng agent (Xử lý theo chuẩn Single-Agent logic)
                state_r1, state_r2 = raw_state[0], raw_state[1]

                act1 = get_action(PLAYER_1_TYPE, PLAYER_1_ARCH, state_r1, m1)
                act2 = get_action(PLAYER_2_TYPE, PLAYER_2_ARCH, state_r2, m2)

                next_raw_state, _, env_done, info = env.step(act1, act2)

                if isinstance(next_raw_state, tuple):
                    next_raw_state = next_raw_state[0]
                next_state_r1, next_state_r2 = next_raw_state[0], next_raw_state[1]

                done = env_done or (step_count + 1 >= MAX_STEPS)

                # Perspective for robot 2 (Lật ngược thông tin winner)
                info_r2 = info.copy()
                if info.get("winner") == 1: info_r2["winner"] = 2
                elif info.get("winner") == 2: info_r2["winner"] = 1

                # Lật ngược các thông số khoảng cách, trượt bánh, quá nhiệt cho góc nhìn của robot 2
                info_r2["r1_dist"] = info.get("r2_dist")
                info_r2["r2_dist"] = info.get("r1_dist")
                info_r2["r1_dist_prev"] = info.get("r2_dist_prev")
                info_r2["r2_dist_prev"] = info.get("r1_dist_prev")
                info_r2["r1_stall_heat"] = info.get("r2_stall_heat")
                info_r2["r2_stall_heat"] = info.get("r1_stall_heat")
                info_r2["r1_slipping"] = info.get("r2_slipping")
                info_r2["r2_slipping"] = info.get("r1_slipping")
                info_r2["r1_action"] = info.get("r2_action")
                info_r2["r2_action"] = info.get("r1_action")
                info_r2["r1_action_prev"] = info.get("r2_action_prev")
                info_r2["r2_action_prev"] = info.get("r1_action_prev")
                info_r2["r1_lifted_front"] = info.get("r2_lifted_front")
                info_r2["r2_lifted_front"] = info.get("r1_lifted_front")
                info_r2["r1_lifted_rear"] = info.get("r2_lifted_rear")
                info_r2["r2_lifted_rear"] = info.get("r1_lifted_rear")
                info_r2["r1_dot"] = info.get("r2_dot")
                info_r2["r2_dot"] = info.get("r1_dot")

                # Tính reward
                r1_s = get_reward(None, info, done, next_state_r1, info.get("is_collision", False))
                r2_s = get_reward(None, info_r2, done, next_state_r2, info.get("is_collision", False))

                total_r1 += r1_s
                total_r2 += r2_s

                # Bắn log lên MLflow (Định kì mỗi 10 steps để tránh nghẽn I/O; phân biệt R1/R2 tránh trùng key)
                if global_step % 10 == 0:
                    mlflow_mgr.log_metrics(global_step, {
                        f"Cumulative_Reward_R1_{PLAYER_1_ARCH}": total_r1,
                        f"Cumulative_Reward_R2_{PLAYER_2_ARCH}": total_r2
                    })

                sys.stdout.write(
                    f"\rStep: {step_count:4d} | R1 ({PLAYER_1_ARCH}): {total_r1:7.1f} | R2 ({PLAYER_2_ARCH}): {total_r2:7.1f}"
                )
                sys.stdout.flush()

                # Cập nhật state & step
                raw_state = next_raw_state
                step_count += 1
                global_step += 1
                
                name_1 = os.path.basename(MODEL_1_PATH) if MODEL_1_PATH else PLAYER_1_TYPE.upper()
                name_2 = os.path.basename(MODEL_2_PATH) if MODEL_2_PATH else PLAYER_2_TYPE.upper()
                env.render(
                    names=[name_1, name_2],
                    archs=[PLAYER_1_ARCH.upper(), PLAYER_2_ARCH.upper()],
                    agents=[m1, m2]
                )

            round_count += 1
            winner = info.get("winner", 0)
            if winner == 1: scores[0] += 1
            elif winner == 2: scores[1] += 1
            
            print(f"\n--- Round {round_count} Over. Winner: {winner} | Score: {scores[0]}-{scores[1]} ---")
            
            # Log kết quả cuối round lên MLflow
            mlflow_mgr.log_metrics(round_count, {
                "Score_R1": scores[0],
                "Score_R2": scores[1]
            })

            pygame.time.wait(1000)
            
            # Khởi tạo lại AI Model nếu cần (tránh memory leak hoặc lỗi state nội tại sau mỗi round)
            if PLAYER_1_TYPE == "ai": m1 = load_ai_model(MODEL_1_PATH, PLAYER_1_ARCH, DEVICE)
            if PLAYER_2_TYPE == "ai": m2 = load_ai_model(MODEL_2_PATH, PLAYER_2_ARCH, DEVICE)

    except KeyboardInterrupt:
        print("\nUser interrupted. Exiting gracefully.")
    finally:
        mlflow_mgr.end_run()

if __name__ == "__main__":
    main()
