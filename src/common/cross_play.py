import argparse
import copy
import glob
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
from src.agents.SAC.agent import GaussianActor as SACGaussianActor
from src.agents.SAC.frame_stack import MultiScaleFrameStack, DEFAULT_STACK_OFFSETS
from src.env.sumo_env import SumoEnv
from src.env.config import OBS_SIZE, ROBOT_SIZE_PX, STEPS_PER_AI, MotorConfig, DriverConfig, BatteryConfig
from src.env.opponent_profiles import (
    get_opponent_profile,
    list_opponent_profiles,
    sample_utc_opponent_profile,
)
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

def find_latest_ppo_model():
    """Tự động tìm checkpoint PPO tốt nhất (ưu tiên model_best.pt / ppo_master.pt, sau đó mới tới file mới nhất)."""
    best_candidates = [
        p for p in [
            "models/checkpoints/PPO/model_best.pt",
            "models/checkpoints/PPO_SelfPlay/ppo_master.pt",
        ]
        if os.path.exists(p)
    ]
    if best_candidates:
        best_candidates.sort(key=lambda p: os.path.getmtime(p), reverse=True)
        return best_candidates[0]

    search_patterns = [
        "models/checkpoints/PPO/model_*.pt",
        "models/checkpoints/PPO_SelfPlay/model_*.pt",
    ]
    candidates = []
    for pat in search_patterns:
        for path in glob.glob(pat):
            base = os.path.basename(path).lower()
            if base.startswith("optimizer"):
                continue
            candidates.append(path)
    if not candidates:
        return ""
    # Fallback: file được cập nhật mới nhất trên đĩa
    candidates.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    return candidates[0]


def find_latest_sac_model():
    """Tự động tìm checkpoint SAC tốt nhất (ưu tiên model_best.pt -> model_bc.pt -> file mới nhất)."""
    for p in [
        "models/checkpoints/SAC/model_best.pt",
        "models/checkpoints/SAC/model_bc.pt",
    ]:
        if os.path.exists(p):
            return p
    candidates = glob.glob("models/checkpoints/SAC/model_*.pt")
    if not candidates:
        return ""
    candidates.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    return candidates[0]


class SACPolicyWrapper:
    """Wrapper chạy deterministic SAC Actor kèm Multi-Scale Frame Stack cho cross_play.py."""

    def __init__(self, ckpt: dict, device):
        self.device = device
        offsets = tuple(ckpt.get("stack_offsets", DEFAULT_STACK_OFFSETS))
        obs_dim = int(ckpt.get("obs_dim", OBS_SIZE))
        state_dim = int(ckpt.get("state_dim", (obs_dim + 2) * len(offsets)))
        hidden_dim = int(ckpt.get("hidden_dim", 256))
        self.stacker = MultiScaleFrameStack(obs_dim=obs_dim, act_dim=2, offsets=offsets)
        self.actor = SACGaussianActor(state_dim=state_dim, action_dim=2, hidden_dim=hidden_dim).to(device)
        self.actor.load_state_dict(ckpt["actor"])
        self.actor.eval()
        self._initialized = False
        self._last_act = [0.0, 0.0]

    def reset(self):
        self._initialized = False
        self._last_act = [0.0, 0.0]

    def select_action(self, state_vec):
        if not self._initialized:
            stacked = self.stacker.reset(state_vec)
            self._initialized = True
        else:
            stacked = self.stacker.push(state_vec, self._last_act)
        with torch.no_grad():
            s_t = torch.as_tensor(stacked, dtype=torch.float32, device=self.device).unsqueeze(0)
            act = self.actor.deterministic_action(s_t).cpu().numpy().flatten()
        self._last_act = act
        return act


def load_ai_model(path, arch, device):
    if path == "auto" and arch == "ppo":
        path = find_latest_ppo_model()
        if path:
            print(f"[INFO] Tu dong chon model PPO moi nhat: {path}")
    elif path == "auto" and arch == "sac":
        path = find_latest_sac_model()
        if path:
            print(f"[INFO] Tu dong chon model SAC tot nhat: {path}")
    if not path or not os.path.exists(path):
        print(f"Model not found: {path}")
        return None

    try:
        if arch == "ppo":
            sd = torch.load(path, map_location=device, weights_only=True)
            model = create_ppo_agent(OBS_SIZE, 128).to(device)
            model.load_state_dict(sd)
            model.eval()
            return model
        elif arch == "sac":
            ckpt = torch.load(path, map_location=device, weights_only=False)
            return SACPolicyWrapper(ckpt, device)
        else:
            return None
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
        if arch == "sac":
            return model.select_action(state_vec)
        with torch.no_grad():
            if arch == "ppo":
                obs_t = torch.FloatTensor(state_vec).to(DEVICE).unsqueeze(0)
                action_params, _ = model(obs_t)
                mu, _ = torch.chunk(action_params, 2, dim=-1)
                return torch.tanh(mu).cpu().numpy().flatten()
                
    return [0.0, 0.0]

def apply_robot_stats(env, stats1, stats2):
    for robot, stats in zip(env.robots, [stats1, stats2]):
        robot.width = ROBOT_SIZE_PX
        if "width_scale" in stats:
            robot.width = int(round(ROBOT_SIZE_PX * stats["width_scale"]))
        if "mass" in stats:
            robot.mass = stats["mass"]
        # Luôn tính lại mô-men quán tính I SAU khi đã áp dụng cả mass và width_scale
        robot.I = (1.0 / 12.0) * robot.mass * (robot.width**2 + robot.width**2)
        if "motor_cfg" in stats:
            robot.motor_cfg = copy.deepcopy(stats["motor_cfg"])
            robot._r_motor = robot.motor_cfg.get_r_motor()
            robot._ke      = robot.motor_cfg.get_ke()
            robot._update_motor_physics()
        if "friction" in stats:
            robot.friction = stats["friction"] * getattr(robot, "rolling_resist_multiplier", 1.0)
        if "lateral_friction" in stats:
            robot.lateral_friction = stats["lateral_friction"]
        if "driver_cfg" in stats:
            robot.driver_cfg = copy.deepcopy(stats["driver_cfg"])
        if "battery_cfg" in stats:
            robot.battery = copy.deepcopy(stats["battery_cfg"])
            robot.battery.v_actual = robot.battery.nominal_voltage
            robot.battery.i_total = 0.0
            robot.battery.sag_v = 0.0

def parse_args():
    parser = argparse.ArgumentParser(description="SumoBot SIL Cross-Play Viewer (Inference Only)")
    parser.add_argument("--p1-type", type=str, default=PLAYER_1_TYPE)
    parser.add_argument("--p1-arch", type=str, default=PLAYER_1_ARCH)
    parser.add_argument("--p1-model", type=str, default=MODEL_1_PATH, help="Path to P1 model or 'auto' for latest PPO")
    parser.add_argument("--p2-type", type=str, default=PLAYER_2_TYPE)
    parser.add_argument("--p2-arch", type=str, default=PLAYER_2_ARCH)
    parser.add_argument("--p2-model", type=str, default=MODEL_2_PATH, help="Path to P2 model or 'auto' for latest PPO")
    parser.add_argument("--max-steps", type=int, default=MAX_STEPS)
    parser.add_argument("--equal-hw", action="store_true", help="Use identical ROBOT_1_STATS for both robots")
    parser.add_argument(
        "--p2-profile",
        type=str,
        default="default",
        help=f"Opponent hardware profile: 'default', 'utc_pool' (random per round), or one of {list_opponent_profiles()}",
    )
    parser.add_argument("--no-mlflow", action="store_true", help="Disable MLflow logging (pure viewer mode)")
    return parser.parse_args()


def main():
    args = parse_args()
    p1_type, p1_arch = args.p1_type, args.p1_arch
    p2_type, p2_arch = args.p2_type, args.p2_arch
    if args.p1_model == "auto" and p1_arch == "ppo":
        p1_model_path = find_latest_ppo_model()
    elif args.p1_model == "auto" and p1_arch == "sac":
        p1_model_path = find_latest_sac_model()
    else:
        p1_model_path = args.p1_model

    if args.p2_model == "auto" and p2_arch == "ppo":
        p2_model_path = find_latest_ppo_model()
    elif args.p2_model == "auto" and p2_arch == "sac":
        p2_model_path = find_latest_sac_model()
    else:
        p2_model_path = args.p2_model
    max_steps = args.max_steps

    # 1. Khởi tạo môi trường chuẩn UTC (có random bụi sàn nhẹ) & MLflow (tùy chọn)
    env = SumoEnv(render_mode=True, domain_randomization=True)
    mlflow_mgr = None
    if not args.no_mlflow:
        mlflow_mgr = MLflowManager(experiment_name="Sumo_CrossPlay")
        run_name = f"{p1_arch.upper()}_vs_{p2_arch.upper()}"
        mlflow_mgr.start_run(run_name=run_name, config={
            "Player_1": p1_arch,
            "Player_2": p2_arch,
            "Max_Steps": max_steps
        })

    # 2. Khởi tạo Agent (Inference-only, không cập nhật trọng số)
    def init_agent(p_type, p_arch, p_path):
        if p_type == "ai": return load_ai_model(p_path, p_arch, DEVICE)
        if p_type == "fsm": return FSMAgent()
        if p_type == "dummy": return DummyAgent()
        if p_type == "real_dummy": return RealDummyAgent()
        return None

    if p1_type == "ai":
        print(f"[INFO] P1 Model ({p1_arch.upper()}): {p1_model_path}")
    if p2_type == "ai":
        print(f"[INFO] P2 Model ({p2_arch.upper()}): {p2_model_path}")

    m1 = init_agent(p1_type, p1_arch, p1_model_path)
    m2 = init_agent(p2_type, p2_arch, p2_model_path)
    if p1_type == "ai" and m1 is None:
        print("[ERROR] Khong nap duoc model P1. Hay kiem tra thu muc models/checkpoints/PPO/.")
        return
    if p2_type == "ai" and m2 is None:
        print("[ERROR] Khong nap duoc model P2. Hay kiem tra thu muc models/checkpoints/PPO/.")
        return

    stats1 = ROBOT_1_STATS
    p2_profile_mode = args.p2_profile.strip()

    scores = [0, 0]
    round_count = 0
    global_step = 0

    print(
        f"\nCROSS-PLAY (EVAL ONLY): {p1_arch.upper()} vs {p2_arch.upper()} "
        f"| Equal HW: {args.equal_hw} | P2 Profile: {p2_profile_mode}"
    )

    try:
        while True:
            if p2_profile_mode == "utc_pool":
                stats2 = sample_utc_opponent_profile()
                p2_hw_tag = stats2["short_label"]
            elif p2_profile_mode != "default":
                stats2 = get_opponent_profile(p2_profile_mode)
                p2_hw_tag = stats2["short_label"]
            else:
                stats2 = ROBOT_1_STATS if args.equal_hw else ROBOT_2_STATS
                p2_hw_tag = ""

            env.reset(randPositions=True)
            apply_robot_stats(env, stats1, stats2)
            if p2_hw_tag:
                print(f"[Round {round_count + 1}] P2 Hardware: {stats2['short_label']} ({stats2['description']})")
            raw_state = env._get_all_state_vecs()
            env.last_state_vecs = raw_state

            if hasattr(m1, 'reset'): m1.reset()
            if hasattr(m2, 'reset'): m2.reset()

            if isinstance(raw_state, tuple):
                raw_state = raw_state[0]

            done, step_count = False, 0
            total_r1, total_r2 = 0.0, 0.0

            while not done and step_count < max_steps:
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        pygame.quit()
                        if mlflow_mgr is not None:
                            mlflow_mgr.end_run()
                        return

                state_r1, state_r2 = raw_state[0], raw_state[1]

                act1 = get_action(p1_type, p1_arch, state_r1, m1)
                act2 = get_action(p2_type, p2_arch, state_r2, m2)

                next_raw_state, _, env_done, info = env.step(act1, act2)

                if isinstance(next_raw_state, tuple):
                    next_raw_state = next_raw_state[0]
                next_state_r1, next_state_r2 = next_raw_state[0], next_raw_state[1]

                done = env_done or (step_count + 1 >= max_steps)

                # Perspective for robot 2 (Lật ngược thông tin winner)
                info_r2 = info.copy()
                if info.get("winner") == 1: info_r2["winner"] = 2
                elif info.get("winner") == 2: info_r2["winner"] = 1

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

                r1_s = get_reward(None, info, done, next_state_r1, info.get("is_collision", False))
                r2_s = get_reward(None, info_r2, done, next_state_r2, info.get("is_collision", False))

                total_r1 += r1_s
                total_r2 += r2_s

                if mlflow_mgr is not None and global_step % 10 == 0:
                    mlflow_mgr.log_metrics(global_step, {
                        f"Cumulative_Reward_R1_{p1_arch}": total_r1,
                        f"Cumulative_Reward_R2_{p2_arch}": total_r2
                    })

                sys.stdout.write(
                    f"\rStep: {step_count:4d} | R1 ({p1_arch}): {total_r1:7.1f} | R2 ({p2_arch}): {total_r2:7.1f}"
                )
                sys.stdout.flush()

                raw_state = next_raw_state
                step_count += 1
                global_step += 1

                name_1 = os.path.basename(p1_model_path) if p1_model_path else p1_type.upper()
                name_2_base = os.path.basename(p2_model_path) if p2_model_path else p2_type.upper()
                name_2 = f"{name_2_base}[{p2_hw_tag}]" if p2_hw_tag else name_2_base
                env.render(
                    names=[name_1, name_2],
                    archs=[p1_arch.upper(), p2_arch.upper()],
                    agents=[m1, m2]
                )

            round_count += 1
            winner = info.get("winner", 0)
            win_reason = info.get("win_reason", "TIMEOUT") if env_done else "TIMEOUT"
            if winner == 1: scores[0] += 1
            elif winner == 2: scores[1] += 1

            print(f"\n--- Round {round_count} Over. Winner: {winner} ({win_reason}) | Score: {scores[0]}-{scores[1]} ---")

            if mlflow_mgr is not None:
                mlflow_mgr.log_metrics(round_count, {
                    "Score_R1": scores[0],
                    "Score_R2": scores[1]
                })

            pygame.time.wait(1000)

            # Tự động kiểm tra lại file model mới nhất sau mỗi ván (chỉ đọc, không train)
            if args.p1_model == "auto" and p1_arch == "ppo":
                latest = find_latest_ppo_model()
                if latest:
                    p1_model_path = latest
            elif args.p1_model == "auto" and p1_arch == "sac":
                latest = find_latest_sac_model()
                if latest:
                    p1_model_path = latest
            if args.p2_model == "auto" and p2_arch == "ppo":
                latest = find_latest_ppo_model()
                if latest:
                    p2_model_path = latest
            elif args.p2_model == "auto" and p2_arch == "sac":
                latest = find_latest_sac_model()
                if latest:
                    p2_model_path = latest
            if p1_type == "ai": m1 = load_ai_model(p1_model_path, p1_arch, DEVICE)
            if p2_type == "ai": m2 = load_ai_model(p2_model_path, p2_arch, DEVICE)

    except KeyboardInterrupt:
        print("\nUser interrupted. Exiting gracefully.")
    finally:
        if mlflow_mgr is not None:
            mlflow_mgr.end_run()

if __name__ == "__main__":
    main()
