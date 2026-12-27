"""
==============================================================================
CHÚ Ý VỀ HỆ TRỤC TỌA ĐỘ VÀ CẢM BIẾN (SENSORS) TRONG MÔ PHỎNG PYGAME
- Trục X: Hướng ngang màn hình (Phải là dương, Trái là âm).
- Trục Y: Hướng dọc màn hình (Lên là âm, Xuống là dương). Gốc (0,0) ở góc top-left.

- 1. Cảm biến Khoảng cách (Distance/ToF):
  + Mảng `SENSOR_ANGLES` = [-90, -45, 0, 45, 90].
  + Góc âm (-) là bên Phải màn hình (Right).
  + Góc dương (+) là bên Trái màn hình (Left).
  + Output mảng obs[10..14]: [R, FR, F, FL, L]. 
  + (Chú ý: FSM Agent C++ mặc định Âm là Trái, Dương là Phải -> Cần map cẩn thận).

- 2. Cảm biến Viền (TCRT5000 Edge):
  + Mảng `edge_readings` (obs[15..18]) có thứ tự các góc:
    [0]: RR (Sau Phải)
    [1]: FR (Trước Phải)
    [2]: FL (Trước Trái)
    [3]: RL (Sau Trái)
  + Output: 1.0 = Trắng (Nguy hiểm), 0.0 = Đen (An toàn).
==============================================================================
"""

import math
import os

import numpy as np
import pygame

from src.env.collisions import check_sat_collision, get_contact_point, get_robot_global_velocity, raycast_robot
from src.env.config import (
    DEFAULT_MOTOR_CONFIG, DEFAULT_DRIVER_CONFIG, DEFAULT_BATTERY_CONFIG,
    MotorConfig, DriverConfig, BatteryConfig,
)
from src.env.config import *
from src.env.renderer import SumoRenderer
from src.env.robot import SumoRobot


class SumoEnv:
    def __init__(self, render_mode=False, render_vectors=True,
                 r1_motor_cfg=None, r2_motor_cfg=None,
                 r1_driver_cfg=None, r2_driver_cfg=None,
                 r1_battery_cfg=None, r2_battery_cfg=None,
                 domain_randomization=False, start_delay_s=0.0):
        self.render_mode = render_mode
        self.render_vectors = render_vectors
        self.domain_randomization = domain_randomization
        self.start_delay_steps = int(round(start_delay_s * AI_HZ))
        self.arena_friction_scale = 1.0
        self.r1_motor_cfg   = r1_motor_cfg   if r1_motor_cfg   is not None else DEFAULT_MOTOR_CONFIG
        self.r2_motor_cfg   = r2_motor_cfg   if r2_motor_cfg   is not None else DEFAULT_MOTOR_CONFIG
        self.r1_driver_cfg  = r1_driver_cfg  if r1_driver_cfg  is not None else DEFAULT_DRIVER_CONFIG
        self.r2_driver_cfg  = r2_driver_cfg  if r2_driver_cfg  is not None else DEFAULT_DRIVER_CONFIG
        # Battery: mỗi robot có battery riêng. Có thể truyền cùng object nếu muốn share.
        self.r1_battery_cfg = r1_battery_cfg if r1_battery_cfg is not None else BatteryConfig()
        self.r2_battery_cfg = r2_battery_cfg if r2_battery_cfg is not None else BatteryConfig()
        self.ARENA_RADIUS = ARENA_RADIUS
        self.center_x, self.center_y = WIDTH // 2, HEIGHT // 2

        self.screen = None
        self.renderer = None

        self.has_collision_occurred = False
        self.scenario_index = 0
        self.last_state_vecs = None

        if self.render_mode:
            if "SDL_VIDEODRIVER" not in os.environ and os.name == "posix":
                os.environ["SDL_AUDIODRIVER"] = "dummy"

            pygame.display.init()
            pygame.font.init()
            pygame.display.set_caption("Robot-Sumo-RL: Cross Play")

            self.screen = pygame.display.set_mode((WIDTH, HEIGHT))

            self.renderer = SumoRenderer(
                self.screen,
                pygame.font.SysFont("Consolas", 14, bold=True),
                pygame.font.SysFont("Consolas", 16, bold=True),
                show_trails=self.render_vectors,
                show_sensors=self.render_vectors,
                show_ui=True,
            )
            self.clock = pygame.time.Clock()

        self.reset()

    def reset(self, randPositions=False):
        if self.renderer:
            self.renderer.clear_trails()

        r1_cfg, r2_cfg = self._generate_start_positions(randPositions)

        self.robot1 = SumoRobot(
            x=r1_cfg["x"], y=r1_cfg["y"], angle=r1_cfg["angle"],
            motor_cfg=self.r1_motor_cfg,
            driver_cfg=self.r1_driver_cfg,
            battery=self.r1_battery_cfg,
        )
        self.robot2 = SumoRobot(
            x=r2_cfg["x"], y=r2_cfg["y"], angle=r2_cfg["angle"],
            motor_cfg=self.r2_motor_cfg,
            driver_cfg=self.r2_driver_cfg,
            battery=self.r2_battery_cfg,
        )

        self.robots = [self.robot1, self.robot2]
        self.done = False
        self.steps = 0

        # Domain randomization (bụi sàn gỗ 0.85..1.10x mỗi ván khi bật)
        if self.domain_randomization:
            self.arena_friction_scale = float(np.random.uniform(0.85, 1.10))
        else:
            self.arena_friction_scale = 1.0

        self.has_collision_occurred = False
        self.last_action1 = np.zeros(2)
        self.last_action2 = np.zeros(2)
        self.r1_action_prev = np.zeros(2)
        self.r2_action_prev = np.zeros(2)

        self.r1_dist_prev = math.hypot(self.robot1.x, self.robot1.y)
        self.r2_dist_prev = math.hypot(self.robot2.x, self.robot2.y)

        self.r1_lift_front_steps = 0
        self.r1_lift_rear_steps = 0
        self.r2_lift_front_steps = 0
        self.r2_lift_rear_steps = 0

        self.r1_dot = 0.0
        self.r2_dot = 0.0

        self.last_state_vecs = self._get_all_state_vecs()
        return self.last_state_vecs

    def step(self, action1, action2):
        self.steps += 1
        self.r1_action_prev = self.last_action1.copy() if isinstance(self.last_action1, np.ndarray) else np.array(self.last_action1)
        self.r2_action_prev = self.last_action2.copy() if isinstance(self.last_action2, np.ndarray) else np.array(self.last_action2)
        self.last_action1 = action1
        self.last_action2 = action2

        self.r1_dot = 0.0
        self.r2_dot = 0.0

        # Nếu đang trong thời gian chờ xuất phát (luật UTC 3 giây), khóa lệnh motor về [0, 0]
        if self.steps <= self.start_delay_steps:
            eff_act1, eff_act2 = [0.0, 0.0], [0.0, 0.0]
        else:
            eff_act1, eff_act2 = action1, action2

        # Reset impact cờ TRƯỚC vòng lặp substep để không xóa mất va chạm ở substep đầu
        black_radius = (ARENA_INNER_DIAMETER_M / 2.0) * M_TO_PX
        for r in self.robots:
            r.impact_detected = False
            r.is_lifting_opponent = False
            r.is_static_locked = False
            # Ma sát sàn đấu thay đổi khi bánh đè lên viền sơn trắng bóng
            (xL, yL), (xR, yR) = r.get_wheel_world_positions()
            on_white = (math.hypot(xL, yL) > black_radius) or (math.hypot(xR, yR) > black_radius)
            r.surface_friction_scale = self.arena_friction_scale * (WHITE_LINE_FRICTION_MULT if on_white else 1.0)
        angle_start = [r.angle for r in self.robots]
        peak_ax = [0.0, 0.0]
        peak_ay = [0.0, 0.0]

        is_collision = False
        for _ in range(STEPS_PER_AI):
            for r, action in zip(self.robots, [eff_act1, eff_act2]):
                # Tính voltage sag: battery cấp cho 2 motor → dòng tổng = I_motor
                total_i = r.motor_current_a
                v_supply = r.battery.compute_voltage_under_load(total_i)
                r.compute_dynamics(action[0], action[1], v_supply=v_supply)
                r.compute_kinematics()

            step_collision = self._handle_collisions()
            for r in self.robots:
                r.is_in_contact = step_collision
            if step_collision:
                is_collision = True
                self.has_collision_occurred = True

            # Cập nhật IMU sau khi cả dynamics và collision của tick này đã xong
            for i, r in enumerate(self.robots):
                r.update_imu()
                if abs(r.accel_x) > abs(peak_ax[i]):
                    peak_ax[i] = r.accel_x
                if abs(r.accel_y) > abs(peak_ay[i]):
                    peak_ay[i] = r.accel_y

        # Giữ lại xung gia tốc lớn nhất trong bước AI và đo vận tốc góc thực tế từ biến thiên góc
        for i, r in enumerate(self.robots):
            r.accel_x = peak_ax[i]
            r.accel_y = peak_ay[i]
            r.measured_omega = math.radians(r.angle - angle_start[i]) / STEPS_PER_AI

        state_vecs, rewards, done, info = self._calculate_env_logic()
        self.last_state_vecs = state_vecs

        info["is_collision"] = is_collision
        info["has_collision"] = self.has_collision_occurred
        info["r1_dot"] = self.r1_dot
        info["r2_dot"] = self.r2_dot

        return state_vecs, rewards, done, info

    def _handle_collisions(self):
        overlap_info = check_sat_collision(
            self.robot1.get_corners(), self.robot2.get_corners()
        )
        if overlap_info:
            overlap, axis = overlap_info
            dir_vec = np.array(
                [self.robot2.x - self.robot1.x, self.robot2.y - self.robot1.y]
            )
            if np.dot(dir_vec, axis) < 0:
                axis = -axis

            m1, m2 = self.robot1.mass, self.robot2.mass

            # Tính hướng đâm (Dot product giữa trục xe và vector va chạm)
            fwd1 = np.array([np.cos(np.radians(self.robot1.angle)), np.sin(np.radians(self.robot1.angle))])
            fwd2 = np.array([np.cos(np.radians(self.robot2.angle)), np.sin(np.radians(self.robot2.angle))])

            dot1_raw = np.dot(fwd1, axis)
            dot2_raw = np.dot(fwd2, -axis)

            # Lưu lại hướng đâm phục vụ tính điểm thưởng chọc hông/chéo góc
            self.r1_dot = dot1_raw
            self.r2_dot = dot2_raw

            def calculate_directional_resist(dot_val):
                if dot_val > 0.8:
                    return 1.0  # Chống chịu 100% bằng lưỡi ủi
                elif dot_val > 0.3:
                    return 0.6  # Húc chéo góc trước (vẫn có tác dụng đẩy nhưng trượt dần)
                elif dot_val > -0.3:
                    return 0.15 # Điểm chết ngang hông (Bánh xích mất hoàn toàn độ bám)
                else:
                    return 0.25 # Bị đâm sau lưng (Không có lưỡi ủi, nhưng vẫn xuôi trục dọc nên đỡ hơn hông một chút)

            resist1 = calculate_directional_resist(dot1_raw)
            resist2 = calculate_directional_resist(dot2_raw)

            base_eff_m1 = m1
            base_eff_m2 = m2

            # Áp dụng thêm hệ số kháng cự hướng lên toàn bộ khối lượng biểu kiến
            eff_m1 = base_eff_m1 * resist1
            eff_m2 = base_eff_m2 * resist2

            # Vận tốc tại trọng tâm (Tính trước để xét cả breakaway static lock lẫn hiệu ứng mặt nêm)
            gv1 = get_robot_global_velocity(self.robot1)
            gv2 = get_robot_global_velocity(self.robot2)
            speed_r1_attack = np.dot(gv1, axis)
            speed_r2_attack = -np.dot(gv2, axis)
            v_closing_mps = (speed_r1_attack + speed_r2_attack) * (PHYSICS_HZ / M_TO_PX)

            # Nếu đâm nhanh từ xa (v_closing >= WORM_BREAKAWAY_SPEED_MPS) -> xung va chạm phá vỡ ma sát tĩnh (tỷ lệ theo xung tốc độ)
            if v_closing_mps >= WORM_BREAKAWAY_SPEED_MPS:
                break_ticks = int(min(180, 90 + (v_closing_mps - WORM_BREAKAWAY_SPEED_MPS) * 200.0))
                self.robot1.static_lock_broken_ticks = max(self.robot1.static_lock_broken_ticks, break_ticks)
                self.robot2.static_lock_broken_ticks = max(self.robot2.static_lock_broken_ticks, break_ticks)

            # --- WORM GEAR BREAKAWAY STATIC LOCK (Vật lý thực tế từ trận V1) ---
            # Khi xe worm-gear phanh đứng yên trên nền đen nhám, mặt đối mặt:
            # - Địch đẩy lì (bánh xoay trít ở μ_k < μ_s) cực khó đẩy lùi -> địch bị ghìm kẹt và nóng motor/driver.
            # - Ngược lại: đâm nhanh từ xa (phá khóa tĩnh), hớt gầm, chọc hông hoặc đẩy lên vạch trắng trơn sẽ phá được thế khóa!
            def _is_worm_locked(robot):
                if not robot.motor_cfg.worm_gear:
                    return False
                l = abs(robot.last_v_target + robot.last_omega_target)
                r = abs(robot.last_v_target - robot.last_omega_target)
                return l < MOTOR_DEADBAND and r < MOTOR_DEADBAND

            def _apply_static_lock_mult(defender, attacker, dot_def, eff_m):
                v_def_mps = abs(defender.v) * (PHYSICS_HZ / M_TO_PX)
                can_lock = (
                    _is_worm_locked(defender)
                    and abs(dot_def) > 0.80
                    and defender.static_lock_broken_ticks == 0
                    and defender.normal_load_scale >= 0.90
                    and defender.surface_friction_scale >= 0.92
                    and v_def_mps < 0.08
                )
                if not can_lock:
                    defender.is_static_locked = False
                    return eff_m
                defender.is_static_locked = True
                attacker_weak = (
                    attacker.is_slipping_L
                    or attacker.is_slipping_R
                    or getattr(attacker, "thermal_power_scale", 1.0) < 0.85
                )
                return eff_m * (25.0 if attacker_weak else 2.2)

            eff_m1 = _apply_static_lock_mult(self.robot1, self.robot2, dot1_raw, eff_m1)
            eff_m2 = _apply_static_lock_mult(self.robot2, self.robot1, dot2_raw, eff_m2)

            # --- HIỆU ỨNG MẶT NÊM & CHUYỂN TẢI TRỌNG (WEDGE / SCOOP EFFECT) ---
            
            if speed_r1_attack + speed_r2_attack > -1.0:
                throttle1 = self.robot1.last_v_target
                throttle2 = self.robot2.last_v_target

                # Độ cao mũi hiệu dụng (mm): khoảng hở lưỡi + ảnh hưởng pitch + góc dốc lưỡi
                h1_eff = (getattr(self.robot1.motor_cfg, "wedge_clearance_mm", 2.0) +
                          max(0.0, self.robot1.pitch) * 0.6 +
                          getattr(self.robot1.motor_cfg, "wedge_angle_deg", 45.0) * 0.05)
                h2_eff = (getattr(self.robot2.motor_cfg, "wedge_clearance_mm", 2.0) +
                          max(0.0, self.robot2.pitch) * 0.6 +
                          getattr(self.robot2.motor_cfg, "wedge_angle_deg", 45.0) * 0.05)

                # Trường hợp 1: Hớt gầm chủ động (phanh/lùi chúi mũi vs địch lao tới)
                # Trường hợp 2: Cả 2 cùng ủi nhưng 1 bên có lưỡi thấp/sắc hơn rõ rệt (chênh > 2.0mm, tránh khóa chui gầm ảo khi 2 xe ngang lưỡi)
                r2_scoops_r1 = (
                    (throttle2 < 0.0 and throttle1 > 0.5 and dot2_raw > 0.8) or
                    (dot2_raw > 0.75 and (h1_eff - h2_eff) > 2.0 and (throttle2 > 0.2 or speed_r2_attack > 0.2))
                )
                r1_scoops_r2 = (
                    (throttle1 < 0.0 and throttle2 > 0.5 and dot1_raw > 0.8) or
                    (dot1_raw > 0.75 and (h2_eff - h1_eff) > 2.0 and (throttle1 > 0.2 or speed_r1_attack > 0.2))
                )

                if r2_scoops_r1 and not r1_scoops_r2:
                    eff_m1 *= 0.55
                    # Bánh dẫn động nằm ở phía sau nên khi bị hớt mũi vẫn giữ ~60% tải trọng bám sàn
                    self.robot1.normal_load_scale = 0.60
                    self.robot2.normal_load_scale = 1.20
                    self.robot2.is_lifting_opponent = True
                    # Mũi xe bị nâng tối đa xấp xỉ góc nêm đối thủ (~18°–26°), không cộng vô hạn gây lật ảo
                    w2_angle = getattr(self.robot2.motor_cfg, "wedge_angle_deg", 30.0)
                    target_pitch = min(28.0, max(16.0, w2_angle * 0.75))
                    if dot1_raw < -0.3:
                        self.robot1.pitch += (-target_pitch - self.robot1.pitch) * 0.30
                    else:
                        self.robot1.pitch += (target_pitch - self.robot1.pitch) * 0.30
                elif r1_scoops_r2 and not r2_scoops_r1:
                    eff_m2 *= 0.55
                    self.robot2.normal_load_scale = 0.60
                    self.robot1.normal_load_scale = 1.20
                    self.robot1.is_lifting_opponent = True
                    w1_angle = getattr(self.robot1.motor_cfg, "wedge_angle_deg", 30.0)
                    target_pitch = min(28.0, max(16.0, w1_angle * 0.75))
                    if dot2_raw < -0.3:
                        self.robot2.pitch += (-target_pitch - self.robot2.pitch) * 0.30
                    else:
                        self.robot2.pitch += (target_pitch - self.robot2.pitch) * 0.30
            total_eff = eff_m1 + eff_m2

            # --- DYNAMICS (ANGULAR IMPULSE) ---
            # Calculate contact point BEFORE separating the robots
            contact_p = get_contact_point(self.robot1, self.robot2)

            # Vector đòn bẩy r
            r1 = contact_p - np.array([self.robot1.x, self.robot1.y])
            r2 = contact_p - np.array([self.robot2.x, self.robot2.y])

            # Positional correction (chống trôi lùi ảo SAT overlap khi một xe đang giữ khóa ma sát tĩnh [LOCK])
            push = axis * (overlap + 0.01)
            r1_anchored = self.robot1.is_static_locked and not self.robot2.is_static_locked and (
                self.robot2.is_slipping_L or self.robot2.is_slipping_R or getattr(self.robot2, "thermal_power_scale", 1.0) < 0.85
            )
            r2_anchored = self.robot2.is_static_locked and not self.robot1.is_static_locked and (
                self.robot1.is_slipping_L or self.robot1.is_slipping_R or getattr(self.robot1, "thermal_power_scale", 1.0) < 0.85
            )
            if r2_anchored:
                sep_r1, sep_r2 = 1.0, 0.0
            elif r1_anchored:
                sep_r1, sep_r2 = 0.0, 1.0
            else:
                sep_r1 = eff_m2 / total_eff
                sep_r2 = eff_m1 / total_eff

            self.robot1.x -= push[0] * sep_r1
            self.robot1.y -= push[1] * sep_r1
            self.robot2.x += push[0] * sep_r2
            self.robot2.y += push[1] * sep_r2
            
            # Vận tốc tuyệt đối tại điểm tiếp xúc: v_contact = v_com + (omega x r)
            # Trong 2D: (omega x r) = [-omega * ry, omega * rx]
            # Lưu ý: omega đang tính bằng độ hay radian? 
            # Trong robot.py, omega tính bằng rad/frame. Góc cũng dùng radians/degrees.
            v_contact1 = gv1 + np.array([-self.robot1.omega * r1[1], self.robot1.omega * r1[0]])
            v_contact2 = gv2 + np.array([-self.robot2.omega * r2[1], self.robot2.omega * r2[0]])

            v_rel = v_contact1 - v_contact2
            v_rel_normal = np.dot(v_rel, axis)

            if v_rel_normal > 0:
                # Giảm hệ số nảy gần 0 để mô phỏng va chạm mềm (xe bám dính)
                restitution = 0.01
                
                # Tính thành phần Momen quán tính (r x n)^2 / I
                # cross_product 2D: a x b = ax*by - ay*bx
                cross1 = r1[0] * axis[1] - r1[1] * axis[0]
                cross2 = r2[0] * axis[1] - r2[1] * axis[0]
                
                inv_m1 = 1.0 / eff_m1
                inv_m2 = 1.0 / eff_m2
                inv_I1 = 1.0 / self.robot1.I
                inv_I2 = 1.0 / self.robot2.I
                
                denom = inv_m1 + inv_m2 + (cross1**2) * inv_I1 + (cross2**2) * inv_I2

                impulse_mag = (1 + restitution) * v_rel_normal / denom
                impulse_vec = impulse_mag * axis

                # --- LỰC MA SÁT TIẾP XÚC (TANGENTIAL CONTACT FRICTION) ---
                tangent = np.array([-axis[1], axis[0]])
                v_rel_tangent = np.dot(v_rel, tangent)

                cross1_t = r1[0] * tangent[1] - r1[1] * tangent[0]
                cross2_t = r2[0] * tangent[1] - r2[1] * tangent[0]
                denom_t = inv_m1 + inv_m2 + (cross1_t**2) * inv_I1 + (cross2_t**2) * inv_I2

                impulse_mag_t = v_rel_tangent / denom_t
                max_friction = CONTACT_FRICTION_COEFF * impulse_mag
                friction_impulse_mag = max(-max_friction, min(max_friction, impulse_mag_t))
                impulse_vec_t = friction_impulse_mag * tangent

                # Tổng hợp xung lực (Normal + Tangential)
                total_impulse1 = -impulse_vec - impulse_vec_t
                total_impulse2 = impulse_vec + impulse_vec_t

                if impulse_mag > 0.35: # Impact threshold (~4G+ trên robot ~1.3kg ở 240Hz)
                    self.robot1.impact_detected = True
                    self.robot2.impact_detected = True
                    self.robot1.was_impacted = True
                    self.robot2.was_impacted = True
                    # If hit sideways (dot is small), bump the roll realistically (capped so normal bumps don't fake-flip)
                    roll_bump = min(15.0, impulse_mag * 2.5)
                    if dot1_raw < 0.5: self.robot1.roll = min(35.0, self.robot1.roll + roll_bump)
                    if dot2_raw < 0.5: self.robot2.roll = min(35.0, self.robot2.roll + roll_bump)

                # Áp dụng xung lực tuyến tính
                self.robot1.apply_impulse(total_impulse1, eff_m1)
                self.robot2.apply_impulse(total_impulse2, eff_m2)

                # Áp dụng xung lực góc: delta_omega = (r x J) / I
                cross_J1 = r1[0] * total_impulse1[1] - r1[1] * total_impulse1[0]
                self.robot1.apply_angular_impulse(cross_J1)
                
                cross_J2 = r2[0] * total_impulse2[1] - r2[1] * total_impulse2[0]
                self.robot2.apply_angular_impulse(cross_J2)

                # Giảm tốc nhẹ do ma sát va chạm
                self.robot1.v_side *= 0.2
                self.robot2.v_side *= 0.2

            return True
        return False

    def _generate_start_positions(self, randPositions):
        # Đảm bảo 4 góc robot (kể cả khi xoay 45°) nằm gọn trong lõi đen 90cm (r_inner ≈ 174px)
        r_inner = (ARENA_INNER_DIAMETER_M / 2.0) * M_TO_PX
        dist = min(self.ARENA_RADIUS * 0.65, r_inner - (ROBOT_SIZE_PX * 0.78))
        
        # 12 kịch bản đặt bot chuẩn trọng tài UTC (rule_UTC.txt):
        # Trực diện, Chéo ±45°, Lưng đối lưng, Hông đối hông, và Chéo lưng ±135°
        scenarios = [
            (0.0, 180.0),     # Trực diện - Trực diện
            (0.0, 225.0),     # Trực diện - Chéo 45°
            (0.0, 135.0),     # Trực diện - Chéo -45°
            (45.0, 180.0),    # Chéo 45° - Trực diện
            (-45.0, 180.0),   # Chéo -45° - Trực diện
            (45.0, 135.0),    # Chéo 45° - Chéo -45°
            (-45.0, 225.0),   # Chéo -45° - Chéo 45°
            (180.0, 0.0),     # Lưng đối lưng (Back-to-Back — luật UTC)
            (90.0, 90.0),     # Hông đối hông cùng chiều (Side-to-Side — luật UTC)
            (90.0, -90.0),    # Hông đối hông ngược chiều (Side-to-Side — luật UTC)
            (135.0, -45.0),   # Chéo lưng 135° / -45°
            (-135.0, 45.0),   # Chéo lưng -135° / 45°
        ]
        
        r1_angle, r2_angle = scenarios[self.scenario_index]
        
        # Tăng chỉ số cho lần reset tiếp theo
        self.scenario_index = (self.scenario_index + 1) % len(scenarios)
        
        r1_x, r1_y = -dist, 0.0
        r2_x, r2_y = dist, 0.0
        
        if randPositions:
            import random
            
            # --- CẤU HÌNH RÀNG BUỘC THEO LUẬT THI ĐẤU ---
            # Bán kính vòng tròn đen trong đấu trường (không tính vạch trắng):
            # ARENA_INNER_DIAMETER_M = 0.95m => Bán kính: R_inner = (0.95 / 2) * 387 = 183.8 px
            r_inner = (ARENA_INNER_DIAMETER_M / 2.0) * M_TO_PX
            
            # Vạch khởi động cách nhau 20cm, tâm ở sàn đấu => cách tâm 10cm = 0.10 * 387 = 38.7 px
            x_line = 0.10 * M_TO_PX
            w = ROBOT_SIZE_PX
            
            def is_valid_position(x, y, theta, robot_idx):
                # Tính tọa độ 4 góc của robot dựa trên tâm (x, y) và góc quay theta
                half = w / 2.0
                rad = math.radians(theta)
                cos_t = math.cos(rad)
                sin_t = math.sin(rad)
                
                corners = []
                for dx, dy in [(-half, -half), (half, -half), (half, half), (-half, half)]:
                    rx = x + dx * cos_t - dy * sin_t
                    ry = y + dx * sin_t + dy * cos_t
                    corners.append((rx, ry))
                
                # 1. Kiểm tra 4 góc xem có nằm hoàn toàn trong sân không (R < r_inner)
                for rx, ry in corners:
                    if rx*rx + ry*ry > r_inner*r_inner:
                        return False
                
                # 2. Kiểm tra không đè vạch khởi động (Robot phải nằm hoàn toàn phía sau vạch)
                # Robot 1 (bên trái) phải nằm hoàn toàn bên trái vạch: rx <= -x_line
                # Robot 2 (bên phải) phải nằm hoàn toàn bên phải vạch: rx >= x_line
                for rx, ry in corners:
                    if robot_idx == 0:
                        if rx > -x_line:
                            return False
                    else:
                        if rx < x_line:
                            return False
                return True
                
            def get_randomized_placement(default_x, angle, robot_idx):
                # Các lựa chọn vị trí ngẫu nhiên:
                # 0: Giữ nguyên vị trí mặc định
                # 1: Lùi lên phía trước một đoạn (chiều ngang - tiến gần tâm)
                # 2: Lùi lên trên một đoạn (chiều dọc, y < 0)
                # 3: Lùi xuống dưới một đoạn (chiều dọc, y > 0)
                option = random.choice([0, 1, 2, 3])
                
                # Xác định khoảng giới hạn X cực đại để không đè vạch
                half = w / 2.0
                rad = math.radians(angle)
                x_extent = half * (abs(math.cos(rad)) + abs(math.sin(rad)))
                
                if robot_idx == 0:
                    limit_x = -x_line - x_extent
                    min_x, max_x = default_x, limit_x
                else:
                    limit_x = x_line + x_extent
                    min_x, max_x = limit_x, default_x
                
                # Để an toàn, nếu dải min_x đến max_x quá hẹp hoặc không hợp lệ:
                if min_x >= max_x:
                    return default_x, 0.0
                
                if option == 0:
                    return default_x, 0.0
                    
                elif option == 1:
                    # Lùi lên phía trước một đoạn (chiều ngang)
                    for _ in range(100):
                        test_x = random.uniform(min_x, max_x)
                        if is_valid_position(test_x, 0.0, angle, robot_idx):
                            return test_x, 0.0
                    return default_x, 0.0
                    
                elif option == 2:
                    # Lùi lên trên một đoạn (chiều dọc, y < 0)
                    for _ in range(200):
                        test_x = random.uniform(min_x, max_x)
                        # Ước lượng y_max thực tế để tránh lọt ra ngoài sân
                        max_y_shift = math.sqrt(max(0.0, (r_inner - half*1.2)**2 - test_x**2))
                        if max_y_shift > 5.0:
                            test_y = -random.uniform(5.0, min(75.0, max_y_shift))
                            if is_valid_position(test_x, test_y, angle, robot_idx):
                                return test_x, test_y
                    return default_x, 0.0
                    
                elif option == 3:
                    # Lùi xuống dưới một đoạn (chiều dọc, y > 0)
                    for _ in range(200):
                        test_x = random.uniform(min_x, max_x)
                        max_y_shift = math.sqrt(max(0.0, (r_inner - half*1.2)**2 - test_x**2))
                        if max_y_shift > 5.0:
                            test_y = random.uniform(5.0, min(75.0, max_y_shift))
                            if is_valid_position(test_x, test_y, angle, robot_idx):
                                return test_x, test_y
                    return default_x, 0.0
                
                return default_x, 0.0
                
            r1_x, r1_y = get_randomized_placement(-dist, r1_angle, 0)
            r2_x, r2_y = get_randomized_placement(dist, r2_angle, 1)
            
        return {"x": r1_x, "y": r1_y, "angle": r1_angle}, {"x": r2_x, "y": r2_y, "angle": r2_angle}

    def _get_state_vec(self, viewer, target):
        v_fwd = viewer.v
        omega = viewer.measured_omega
        global_angle_rad = math.radians(viewer.angle % 360)

        # 1. Multi-Sensor Raycasting từ đúng vị trí gắn 5 mắt VL53L1X (đo từ test_fixed.step)
        sensor_readings = []
        cos_g = math.cos(global_angle_rad)
        sin_g = math.sin(global_angle_rad)
        scale_w = viewer.width / max(1.0, float(ROBOT_SIZE_PX))
        
        fov_rad = math.radians(SENSOR_FOV)
        if SENSOR_RAYS > 1:
            step_rad = fov_rad / (SENSOR_RAYS - 1)
        else:
            step_rad = 0.0
            
        for s_idx, angle_deg in enumerate(SENSOR_ANGLES):
            fwd_off_m, left_off_m = SENSOR_MOUNT_OFFSETS_M[s_idx]
            fwd_px = fwd_off_m * M_TO_PX * scale_w
            left_px = left_off_m * M_TO_PX * scale_w
            ox = viewer.x + fwd_px * cos_g - left_px * sin_g
            oy = viewer.y + fwd_px * sin_g + left_px * cos_g
            ray_origin = np.array([ox, oy])

            base_ray_angle = global_angle_rad + math.radians(angle_deg)
            start_angle = base_ray_angle - (fov_rad / 2)
            
            min_dist = float('inf')
            
            # Quét nhiều tia trong FOV hình nón
            for k in range(SENSOR_RAYS):
                ray_angle = start_angle + k * step_rad
                ray_dir = np.array([math.cos(ray_angle), math.sin(ray_angle)])
                
                dist = raycast_robot(ray_origin, ray_dir, target)
                if dist is not None and dist < min_dist:
                    min_dist = dist
            
            if min_dist > SENSOR_MAX_DIST_PX:
                sensor_readings.append(1.0) # Không thấy
            else:
                # Xác suất chết lâm sàng 3% (Mô phỏng khắc nghiệt của phần cứng)
                if np.random.rand() < 0.03:
                    sensor_readings.append(1.0) # Trả về mù
                else:
                    # Có nhiễu nhẹ (nhiễu tăng dần theo khoảng cách)
                    noise_std = (ARENA_RADIUS * 0.01) * (min_dist / SENSOR_MAX_DIST_PX)
                    dist_noisy = min_dist + np.random.normal(0, noise_std)
                    dist_noisy = max(0, min(dist_noisy, SENSOR_MAX_DIST_PX))
                    sensor_readings.append(dist_noisy / SENSOR_MAX_DIST_PX)

        # 2. TCRT 5000 Edge Detection (4 góc xe: RL, FL, FR, RR)
        corners = viewer.get_corners()
        black_radius = (ARENA_INNER_DIAMETER_M / 2) * M_TO_PX
        
        edge_readings = []
        for c in corners:
            dist_to_center = math.hypot(c[0], c[1])
            # Chỉ cảm nhận vạch trắng khi nằm trên vòng biên trắng (black_radius < dist <= ARENA_RADIUS)
            # Nếu vượt quá ARENA_RADIUS (ra ngoài khoảng không) thì không còn phản xạ -> 0.0
            if black_radius < dist_to_center <= self.ARENA_RADIUS:
                edge_readings.append(1.0) # Trắng (Nguy hiểm)
            else:
                edge_readings.append(0.0) # Đen hoặc ngoài vòng trắng (An toàn hoặc ra ngoài)

        # 3. IMU Readings (thêm rung nền cơ khí LSM6DS3 nếu cấu hình imu_noise_g > 0)
        imu_noise_g = float(getattr(viewer.motor_cfg, "imu_noise_g", 0.0))
        ax_norm = viewer.accel_x / MAX_ACCEL_OBS
        ay_norm = viewer.accel_y / MAX_ACCEL_OBS
        if imu_noise_g > 0.0:
            ax_norm += float(np.random.normal(0.0, imu_noise_g / 10.0))
            ay_norm += float(np.random.normal(0.0, imu_noise_g / 10.0))

        imu_readings = [
            np.clip(ax_norm, -1.0, 1.0),
            np.clip(ay_norm, -1.0, 1.0),
            np.clip(viewer.pitch / MAX_PITCH, -1.0, 1.0),
            np.clip(viewer.roll / MAX_PITCH, -1.0, 1.0),
            1.0 if viewer.impact_detected else 0.0
        ]

        state_list = [
            v_fwd / MAX_SPEED,
            omega / ROTATE_SPEED,
        ]
        state_list.extend(imu_readings)    # 5 IMU sensors
        state_list.extend(sensor_readings) # Thêm mảng sensor
        state_list.extend(edge_readings)   # 4 edge sensors

        viewer.d0 = sensor_readings[2]

        return np.array(state_list, dtype=np.float32)

    def _get_all_state_vecs(self):
        return [
            self._get_state_vec(self.robot1, self.robot2),
            self._get_state_vec(self.robot2, self.robot1),
        ]

    def _calculate_env_logic(self):
        winner = 0
        r1_dist = math.hypot(self.robot1.x, self.robot1.y)
        r2_dist = math.hypot(self.robot2.x, self.robot2.y)

        out_flags = [False, False]
        out_reasons = ["", ""]
        for idx, r in enumerate(self.robots):
            # Dùng tọa độ 2 bánh thực tế (đã tính wheel_pos_offset & wheel_track_m từ CAD)
            (x_L, y_L), (x_R, y_R) = r.get_wheel_world_positions()
            dist_L = math.hypot(x_L, y_L)
            dist_R = math.hypot(x_R, y_R)
            dist_center = math.hypot(r.x, r.y)

            # Luật UTC: Thua nếu rơi sàn (2 bánh vượt biên hoặc 2/3 thân ra ngoài) HOẶC bị lật ngã
            if abs(r.pitch) >= TIP_OVER_ANGLE_DEG:
                out_flags[idx] = True
                out_reasons[idx] = f"TIP_OVER_PITCH({r.pitch:.1f}deg)"
            elif abs(r.roll) >= TIP_OVER_ANGLE_DEG:
                out_flags[idx] = True
                out_reasons[idx] = f"TIP_OVER_ROLL({r.roll:.1f}deg)"
            elif dist_L > self.ARENA_RADIUS and dist_R > self.ARENA_RADIUS:
                out_flags[idx] = True
                out_reasons[idx] = "RING_OUT_WHEELS"
            elif dist_center > self.ARENA_RADIUS + r.width / 6.0:
                out_flags[idx] = True
                out_reasons[idx] = "RING_OUT_CENTER"

        win_reason = "ONGOING"
        if out_flags[0] and out_flags[1]:
            self.done = True
            winner = 0  # Cả hai rơi/lật cùng lúc -> Hòa
            win_reason = f"DRAW_SIMULTANEOUS(R1:{out_reasons[0]}, R2:{out_reasons[1]})"
        elif out_flags[0]:
            self.done = True
            winner = 2
            win_reason = f"R1_{out_reasons[0]}"
        elif out_flags[1]:
            self.done = True
            winner = 1
            win_reason = f"R2_{out_reasons[1]}"

        # Check Robot 1 pitch
        if self.robot1.pitch > 15.0:
            self.r1_lift_front_steps += 1
        else:
            self.r1_lift_front_steps = 0
            
        if self.robot1.pitch < -15.0:
            self.r1_lift_rear_steps += 1
        else:
            self.r1_lift_rear_steps = 0
            
        # Check Robot 2 pitch
        if self.robot2.pitch > 15.0:
            self.r2_lift_front_steps += 1
        else:
            self.r2_lift_front_steps = 0
            
        if self.robot2.pitch < -15.0:
            self.r2_lift_rear_steps += 1
        else:
            self.r2_lift_rear_steps = 0

        info = {
            "winner": winner,
            "win_reason": win_reason,
            "steps": self.steps,
            "r1_dist": r1_dist,
            "r2_dist": r2_dist,
            "r1_dist_prev": self.r1_dist_prev,
            "r2_dist_prev": self.r2_dist_prev,
            "r1_stall_heat": self.robot1.stall_heat,
            "r2_stall_heat": self.robot2.stall_heat,
            "r1_driver_heat": self.robot1.driver_heat,
            "r2_driver_heat": self.robot2.driver_heat,
            "r1_static_locked": self.robot1.is_static_locked,
            "r2_static_locked": self.robot2.is_static_locked,
            "r1_slipping": self.robot1.is_slipping_L or self.robot1.is_slipping_R,
            "r2_slipping": self.robot2.is_slipping_L or self.robot2.is_slipping_R,
            "r1_action": self.last_action1,
            "r2_action": self.last_action2,
            "r1_action_prev": self.r1_action_prev,
            "r2_action_prev": self.r2_action_prev,
            "r1_lifted_front": self.r1_lift_front_steps >= 10,
            "r1_lifted_rear": self.r1_lift_rear_steps >= 10,
            "r2_lifted_front": self.r2_lift_front_steps >= 10,
            "r2_lifted_rear": self.r2_lift_rear_steps >= 10,
            "r1_lifting": self.robot1.is_lifting_opponent,
            "r2_lifting": self.robot2.is_lifting_opponent,
            "arena_friction_scale": self.arena_friction_scale,
        }

        # Cập nhật lại khoảng cách trước đó
        self.r1_dist_prev = r1_dist
        self.r2_dist_prev = r2_dist

        return self._get_all_state_vecs(), [0.0, 0.0], self.done, info

    def render(self, names=None, archs=None, agents=None):
        if not self.render_mode or self.renderer is None:
            return
        self.clock.tick(RENDER_FPS)
        self.renderer.draw_arena(self.ARENA_RADIUS)
        state_vecs = self.last_state_vecs if self.last_state_vecs is not None else self._get_all_state_vecs()
        if self.render_vectors:
            self.renderer.draw_observations_visual(self.robots, state_vecs)
        self.renderer.draw_robot(self.robot1, ROBOT_COLOR_1, 0)
        self.renderer.draw_robot(self.robot2, ROBOT_COLOR_2, 1)
        self.renderer.draw_ui(
            self.robots, observations=state_vecs, names=names, archs=archs, agents=agents
        )
        actions = [self.last_action1, self.last_action2]
        self.renderer.draw_actions(actions)
        self.renderer.draw_motor_status(self.robots)

        pygame.display.flip()
