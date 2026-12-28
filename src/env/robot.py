"""
==============================================================================
CHÚ Ý VỀ HỆ TRỤC TỌA ĐỘ VÀ ĐỘNG HỌC (KINEMATICS) TRONG MÔ PHỎNG PYGAME
- Trục X: Hướng ngang màn hình (Phải là dương, Trái là âm).
- Trục Y: Hướng dọc màn hình (Lên là âm, Xuống là dương). Gốc (0,0) ở góc top-left.
- Góc quay (Angle):
  + 0 độ: Hướng về phía trục X dương (bên phải).
  + Quay CCW (Ngược chiều kim đồng hồ, tăng độ): Rẽ Trái.
  + Quay CW (Cùng chiều kim đồng hồ, giảm độ): Rẽ Phải.

- Động học Bánh xe (Motors):
  + Biến `l_raw` trong `compute_dynamics` đang xử lý PWM của Bánh Phải.
  + Biến `r_raw` trong `compute_dynamics` đang xử lý PWM của Bánh Trái.
  + Lưu ý: Việc đảo ngược này đã được bù trừ (compensate) trực tiếp ở phía
    Agent (ví dụ: fsm_agent.py tính `pivot` ngược lại) nên không sửa code gốc
    của môi trường để tránh break các agents RL đã train trước đó.

- Toạ độ góc (Corners) dùng cho TCRT Edge Detection:
  + dx, dy (Forward, Left):
    (-half, -half) -> [0]: RR (Sau Phải)
    ( half, -half) -> [1]: FR (Trước Phải)
    ( half,  half) -> [2]: FL (Trước Trái)
    (-half,  half) -> [3]: RL (Sau Trái)

==============================================================================
CHUỖI MÔ PHỎNG ĐỘNG CƠ ĐẦY ĐỦ
==============================================================================

  action ∈ [-1, 1]
      │
      ▼ [Tank steering mix → 2 kênh PWM độc lập]
  l_pwm, r_pwm  (duty cycle 0–255, có dấu để biết chiều)
      │
      ▼ [BTS7960 DriverConfig]
  V_eff = (|duty| / pwm_res) × V_battery
  Kiểm tra UVLO / OVLO → cắt nếu ngoài dải
  V_drop = I_motor × bridge_resistance
  V_motor = V_eff − V_drop
      │
      ▼ [DC Motor — đặc tuyến Torque-Speed scale theo điện áp]
  v_ratio = V_motor / nominal_voltage
  no_load_rpm_eff  = no_load_rpm  × v_ratio
  stall_torque_eff = stall_torque × v_ratio
  T(rpm) = stall_torque_eff × (1 − rpm / no_load_rpm_eff)
      │
      ▼ [Stall Heat & Thermal Derating]
  Phát hiện stall → tích nhiệt → giảm công suất
      │
      ▼ [F = T / r_wheel → a = F / m]
  Cập nhật v, omega

==============================================================================
"""

import math
from collections import deque
import numpy as np

from src.env.config import (
    DEFAULT_MOTOR_CONFIG, DEFAULT_DRIVER_CONFIG, DEFAULT_BATTERY_CONFIG,
    MOTOR_DEADBAND, FRICTION, LATERAL_FRICTION,
    STATIC_FRICTION_COEFF, GRAVITY_MPS2, GRAVITY, ROBOT_SIZE_PX,
    PHYSICS_HZ, M_TO_PX, WHEEL_TRACK_M, WHEEL_POS_OFFSET,
)


class SumoRobot:
    def __init__(self, x, y, angle, mass=1.0,
                 motor_cfg=None, driver_cfg=None, battery=None):
        """
        Args:
            motor_cfg:  MotorConfig — thông số động cơ DC
            driver_cfg: DriverConfig — thông số motor driver (BTS7960)
            battery:    BatteryConfig — nguồn điện (shared giữa 2 motor của 1 xe)
                        Nếu None thì mỗi robot tự tạo battery riêng.
                        Để 2 robot share 1 battery, truyền cùng object vào.
        """
        self.x = x
        self.y = y
        self.angle = angle

        self.v = 0.0
        self.v_side = 0.0
        self.omega = 0.0
        self.measured_omega = 0.0
        self.last_v_target = 0.0
        self.last_omega_target = 0.0
        self.last_v = 0.0
        self.last_v_side = 0.0

        # Fake IMU data
        self.accel_x = 0.0
        self.accel_y = 0.0
        self.pitch = 0.0
        self.roll = 0.0
        self.impact_detected = False
        self.was_impacted = False
        self.is_lifting_opponent = False

        # Tải trọng pháp tuyến động (bị hớt gầm -> < 1.0, đè được địch -> > 1.0) & ma sát mặt sàn cục bộ
        self.normal_load_scale = 1.0
        self.surface_friction_scale = 1.0

        self.mass = mass
        self.width = ROBOT_SIZE_PX

        # ---- Configs ----
        self.motor_cfg  = motor_cfg  if motor_cfg  is not None else DEFAULT_MOTOR_CONFIG
        self.driver_cfg = driver_cfg if driver_cfg is not None else DEFAULT_DRIVER_CONFIG
        self.battery    = battery    if battery    is not None else DEFAULT_BATTERY_CONFIG

        # Derived motor constants (tại nominal voltage)
        self._r_motor  = self.motor_cfg.get_r_motor()
        self._ke       = self.motor_cfg.get_ke()
        self.lr_gain_L = 1.0
        self.lr_gain_R = 1.0
        self._update_motor_physics()

        # Stall & Driver Thermal state
        self.stall_heat  = 0.0
        self.stall_heat_L = 0.0
        self.stall_heat_R = 0.0
        self.driver_heat = 0.0
        self.thermal_power_scale = 1.0
        self.is_stalling = False

        # Trạng thái tiếp xúc & phá khóa ma sát tĩnh worm-gear
        self.is_in_contact = False
        self.static_lock_broken_ticks = 0
        self.is_static_locked = False
        
        # --- Trễ vi điều khiển (Control Latency) ---
        self.latency_ticks = 1  # Trễ tick mô phỏng
        self.action_queue = deque([(0.0, 0.0) for _ in range(self.latency_ticks)])
        
        # --- Động học trượt (Slip Dynamics) ---
        self.is_slipping_L = False
        self.is_slipping_R = False

        # Telemetry — cập nhật mỗi tick để renderer/debug đọc
        self.motor_current_a  = 0.0   # Dòng điện ước tính đang kéo (A)
        self.motor_voltage_v  = 0.0   # Điện áp thực tế trên motor (V)
        self.duty_cycle       = 0.0   # Duty cycle hiện tại (0.0–1.0)
        self.driver_cutoff    = False  # True nếu driver đang cắt (UVLO/OVLO)
        
        # Telemetry RPM và cảm biến trước d0
        self.rpm_L = 0.0
        self.rpm_R = 0.0
        self.d0 = 1.0

        # Current state
        self.i_L = 0.0
        self.i_R = 0.0

        # Moment of Inertia for a solid square: I = 1/12 * m * (w^2 + h^2)
        self.I = (1.0 / 12.0) * self.mass * (self.width**2 + self.width**2)

        self.friction         = FRICTION * getattr(self, 'rolling_resist_multiplier', 1.0)
        self.lateral_friction = LATERAL_FRICTION

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _update_motor_physics(self):
        """Cache wheel geometry từ motor_cfg (không phụ thuộc voltage)."""
        self.wheel_radius = self.motor_cfg.wheel_diameter_m / 2
        mot = self.motor_cfg
        self.wheel_track_m = getattr(mot, "wheel_track_m", WHEEL_TRACK_M)
        self.wheel_pos_offset = getattr(mot, "wheel_pos_offset", WHEEL_POS_OFFSET)
        delta_i = max(1e-3, mot.stall_current_a - mot.no_load_current_a)
        self._kt = mot.stall_torque_nm / delta_i

        # Sai lệch tự nhiên giữa 2 motor trái/phải (cố định trong suốt 1 trận)
        mismatch = float(getattr(mot, "motor_lr_mismatch", 0.0))
        if mismatch > 0.0:
            delta_m = float(np.random.uniform(-mismatch, mismatch))
            self.lr_gain_L = 1.0 + delta_m
            self.lr_gain_R = 1.0 - delta_m
        else:
            self.lr_gain_L = 1.0
            self.lr_gain_R = 1.0
        
        # ============================================================
        # TÍNH TOÁN HIỆU ỨNG TỪ BỀ RỘNG VÀ ĐỘ CỨNG SHORE A
        # ============================================================
        ref_width_m = 0.020 
        ref_shore_A = 30.0  # Chọn 30A (Mềm, co giãn tốt) làm chuẩn 1.0
        
        # 1. Hiệu ứng bề rộng lốp (Diminishing returns - Mũ 0.3)
        width_mult = (mot.wheel_width_m / ref_width_m) ** 0.3
        
        # 2. Giới hạn độ cứng Shore A theo bảng thực tế (10A -> 90A)
        # Ép kiểu để tránh agent khai báo lốp 0A (lỏng) hoặc 200A (sai thực tế)
        safe_shore = max(10.0, min(90.0, mot.shore_A))
        
        # 3. Lực bám (Grip): Tỷ lệ nghịch với độ cứng.
        # Dùng hàm mũ 0.6 để tạo chênh lệch rõ ràng giữa lốp 10A và 90A.
        shore_grip_mult = (ref_shore_A / safe_shore) ** 0.6
        
        # Tổng hợp hệ số bám (Nhân vào giới hạn Traction Circle)
        self.grip_multiplier = width_mult * shore_grip_mult
        
        # 4. Lực cản lăn (Rolling Resistance): Hysteresis loss của cao su.
        # Lốp càng mềm, độ lún càng cao -> Hao hụt động năng càng lớn (Mũ 0.9).
        self.rolling_resist_multiplier = (ref_shore_A / safe_shore) ** 0.9

    def _update_motor_current(self, i_old: float, duty_sign: float, duty_norm: float,
                              v_supply: float, rpm: float, heat: float = 0.0) -> tuple[float, float, bool]:
        """
        Tính dòng điện motor I bằng việc giải PT vi phân mạch RL:
        V_eff = I*R(T) + L*(di/dt) + E
        """
        drv = self.driver_cfg
        mot = self.motor_cfg

        # 1. Undervoltage / Overvoltage Lockout
        if v_supply < drv.undervoltage_lockout_v or v_supply > drv.overvoltage_lockout_v:
            return 0.0, 0.0, True

        # Điện áp đặt vào hai đầu cầu H
        v_eff = duty_norm * duty_sign * v_supply

        # Sức điện động phản điện (Back-EMF)
        omega_rad_s = rpm * (2 * math.pi / 60.0)
        v_back_emf  = self._ke * omega_rad_s

        # Điện trở dây đồng tăng theo nhiệt độ cuộn dây R(T) = R0 * (1 + gain * heat)
        temp_gain = getattr(mot, "winding_temp_resistance_gain", 0.35)
        r_motor_eff = self._r_motor * (1.0 + temp_gain * max(0.0, min(1.0, heat)))
        r_total  = r_motor_eff + drv.bridge_resistance_ohm
        
        # Dòng điện mục tiêu ở trạng thái xác lập (Steady-state)
        i_steady = (v_eff - v_back_emf) / r_total
        
        # Giới hạn dòng đỉnh của driver
        i_steady = max(-drv.peak_current_a, min(drv.peak_current_a, i_steady))

        # Giải chính xác PT vi phân I(t) = I_steady + (I_old - I_steady) * e^(-R*dt/L)
        dt = 1.0 / PHYSICS_HZ
        L = getattr(mot, 'inductance_h', 0.002)

        if L > 1e-6:
            decay = math.exp(-r_total * dt / L)
            i_new = i_steady + (i_old - i_steady) * decay
        else:
            i_new = i_steady

        # Clamp an toàn lần cuối
        i_new = max(-drv.peak_current_a, min(drv.peak_current_a, i_new))

        return i_new, abs(v_eff), False

    def _get_motor_torque_at_voltage(self, current_rpm: float, v_motor: float) -> float:
        """
        Tính torque theo đặc tuyến Torque-Speed tuyến tính, đã scale theo điện áp.

        T(rpm, V) = T_stall_rated × (V/V_rated) × (1 − rpm / (RPM_no_load_rated × V/V_rated))
        """
        mot = self.motor_cfg
        v_ratio = v_motor / mot.nominal_voltage if mot.nominal_voltage > 0 else 0.0
        v_ratio = max(0.0, v_ratio)

        no_load_rpm_eff  = mot.no_load_rpm  * v_ratio
        stall_torque_eff = mot.stall_torque_nm * v_ratio

        if no_load_rpm_eff <= 0:
            return stall_torque_eff  # pure stall

        ratio  = current_rpm / no_load_rpm_eff
        torque = stall_torque_eff * max(0.0, 1.0 - ratio)
        return torque

    def _get_max_speed_at_voltage(self, v_motor: float) -> float:
        """Max speed (px/tick) tại v_motor áp vào."""
        mot = self.motor_cfg
        v_ratio       = max(0.0, v_motor / mot.nominal_voltage) if mot.nominal_voltage > 0 else 0.0
        no_load_rpm_eff = mot.no_load_rpm * v_ratio
        wheel_v_max   = 2 * math.pi * self.wheel_radius * no_load_rpm_eff / 60.0
        return (wheel_v_max * M_TO_PX) / PHYSICS_HZ

    def _get_rotate_speed_at_voltage(self, v_motor: float) -> float:
        """Max angular speed (rad/tick) tại v_motor."""
        max_speed_px = self._get_max_speed_at_voltage(v_motor)
        # omega_max = v_wheel_max / (half_width)  → rad/s → rad/tick
        half_w = self.width / (2.0 * M_TO_PX)  # m
        v_wheel_ms = max_speed_px * PHYSICS_HZ / M_TO_PX
        omega_max_rads = v_wheel_ms / half_w if half_w > 0 else 0.0
        return omega_max_rads / PHYSICS_HZ

    def _get_thermal_derating_for(self, heat: float) -> float:
        """
        Hệ số công suất còn lại do nhiệt cho một mức nhiệt cụ thể (1.0 = full).
        - Worm-gear: Tụt xuống còn 20% do ma sát trượt tăng vọt khi chất bôi trơn mất hiệu quả.
        - Planetary/Spur gear (Không phải worm-gear): Chỉ tụt xuống còn 60% do cấu trúc tiếp xúc lăn ít bị ảnh hưởng cơ học hơn.
        """
        start = self.motor_cfg.thermal_derating_start
        if heat < start:
            return 1.0
        
        # Đặt mức công suất tối thiểu dựa trên loại hộp số
        if self.motor_cfg.worm_gear:
            min_power = 0.25  # Hộp số trục vít nóng -> suy giảm công suất rõ rệt còn 25%
        else:
            min_power = 0.65  # Hộp số hành tinh / bánh răng thẳng chịu nhiệt tốt hơn

        return 1.0 - (1.0 - min_power) * (heat - start) / (1.0 - start)

    def _get_driver_thermal_derating(self) -> float:
        """Hệ số giảm công suất do Driver IC quá nhiệt (BTS7960 25A hiếm khi tụt; L298N/TB6612 tụt mạnh)."""
        drv = self.driver_cfg
        start = getattr(drv, "driver_derating_start", 0.65)
        if self.driver_heat < start:
            return 1.0
        min_p = getattr(drv, "driver_derating_min", 0.30)
        return 1.0 - (1.0 - min_p) * (self.driver_heat - start) / max(1e-6, 1.0 - start)

    def _get_thermal_derating(self) -> float:
        """Hệ số công suất còn lại do nhiệt của xe (kết hợp cả motor & driver)."""
        return self._get_thermal_derating_for(self.stall_heat) * self._get_driver_thermal_derating()

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def update_imu(self):
        """
        Cập nhật cảm biến IMU sau khi cả động lực học và va chạm của tick hiện tại đã hoàn tất.
        Có tính chuyển tải trọng động (weight transfer / wheelie) theo chiều cao trọng tâm thực tế.
        """
        self.accel_x = self.v - self.last_v
        self.accel_y = self.v_side - self.last_v_side

        # Chuyển tải trọng theo chiều cao trọng tâm (tăng tốc -> bổng mũi nhẹ, phanh -> chúi mũi)
        a_g = self.accel_x / GRAVITY if GRAVITY > 1e-9 else 0.0
        com_h = getattr(self.motor_cfg, "com_height_m", 0.052)
        pitch_impulse = a_g * (com_h / 0.052) * 0.45
        self.pitch = max(-90.0, min(90.0, (self.pitch + pitch_impulse) * 0.88))
        self.roll  = max(-90.0, min(90.0, self.roll * 0.88))

        # Hồi dần tải trọng pháp tuyến động về 1.0 sau pha hớt gầm
        self.normal_load_scale = 1.0 + (self.normal_load_scale - 1.0) * 0.85

    def get_wheel_world_positions(self):
        """Trả về tọa độ thế giới (x_L, y_L), (x_R, y_R) của 2 bánh theo đúng wheel_track_m & wheel_pos_offset."""
        rad = math.radians(self.angle)
        fwd_x, fwd_y = math.cos(rad), math.sin(rad)
        side_x, side_y = -math.sin(rad), math.cos(rad)  # +side là bên Trái robot

        axle_shift_px = self.width * self.wheel_pos_offset
        half_track_px = (self.wheel_track_m / 2.0) * M_TO_PX

        axle_x = self.x + fwd_x * axle_shift_px
        axle_y = self.y + fwd_y * axle_shift_px

        left_pos  = (axle_x + side_x * half_track_px, axle_y + side_y * half_track_px)
        right_pos = (axle_x - side_x * half_track_px, axle_y - side_y * half_track_px)
        return left_pos, right_pos

    def compute_dynamics(self, v_target_raw, omega_target_raw,
                         v_supply: float = None):
        """
        Tính động học robot theo chuỗi:
            Action → Duty Cycle → V_eff → V_motor → Torque → Accel → Velocity

        Args:
            v_target_raw:     Throttle tịnh tiến ∈ [-1, 1]
            omega_target_raw: Throttle xoay     ∈ [-1, 1]
            v_supply:         Điện áp nguồn (V). None = lấy từ battery config.
        """
        # Lưu lại vận tốc bắt đầu của frame hiện tại (dùng cho update_imu cuối tick)
        self.last_v      = self.v
        self.last_v_side = self.v_side

        self.last_v_target = v_target_raw
        self.last_omega_target = omega_target_raw

        # ============================================================
        # 0. ĐIỆN ÁP NGUỒN (từ battery, có voltage sag)
        # ============================================================
        if v_supply is None:
            # Ước tính tổng dòng (dùng motor_current từ tick trước để tránh circular)
            v_supply = self.battery.compute_voltage_under_load(self.motor_current_a)

        # ============================================================
        # 1. TANK STEERING MIX → 2 kênh duty cycle độc lập
        # ============================================================
        # Lấy action từ latency_ticks trước ra thực thi, rồi đưa action mới vào cuối hàng đợi
        if self.latency_ticks > 0 and len(self.action_queue) > 0:
            delayed_v, delayed_omega = self.action_queue.popleft()
            self.action_queue.append((v_target_raw, omega_target_raw))
        else:
            delayed_v, delayed_omega = v_target_raw, omega_target_raw

        # Áp dụng tank steering từ lệnh đã bị delay
        l_raw = delayed_v + delayed_omega
        r_raw = delayed_v - delayed_omega

        # Clamp về [-1, 1]
        l_raw = max(-1.0, min(1.0, l_raw))
        r_raw = max(-1.0, min(1.0, r_raw))

        # Deadband theo starting_voltage_v thực tế và điện áp nguồn hiện tại
        deadband = (self.motor_cfg.starting_voltage_v / v_supply) if v_supply > 1e-3 else 1.0
        if abs(l_raw) < deadband: l_raw = 0.0
        if abs(r_raw) < deadband: r_raw = 0.0

        # Cập nhật RPM từ lệnh điều khiển của code (Setpoints)
        # l_raw điều khiển bánh Phải, r_raw điều khiển bánh Trái
        self.rpm_L = r_raw * self.motor_cfg.no_load_rpm
        self.rpm_R = l_raw * self.motor_cfg.no_load_rpm

        # Duty cycle (0–255)
        drv = self.driver_cfg
        l_duty = abs(l_raw) * drv.pwm_resolution  # 0–255
        r_duty = abs(r_raw) * drv.pwm_resolution

        # Duty cycle chuẩn hóa 0.0–1.0 cho tính toán điện áp
        l_duty_norm = l_duty / drv.pwm_resolution
        r_duty_norm = r_duty / drv.pwm_resolution

        # Tổng hợp lại v/omega target (normalized, sau deadband)
        l_sign = 1.0 if l_raw >= 0 else -1.0
        r_sign = 1.0 if r_raw >= 0 else -1.0
        v_eff_norm    = (l_duty_norm * l_sign + r_duty_norm * r_sign) / 2.0
        omega_eff_norm = (l_duty_norm * l_sign - r_duty_norm * r_sign) / 2.0

        throttle_abs = abs(v_eff_norm)

        # Duty cycle trung bình cho telemetry
        avg_duty_norm  = (l_duty_norm + r_duty_norm) / 2.0
        self.duty_cycle = avg_duty_norm

        # Đếm ngược thời gian bị phá khóa ma sát tĩnh sau cú đâm mạnh từ xa
        if self.static_lock_broken_ticks > 0:
            self.static_lock_broken_ticks -= 1

        # ============================================================
        # 2. ĐỘNG HỌC TỪNG BÁNH (TANK-DRIVE PHYSICS theo đúng wheel_track_m thật)
        # ============================================================
        half_track_px = (self.wheel_track_m / 2.0) * M_TO_PX
        # Vận tốc thực tế từng bánh (px/tick) tại đầu frame
        v_L_px = self.v + self.omega * half_track_px
        v_R_px = self.v - self.omega * half_track_px

        def get_wheel_force(duty_norm, duty_sign, v_wheel_px, i_old, heat, derating, lr_gain):
            v_ms = v_wheel_px * (PHYSICS_HZ / M_TO_PX)
            rpm = (v_ms / (2 * math.pi * self.wheel_radius)) * 60.0

            # Giải mạch RL lấy dòng i_new (có dấu) với điện trở đồng tăng theo nhiệt độ
            i_new, v_eff_abs, cutoff = self._update_motor_current(i_old, duty_sign, duty_norm, v_supply, rpm, heat=heat)

            # Phanh thụ động khi không cấp điện hoặc driver cắt (worm-gear tự khóa / gear backdrive friction)
            if duty_norm < 1e-3 or cutoff:
                i_new = 0.0
                if self.motor_cfg.worm_gear:
                    brake_factor = 1.0
                else:
                    brake_factor = max(0.0, min(1.0, self.motor_cfg.gear_backdrive_friction))

                if brake_factor > 0.0 and abs(v_wheel_px) > 1e-9:
                    # Nếu đang bị cú đâm nhanh phá khóa tĩnh -> trượt trên ma sát động (0.80x cao su mềm 33A);
                    # nếu giữ nguyên thế phanh -> giữ toàn bộ ma sát tĩnh μ_s
                    mu_brake = (STATIC_FRICTION_COEFF * 0.80) if self.static_lock_broken_ticks > 0 else STATIC_FRICTION_COEFF
                    f_max = (mu_brake * self.grip_multiplier * self.surface_friction_scale *
                             self.normal_load_scale * (self.mass / 2.0) * GRAVITY_MPS2 * brake_factor)
                    f_stop = abs(v_ms) * (self.mass / 2.0) * PHYSICS_HZ
                    f_brake = min(f_max, f_stop)
                    return -math.copysign(f_brake, v_wheel_px), i_new, v_eff_abs, cutoff
                return 0.0, i_new, v_eff_abs, cutoff

            # Tính Torque từ dòng điện: T = Kt * (I - I_0) * derating * lr_gain
            i_abs = abs(i_new)
            if i_abs > self.motor_cfg.no_load_current_a:
                torque_mag = self._kt * (i_abs - self.motor_cfg.no_load_current_a) * lr_gain
            else:
                torque_mag = 0.0

            # Khử định mức nhiệt (Motor + Driver)
            torque_mag *= derating

            torque_nm = math.copysign(torque_mag, i_new)

            # Lực kéo từ bánh (N)
            force_n = torque_nm / self.wheel_radius

            return force_n, i_new, v_eff_abs, cutoff

        # Lấy hệ số giảm công suất từ nhiệt tích lũy ở tick trước (Motor x Driver)
        drv_derating = self._get_driver_thermal_derating()
        derating_L = self._get_thermal_derating_for(self.stall_heat_L) * drv_derating
        derating_R = self._get_thermal_derating_for(self.stall_heat_R) * drv_derating
        self.thermal_power_scale = min(derating_L, derating_R)

        # Tính lực từng bánh và cập nhật state dòng điện giả định chưa trượt
        F_L, self.i_L, v_mot_L, cut_L = get_wheel_force(l_duty_norm, l_sign, v_L_px, self.i_L, self.stall_heat_L, derating_L, self.lr_gain_L)
        F_R, self.i_R, v_mot_R, cut_R = get_wheel_force(r_duty_norm, r_sign, v_R_px, self.i_R, self.stall_heat_R, derating_R, self.lr_gain_R)

        # ============================================================
        # 4. KINEMATICS & TRACTION CIRCLE (Xử lý trượt bánh trước để cập nhật dòng điện thực tế)
        # ============================================================
        cfg = self.motor_cfg
        drv = self.driver_cfg
        
        # Lực pháp tuyến trên mỗi bánh (tính cả chuyển tải trọng khi bị hớt gầm / đè địch)
        f_normal = (self.mass / 2.0) * GRAVITY_MPS2 * max(0.15, self.normal_load_scale)
        
        # Tính toán lại hệ số ma sát thực tế (bề rộng + Shore A + mặt sàn/vạch trắng/bụi)
        mu_static_eff = STATIC_FRICTION_COEFF * self.grip_multiplier * self.surface_friction_scale
        # Cao su mềm 33A trên gỗ sơn nhám giữ ~80% độ bám khi trượt (không tụt đột ngột 35% như nhựa cứng trên băng)
        mu_kinetic_eff = (STATIC_FRICTION_COEFF * 0.80) * self.grip_multiplier * self.surface_friction_scale

        # Lực bám cực đại theo bề rộng lốp
        max_f_static = mu_static_eff * f_normal
        max_f_kinetic = mu_kinetic_eff * f_normal 

        # Kiểm tra chấn động va chạm (shock-induced traction loss)
        is_shocked = getattr(self, "was_impacted", False)
        if is_shocked:
            self.was_impacted = False

        v_L_ms = v_L_px * (PHYSICS_HZ / M_TO_PX)
        v_R_ms = v_R_px * (PHYSICS_HZ / M_TO_PX)

        # Xử lý trượt bánh trái (khi kẹt mặt đối mặt với đối thủ, bánh giật stick-slip nên dòng vẫn cao ~85% stall)
        slip_limit = max_f_kinetic if (is_shocked or self.static_lock_broken_ticks > 0) else max_f_static
        if abs(F_L) > slip_limit:
            F_L = math.copysign(max_f_kinetic, F_L)
            self.is_slipping_L = True
            
            # Khi kẹt mặt đối mặt (in_contact & tốc độ bánh ~0), motor vẫn kéo dòng tải nặng ~85% stall
            if not cut_L and l_duty_norm > 1e-3:
                t_kinetic = max_f_kinetic * self.wheel_radius
                i_slip = (t_kinetic / self._kt) + cfg.no_load_current_a
                i_pinned_ratio = 0.85 if (self.is_in_contact and abs(v_L_ms) < 0.15) else 0.35
                i_load = max(i_slip, i_pinned_ratio * abs(self.i_L))
                temp_gain = getattr(cfg, "winding_temp_resistance_gain", 0.35)
                r_l = self._r_motor * (1.0 + temp_gain * self.stall_heat_L) + drv.bridge_resistance_ohm
                i_max = v_mot_L / r_l
                self.i_L = math.copysign(min(i_max, i_load), l_sign)
        else:
            self.is_slipping_L = False

        # Xử lý trượt bánh phải
        if abs(F_R) > slip_limit:
            F_R = math.copysign(max_f_kinetic, F_R)
            self.is_slipping_R = True
            
            # Khi kẹt mặt đối mặt (in_contact & tốc độ bánh ~0), motor vẫn kéo dòng tải nặng ~85% stall
            if not cut_R and r_duty_norm > 1e-3:
                t_kinetic = max_f_kinetic * self.wheel_radius
                i_slip = (t_kinetic / self._kt) + cfg.no_load_current_a
                i_pinned_ratio = 0.85 if (self.is_in_contact and abs(v_R_ms) < 0.15) else 0.35
                i_load = max(i_slip, i_pinned_ratio * abs(self.i_R))
                temp_gain = getattr(cfg, "winding_temp_resistance_gain", 0.35)
                r_r = self._r_motor * (1.0 + temp_gain * self.stall_heat_R) + drv.bridge_resistance_ohm
                i_max = v_mot_R / r_r
                self.i_R = math.copysign(min(i_max, i_load), r_sign)
        else:
            self.is_slipping_R = False

        # Nếu motor hoặc driver đang quá nhiệt (derating < 1.0), suy giảm trực tiếp lực đẩy hữu ích
        # (mô phỏng mất lực do cuộn dây/chổi than nóng, sụt hiệu suất trục vít và thermal foldback —
        # tránh lỗi motor 5840-31zy dư torque 9x bị clamp về cùng max_f_kinetic dù đã nóng 100%)
        if not cut_L and l_duty_norm >= 1e-3 and derating_L < 1.0:
            F_L *= derating_L
        if not cut_R and r_duty_norm >= 1e-3 and derating_R < 1.0:
            F_R *= derating_R

        # Cập nhật telemetry dòng điện thực tế
        self.motor_current_a = abs(self.i_L) + abs(self.i_R)
        self.motor_voltage_v = (v_mot_L + v_mot_R) / 2.0
        self.driver_cutoff = cut_L or cut_R

        # ============================================================
        # 3. MOTOR I²R & DRIVER THERMAL UPDATE (Quá tải thật khi đẩy lì mặt đối mặt)
        # ============================================================
        rpm_L = (v_L_ms / (2 * math.pi * self.wheel_radius)) * 60.0
        rpm_R = (v_R_ms / (2 * math.pi * self.wheel_radius)) * 60.0

        v_ratio_L = max(0.0, v_mot_L / cfg.nominal_voltage) if cfg.nominal_voltage > 0 else 0.0
        no_load_rpm_eff_L = cfg.no_load_rpm * v_ratio_L
        threshold_rpm_L = cfg.stall_speed_fraction * no_load_rpm_eff_L

        v_ratio_R = max(0.0, v_mot_R / cfg.nominal_voltage) if cfg.nominal_voltage > 0 else 0.0
        no_load_rpm_eff_R = cfg.no_load_rpm * v_ratio_R
        threshold_rpm_R = cfg.stall_speed_fraction * no_load_rpm_eff_R

        i_overload_thresh = 1.25 * cfg.rated_current_a
        i_stall_ref = max(0.5, cfg.stall_current_a)

        is_stalling_L = (
            abs(self.i_L) > i_overload_thresh
            or (l_duty_norm > cfg.stall_throttle_threshold and no_load_rpm_eff_L > 1e-6
                and abs(rpm_L) < threshold_rpm_L and (self.is_in_contact or not self.is_slipping_L))
        )
        if is_stalling_L:
            ratio_L = abs(self.i_L) / i_stall_ref
            self.stall_heat_L = min(1.0, self.stall_heat_L + cfg.stall_heat_rate * max(0.25, ratio_L * ratio_L))
        else:
            self.stall_heat_L = max(0.0, self.stall_heat_L - cfg.cool_rate)

        is_stalling_R = (
            abs(self.i_R) > i_overload_thresh
            or (r_duty_norm > cfg.stall_throttle_threshold and no_load_rpm_eff_R > 1e-6
                and abs(rpm_R) < threshold_rpm_R and (self.is_in_contact or not self.is_slipping_R))
        )
        if is_stalling_R:
            ratio_R = abs(self.i_R) / i_stall_ref
            self.stall_heat_R = min(1.0, self.stall_heat_R + cfg.stall_heat_rate * max(0.25, ratio_R * ratio_R))
        else:
            self.stall_heat_R = max(0.0, self.stall_heat_R - cfg.cool_rate)

        # Cập nhật nhiệt Driver (BTS7960 continuous=25A rất mát; driver yếu 2-4A sẽ nóng và foldback nhanh)
        i_cont = getattr(drv, "continuous_current_a", 25.0)
        if self.motor_current_a > i_cont:
            drv_excess = (self.motor_current_a - i_cont) / max(1.0, i_cont)
            self.driver_heat = min(
                1.0,
                self.driver_heat + getattr(drv, "driver_heat_rate", 0.0014) * (0.5 + drv_excess * drv_excess),
            )
        else:
            self.driver_heat = max(0.0, self.driver_heat - getattr(drv, "driver_cool_rate", 0.0005))

        self.stall_heat = max(self.stall_heat_L, self.stall_heat_R)
        self.is_stalling = is_stalling_L or is_stalling_R

        # Tính tổng lực và Momen xoắn (cánh tay đòn dùng đúng khoảng cách tâm 2 bánh wheel_track_m)
        F_total = F_L + F_R
        Torque_total = (F_L - F_R) * (self.wheel_track_m / 2.0)

        # Momen quán tính chuẩn (kg * m^2)
        I_m2 = self.I / (M_TO_PX**2)

        # Gia tốc (m/s^2 và rad/s^2)
        accel_mps2 = F_total / self.mass
        alpha_rads2 = Torque_total / I_m2

        # Đổi sang px/tick và rad/tick
        accel_px = accel_mps2 * (M_TO_PX / PHYSICS_HZ**2)
        alpha_rad_tick = alpha_rads2 / (PHYSICS_HZ**2)

        # Cập nhật vận tốc
        self.v += accel_px
        self.omega += alpha_rad_tick

        # Momen cản xoay thực tế (Tire Contact-Patch Scrubbing + ma sát trượt mũi lưỡi ủi trước):
        # Giúp xe xoay vẫn nhanh (~500-550°/s) nhưng hãm dứt khoát, không bị trôi lố "như trượt băng" khi khóa mục tiêu
        if abs(self.omega) > 1e-9:
            omega_rads = self.omega * PHYSICS_HZ
            f_normal_total = self.mass * GRAVITY_MPS2 * max(0.15, self.normal_load_scale)
            width_scrub = min(1.6, self.motor_cfg.wheel_width_m / 0.020)
            t_coulomb = (
                0.24 * f_normal_total * (self.wheel_track_m / 2.0)
                * self.surface_friction_scale * width_scrub
            )
            t_viscous = 0.075 * abs(omega_rads) * self.surface_friction_scale * max(0.2, self.normal_load_scale)
            domega_scrub = ((t_coulomb + t_viscous) / I_m2) / (PHYSICS_HZ**2)
            if abs(self.omega) <= domega_scrub:
                self.omega = 0.0
            else:
                self.omega -= math.copysign(domega_scrub, self.omega)

        # Rolling resistance nhẹ (chạy thẳng)
        self.v     *= 1.0 - self.friction
        self.omega *= 1.0 - self.friction

        # Lateral friction (Trượt ngang) - Lốp rộng hơn thì phanh ngang gắt hơn
        effective_lateral_friction = min(1.0, self.lateral_friction * self.grip_multiplier)
        self.v_side *= 1.0 - effective_lateral_friction

    def compute_kinematics(self, dt=1.0):
        self.angle += math.degrees(self.omega * dt)

        rad = math.radians(self.angle)

        forward_vec = np.array([math.cos(rad), math.sin(rad)])
        side_vec    = np.array([-math.sin(rad), math.cos(rad)])

        self.x += (self.v * forward_vec[0] + self.v_side * side_vec[0]) * dt
        self.y += (self.v * forward_vec[1] + self.v_side * side_vec[1]) * dt

    def apply_impulse(self, impulse_vec, effective_mass=None):
        """Convert collision impulse into local velocity changes."""
        m = effective_mass if effective_mass is not None else self.mass
        dv_x = impulse_vec[0] / m
        dv_y = impulse_vec[1] / m

        rad = math.radians(self.angle)
        forward_vec = np.array([math.cos(rad), math.sin(rad)])
        side_vec    = np.array([-math.sin(rad), math.cos(rad)])

        self.v      += np.dot(np.array([dv_x, dv_y]), forward_vec)
        self.v_side += np.dot(np.array([dv_x, dv_y]), side_vec)

    def apply_angular_impulse(self, angular_impulse):
        """Apply an angular impulse (torque * dt) to change angular velocity."""
        self.omega += angular_impulse / self.I

    def get_corners(self):
        """Return square vertices for SAT collision detection."""
        corners = []
        half = self.width / 2
        rad  = math.radians(self.angle)
        for dx, dy in [(-half, -half), (half, -half), (half, half), (-half, half)]:
            rx = self.x + dx * math.cos(rad) - dy * math.sin(rad)
            ry = self.y + dx * math.sin(rad) + dy * math.cos(rad)
            corners.append(np.array([rx, ry]))
        return corners
