import math
from dataclasses import dataclass

# Display
WIDTH, HEIGHT = 1100, 700
PHYSICS_HZ = 240
RENDER_FPS = 120
AI_HZ = 120
STEPS_PER_AI = PHYSICS_HZ // AI_HZ
M_TO_PX = 387

# Arena (Chuẩn luật UTC: Đường kính 100cm, viền trắng 5cm -> lõi đen 90cm)
ARENA_INNER_DIAMETER_M = 0.90
ARENA_EDGE_WIDTH_M = 0.05
ARENA_DIAMETER_M = ARENA_INNER_DIAMETER_M + (2 * ARENA_EDGE_WIDTH_M)  # 1.00m
ARENA_RADIUS = int((ARENA_DIAMETER_M / 2) * M_TO_PX)
SHIKIRI_HALF_DIST_M = 0.10  # Hai vạch khởi động cách nhau 20cm (mỗi bên cách tâm 10cm)
SHIKIRI_LENGTH_M = 0.20     # Chiều dài vạch khởi động tiêu chuẩn
BACKGROUND_COLOR = (120, 120, 120)
ARENA_COLOR = (20, 20, 20)
ARENA_LINE_COLOR = (255, 255, 255)
SHIKIRI_LINE_COLOR = (95, 75, 55)  # Nâu tối (không kích hoạt cảm biến vạch trắng)

# Robot (Thông số đo thật từ test_fixed.step của Non-magnetic-Sumobot-V2)
ROBOT_SIDE = 0.149           # 149.0 x 149.0 mm (luật UTC <= 150x150mm)
ROBOT_SIZE_PX = int(ROBOT_SIDE * M_TO_PX)
WHEEL_TRACK_M = 0.1186       # Khoảng cách tâm 2 bánh thật = 118.6 mm
COM_HEIGHT_M = 0.052         # Trọng tâm cao 51.95 mm so với mặt sàn (do 2 motor 5840 dựng đứng)
COM_FWD_FROM_AXLE_M = 0.0097 # Trọng tâm (Y=51.0mm) nằm trước trục bánh (Y=41.35mm) khoảng 9.7mm
WEDGE_ANGLE_DEG = 45.75      # Góc lưỡi ủi dưới đo từ Component5:1
WEDGE_CLEARANCE_MM = 2.06    # Khoảng hở mũi lưỡi ủi so với mặt sàn
TIP_OVER_ANGLE_DEG = 65.0    # Luật UTC: Lật ngã quá ngưỡng này tính thua hiệp
ROBOT_COLOR_1 = (225, 110, 35)   # Cam đậm hơn
ROBOT_COLOR_2 = (65, 145, 220)   # Xanh dương đậm hơn

# ============================================================
# Motor Configuration (DC Motor + Worm Gear)
# ============================================================

@dataclass
class MotorConfig:
    """
    Thông số vật lý đầy đủ của một cặp động cơ DC + hộp giảm tốc.
    Tất cả thông số đều là của 1 motor (mỗi xe có 2 motor).

    Đường đặc tính Torque-Speed tuyến tính:
        T(rpm) = stall_torque * (1 - rpm / no_load_rpm)
    Được đo tại nominal_voltage (điện áp định mức).

    Khi áp vào một điện áp khác (V_applied):
        Toàn bộ đặc tuyến scale theo tỉ lệ V_applied / nominal_voltage:
            no_load_rpm_eff  = no_load_rpm  * (V / V_rated)
            stall_torque_eff = stall_torque * (V / V_rated)
    """
    # --- Điện áp định mức ---
    nominal_voltage: float = 12.0         # Điện áp (V) mà các thông số dưới đây được đo

    # --- Tốc độ (RPM) tại nominal_voltage ---
    no_load_rpm: float = 260.0            # Tốc độ không tải
    rated_rpm: float = 200.0             # Tốc độ định mức (tải định mức)

    # --- Torque (N.m) tại nominal_voltage ---
    rated_torque_nm: float = 0.49        # Torque định mức (5 kg.cm)
    stall_torque_nm: float = 2.45        # Torque khi kẹt cứng (25 kg.cm)
    starting_voltage_v: float = 2.0      # Điện áp khởi động (V)

    # --- Dòng điện (A) tại nominal_voltage ---
    no_load_current_a: float = 0.3       # Dòng không tải
    rated_current_a: float = 1.6         # Dòng định mức
    stall_current_a: float = 6.5         # Dòng khi kẹt cứng

    r_motor_ohm: float = None            # Ω — None = tự tính
    inductance_h: float = 0.002          # Độ tự cảm của cuộn dây (H) - Mặc định 2mH

    # --- Cơ khí ---
    wheel_diameter_m: float = 0.065      # Đường kính bánh xe (m)
    wheel_width_m: float = 0.027         # Bề rộng lốp xe (m)
    shore_A: float = 33.0                # Độ cứng lốp xe (Thang Shore A).
    worm_gear: bool = True               # Worm-gear tự khóa → phanh tức thời khi ngắt ga
    gear_backdrive_friction: float = 0.0 # Hệ số phanh thụ động khi PWM = 0 (chỉ dùng khi worm_gear=False)
                                         # 0.0  = freewheel hoàn toàn (spur gear)
                                         # 0.3  = planetary gear (cản nhẹ)
                                         # 0.5  = helical gear (cản vừa)
                                         # 1.0  = tương đương worm-gear (tự khóa)

    # --- Stall / Overload Thermal (Nhiệt tích lũy theo I²R khi kẹt tải / đẩy lì) ---
    stall_heat_rate: float = 0.0024      # Tốc độ tích nhiệt ở dòng stall đầy (quá tải rõ rệt sau ~3-5s đẩy lì @240Hz)
    cool_rate: float = 0.00055           # Tốc độ tản nhiệt tự nhiên (~7.5s từ 100% về 0%)
    thermal_derating_start: float = 0.60 # Bắt đầu giảm công suất khi heat >= 60%
    winding_temp_resistance_gain: float = 0.35  # Điện trở dây đồng tăng tối đa +35% khi nóng đỏ

    # --- Phát hiện Stall ---
    stall_throttle_threshold: float = 0.15
    stall_speed_fraction: float = 0.06

    # --- Hình học khung & sai lệch phần cứng thực tế (đo từ test_fixed.step) ---
    wheel_track_m: float = 0.1186        # Khoảng cách tâm 2 bánh (m)
    wheel_pos_offset: float = -0.2225    # Vị trí trục bánh so với tâm khung (-33.15mm / 149mm)
    com_height_m: float = 0.052          # Chiều cao trọng tâm so với sàn (m)
    com_fwd_from_axle_m: float = 0.0097  # Trọng tâm nằm trước trục bánh (m)
    wedge_angle_deg: float = 45.75       # Góc dốc lưỡi ủi trước (độ)
    wedge_clearance_mm: float = 2.06     # Độ hở mũi lưỡi ủi so với sàn (mm)
    motor_lr_mismatch: float = 0.0       # Sai lệch tự nhiên giữa 2 motor (VD 0.03 = ±3%)
    imu_noise_g: float = 0.0             # Nhiễu rung nền IMU LSM6DS3 (G RMS, VD 0.04G)

    def get_r_motor(self) -> float:
        """Điện trở cuộn dây. Nếu không set, derive từ V/I_stall."""
        if self.r_motor_ohm is not None:
            return self.r_motor_ohm
        return self.nominal_voltage / self.stall_current_a

    def get_ke(self) -> float:
        """
        Hằng số back-EMF (V / rad/s).
        Tại no-load: V_back = V_nominal - I_no_load * R_motor
        Ke = V_back / omega_no_load
        """
        r = self.get_r_motor()
        v_back = self.nominal_voltage - self.no_load_current_a * r
        omega_no_load = self.no_load_rpm * (2 * math.pi / 60.0)
        return v_back / omega_no_load


# ============================================================
# Motor Driver Configuration (BTS7960 H-Bridge)
# ============================================================

@dataclass
class DriverConfig:
    """
    Thông số của motor driver (mạch cầu H).
    Default: BTS7960 dual H-bridge.

    Lưu ý về bridge_resistance:
        BTS7960 có RDS(on) ~7–9 mΩ mỗi MOSFET.
        Trong một chu kỳ dẫn, dòng qua 2 MOSFET nối tiếp (high + low của nhánh đối).
        Tổng nội trở trên đường dẫn ≈ 2 × 8 mΩ = 16 mΩ.
    """
    undervoltage_lockout_v: float = 6.0   # Cắt output nếu V_supply thấp hơn (V)
    overvoltage_lockout_v: float = 27.0   # Cắt output nếu V_supply vượt quá (V)
    peak_current_a: float = 43.0          # Giới hạn dòng đỉnh của driver (A)
    continuous_current_a: float = 25.0    # Dòng liên tục không quá nhiệt (BTS7960 ≈ 25A; L298N/TB6612 ≈ 2-3A)
    bridge_resistance_ohm: float = 0.016  # Nội trở H-bridge trên đường dẫn (Ω)
    pwm_resolution: int = 255             # Độ phân giải PWM (8-bit → 255)
    driver_heat_rate: float = 0.0014      # Tốc độ tích nhiệt driver khi vượt continuous_current_a
    driver_cool_rate: float = 0.0005      # Tốc độ nguội của tản nhiệt driver
    driver_derating_start: float = 0.65   # Ngưỡng bắt đầu thermal foldback của driver
    driver_derating_min: float = 0.30     # Công suất tối thiểu khi driver quá nhiệt


# ============================================================
# Battery / Power Supply Configuration
# ============================================================

@dataclass
class BatteryConfig:
    """
    Mô hình pin/nguồn điện cung cấp cho driver.

    Voltage sag (sụt áp dưới tải):
        V_actual = nominal_voltage - I_total * r_internal
    Trong đó I_total là tổng dòng cả 2 motor đang kéo.

    Nếu I_total vượt max_discharge_a, clamp lại để bảo vệ pin.
    """
    nominal_voltage: float = 12.0         # Điện áp danh định (V) — lúc không tải
    r_internal_ohm: float = 0.05          # Nội trở pin (Ω) — gây voltage sag dưới tải
    max_discharge_a: float = 20.0         # Dòng xả tối đa liên tục (A)

    # Trạng thái runtime (thay đổi theo thời gian mô phỏng)
    current_voltage: float = None         # None → tự init = nominal_voltage

    def __post_init__(self):
        if self.current_voltage is None:
            self.current_voltage = self.nominal_voltage

    def compute_voltage_under_load(self, total_current_a: float) -> float:
        """
        Tính điện áp thực tế khi đang kéo dòng total_current_a.
        V = V_nominal - I * R_internal
        """
        i_clamped = min(total_current_a, self.max_discharge_a)
        v = self.nominal_voltage - i_clamped * self.r_internal_ohm
        return max(0.0, v)


# ============================================================
# Default instances
# ============================================================

DEFAULT_MOTOR_CONFIG  = MotorConfig()
DEFAULT_DRIVER_CONFIG = DriverConfig()
DEFAULT_BATTERY_CONFIG = BatteryConfig()


# ============================================================
# Physics derivation from MotorConfig + voltage
# ============================================================

def compute_physics_from_motor(cfg: MotorConfig, v_applied: float = None):
    """
    Tính các hằng số vật lý từ MotorConfig tại một điện áp cho trước.
    Nếu v_applied=None, dùng nominal_voltage (thông số gốc của motor).

    Toàn bộ đặc tuyến Torque-Speed scale tuyến tính theo điện áp:
        no_load_rpm_eff  = no_load_rpm  * (v_applied / nominal_voltage)
        stall_torque_eff = stall_torque * (v_applied / nominal_voltage)
    """
    if v_applied is None:
        v_applied = cfg.nominal_voltage

    v_ratio = v_applied / cfg.nominal_voltage  # Hệ số scale điện áp

    wheel_radius     = cfg.wheel_diameter_m / 2
    no_load_rpm_eff  = cfg.no_load_rpm  * v_ratio
    stall_torque_eff = cfg.stall_torque_nm * v_ratio

    wheel_v_max    = 2 * math.pi * wheel_radius * no_load_rpm_eff / 60  # m/s
    max_speed      = (wheel_v_max * M_TO_PX) / PHYSICS_HZ              # px/tick
    half_track     = getattr(cfg, "wheel_track_m", WHEEL_TRACK_M) / 2.0
    omega_max_rads = wheel_v_max / half_track
    rotate_speed   = omega_max_rads / PHYSICS_HZ                        # rad/tick
    stall_force    = stall_torque_eff / wheel_radius                    # N
    rated_force    = cfg.rated_torque_nm * v_ratio / wheel_radius       # N

    return {
        "wheel_radius":    wheel_radius,
        "wheel_v_max":     wheel_v_max,
        "max_speed":       max_speed,
        "rotate_speed":    rotate_speed,
        "stall_force":     stall_force,
        "rated_force":     rated_force,
        "omega_max_rads":  omega_max_rads,
        "no_load_rpm_eff": no_load_rpm_eff,
        "stall_torque_eff": stall_torque_eff,
        "v_ratio":         v_ratio,
    }


# Pre-compute từ default config tại nominal voltage (backward compat)
_default_physics = compute_physics_from_motor(DEFAULT_MOTOR_CONFIG)

WHEEL_DIAMETER   = DEFAULT_MOTOR_CONFIG.wheel_diameter_m
WHEEL_POS_OFFSET = DEFAULT_MOTOR_CONFIG.wheel_pos_offset
MOTOR_MAX_RPM    = DEFAULT_MOTOR_CONFIG.no_load_rpm
WHEEL_V_MAX      = _default_physics["wheel_v_max"]
MAX_FORCE_N      = _default_physics["stall_force"]
V_MAX_MPS        = WHEEL_V_MAX
OMEGA_MAX_RADS   = _default_physics["omega_max_rads"]

DT_S         = 1.0 / PHYSICS_HZ
MAX_SPEED    = _default_physics["max_speed"]
ROTATE_SPEED = _default_physics["rotate_speed"]

# Dynamics (legacy)
A_MPS2      = 25.0
ALPHA_RADS2 = 250.0
ACCELERATION  = (A_MPS2 * M_TO_PX) * (DT_S**2)
ACCEL_ANGULAR = ALPHA_RADS2 * (DT_S**2)

# Friction and Physics
FRICTION              = 0.003   # Rolling resistance nhẹ (ma sát lăn bánh + cản không khí)
                                # 0.003/tick tại 240 Hz → half-life coasting ~1 giây
LATERAL_FRICTION      = 0.85
GRAVITY_MPS2          = 9.8
GRAVITY               = (GRAVITY_MPS2 * M_TO_PX) * (DT_S**2)
STATIC_FRICTION_COEFF = 1.25   # Sàn gỗ/MDF sơn đen không từ tính (lốp cao su 33A thực tế ~1.0–1.35)
WHITE_LINE_FRICTION_MULT = 0.85 # Viền sơn trắng bóng hơi trơn hơn nền đen nhám
CONTACT_FRICTION_COEFF = 0.5   # Hệ số ma sát tiếp xúc giữa 2 robot khi va chạm
WORM_BREAKAWAY_SPEED_MPS = 0.35 # Vận tốc đâm tương đối (m/s) để phá khóa ma sát tĩnh của xe phanh worm-gear
MAX_TORQUE_ACCEL      = ACCELERATION * 2.0
MOTOR_DEADBAND        = 2.0 / 12.0  # Điện áp khởi động 2V trên nguồn định mức 12V (2/12 ≈ 0.167)

# IMU Simulation Constants
# 10G in px/tick^2 so obs accel * 10.0 directly represents acceleration in G
MAX_ACCEL_OBS = 10.0 * GRAVITY
MAX_PITCH     = 90.0

# Sensors (Tọa độ gắn 5 mắt VL53L1X đo thật từ test_fixed.step theo hệ (fwd_m, left_m) từ tâm xe)
SENSOR_ANGLES      = [-90, -45, 0, 45, 90]
SENSOR_MOUNT_OFFSETS_M = [
    (0.0233, -0.0692),  # -90° (Right, VL53l1X:5)
    (0.0342, -0.0202),  # -45° (Front-Right, VL53l1X:2)
    (0.0465,  0.0000),  #   0° (Front, VL53l1X:1 — lùi 28mm sau mũi lưỡi ủi)
    (0.0355,  0.0197),  # +45° (Front-Left, VL53l1X:3)
    (0.0233,  0.0702),  # +90° (Left, VL53l1X:4)
]
NUM_SENSORS        = len(SENSOR_ANGLES)
SENSOR_MAX_DIST_M  = 0.8
SENSOR_MAX_DIST_PX = SENSOR_MAX_DIST_M * M_TO_PX
SENSOR_FOV         = 27.0
SENSOR_RAYS        = 5
OBS_SIZE           = 11 + NUM_SENSORS
