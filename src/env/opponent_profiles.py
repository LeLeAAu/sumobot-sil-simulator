"""
UTC SumoBot Opponent Hardware Profiles (1.5kg / 15x15cm Non-Magnetic Class)
==========================================================================
Tổng hợp thông số thực tế từ:
  - CAD & linh kiện thật của SumoBot V2 (5840-31zy + BTS7960 + 3S LiPo 45C)
  - Tài liệu phân tích đối thủ UTC (opponent_component_and_tactic_sumobot_overdetail.txt):
      * 32GP-31ZY (12V, Common) + BTS7960 hoặc L298N + pin Li-ion
      * JGY-370 (24V Worm Gear, Uncommon)
      * JGB37-3530 (24V Tanker, Uncommon)
      * 36GP-3650 (12V Planetary Gearbox, Epic)
      * Speeder 330 RPM (Planetary tốc độ cao, nhẹ, phá khóa tĩnh)

Mỗi profile mô phỏng đúng:
  - Động cơ (RPM, Torque định mức/stall, dòng điện, worm_gear vs planetary/spur)
  - Driver (BTS7960 25A liên tục vs L298N 2A sụt áp 2-3V & nhanh quá nhiệt)
  - Pin (3S LiPo 45C nội trở thấp vs Li-ion sụt áp vs 6S 24V nặng máy)
  - Khung & hình học (khối lượng, lưỡi xẻng, trọng tâm, độ cứng lốp Shore A)
"""

import copy
import random
from src.env.config import MotorConfig, DriverConfig, BatteryConfig


def _make_profile(
    profile_id: str,
    short_label: str,
    rarity: str,
    weight: float,
    description: str,
    mass: float,
    width_scale: float,
    motor_cfg: MotorConfig,
    driver_cfg: DriverConfig,
    battery_cfg: BatteryConfig,
    friction: float = 0.003,
    lateral_friction: float = 0.85,
):
    return {
        "profile_id": profile_id,
        "short_label": short_label,
        "rarity": rarity,
        "pool_weight": float(weight),
        "description": description,
        "mass": float(mass),
        "width_scale": float(width_scale),
        "friction": float(friction),
        "lateral_friction": float(lateral_friction),
        "motor_cfg": motor_cfg,
        "driver_cfg": driver_cfg,
        "battery_cfg": battery_cfg,
    }


UTC_OPPONENT_PROFILES = {
    # 1. Mirror đúng xe CAD thật của bạn (5840-31zy Worm Gear + BTS7960 + 3S LiPo 45C)
    "my_5840_worm": _make_profile(
        profile_id="my_5840_worm",
        short_label="5840-Worm",
        rarity="Mirror",
        weight=0.22,
        description="5840-31zy 12V Worm Gear + BTS7960 + 3S LiPo 45C (1.33kg, lưỡi 45.75°)",
        mass=1.33,
        width_scale=1.0,
        motor_cfg=MotorConfig(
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
            motor_lr_mismatch=0.03,
            imu_noise_g=0.04,
        ),
        driver_cfg=DriverConfig(
            undervoltage_lockout_v=6.0,
            overvoltage_lockout_v=27.0,
            peak_current_a=43.0,
            continuous_current_a=25.0,
            bridge_resistance_ohm=0.016,
            pwm_resolution=255,
        ),
        battery_cfg=BatteryConfig(
            nominal_voltage=12.2,
            r_internal_ohm=0.05,
            max_discharge_a=45.0,
        ),
    ),

    # 2. Common UTC: 32GP-31ZY (12V, 160 RPM, Stall 23 kg.cm / 5A) + BTS7960 + 3S LiPo
    #    Không có worm-gear tự khóa, đẩy cân lực lì hơn vì planetary chịu nhiệt tốt hơn (min_power=0.65)
    "utc_32gp_bts": _make_profile(
        profile_id="utc_32gp_bts",
        short_label="32GP+BTS",
        rarity="Common",
        weight=0.22,
        description="32GP-31ZY 12V (160RPM, 23kg.cm, non-worm) + BTS7960 + 3S LiPo (1.30kg)",
        mass=1.30,
        width_scale=0.98,
        motor_cfg=MotorConfig(
            nominal_voltage=12.0,
            no_load_rpm=160.0,
            rated_rpm=130.0,
            rated_torque_nm=0.69,       # 7.0 kg.cm
            stall_torque_nm=2.26,       # 23.0 kg.cm
            stall_current_a=5.0,
            rated_current_a=1.8,
            no_load_current_a=0.45,
            worm_gear=False,
            gear_backdrive_friction=0.30,
            stall_heat_rate=0.0020,
            wheel_diameter_m=0.065,
            wheel_width_m=0.025,
            shore_A=35.0,
            starting_voltage_v=1.5,
            wheel_track_m=0.115,
            wheel_pos_offset=-0.18,
            com_height_m=0.044,
            com_fwd_from_axle_m=0.012,
            wedge_angle_deg=35.0,
            wedge_clearance_mm=1.8,
            motor_lr_mismatch=0.03,
            imu_noise_g=0.03,
        ),
        driver_cfg=DriverConfig(
            undervoltage_lockout_v=6.0,
            overvoltage_lockout_v=27.0,
            peak_current_a=43.0,
            continuous_current_a=25.0,
            bridge_resistance_ohm=0.016,
            pwm_resolution=255,
        ),
        battery_cfg=BatteryConfig(
            nominal_voltage=12.2,
            r_internal_ohm=0.06,
            max_discharge_a=35.0,
        ),
    ),

    # 3. Common sinh viên: 32GP-31ZY + L298N (sụt áp ~2V, 2A liên tục -> nhanh quá nhiệt driver!) + Li-ion 3S
    "utc_32gp_l298n": _make_profile(
        profile_id="utc_32gp_l298n",
        short_label="32GP+L298N",
        rarity="Common",
        weight=0.15,
        description="32GP-31ZY 12V + L298N (sụt áp mạnh, quá nhiệt driver nhanh) + 3S Li-ion (1.22kg)",
        mass=1.22,
        width_scale=0.98,
        motor_cfg=MotorConfig(
            nominal_voltage=12.0,
            no_load_rpm=160.0,
            rated_rpm=130.0,
            rated_torque_nm=0.69,
            stall_torque_nm=2.26,
            stall_current_a=5.0,
            rated_current_a=1.8,
            no_load_current_a=0.45,
            worm_gear=False,
            gear_backdrive_friction=0.25,
            stall_heat_rate=0.0024,
            wheel_diameter_m=0.065,
            wheel_width_m=0.024,
            shore_A=40.0,               # Lốp sinh viên cứng hơn một chút
            starting_voltage_v=2.0,
            wheel_track_m=0.112,
            wheel_pos_offset=-0.16,
            com_height_m=0.048,
            com_fwd_from_axle_m=0.008,
            wedge_angle_deg=40.0,
            wedge_clearance_mm=2.5,
            motor_lr_mismatch=0.05,
            imu_noise_g=0.04,
        ),
        driver_cfg=DriverConfig(
            undervoltage_lockout_v=6.5,
            overvoltage_lockout_v=27.0,
            peak_current_a=3.5,         # L298N thực tế ghìm peak ~3-3.5A/kênh
            continuous_current_a=2.0,   # Quá 2A là sinh nhiệt tản nhiệt nhôm rất gắt
            bridge_resistance_ohm=0.65, # Mô phỏng sụt áp BJT ~2V-2.5V dưới tải
            pwm_resolution=255,
            driver_heat_rate=0.0045,    # Nhanh bị thermal foldback nếu bị phanh khóa đầu
            driver_cool_rate=0.0004,
            driver_derating_start=0.55,
            driver_derating_min=0.25,
        ),
        battery_cfg=BatteryConfig(
            nominal_voltage=11.4,       # 3S Li-ion thực tế
            r_internal_ohm=0.18,        # Nội trở cao -> sụt áp mạnh khi stall
            max_discharge_a=10.0,
        ),
    ),

    # 4. Uncommon Worm Tanker: JGY-370 (24V Worm Gear, 115 RPM, Stall 13 kg.cm, dòng cực thấp 1.6A)
    "utc_jgy370_worm": _make_profile(
        profile_id="utc_jgy370_worm",
        short_label="JGY370-Worm",
        rarity="Uncommon",
        weight=0.09,
        description="JGY-370 24V Worm Gear (115RPM, 13kg.cm, tự khóa, siêu mát máy, 1.35kg)",
        mass=1.35,
        width_scale=0.96,
        motor_cfg=MotorConfig(
            nominal_voltage=24.0,
            no_load_rpm=115.0,
            rated_rpm=90.0,
            rated_torque_nm=0.34,       # 3.5 kg.cm
            stall_torque_nm=1.27,       # 13.0 kg.cm
            stall_current_a=1.6,        # Dòng cực thấp -> rất ít nóng
            rated_current_a=0.65,
            no_load_current_a=0.15,
            worm_gear=True,
            stall_heat_rate=0.0014,
            wheel_diameter_m=0.062,
            wheel_width_m=0.026,
            shore_A=30.0,
            starting_voltage_v=3.0,
            wheel_track_m=0.114,
            wheel_pos_offset=-0.20,
            com_height_m=0.042,
            com_fwd_from_axle_m=0.012,
            wedge_angle_deg=32.0,
            wedge_clearance_mm=1.8,
            motor_lr_mismatch=0.03,
            imu_noise_g=0.03,
        ),
        driver_cfg=DriverConfig(
            undervoltage_lockout_v=6.0,
            overvoltage_lockout_v=27.5,
            peak_current_a=43.0,
            continuous_current_a=25.0,
            bridge_resistance_ohm=0.016,
            pwm_resolution=255,
        ),
        battery_cfg=BatteryConfig(
            nominal_voltage=23.5,       # 6S LiPo
            r_internal_ohm=0.08,
            max_discharge_a=30.0,
        ),
    ),

    # 5. Uncommon Tanker hạng nặng: JGB37-3530 (24V, 105 RPM, Stall 23.2 kg.cm, nặng 1.45kg)
    "utc_jgb37_24v": _make_profile(
        profile_id="utc_jgb37_24v",
        short_label="JGB37-24V",
        rarity="Uncommon",
        weight=0.10,
        description="JGB37-3530 24V Tanker (105RPM, 23.2kg.cm, non-worm, nặng 1.45kg, 6S)",
        mass=1.45,
        width_scale=0.98,
        motor_cfg=MotorConfig(
            nominal_voltage=24.0,
            no_load_rpm=105.0,
            rated_rpm=85.0,
            rated_torque_nm=0.57,       # 5.8 kg.cm
            stall_torque_nm=2.28,       # 23.2 kg.cm
            stall_current_a=3.8,
            rated_current_a=1.1,
            no_load_current_a=0.25,
            worm_gear=False,
            gear_backdrive_friction=0.25,
            stall_heat_rate=0.0018,
            wheel_diameter_m=0.065,
            wheel_width_m=0.028,
            shore_A=30.0,
            starting_voltage_v=2.5,
            wheel_track_m=0.116,
            wheel_pos_offset=-0.18,
            com_height_m=0.040,
            com_fwd_from_axle_m=0.014,
            wedge_angle_deg=32.0,
            wedge_clearance_mm=1.6,
            motor_lr_mismatch=0.025,
            imu_noise_g=0.03,
        ),
        driver_cfg=DriverConfig(
            undervoltage_lockout_v=6.0,
            overvoltage_lockout_v=27.5,
            peak_current_a=43.0,
            continuous_current_a=25.0,
            bridge_resistance_ohm=0.016,
            pwm_resolution=255,
        ),
        battery_cfg=BatteryConfig(
            nominal_voltage=23.5,
            r_internal_ohm=0.07,
            max_discharge_a=35.0,
        ),
    ),

    # 6. Epic Boss: 36GP-3650 Planetary Gearbox (12V, 180 RPM, Stall 22 kg.cm, lưỡi sắc 30°, lốp 30A)
    "utc_36gp_planetary": _make_profile(
        profile_id="utc_36gp_planetary",
        short_label="36GP-Planet",
        rarity="Epic",
        weight=0.12,
        description="36GP-3650 Planetary 12V (180RPM, 22kg.cm, lưỡi 30°/1.5mm, lốp 30A, 1.38kg)",
        mass=1.38,
        width_scale=0.95,
        motor_cfg=MotorConfig(
            nominal_voltage=12.0,
            no_load_rpm=180.0,
            rated_rpm=140.0,
            rated_torque_nm=0.78,       # 8.0 kg.cm
            stall_torque_nm=2.16,       # 22.0 kg.cm
            stall_current_a=6.2,
            rated_current_a=2.1,
            no_load_current_a=0.40,
            worm_gear=False,
            gear_backdrive_friction=0.35,
            stall_heat_rate=0.0019,
            wheel_diameter_m=0.065,
            wheel_width_m=0.028,
            shore_A=30.0,
            starting_voltage_v=1.5,
            wheel_track_m=0.115,
            wheel_pos_offset=-0.18,
            com_height_m=0.038,
            com_fwd_from_axle_m=0.015,
            wedge_angle_deg=30.0,
            wedge_clearance_mm=1.5,
            motor_lr_mismatch=0.02,
            imu_noise_g=0.03,
        ),
        driver_cfg=DriverConfig(
            undervoltage_lockout_v=6.0,
            overvoltage_lockout_v=27.0,
            peak_current_a=43.0,
            continuous_current_a=25.0,
            bridge_resistance_ohm=0.016,
            pwm_resolution=255,
        ),
        battery_cfg=BatteryConfig(
            nominal_voltage=12.2,
            r_internal_ohm=0.045,
            max_discharge_a=45.0,
        ),
    ),

    # 7. Speeder tốc độ cao (330 RPM, nhẹ 1.15kg, non-worm — dễ tạo xung lực >0.35 m/s phá khóa tĩnh)
    "utc_speeder_330rpm": _make_profile(
        profile_id="utc_speeder_330rpm",
        short_label="Speeder-330",
        rarity="Uncommon",
        weight=0.10,
        description="Speeder Planetary 12V (330RPM, 12kg.cm, nhẹ 1.15kg, lao nhanh phá khóa tĩnh)",
        mass=1.15,
        width_scale=0.95,
        motor_cfg=MotorConfig(
            nominal_voltage=12.0,
            no_load_rpm=330.0,
            rated_rpm=270.0,
            rated_torque_nm=0.35,       # 3.6 kg.cm
            stall_torque_nm=1.18,       # 12.0 kg.cm
            stall_current_a=4.8,
            rated_current_a=1.5,
            no_load_current_a=0.35,
            worm_gear=False,
            gear_backdrive_friction=0.15,
            stall_heat_rate=0.0022,
            wheel_diameter_m=0.065,
            wheel_width_m=0.025,
            shore_A=35.0,
            starting_voltage_v=1.5,
            wheel_track_m=0.114,
            wheel_pos_offset=-0.16,
            com_height_m=0.040,
            com_fwd_from_axle_m=0.012,
            wedge_angle_deg=34.0,
            wedge_clearance_mm=1.8,
            motor_lr_mismatch=0.025,
            imu_noise_g=0.03,
        ),
        driver_cfg=DriverConfig(
            undervoltage_lockout_v=6.0,
            overvoltage_lockout_v=27.0,
            peak_current_a=43.0,
            continuous_current_a=25.0,
            bridge_resistance_ohm=0.016,
            pwm_resolution=255,
        ),
        battery_cfg=BatteryConfig(
            nominal_voltage=12.2,
            r_internal_ohm=0.05,
            max_discharge_a=35.0,
        ),
    ),
}

UTC_PROFILE_ORDER = list(UTC_OPPONENT_PROFILES.keys())


def list_opponent_profiles() -> list[str]:
    return list(UTC_PROFILE_ORDER)


def get_opponent_profile(name: str) -> dict:
    """Trả về bản sao sạch (fresh copy) của profile phần cứng đối thủ."""
    if name not in UTC_OPPONENT_PROFILES:
        valid = ", ".join(UTC_PROFILE_ORDER)
        raise ValueError(f"Unknown opponent profile '{name}'. Valid profiles: {valid}")
    return copy.deepcopy(UTC_OPPONENT_PROFILES[name])


def sample_utc_opponent_profile(exclude_mirror: bool = False) -> dict:
    """Bốc ngẫu nhiên 1 cấu hình phần cứng đối thủ theo tỷ lệ thực tế tại UTC."""
    keys = [k for k in UTC_PROFILE_ORDER if not (exclude_mirror and k == "my_5840_worm")]
    weights = [UTC_OPPONENT_PROFILES[k]["pool_weight"] for k in keys]
    chosen = random.choices(keys, weights=weights, k=1)[0]
    return copy.deepcopy(UTC_OPPONENT_PROFILES[chosen])
