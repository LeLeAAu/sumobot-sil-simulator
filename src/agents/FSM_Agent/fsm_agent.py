"""
==============================================================================
PYTHON SIL PORT CỦA FIRMWARE C++: Non-magnetic-Sumobot-V2
Đồng bộ 1-1 từ:
  - main/Config.h & main/config.cpp
  - main/SensorTask.cpp (Core 0: Median/Spike filter, EMA v_e, Intercept Flank,
                         TCRT 20ms hold, IMU impact jolt, leaky integrator imu_v_x)
  - main/MotorControl.cpp (12ms H-bridge deadtime, 15ms Kickstart bypass ramp,
                           smartRamp traction control 3 PWM/ms)
  - main/FSMTask.cpp (Core 1: Global Safety, Kamikaze 5x, Anchor Brake,
                      First Flank, Matador Edge Avoid, Anti-Lift tự cứu vạch,
                      Rear/Side Guard, Lock, Strike, Stalemate/Super/Ultra Brake,
                      Delay Rush, Lift, Recover, Search, Last Stand)

ÁNH XẠ TỌA ĐỘ & CẢM BIẾN TỪ SumoEnv (OBS_SIZE = 16) SANG C++ SystemData:
  - obs[0]     : v_fwd (normalized -1..1)
  - obs[1]     : omega (normalized rad/physics_tick)
  - obs[2..3]  : accel_x, accel_y (normalized, MAX_ACCEL_OBS = 10G -> *10.0 = G)
  - obs[4..5]  : pitch, roll (normalized -1..1 -> *90.0 = độ)
  - obs[6]     : env impact flag
  - obs[7..11] : 5 ToF [R(-90), FR(-45), F(0), FL(+45), L(+90)] (0..1, 1.0=mù)
                 -> Map sang thứ tự C++ dist[5] (mm, 8190=mù):
                    dist[0]=F(obs[9]), dist[1]=FL(obs[10]), dist[2]=FR(obs[8]),
                    dist[3]=L(obs[11]), dist[4]=R(obs[7])
  - obs[12..15]: 4 TCRT [RR, FR, FL, RL] (1.0=trắng, 0.0=đen)
                 -> Map sang thứ tự C++ line[4] (0=trắng <= TCRT_EDGE_TH, 4095=đen):
                    line[0]=FL(obs[14]), line[1]=FR(obs[13]),
                    line[2]=BL(obs[15]), line[3]=BR(obs[12])
  - Motor PWM  : SumoEnv đảo ngược kênh l_raw (bánh Phải) và r_raw (bánh Trái),
                 nên pivot = (pwm_r_norm - pwm_l_norm) / 2.0 để khớp quy ước C++
                 (Góc dương + = Phải -> quay Phải: left > right).
==============================================================================
"""

import math
import numpy as np
from src.env.config import AI_HZ, ROTATE_SPEED, STEPS_PER_AI, SENSOR_MAX_DIST_M


class RobotState:
    """Định nghĩa hệt như enum RobotState trong Config.h"""
    IDLE                = 0
    INIT_DELAY          = 1
    ATK_FIRST_FLANK     = 2
    ATK_STRIKE          = 3
    ATK_LIFT            = 4
    ATK_DELAY_RUSH      = 5
    ATK_LOCK            = 6
    ATK_STALEMATE_BRAKE = 7
    DEF_ANTI_PUSH       = 8
    DEF_SIDE_GUARD      = 9
    DEF_REAR_GUARD      = 10
    DEF_EDGE_AVOID      = 11
    DEF_ANTI_LIFT       = 12
    DEF_LAST_STAND      = 13
    REC_RECOVER         = 14
    SEARCH_ENEMY        = 15
    CALIBRATION         = 16

    _NAMES = {
        0: "IDLE",           1: "INIT_DELAY",
        2: "1ST_FLANK",      3: "STRIKE",
        4: "ATK_LIFT",       5: "DELAY_RUSH",
        6: "LOCK",           7: "BRAKE",
        8: "ANTI_PUSH",      9: "SIDE_GUARD",
        10: "REAR_GUARD",    11: "EDGE_AVOID",
        12: "ANTI_LIFT",     13: "LAST_STAND",
        14: "RECOVER",       15: "SEARCH",
        16: "CALIB_MODE",
    }

    @classmethod
    def name(cls, state_int):
        return cls._NAMES.get(state_int, f"STATE_{state_int}")


class SystemData:
    """Mô phỏng struct SystemData từ Config.h (đơn vị chuẩn C++: mm, mm/s, G, độ)"""
    def __init__(self):
        # Raw Data (thứ tự C++: dist=[F, FL, FR, L, R], line=[FL, FR, BL, BR])
        self.dist = [8190, 8190, 8190, 8190, 8190]
        self.line = [4095, 4095, 4095, 4095]

        # IMU & Kinematics Variables
        self.pitch       = 0.0
        self.roll        = 0.0
        self.yaw         = 0.0
        self.accelX      = 0.0
        self.accelY      = 0.0
        self.accelZ      = -1.0
        self.enemy_angle = 0.0   # độ: Âm = Trái, Dương = Phải
        self.v_0         = 0.0   # mm/s (ước lượng từ PWM)
        self.v_e         = 0.0   # mm/s (vận tốc tiếp cận đối thủ)
        self.t_robot     = 0.0
        self.t_enemy     = 9999.0
        self.current_PWM = 0
        self.imu_v_x     = 0.0   # mm/s (tích phân rò từ accelX)

        # Boolean Flags (tạo bởi Core 0 - SensorTask)
        self.closingFast     = False
        self.flkPossible     = False
        self.fallOut         = False
        self.liftDetected    = False
        self.impactDetected  = False
        self.sideDanger      = False
        self.edgeDetect      = False
        self.isTargetLost    = True
        self.liftedFront     = False
        self.liftedRear      = False
        self.beingLifted     = False
        self.timestamp       = 0.0
        self.hardwareFailure = False


def _constrain(val, lo, hi):
    return lo if val < lo else (hi if val > hi else val)


def _get_median3(arr):
    a, b, c = arr[0], arr[1], arr[2]
    if a > b:
        a, b = b, a
    if b > c:
        b, c = c, b
    if a > b:
        a, b = b, a
    return b


class FSMAgent:
    def __init__(self, start_delay_ms=0.0):
        """
        Args:
            start_delay_ms: Thời gian đếm ngược INIT_DELAY (ms).
                            Phần cứng thật theo luật UTC dùng 3000ms;
                            trong SIL mặc định 0ms vì đối thủ chạy ngay lập tức ở t=0.
        """
        self.START_DELAY_MS = float(start_delay_ms)

        # ---- Constants từ config.cpp (đơn vị: mm, ms, độ, G) ----
        self.CONF_ENY            = 1300
        self.WARN_DIST           = 550
        self.STRIKE_DIST         = 450
        self.DIST_CLOSE          = 300
        self.DIST_BLIND          = 2000
        self.DIST_CORNER_SCAN_MAX = 150
        self.TOF_SLID_MISMATCH_TH = 90

        # Timing (ms)
        self.MIN_STT_TIME      = 50.0
        self.PUSH_MS           = 500.0
        self.HOLD_PUSH_MS      = 500.0
        self.TIMEOUT_MAX       = 500.0
        self.ATK_LOCK_TIME     = 250.0
        self.SIDE_DANGER_TIME  = 80.0
        self.FLK_STABLE_TIME   = 100.0
        self.EDGE_TIMEOUT      = 300.0
        self.MAX_RECOVER_TIME  = 800.0
        self.FLK_DEBOUNCE_TIME = 30.0

        # System
        self.RETRY_LIMIT      = 7
        self.MAX_LOCK_RETRIES = 2
        self.TCRT_EDGE_TH     = 500
        self.TCRT_LIFT_TH     = 3000
        self.MEDIAN_WINDOW    = 3

        # Kinematics Calibration
        self.V_MAX_60      = 500.0
        self.OMEGA_60      = 180.0
        self.BOT_HALF_WIDTH = 80.0
        self.R_SIDE_MARGIN = 50.0
        self.R_SIDE        = self.BOT_HALF_WIDTH + self.R_SIDE_MARGIN
        self.PITCH_TH      = 8.5
        self.ACC_IMPACT_TH = 0.45
        self.SENSOR_SIN    = [0.0, -0.7071, 0.7071, -1.0, 1.0]
        self.SENSOR_COS    = [1.0,  0.7071, 0.7071,  0.0, 0.0]
        self.V_EMA_ALPHA   = 0.25
        self.V_DEADBAND_MM = 5.0

        # Motor PWM (0-255)
        self.PWM_MAX         = 255
        self.PWM_STRIKE_HOLD = 240
        self.PWM_HIGH        = 220
        self.PWM_JIGGLE      = 197
        self.PWM_MED         = 170
        self.PWM_LOW         = 150
        self.PWM_TURN_MIN    = 130
        self.PWM_PIVOT       = 50

        # Angles
        self.ANGLE_TIGHT  = 5.0
        self.ANGLE_WIDE   = 15.0
        self.ANGLE_LOST   = 20.0
        self.ANGLE_FLANK  = 25.0
        self.ANGLE_REAR   = -120.0
        self.ANGLE_BIN_RES = 5.0
        self.KP_STEERING  = 7.5
        self.ANGLE_SLOPPY = 30.0

        # Simulation tick
        self.DT_MS = 1000.0 / AI_HZ

        # ---- Core 0 (SensorTask) static memories ----
        self.observation_history = []
        self.last_tof_poll_time  = -999.0
        self.dist_history        = [[8190, 8190, 8190] for _ in range(5)]
        self.dist_idx            = [0] * 5
        self.last_valid_dist     = [8190] * 5
        self.spike_count         = [0] * 5

        self.real_v_e             = 0.0
        self.real_closingFast     = False
        self.real_t_robot         = 0.0
        self.real_t_enemy         = 9999.0
        self.prev_d               = 8190.0
        self.fast_trigger_time    = 0.0
        self.last_kinematic_time  = 0.0
        self.last_any_tof_time    = 0.0
        self.condition_flank_met  = False
        self.flk_timer_start      = 0.0
        self.last_flk_true_time   = 0.0

        self.last_vx_time         = 0.0
        self.estimated_vx         = 0.0
        self.pitch_up_start       = 0.0
        self.pitch_down_start     = 0.0
        self.roll_start           = 0.0
        self.safe_timer_start     = -999.0
        self.ema_horizontal_accel = 0.0
        self.side_danger_start    = 0.0

        # ---- Core 1 (FSMTask) state & static memories ----
        self.sys_data         = SystemData()
        self.current_time     = 0.0
        self.current_state    = RobotState.INIT_DELAY
        self.previous_state   = RobotState.IDLE
        self.state_start_time = 0.0
        self.state_just_entered = True
        self._last_processed_state = RobotState.IDLE

        self.failed_strike_count        = 0
        self.target_lost_start_time     = 0.0
        self.forced_brake_count         = 0
        self.super_brake_count          = 0
        self.has_confirmed_first_strike = False
        self.strike_edge_count          = 0
        self.edge_ignore_start          = 0.0
        self.should_ignore_edge         = False

        self.has_first_flanked  = False
        self.stored_first_angle = 0.0
        self.HIST_SIZE          = 50
        self.angle_histogram    = [999.0] * self.HIST_SIZE
        self.hist_idx           = 0
        self.stalemate_cycles   = 0

        # Per-state static variables (khớp với static vars trong từng case của FSMTask.cpp)
        self.flank_scenario          = 0
        self.first_flank_turn_dir    = 1
        self.edge_clear_time         = 0.0
        self.edge_last_esc_l         = 0
        self.edge_last_esc_r         = 0
        self.last_stand_stable_time  = 0.0
        self.anti_lift_base_pwm      = -self.PWM_MAX
        self.anti_lift_safe_time     = 0.0
        self.side_guard_turn_dir     = 1
        self.rear_guard_turn_dir     = 1
        self.rear_guard_start_yaw    = 0.0
        self.search_dir              = 1
        self.recover_turn_dir        = 1
        self.lock_retries            = 0
        self.pushed_back_start       = 0.0
        self.abs_strike_start        = 0.0
        self.continuous_vx_start     = 0.0
        self.rear_safe_timer         = 0.0
        self.edge_anchor_active      = False
        self.is_super_brake          = False
        self.is_ultra_brake          = False

        # ---- MotorControl.cpp static memories (Deadtime 12ms + Traction Control) ----
        self.last_cmd_pwm        = [0, 0]
        self.active_pwm          = 0
        self.last_left_sign      = 0
        self.last_right_sign     = 0
        self.left_deadtime_start = 0.0
        self.right_deadtime_start = 0.0
        self.left_zero_start     = 0.0
        self.right_zero_start    = 0.0
        self.left_in_deadtime    = False
        self.right_in_deadtime   = False
        self.current_pwm_L       = 0
        self.current_pwm_R       = 0
        self.last_ramp_time      = 0.0

        # ---- Flat attrs cho renderer ----
        self.v_e            = 0.0
        self.v_0            = 0.0
        self.enemy_angle    = 0.0
        self.closingFast    = False
        self.flkPossible    = False
        self.sideDanger     = False
        self.impactDetected = False

    @property
    def current_state_name(self):
        return RobotState.name(self.current_state)

    def reset(self):
        self.__init__(start_delay_ms=self.START_DELAY_MS)

    # ==========================================================
    # PUBLIC API
    # ==========================================================
    def select_action(self, observation):
        self.current_time += self.DT_MS

        # 1. Core 0: SensorTask (có độ trễ đo 33ms của VL53L1X)
        self.observation_history.append(np.copy(observation))
        delay_frames = int(round(33.0 / self.DT_MS))
        delayed_obs = np.copy(observation)
        if len(self.observation_history) > delay_frames:
            hist_obs = self.observation_history[-delay_frames - 1]
            delayed_obs[7:12] = hist_obs[7:12]
            self.observation_history = self.observation_history[-delay_frames - 2:]

        self._run_sensor_task(delayed_obs)

        # 2. Core 1: FSMTask (Kamikaze timer, lost_duration, Global Safety, Switch-Case)
        self._update_kamikaze_timer()

        data = self.sys_data
        if data.isTargetLost:
            if self.target_lost_start_time == 0.0:
                self.target_lost_start_time = self.current_time
        else:
            self.target_lost_start_time = 0.0
        lost_duration = (self.current_time - self.target_lost_start_time) if self.target_lost_start_time > 0.0 else 0.0

        hw_halt = self._check_global_safety()
        if hw_halt:
            pwm_cmd = [0, 0]
        else:
            pwm_cmd = self._run_current_state(lost_duration)

        # Cập nhật state_just_entered theo đúng mẫu last_processed_state ở cuối vòng lặp FSMTask.cpp
        if self._last_processed_state == self.current_state:
            self.state_just_entered = False
        self._last_processed_state = self.current_state

        if pwm_cmd is not None:
            self.last_cmd_pwm = pwm_cmd
        return self._drive_bot(self.last_cmd_pwm[0], self.last_cmd_pwm[1])

    # ==========================================================
    # CORE 0 – SENSOR TASK (Mirror 1-1 từ SensorTask.cpp)
    # ==========================================================
    def _get_estimated_velocity(self, pwm):
        if abs(pwm) < 30:
            return 0.0
        return (float(pwm) / 150.0) * self.V_MAX_60

    def _run_sensor_task(self, obs):
        data = self.sys_data
        now = self.current_time
        data.current_PWM = self.active_pwm
        data.timestamp = now

        # 1. Đọc 5 cảm biến ToF theo đúng thứ tự C++: [0:F, 1:FL, 2:FR, 3:L, 4:R]
        #    Chu kỳ đo VL53L1X >= 28ms (hoặc lần đọc đầu tiên)
        max_dist_mm = SENSOR_MAX_DIST_M * 1000.0
        raw_norm = [
            float(obs[9]),   # 0: Front (0°)
            float(obs[10]),  # 1: Front-Left (+45° trong Env)
            float(obs[8]),   # 2: Front-Right (-45° trong Env)
            float(obs[11]),  # 3: Left (+90° trong Env)
            float(obs[7]),   # 4: Right (-90° trong Env)
        ]

        has_new_tof = False
        if self.last_tof_poll_time < 0.0 or (now - self.last_tof_poll_time >= 28.0):
            has_new_tof = True
            self.last_tof_poll_time = now
            for i in range(5):
                raw_dist = 8190 if raw_norm[i] >= 0.999 else int(max(0.0, round(raw_norm[i] * max_dist_mm)))

                if self.current_state in (RobotState.IDLE, RobotState.INIT_DELAY):
                    self.dist_history[i][self.dist_idx[i]] = raw_dist
                    self.dist_idx[i] = (self.dist_idx[i] + 1) % self.MEDIAN_WINDOW
                    data.dist[i] = _get_median3(self.dist_history[i])
                    self.last_valid_dist[i] = data.dist[i]
                else:
                    delta_dist = raw_dist - self.last_valid_dist[i]
                    if delta_dist > 200 and self.last_valid_dist[i] < 1500:
                        self.spike_count[i] += 1
                        if self.spike_count[i] <= 1:
                            raw_dist = self.last_valid_dist[i]
                        else:
                            self.last_valid_dist[i] = raw_dist
                    else:
                        self.spike_count[i] = 0
                        self.last_valid_dist[i] = raw_dist
                    data.dist[i] = raw_dist

        # 2. Tính tọa độ trọng tâm địch & Kinematics khi có mẫu ToF mới
        if has_new_tof:
            sum_x = 0.0
            sum_y = 0.0
            sum_weights = 0.0
            d_closest = 8190.0

            for i in range(5):
                if data.dist[i] < self.CONF_ENY:
                    d_val = 1.0 if data.dist[i] < 1.0 else float(data.dist[i])
                    weight = 1000000.0 / (d_val * d_val)
                    sum_x += self.SENSOR_SIN[i] * weight
                    sum_y += self.SENSOR_COS[i] * weight
                    sum_weights += weight
                    if data.dist[i] < d_closest:
                        d_closest = float(data.dist[i])

            if sum_weights > 0.0:
                data.isTargetLost = False
                data.enemy_angle = math.degrees(math.atan2(sum_x, sum_y))
                d = d_closest
            else:
                data.isTargetLost = True
                d = 8190.0

            self.last_any_tof_time = now
            if self.last_kinematic_time == 0.0:
                self.last_kinematic_time = now
                self.prev_d = d
            dt_kinematic = (now - self.last_kinematic_time) / 1000.0

            if not data.isTargetLost and self.prev_d < 8190.0:
                if dt_kinematic >= 0.025:
                    delta_d = d - self.prev_d
                    if abs(delta_d) <= self.V_DEADBAND_MM:
                        delta_d = 0.0
                    v_raw = -delta_d / dt_kinematic  # mm/s (+: đang tiến lại gần)

                    self.real_v_e = (self.V_EMA_ALPHA * v_raw) + ((1.0 - self.V_EMA_ALPHA) * self.real_v_e)

                    if self.real_v_e > 450.0:
                        self.real_closingFast = True
                        self.fast_trigger_time = now
                    elif self.real_v_e < 350.0:
                        if (now - self.fast_trigger_time) >= 500.0:
                            self.real_closingFast = False

                    self.prev_d = d
                    self.last_kinematic_time = now
            else:
                self.real_v_e = 0.0
                self.real_closingFast = False
                self.fast_trigger_time = 0.0
                self.prev_d = d
                self.last_kinematic_time = now

            # Tính Intercept Point để tạt sườn (flkPossible)
            T_MARGIN = 0.1
            alpha_rad = math.radians(data.enemy_angle)
            x_e = d * math.sin(alpha_rad)
            y_e = d * math.cos(alpha_rad)
            side_rad = math.radians(data.enemy_angle - 90.0)
            x_p = x_e + self.R_SIDE * math.sin(side_rad)
            y_p = y_e + self.R_SIDE * math.cos(side_rad)
            l_path = math.hypot(x_p, y_p)
            theta_target = math.degrees(math.atan2(x_p, y_p))

            self.real_t_robot = (abs(theta_target) / self.OMEGA_60) + (l_path / self.V_MAX_60)
            self.real_t_enemy = 9999.0 if self.real_v_e < 5.0 else (self.R_SIDE / self.real_v_e)
            if d <= self.DIST_CLOSE or data.isTargetLost:
                self.condition_flank_met = False
            else:
                self.condition_flank_met = (self.real_t_robot + T_MARGIN) < self.real_t_enemy

        elif self.last_any_tof_time != 0.0 and (now - self.last_any_tof_time > 150.0):
            self.real_v_e = 0.0
            self.real_closingFast = False
            data.isTargetLost = True

        data.v_e = self.real_v_e
        data.closingFast = self.real_closingFast
        data.t_robot = self.real_t_robot
        data.t_enemy = self.real_t_enemy
        data.v_0 = self._get_estimated_velocity(data.current_PWM)

        # Debounce cờ tạt sườn
        if self.condition_flank_met:
            self.last_flk_true_time = now
            if self.flk_timer_start == 0.0:
                self.flk_timer_start = now
            if (now - self.flk_timer_start) >= self.FLK_STABLE_TIME:
                data.flkPossible = True
        else:
            if (now - self.last_flk_true_time) > self.FLK_DEBOUNCE_TIME:
                self.flk_timer_start = 0.0
                data.flkPossible = False

        # 3. Cảm biến Line TCRT theo đúng thứ tự C++: [0:FL, 1:FR, 2:BL, 3:BR]
        #    SumoEnv obs[12..15] = [RR, FR, FL, RL] (1.0=trắng -> 0, 0.0=đen -> 4095)
        data.line[0] = 0 if float(obs[14]) > 0.5 else 4095  # FL
        data.line[1] = 0 if float(obs[13]) > 0.5 else 4095  # FR
        data.line[2] = 0 if float(obs[15]) > 0.5 else 4095  # BL (RL)
        data.line[3] = 0 if float(obs[12]) > 0.5 else 4095  # BR (RR)

        # 4. IMU: accel (G), pitch/roll (độ), yaw liên tục (không wrap để REAR_GUARD đo đủ 180°)
        data.accelX = float(obs[2]) * 10.0
        data.accelY = float(obs[3]) * 10.0
        data.pitch  = float(obs[4]) * 90.0
        data.roll   = float(obs[5]) * 90.0

        # Tích phân Yaw liên tục theo biến thiên góc thực của bước AI
        dyaw_deg = math.degrees(float(obs[1]) * ROTATE_SPEED) * STEPS_PER_AI
        data.yaw += dyaw_deg

        # Tích phân rò vận tốc tuyến tính imu_v_x mỗi >= 40ms (mm/s)
        if self.last_vx_time == 0.0:
            self.last_vx_time = now
        dt_vx = (now - self.last_vx_time) / 1000.0
        if dt_vx >= 0.040:
            if dt_vx <= 0.25:
                accel_mm_s2 = data.accelX * 9810.0
                self.estimated_vx = (self.estimated_vx * 0.92) + (accel_mm_s2 * dt_vx)
            else:
                self.estimated_vx = 0.0
            data.imu_v_x = self.estimated_vx
            self.last_vx_time = now

        # 5. Debounce góc nghiêng 80ms + lọc TCRT giả khi hếch mũi/đuôi
        raw_pitchUp   = data.pitch > self.PITCH_TH
        raw_pitchDown = data.pitch < -self.PITCH_TH

        pitchUp = False
        if raw_pitchUp:
            if self.pitch_up_start == 0.0:
                self.pitch_up_start = now
            if (now - self.pitch_up_start) >= 80.0:
                pitchUp = True
        else:
            self.pitch_up_start = 0.0

        pitchDown = False
        if raw_pitchDown:
            if self.pitch_down_start == 0.0:
                self.pitch_down_start = now
            if (now - self.pitch_down_start) >= 80.0:
                pitchDown = True
        else:
            self.pitch_down_start = 0.0

        raw_rollChange = abs(data.roll) > self.PITCH_TH
        rollChange = False
        if raw_rollChange:
            if self.roll_start == 0.0:
                self.roll_start = now
            if (now - self.roll_start) >= 80.0:
                rollChange = True
        else:
            self.roll_start = 0.0

        isTipping = pitchUp or pitchDown or rollChange
        extremeTilt = (abs(data.pitch) > 35.0) or (abs(data.roll) > 35.0)

        ignore_front = raw_pitchUp
        ignore_rear  = raw_pitchDown

        edge_FL = (not ignore_front) and (data.line[0] <= self.TCRT_EDGE_TH)
        edge_FR = (not ignore_front) and (data.line[1] <= self.TCRT_EDGE_TH)
        edge_BL = (not ignore_rear)  and (data.line[2] <= self.TCRT_EDGE_TH)
        edge_BR = (not ignore_rear)  and (data.line[3] <= self.TCRT_EDGE_TH)
        raw_edge = edge_FL or edge_FR or edge_BL or edge_BR

        # Lọc nhiễu giữ vạch trắng 20ms (SensorTask.cpp)
        if raw_edge:
            data.edgeDetect = True
            self.safe_timer_start = now
        else:
            if (now - self.safe_timer_start) >= 20.0:
                data.edgeDetect = False
            else:
                data.edgeDetect = True

        # Phân tích trạng thái nâng / rơi (SumoEnv không có TCRT bụng nên liftDetected = False)
        data.liftDetected = False
        enemy_at_rear = (data.dist[3] < self.WARN_DIST) or (data.dist[4] < self.WARN_DIST)
        data.liftedFront = pitchUp and (data.dist[0] < self.WARN_DIST) and (not data.liftDetected)
        data.liftedRear  = pitchDown and enemy_at_rear
        data.beingLifted = data.liftedFront or data.liftedRear
        # Chỉ bật fallOut (LAST_STAND) khi nghiêng cực đoan (>35°) HOẶC nghiêng mà không phải bị địch hớt gầm
        data.fallOut     = (not data.liftDetected) and (extremeTilt or (isTipping and not data.beingLifted))

        # 6. Thuật toán nhận diện va chạm (EMA 0.15 / 0.85 như SensorTask.cpp)
        horizontal_accel = math.hypot(data.accelX, data.accelY)
        self.ema_horizontal_accel = (0.15 * horizontal_accel) + (0.85 * self.ema_horizontal_accel)
        impact_jolt = abs(horizontal_accel - self.ema_horizontal_accel)
        data.impactDetected = (impact_jolt > self.ACC_IMPACT_TH)

        # 7. Cảnh báo địch rúc sườn (cả 4 cảm biến ±45° và ±90° giữ >= 80ms)
        is_side_close = (
            data.dist[1] < self.WARN_DIST or data.dist[2] < self.WARN_DIST or
            data.dist[3] < self.WARN_DIST or data.dist[4] < self.WARN_DIST
        )
        if is_side_close:
            if self.side_danger_start == 0.0:
                self.side_danger_start = now
            if (now - self.side_danger_start) >= self.SIDE_DANGER_TIME:
                data.sideDanger = True
        else:
            self.side_danger_start = 0.0
            data.sideDanger = False

        # Expose flat attrs cho renderer (v_0 hiển thị theo m/s cho gọn)
        self.v_e            = data.v_e / 1000.0
        self.v_0            = data.v_0 / 1000.0
        self.enemy_angle    = data.enemy_angle
        self.closingFast    = data.closingFast
        self.flkPossible    = data.flkPossible
        self.sideDanger     = data.sideDanger
        self.impactDetected = data.impactDetected

    # ==========================================================
    # CORE 1 – GLOBAL SAFETY & STATE TRANSITION (FSMTask.cpp)
    # ==========================================================
    def _update_kamikaze_timer(self):
        self.should_ignore_edge = False
        if self.edge_ignore_start > 0.0:
            if (self.current_time - self.edge_ignore_start) < 5000.0:
                self.should_ignore_edge = True
            else:
                self.edge_ignore_start = 0.0
                self.strike_edge_count = 0

    def _check_global_safety(self):
        """Trả về True nếu cần ghi đè phanh cứng [0, 0] do hardwareFailure."""
        if self.current_state in (RobotState.IDLE, RobotState.INIT_DELAY, RobotState.CALIBRATION):
            return False

        data = self.sys_data
        is_self_jerk = (self.current_time - self.state_start_time) < 80.0

        # ƯU TIÊN 0: Cảm biến chết lâm sàng
        if data.hardwareFailure:
            if self.current_state != RobotState.DEF_LAST_STAND:
                self._enter_state(RobotState.DEF_LAST_STAND)
            return True

        # ƯU TIÊN 1: Lật xe / rớt đài
        if data.fallOut:
            if self.current_state != RobotState.DEF_LAST_STAND:
                self._enter_state(RobotState.DEF_LAST_STAND)

        # ƯU TIÊN 2: Bị xới gầm / nhấc bổng
        elif data.liftedFront or data.liftedRear or data.beingLifted:
            if self.current_state != RobotState.DEF_ANTI_LIFT:
                self._enter_state(RobotState.DEF_ANTI_LIFT)

        # ƯU TIÊN 3: Gặp vạch trắng (Edge)
        elif data.edgeDetect and not self.should_ignore_edge:
            # Ngoại lệ Anchor Brake: đang STRIKE, mũi sạch (FL/FR), địch chính diện trong STRIKE_DIST
            # (Bao gồm cả cửa sổ 20ms hold sau khi đuôi vừa trượt qua mép vạch trắng để không đá robot ra khỏi Anchor Brake)
            is_pushed_to_edge = (
                self.current_state == RobotState.ATK_STRIKE and
                (data.line[0] > self.TCRT_EDGE_TH and data.line[1] > self.TCRT_EDGE_TH) and
                (not data.isTargetLost and -10.0 <= data.enemy_angle <= 10.0) and
                (data.dist[0] < self.STRIKE_DIST)
            )
            if is_pushed_to_edge:
                pass
            elif self.current_state not in (RobotState.DEF_EDGE_AVOID, RobotState.DEF_LAST_STAND):
                if self.current_state == RobotState.ATK_STRIKE:
                    self.strike_edge_count += 1
                    if self.strike_edge_count >= 5:
                        self.edge_ignore_start = self.current_time
                        self.should_ignore_edge = True
                elif self.current_state not in (RobotState.ATK_LOCK, RobotState.ATK_DELAY_RUSH):
                    self.strike_edge_count = 0

                if not self.should_ignore_edge:
                    self._enter_state(RobotState.DEF_EDGE_AVOID)

        # ƯU TIÊN 4: Bị đâm mạnh
        elif (data.impactDetected and not is_self_jerk and
              self.current_state not in (RobotState.ATK_STRIKE, RobotState.ATK_LIFT,
                                         RobotState.DEF_REAR_GUARD, RobotState.DEF_SIDE_GUARD)):
            blind_hit = all(d > self.WARN_DIST for d in data.dist)
            side_hit  = (data.dist[3] < self.DIST_CLOSE or data.dist[4] < self.DIST_CLOSE)
            if blind_hit:
                self._enter_state(RobotState.DEF_REAR_GUARD)
            elif side_hit and self.current_state == RobotState.SEARCH_ENEMY:
                self._enter_state(RobotState.DEF_SIDE_GUARD)
            elif (data.dist[0] < self.DIST_CLOSE or
                  data.dist[1] < self.DIST_CLOSE or
                  data.dist[2] < self.DIST_CLOSE):
                self._enter_state(RobotState.ATK_STRIKE)

        return False

    def _enter_state(self, new_state):
        emergency_states = (
            RobotState.DEF_LAST_STAND,
            RobotState.DEF_EDGE_AVOID,
            RobotState.DEF_ANTI_LIFT,
            RobotState.REC_RECOVER,
            RobotState.CALIBRATION,
        )
        if new_state not in emergency_states:
            if (self.current_time - self.state_start_time) < self.MIN_STT_TIME:
                return False

        self.previous_state     = self.current_state
        self.current_state      = new_state
        self.state_start_time   = self.current_time
        self.state_just_entered = True
        return True

    def _get_mode_angle(self):
        """Tìm góc phổ biến nhất theo bucket ANGLE_BIN_RES (getModeAngle trong FSMTask.cpp)"""
        max_count = 0
        mode_val = 999.0
        buckets = [int(a / self.ANGLE_BIN_RES) for a in self.angle_histogram]
        for i in range(self.HIST_SIZE):
            if self.angle_histogram[i] == 999.0:
                continue
            count = sum(1 for j in range(self.HIST_SIZE) if buckets[j] == buckets[i])
            if count > max_count:
                max_count = count
                mode_val = self.angle_histogram[i]
        return mode_val

    def _run_current_state(self, lost_duration):
        s = self.current_state
        if s == RobotState.CALIBRATION:
            return [0, 0]
        if s == RobotState.IDLE:
            return self._state_idle()
        if s == RobotState.INIT_DELAY:
            return self._state_init_delay()
        if s == RobotState.ATK_FIRST_FLANK:
            return self._state_atk_first_flank()
        if s == RobotState.DEF_EDGE_AVOID:
            return self._state_def_edge_avoid()
        if s == RobotState.DEF_LAST_STAND:
            return self._state_def_last_stand()
        if s == RobotState.DEF_ANTI_LIFT:
            return self._state_def_anti_lift()
        if s == RobotState.DEF_SIDE_GUARD:
            return self._state_def_side_guard()
        if s == RobotState.DEF_REAR_GUARD:
            return self._state_def_rear_guard()
        if s == RobotState.SEARCH_ENEMY:
            return self._state_search_enemy()
        if s == RobotState.REC_RECOVER:
            return self._state_rec_recover()
        if s == RobotState.ATK_LOCK:
            return self._state_atk_lock(lost_duration)
        if s == RobotState.ATK_STRIKE:
            return self._state_atk_strike()
        if s == RobotState.ATK_STALEMATE_BRAKE:
            return self._state_atk_stalemate_brake()
        if s == RobotState.ATK_LIFT:
            return self._state_atk_lift()
        if s == RobotState.ATK_DELAY_RUSH:
            return self._state_atk_delay_rush()

        self._enter_state(RobotState.SEARCH_ENEMY)
        return [0, 0]

    # ==========================================================
    # STATE IMPLEMENTATIONS (1-1 với FSMTask.cpp)
    # ==========================================================
    def _state_idle(self):
        data = self.sys_data
        if self.state_just_entered:
            self.angle_histogram = [999.0] * self.HIST_SIZE
            self.hist_idx = 0
        self.has_first_flanked = False
        self.super_brake_count = 0
        self.forced_brake_count = 0
        self.has_confirmed_first_strike = False
        if not data.isTargetLost:
            self.angle_histogram[self.hist_idx] = data.enemy_angle
            self.hist_idx = (self.hist_idx + 1) % self.HIST_SIZE
        return [0, 0]

    def _state_init_delay(self):
        data = self.sys_data
        if not data.isTargetLost:
            self.angle_histogram[self.hist_idx] = data.enemy_angle
            self.hist_idx = (self.hist_idx + 1) % self.HIST_SIZE
        else:
            if all(d > self.DIST_BLIND for d in data.dist):
                self.angle_histogram[self.hist_idx] = 180.0
                self.hist_idx = (self.hist_idx + 1) % self.HIST_SIZE

        if (self.current_time - self.state_start_time) >= self.START_DELAY_MS:
            # Nếu start_delay_ms == 0 ở frame đầu, dùng ngay góc vừa ghi nhận
            target_angle = self._get_mode_angle()
            if target_angle == 999.0 and not data.isTargetLost:
                target_angle = data.enemy_angle

            # Đảm bảo không bị MIN_STT_TIME chặn chuyển state ngay đầu trận khi START_DELAY_MS < MIN_STT_TIME
            if self.START_DELAY_MS < self.MIN_STT_TIME:
                self.state_start_time = self.current_time - self.MIN_STT_TIME

            if not self.has_first_flanked and target_angle != 999.0:
                self.stored_first_angle = target_angle
                if self._enter_state(RobotState.ATK_FIRST_FLANK):
                    self.has_first_flanked = True
            elif data.dist[0] < self.CONF_ENY:
                self._enter_state(RobotState.ATK_LOCK)
            elif any(data.dist[i] < self.CONF_ENY for i in (1, 2, 3, 4)):
                self._enter_state(RobotState.ATK_LOCK)
            else:
                self._enter_state(RobotState.SEARCH_ENEMY)

        return [0, 0]

    def _state_atk_first_flank(self):
        ANGLE_UNKNOWN      = 999.0
        ANGLE_FRONT_TH     = 15.0
        ANGLE_DIAG_TH      = 60.0
        BLIND_TIME_MS      = 233.0
        TIME_PIVOT_45      = 60.0
        TIME_RUSH_BLIND    = 400.0
        TIME_RUSH_STRAIGHT = 350.0

        data = self.sys_data
        elapsed = self.current_time - self.state_start_time

        if self.state_just_entered:
            if self.stored_first_angle == ANGLE_UNKNOWN:
                self.flank_scenario = 4
            elif abs(self.stored_first_angle) <= ANGLE_FRONT_TH:
                self.flank_scenario = 1
                self.first_flank_turn_dir = 1 if np.random.rand() > 0.5 else -1
            elif abs(self.stored_first_angle) <= ANGLE_DIAG_TH:
                self.flank_scenario = 2
                self.first_flank_turn_dir = -1 if self.stored_first_angle < 0 else 1
            else:
                self.flank_scenario = 3
                self.first_flank_turn_dir = -1 if self.stored_first_angle < 0 else 1

        # 1. Global Safety Early Exit
        if data.edgeDetect and not self.should_ignore_edge:
            self._enter_state(RobotState.DEF_EDGE_AVOID)
            return None

        # 2. Trigger ngắt khẩn cấp sau BLIND_TIME_MS
        if elapsed > BLIND_TIME_MS:
            if data.dist[0] < 350:
                self._enter_state(RobotState.ATK_STRIKE)
                return None
            elif any(data.dist[i] < 450 for i in (1, 2, 3, 4)):
                self._enter_state(RobotState.ATK_LOCK)
                return None

        # 3. 4 kịch bản động học
        td = self.first_flank_turn_dir
        if self.flank_scenario in (1, 3):
            if elapsed < TIME_PIVOT_45:
                return [self.PWM_MAX * td, -self.PWM_MAX * td]
            elif elapsed < (TIME_PIVOT_45 + TIME_RUSH_STRAIGHT):
                return [self.PWM_MAX, self.PWM_MAX]
            else:
                self._enter_state(RobotState.ATK_LOCK)
                return None
        elif self.flank_scenario == 2:
            if elapsed < TIME_RUSH_BLIND:
                return [self.PWM_MAX, self.PWM_MAX]
            else:
                self._enter_state(RobotState.ATK_LOCK)
                return None
        else:
            self._enter_state(RobotState.SEARCH_ENEMY)
            return None

    def _state_def_edge_avoid(self):
        data = self.sys_data
        elapsed = self.current_time - self.state_start_time
        pwm_out = None

        if self.state_just_entered:
            self.edge_clear_time = 0.0
            self.edge_last_esc_l = 0
            self.edge_last_esc_r = 0

        ignore_front = data.pitch > self.PITCH_TH
        ignore_rear  = data.pitch < -self.PITCH_TH

        edge_FL = (not ignore_front) and (data.line[0] <= self.TCRT_EDGE_TH)
        edge_FR = (not ignore_front) and (data.line[1] <= self.TCRT_EDGE_TH)
        edge_BL = (not ignore_rear)  and (data.line[2] <= self.TCRT_EDGE_TH)
        edge_BR = (not ignore_rear)  and (data.line[3] <= self.TCRT_EDGE_TH)

        if data.edgeDetect:
            self.edge_clear_time = 0.0

            # CẤP ĐỘ 1: MATADOR DODGE (chỉ lùi né khi VẠCH TRƯỚC dẫm mép)
            if (edge_FL or edge_FR) and (data.dist[0] < self.WARN_DIST or data.closingFast):
                if edge_FL:
                    esc_l, esc_r = -self.PWM_MED, -self.PWM_MAX
                else:
                    esc_l, esc_r = -self.PWM_MAX, -self.PWM_MED
            # CẤP ĐỘ 2: Giẫm 3-4 mắt
            elif (edge_FL and edge_FR and edge_BL) or (edge_FL and edge_FR and edge_BR):
                esc_l, esc_r = -self.PWM_MAX, -self.PWM_MAX
            elif (edge_BL and edge_BR and edge_FL) or (edge_BL and edge_BR and edge_FR):
                esc_l, esc_r = self.PWM_MAX, self.PWM_MAX
            # CẤP ĐỘ 3: Thoát hiểm cơ bản (đúng từng cặp bánh như FSMTask.cpp)
            else:
                if   edge_FL and edge_FR: esc_l, esc_r = -self.PWM_MAX, -self.PWM_MAX
                elif edge_BL and edge_BR: esc_l, esc_r =  self.PWM_MAX,  self.PWM_MAX
                elif edge_FL and edge_BR: esc_l, esc_r = -self.PWM_MAX, -self.PWM_MED
                elif edge_FR and edge_BL: esc_l, esc_r = -self.PWM_MED, -self.PWM_MAX
                elif edge_FL:             esc_l, esc_r = -self.PWM_HIGH, -self.PWM_MAX
                elif edge_FR:             esc_l, esc_r = -self.PWM_MAX, -self.PWM_HIGH
                elif edge_BL:             esc_l, esc_r =  self.PWM_HIGH,  self.PWM_MAX
                elif edge_BR:             esc_l, esc_r =  self.PWM_MAX,  self.PWM_HIGH
                else:
                    # Đang trong 20ms hold (edgeDetect=True nhưng 4 mắt đều False):
                    # Giữ hướng né hợp lệ trước đó; tuyệt đối không fallback lùi full ga ra vực!
                    if self.edge_last_esc_l != 0 or self.edge_last_esc_r != 0:
                        esc_l, esc_r = self.edge_last_esc_l, self.edge_last_esc_r
                    elif data.dist[0] < self.WARN_DIST:
                        esc_l, esc_r = self.PWM_MAX, self.PWM_MAX
                    else:
                        esc_l, esc_r = 0, 0

            self.edge_last_esc_l = esc_l
            self.edge_last_esc_r = esc_r
            pwm_out = [esc_l, esc_r]
        else:
            if self.edge_clear_time == 0.0:
                self.edge_clear_time = self.current_time
            time_since_clear = self.current_time - self.edge_clear_time

            if data.dist[0] < self.WARN_DIST:
                # Chủ động tiến ngay cả khi _enter_state bị MIN_STT_TIME (50ms) trì hoãn
                self._enter_state(RobotState.ATK_STRIKE)
                return [self.PWM_MAX, self.PWM_MAX]

            if time_since_clear < 200.0:
                if self.edge_last_esc_l < self.edge_last_esc_r:
                    pwm_out = [-self.PWM_MAX, self.PWM_MAX]
                elif self.edge_last_esc_l > self.edge_last_esc_r:
                    pwm_out = [self.PWM_MAX, -self.PWM_MAX]
                else:
                    pwm_out = [self.PWM_MAX, -self.PWM_MAX]
            else:
                self._enter_state(RobotState.REC_RECOVER)

        # Ngắt khẩn cấp khi bị đâm trong lúc né vạch
        if elapsed > 80.0 and data.impactDetected:
            self._enter_state(RobotState.ATK_STRIKE)
            return pwm_out

        # Timeout chống kẹt
        if elapsed > 600.0:
            self._enter_state(RobotState.SEARCH_ENEMY)

        return pwm_out

    def _state_def_last_stand(self):
        data = self.sys_data

        if data.pitch < -self.PITCH_TH:
            pwm_out = [-self.PWM_MAX, -self.PWM_MAX]
        elif data.pitch > self.PITCH_TH:
            pwm_out = [self.PWM_MAX, self.PWM_MAX]
        elif data.roll < -self.PITCH_TH:
            pwm_out = [-self.PWM_LOW, -self.PWM_MAX]
        elif data.roll > self.PITCH_TH:
            pwm_out = [-self.PWM_MAX, -self.PWM_LOW]
        else:
            pwm_out = [-200, -200]

        if self.state_just_entered:
            self.last_stand_stable_time = 0.0

        if abs(data.pitch) <= 5.0 and abs(data.roll) <= 5.0 and not data.fallOut:
            if self.last_stand_stable_time == 0.0:
                self.last_stand_stable_time = self.current_time
            if (self.current_time - self.last_stand_stable_time) >= 100.0:
                self._enter_state(RobotState.REC_RECOVER)
                self.last_stand_stable_time = 0.0
        else:
            self.last_stand_stable_time = 0.0

        return pwm_out

    def _state_def_anti_lift(self):
        data = self.sys_data
        elapsed = self.current_time - self.state_start_time

        if self.state_just_entered:
            self.anti_lift_base_pwm = -self.PWM_MAX if data.liftedFront else self.PWM_MAX
            self.anti_lift_safe_time = 0.0

        escape_pwm = self.anti_lift_base_pwm

        # 1. Tự cứu mạng chống rớt đài oan
        if escape_pwm < 0 and (data.line[2] <= self.TCRT_EDGE_TH or data.line[3] <= self.TCRT_EDGE_TH):
            escape_pwm = self.PWM_MAX
        elif escape_pwm > 0 and (data.line[0] <= self.TCRT_EDGE_TH or data.line[1] <= self.TCRT_EDGE_TH):
            escape_pwm = -self.PWM_MAX

        # 2. Kịch bản thoát gầm cường độ cao (0-150ms, 150-500ms 50ms/pha 255 vs 100, >500ms vặn xoắn)
        if elapsed < 150.0:
            pwm_out = [escape_pwm, escape_pwm]
        elif elapsed < 500.0:
            phase = int((elapsed - 150.0) / 50.0) % 2
            weak_pwm = 100 if escape_pwm > 0 else -100
            pwm_out = [escape_pwm, weak_pwm] if phase == 0 else [weak_pwm, escape_pwm]
        else:
            pwm_out = [escape_pwm, -escape_pwm]

        # 3. Điều kiện thoát khi hạ sàn ổn định 150ms
        if not data.liftedFront and not data.liftedRear and abs(data.pitch) <= 5.0 and abs(data.roll) <= 5.0:
            if self.anti_lift_safe_time == 0.0:
                self.anti_lift_safe_time = self.current_time
            if (self.current_time - self.anti_lift_safe_time) > 150.0:
                self._enter_state(RobotState.REC_RECOVER)
                self.anti_lift_safe_time = 0.0
        else:
            self.anti_lift_safe_time = 0.0

        # 4. Timeout xuống LAST_STAND sau 800ms
        if elapsed > 800.0:
            self._enter_state(RobotState.DEF_LAST_STAND)

        return pwm_out

    def _state_def_side_guard(self):
        data = self.sys_data
        elapsed = self.current_time - self.state_start_time

        if self.state_just_entered:
            self.side_guard_turn_dir = -1 if (data.enemy_angle < 0.0 or data.dist[3] < data.dist[4]) else 1

        if data.edgeDetect and not self.should_ignore_edge:
            self._enter_state(RobotState.DEF_EDGE_AVOID)
            return None

        pwm_out = [self.PWM_MAX * self.side_guard_turn_dir, -self.PWM_MAX * self.side_guard_turn_dir]

        if data.dist[0] < self.WARN_DIST:
            self._enter_state(RobotState.ATK_STRIKE)
        elif elapsed > 400.0:
            self._enter_state(RobotState.SEARCH_ENEMY)

        return pwm_out

    def _state_def_rear_guard(self):
        data = self.sys_data
        elapsed = self.current_time - self.state_start_time

        if self.state_just_entered:
            self.rear_guard_turn_dir = -1 if data.enemy_angle < 0.0 else 1
            self.rear_guard_start_yaw = data.yaw

        # 1. Phản xạ sớm khi mắt trước thấy địch
        if data.dist[0] < self.WARN_DIST:
            self._enter_state(RobotState.ATK_LOCK)
            return None

        # 2. Pivot tại chỗ cho đến khi xoay đủ 180° theo Gyro Yaw liên tục
        if abs(data.yaw - self.rear_guard_start_yaw) < 180.0:
            if elapsed > 800.0:
                self._enter_state(RobotState.REC_RECOVER)
            return [self.PWM_MAX * self.rear_guard_turn_dir, -self.PWM_MAX * self.rear_guard_turn_dir]
        else:
            if any(data.dist[i] < self.CONF_ENY for i in (1, 2, 3, 4)):
                self._enter_state(RobotState.ATK_LOCK)
            else:
                self._enter_state(RobotState.SEARCH_ENEMY)
            return None

    def _state_search_enemy(self):
        data = self.sys_data
        elapsed = self.current_time - self.state_start_time

        if self.state_just_entered:
            self.search_dir = -1 if data.enemy_angle < 0.0 else 1

        # Phản xạ săn đuôi khi mù hoàn toàn
        if data.isTargetLost and self.previous_state != RobotState.DEF_REAR_GUARD:
            if self.previous_state in (RobotState.ATK_LOCK, RobotState.ATK_STRIKE):
                self._enter_state(RobotState.DEF_REAR_GUARD)
                return None
            elif elapsed > 150.0:
                self._enter_state(RobotState.DEF_REAR_GUARD)
                return None

        # Quét xoay ốc
        if elapsed < 600.0:
            pwm_out = [150 * self.search_dir, -150 * self.search_dir]
        elif elapsed < 1500.0:
            pwm_out = [200 * self.search_dir, 50 * self.search_dir]
        else:
            self.search_dir = -self.search_dir
            self.state_start_time = self.current_time
            pwm_out = None

        # Tìm thấy mục tiêu trước mặt
        if data.dist[0] < self.CONF_ENY:
            if any(data.dist[i] < self.WARN_DIST for i in (1, 2, 3, 4)):
                self._enter_state(RobotState.ATK_LOCK)
            elif data.dist[0] <= self.WARN_DIST or data.closingFast:
                self._enter_state(RobotState.ATK_STRIKE)
            else:
                self._enter_state(RobotState.ATK_LOCK)

        return pwm_out

    def _state_rec_recover(self):
        data = self.sys_data
        elapsed = self.current_time - self.state_start_time

        if self.state_just_entered:
            if data.isTargetLost:
                self.recover_turn_dir = 1 if np.random.rand() > 0.5 else -1
            else:
                self.recover_turn_dir = -1 if data.enemy_angle < 0.0 else 1

        # 1. Early Exit 1: Bị đâm -> bật lại STRIKE
        if elapsed > 50.0 and data.impactDetected:
            self._enter_state(RobotState.ATK_STRIKE)
            return None

        # 2. Early Exit 2: Đạp vạch -> AVOID
        if data.edgeDetect and not self.should_ignore_edge:
            self._enter_state(RobotState.DEF_EDGE_AVOID)
            return None

        # 3. Early Exit 3: Thấy địch sau 50ms -> LOCK
        if elapsed > 50.0:
            if data.dist[0] < self.WARN_DIST:
                self._enter_state(RobotState.ATK_LOCK)
                return None
            elif any(data.dist[i] < self.WARN_DIST for i in (1, 2, 3, 4)):
                self._enter_state(RobotState.ATK_LOCK)
                return None

        # 4. Early Exit 4: Mù sau 150ms -> REAR_GUARD
        if elapsed > 150.0 and data.isTargetLost:
            self._enter_state(RobotState.DEF_REAR_GUARD)
            return None

        # 5. Kinematics bám đuổi
        pwm_out = None
        if elapsed < 150.0:
            pwm_out = [self.PWM_MAX * self.recover_turn_dir, -self.PWM_MAX * self.recover_turn_dir]
        elif elapsed < self.MAX_RECOVER_TIME:
            if self.recover_turn_dir == 1:
                pwm_out = [self.PWM_MAX, self.PWM_MED]
            else:
                pwm_out = [self.PWM_MED, self.PWM_MAX]

        # 6. Timeout dự phòng
        if elapsed >= self.MAX_RECOVER_TIME:
            self._enter_state(RobotState.SEARCH_ENEMY)

        return pwm_out

    def _state_atk_lock(self, lost_duration):
        data = self.sys_data
        elapsed = self.current_time - self.state_start_time

        if self.state_just_entered:
            self.stalemate_cycles = 0

        # Mất dấu chớp nhoáng (< 200ms): giữ nguyên lệnh motor trước đó (như `break;` trong C++)
        if data.isTargetLost:
            if lost_duration < 200.0:
                return None
            self.lock_retries += 1
            if self.lock_retries >= self.MAX_LOCK_RETRIES:
                self._enter_state(RobotState.SEARCH_ENEMY)
                self.lock_retries = 0
            else:
                self.state_start_time = self.current_time
            return [0, 0]

        # Thoát khẩn cấp khi góc quá gắt (> 60°)
        if abs(data.enemy_angle) > 60.0:
            if data.dist[3] < self.WARN_DIST or data.dist[4] < self.WARN_DIST:
                self._enter_state(RobotState.DEF_SIDE_GUARD)
            else:
                self._enter_state(RobotState.SEARCH_ENEMY)
            return None

        # Điều hướng mục tiêu vào chính diện (KP_STEERING = 7.5, PWM_TURN_MIN = 130, PWM_HIGH = 220)
        err_angle = data.enemy_angle
        if abs(err_angle) <= self.ANGLE_TIGHT:
            pwm_out = [self.PWM_HIGH, self.PWM_HIGH]
        else:
            turn_pwm = int(_constrain(abs(err_angle) * self.KP_STEERING, self.PWM_TURN_MIN, self.PWM_HIGH))
            forward_pwm = self.PWM_MED if abs(err_angle) < self.ANGLE_FLANK else 0
            if err_angle > 0.0:
                pwm_out = [forward_pwm + turn_pwm, forward_pwm - turn_pwm]
            else:
                pwm_out = [forward_pwm - turn_pwm, forward_pwm + turn_pwm]

        # Phát hiện bế tắc: địch sát mặt nhưng không tiến triển
        if data.dist[0] < 150 and abs(data.v_e) < 50.0 and elapsed > 500.0:
            self._enter_state(RobotState.ATK_STRIKE)
            return pwm_out

        # Tính toán khoảng cách tấn công động
        dynamic_strike_dist = self.STRIKE_DIST
        if data.closingFast:
            dynamic_strike_dist = 650
        elif data.v_e < 50.0:
            dynamic_strike_dist = 350

        # Kiểm tra điều kiện ra đòn
        is_exposing_corner = (
            data.dist[0] < self.DIST_CORNER_SCAN_MAX and
            data.dist[1] > data.dist[0] + self.TOF_SLID_MISMATCH_TH and
            data.dist[2] > data.dist[0] + self.TOF_SLID_MISMATCH_TH
        )

        is_ready_to_strike = (
            (data.dist[0] < dynamic_strike_dist and abs(err_angle) <= self.ANGLE_WIDE) or
            is_exposing_corner
        )

        if is_ready_to_strike and not data.sideDanger:
            if data.closingFast:
                self._enter_state(RobotState.ATK_DELAY_RUSH)
                self.lock_retries = 0
            else:
                if self.failed_strike_count >= 2 or self.lock_retries >= 2:
                    if abs(data.v_e) < 50.0:
                        self._enter_state(RobotState.REC_RECOVER)
                    else:
                        self._enter_state(RobotState.ATK_STRIKE)
                    self.failed_strike_count = 0
                    self.lock_retries = 0
                else:
                    self._enter_state(RobotState.ATK_STRIKE)
                    self.lock_retries = 0

        if data.dist[0] >= self.CONF_ENY and (data.dist[3] < self.CONF_ENY or data.dist[4] < self.CONF_ENY):
            self._enter_state(RobotState.REC_RECOVER)
            return pwm_out

        if data.edgeDetect and not self.should_ignore_edge and data.dist[0] < self.WARN_DIST:
            self._enter_state(RobotState.DEF_EDGE_AVOID)
            return pwm_out

        # Timeout ATK_LOCK_TIME (250ms)
        if elapsed > self.ATK_LOCK_TIME:
            if data.dist[0] < self.CONF_ENY:
                self._enter_state(RobotState.ATK_STRIKE)
            else:
                self._enter_state(RobotState.SEARCH_ENEMY)
            self.lock_retries = 0

        return pwm_out

    def _state_atk_strike(self):
        data = self.sys_data
        elapsed = self.current_time - self.state_start_time
        REAR_SAFE_TIMEOUT = 150.0

        # Reset toàn bộ cờ nội bộ TRƯỚC khi kiểm tra Anchor Brake (giống FSMTask.cpp)
        if self.state_just_entered:
            self.abs_strike_start    = self.current_time
            self.pushed_back_start   = 0.0
            self.continuous_vx_start = 0.0
            self.edge_anchor_active  = False
            self.rear_safe_timer     = 0.0

        # ANCHOR BRAKE TẠI MÉP VỰC (WORM GEAR LOCK)
        rear_on_edge = (
            (data.line[2] <= self.TCRT_EDGE_TH or data.line[3] <= self.TCRT_EDGE_TH) and
            (not data.isTargetLost and -10.0 <= data.enemy_angle <= 10.0) and
            (data.dist[0] < self.STRIKE_DIST)
        )

        if rear_on_edge:
            self.edge_anchor_active = True
            self.rear_safe_timer = 0.0

        if self.edge_anchor_active:
            if not rear_on_edge:
                if self.rear_safe_timer == 0.0:
                    self.rear_safe_timer = self.current_time
                if (self.current_time - self.rear_safe_timer) >= REAR_SAFE_TIMEOUT:
                    self.edge_anchor_active = False
            return [0, 0]

        # Chuyển sang ATK_LIFT nếu đã bế được địch lên lưỡi ủi
        if data.liftDetected:
            self._enter_state(RobotState.ATK_LIFT)
            return None

        abs_elapsed = self.current_time - self.abs_strike_start

        # 0. Theo dõi bị đẩy lùi thực tế bằng IMU (imu_v_x < -50 mm/s liên tục > 100ms)
        if data.imu_v_x < -50.0:
            if self.pushed_back_start == 0.0:
                self.pushed_back_start = self.current_time
        else:
            self.pushed_back_start = 0.0

        if self.pushed_back_start > 0.0 and (self.current_time - self.pushed_back_start) > 100.0:
            self.forced_brake_count += 1
            self._enter_state(RobotState.ATK_STALEMATE_BRAKE)
            return None

        if not self.has_confirmed_first_strike:
            if data.impactDetected or data.accelX < -0.15:
                self.has_confirmed_first_strike = True
                self.abs_strike_start = self.current_time
                abs_elapsed = 0.0
            elif elapsed > 7000.0:
                self.has_confirmed_first_strike = True
                self.abs_strike_start = self.current_time
                abs_elapsed = 0.0
            else:
                abs_elapsed = 0.0
                if data.isTargetLost and elapsed > 1500.0:
                    self.has_confirmed_first_strike = True
                    self._enter_state(RobotState.SEARCH_ENEMY)
                    return None

        # Timeout 3s giật nhả thoát đè
        if abs_elapsed > 3000.0:
            if abs_elapsed < 4100.0:
                return [-self.PWM_MAX, -self.PWM_MAX]
            elif abs_elapsed < 4200.0:
                return [self.PWM_MAX, self.PWM_MAX]
            else:
                self.forced_brake_count += 1
                self._enter_state(RobotState.ATK_STALEMATE_BRAKE)
                return None

        # 1. Ngắt đòn khi mất dấu > 80ms
        if data.isTargetLost and elapsed > 80.0:
            self._enter_state(RobotState.DEF_REAR_GUARD)
            return None

        # 2. High-Torque Active Homing
        err_angle = data.enemy_angle
        if abs(err_angle) <= 7.0:
            pwm_out = [self.PWM_MAX, self.PWM_MAX]
        else:
            steer = int(_constrain(abs(err_angle) * 4.5, 0.0, 185.0))
            if err_angle > 0.0:
                pwm_out = [self.PWM_MAX, self.PWM_MAX - steer]
            else:
                pwm_out = [self.PWM_MAX - steer, self.PWM_MAX]

        # 3. Cửa sổ trượt góc (> 45° sau 200ms)
        if elapsed > 200.0:
            if abs(err_angle) > 45.0:
                if data.dist[0] < self.STRIKE_DIST:
                    self.forced_brake_count += 1
                    self._enter_state(RobotState.ATK_STALEMATE_BRAKE)
                else:
                    self._enter_state(RobotState.ATK_LOCK)
                    self.failed_strike_count += 1
                return pwm_out

        # 3.8 Đòn cày xoắn chẻ nêm áp sát (Aggressive Offensive Grind)
        if data.dist[0] < self.DIST_CLOSE and (data.pitch > 2.5 or data.accelX < -0.2) and data.pitch < self.PITCH_TH:
            inner_grind_pwm = self.PWM_PIVOT if abs(err_angle) > 30.0 else 75
            if data.enemy_angle > 0.0:
                return [self.PWM_MAX, inner_grind_pwm]
            else:
                return [inner_grind_pwm, self.PWM_MAX]

        # Tracking đà tiến thực tế từ IMU (imu_v_x > 150 mm/s)
        if data.imu_v_x > 150.0:
            if self.continuous_vx_start == 0.0:
                self.continuous_vx_start = self.current_time
        else:
            self.continuous_vx_start = 0.0

        # Timeout bế tắc 1200ms
        if elapsed > 1200.0:
            has_continuous_vx = (
                self.continuous_vx_start > 0.0 and
                (self.current_time - self.continuous_vx_start) > 150.0
            )
            if has_continuous_vx or data.accelX > 0.1:
                self.state_start_time = self.current_time - 500.0
            else:
                if data.v_e < 50.0:
                    self.failed_strike_count += 1
                self.forced_brake_count += 1
                self._enter_state(RobotState.ATK_STALEMATE_BRAKE)

        return pwm_out

    def _state_atk_stalemate_brake(self):
        data = self.sys_data
        elapsed = self.current_time - self.state_start_time
        pwm_out = [0, 0]

        if self.state_just_entered:
            if self.forced_brake_count >= 4:
                self.is_super_brake = True
                self.forced_brake_count = 0
                self.super_brake_count += 1
                self.is_ultra_brake = (self.super_brake_count >= 4)
            else:
                self.is_super_brake = False
                self.is_ultra_brake = False

        # Xả lực ép sớm nếu phanh vẫn bị cày lùi mạnh (áp dụng cho cả Normal / Super / Ultra)
        if data.accelX < -0.4 and elapsed > 100.0:
            self._enter_state(RobotState.ATK_STRIKE)
            return pwm_out

        current_brake_target = 30000.0 if self.is_ultra_brake else (1500.0 if self.is_super_brake else 250.0)

        if elapsed >= current_brake_target:
            if self.is_ultra_brake:
                self.super_brake_count = 0
                self._enter_state(RobotState.ATK_STRIKE)
            elif self.is_super_brake:
                self._enter_state(RobotState.ATK_STRIKE)
            else:
                if data.dist[0] <= self.WARN_DIST and abs(data.enemy_angle) <= 15.0:
                    self.stalemate_cycles += 1
                    if self.stalemate_cycles >= 2:
                        self.stalemate_cycles = 0
                    self._enter_state(RobotState.ATK_STRIKE)
                else:
                    self.stalemate_cycles = 0
                    self._enter_state(RobotState.ATK_LOCK)

        return pwm_out

    def _state_atk_lift(self):
        self.forced_brake_count = 0
        self.super_brake_count = 0
        data = self.sys_data
        elapsed = self.current_time - self.state_start_time
        pwm_out = [self.PWM_MAX, self.PWM_MAX]

        if data.edgeDetect and not self.should_ignore_edge:
            self._enter_state(RobotState.DEF_EDGE_AVOID)
            return pwm_out

        if (not data.liftDetected) or elapsed > 2000.0:
            if data.dist[0] < self.WARN_DIST:
                self._enter_state(RobotState.ATK_STRIKE)
            else:
                self._enter_state(RobotState.SEARCH_ENEMY)

        return pwm_out

    def _state_atk_delay_rush(self):
        data = self.sys_data
        elapsed = self.current_time - self.state_start_time
        pwm_out = [80, 80]

        if data.dist[0] <= 150 or data.accelX < -0.2 or data.impactDetected:
            self._enter_state(RobotState.ATK_STRIKE)
        elif abs(data.enemy_angle) > 20.0:
            self._enter_state(RobotState.ATK_LOCK)
        elif data.v_e <= 100.0:
            self._enter_state(RobotState.ATK_STRIKE)
        elif elapsed > 600.0:
            self._enter_state(RobotState.ATK_STRIKE)

        return pwm_out

    # ==========================================================
    # MOTOR CONTROL (Mirror 1-1 từ MotorControl.cpp)
    # ==========================================================
    def _apply_deadtime(self, speed, side):
        DEADTIME_MS = 12.0
        now = self.current_time
        req_sign = 1 if speed > 0 else (-1 if speed < 0 else 0)

        if side == "L":
            last_sign      = self.last_left_sign
            deadtime_start = self.left_deadtime_start
            zero_start     = self.left_zero_start
            in_deadtime    = self.left_in_deadtime
        else:
            last_sign      = self.last_right_sign
            deadtime_start = self.right_deadtime_start
            zero_start     = self.right_zero_start
            in_deadtime    = self.right_in_deadtime

        out = speed
        if in_deadtime:
            if (now - deadtime_start) < DEADTIME_MS:
                out = 0
            else:
                in_deadtime = False
                last_sign = req_sign
                zero_start = now if req_sign == 0 else 0.0
                out = speed
        elif req_sign == 0:
            if zero_start == 0.0:
                zero_start = now
            if (now - zero_start) >= DEADTIME_MS:
                last_sign = 0
            out = 0
        else:
            zero_start = 0.0
            if last_sign != 0 and req_sign != last_sign:
                in_deadtime = True
                deadtime_start = now
                out = 0
            else:
                last_sign = req_sign
                out = speed

        if side == "L":
            self.last_left_sign      = last_sign
            self.left_deadtime_start = deadtime_start
            self.left_zero_start     = zero_start
            self.left_in_deadtime    = in_deadtime
        else:
            self.last_right_sign      = last_sign
            self.right_deadtime_start = deadtime_start
            self.right_zero_start     = zero_start
            self.right_in_deadtime    = in_deadtime

        return out

    def _set_motors(self, left_speed, right_speed, bypass_ramp=False):
        left_speed  = int(_constrain(left_speed, -self.PWM_MAX, self.PWM_MAX))
        right_speed = int(_constrain(right_speed, -self.PWM_MAX, self.PWM_MAX))

        # 1 & 2. Deadtime 12ms bảo vệ cầu H khi đảo chiều gắt
        left_speed  = self._apply_deadtime(left_speed, "L")
        right_speed = self._apply_deadtime(right_speed, "R")

        # 3. Traction Control (smartRamp 3 PWM/ms, bỏ qua khi đang Kickstart)
        dt = self.current_time - self.last_ramp_time
        self.last_ramp_time = self.current_time
        if dt > 50.0 or dt <= 0.0:
            dt = 5.0
        max_step = int(dt * 3.0)

        def smart_ramp(target, current, step):
            if target == 0 or (target > 0 and current < 0) or (target < 0 and current > 0):
                return target
            if target > 0 and target > current:
                return min(target, current + step)
            if target < 0 and target < current:
                return max(target, current - step)
            return target

        if not bypass_ramp:
            left_speed  = smart_ramp(left_speed, self.current_pwm_L, max_step)
            right_speed = smart_ramp(right_speed, self.current_pwm_R, max_step)

        self.current_pwm_L = left_speed
        self.current_pwm_R = right_speed

        # Convert sang Action [-1, 1] của SumoEnv (bù trừ đảo chiều kênh l_raw/r_raw)
        pwm_l_norm = float(np.clip(left_speed / 255.0, -1.0, 1.0))
        pwm_r_norm = float(np.clip(right_speed / 255.0, -1.0, 1.0))
        thrust = (pwm_l_norm + pwm_r_norm) / 2.0
        pivot  = (pwm_r_norm - pwm_l_norm) / 2.0
        return [thrust, pivot]

    def _drive_bot(self, left_speed, right_speed):
        KICKSTART_MS        = 15.0
        SLOW_TURN_THRESHOLD = 120
        KICK_PWM            = 220

        elapsed_in_state = self.current_time - self.state_start_time
        kickstart_active = False

        if elapsed_in_state < KICKSTART_MS:
            if 0 < abs(left_speed) < SLOW_TURN_THRESHOLD:
                left_speed = KICK_PWM if left_speed > 0 else -KICK_PWM
                kickstart_active = True
            if 0 < abs(right_speed) < SLOW_TURN_THRESHOLD:
                right_speed = KICK_PWM if right_speed > 0 else -KICK_PWM
                kickstart_active = True

        action = self._set_motors(left_speed, right_speed, bypass_ramp=kickstart_active)

        clamped_L = int(_constrain(left_speed, -self.PWM_MAX, self.PWM_MAX))
        clamped_R = int(_constrain(right_speed, -self.PWM_MAX, self.PWM_MAX))
        self.active_pwm = int((clamped_L + clamped_R) / 2)
        return action
