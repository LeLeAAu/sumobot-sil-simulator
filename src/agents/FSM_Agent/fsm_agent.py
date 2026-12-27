"""
==============================================================================
CHÚ Ý VỀ HỆ TRỤC TỌA ĐỘ VÀ ÁNH XẠ (MAPPING) TỪ MÔ PHỎNG SANG FSM C++
1. Hướng quay (Kinematics): 
   - Pygame/SumoEnv: CCW (+) là rẽ Trái, CW (-) là rẽ Phải.
   - Do SumoEnv nhận nhầm Right-PWM thành Left-PWM, `_convert_pwm_to_action` 
     đã đảo công thức Pivot (Positive = Rẽ Trái) để bù trừ lỗi này.

2. Cảm biến lề (TCRT5000 Edge):
   - SumoEnv trả về mảng 4 góc: [RR, FR, FL, RL].
   - FSMAgent phải map tay vào các biến `rr, fr, fl, rl` cho khớp với logic C++.

3. Cảm biến khoảng cách (Distance):
   - C++ FSM dùng `dist[3]`: [0: Trái, 1: Giữa, 2: Phải].
   - SumoEnv trả về 5 tia: [R(-90), FR(-45), F(0), FL(+45), L(+90)].
   - Đã được xử lý ở `_run_sensor_task` để đồng bộ với góc độ âm/dương của C++:
     (Âm = Trái, Dương = Phải).
==============================================================================
"""

import math
import numpy as np
from src.env.config import AI_HZ, ROTATE_SPEED, STEPS_PER_AI, V_MAX_MPS, SENSOR_MAX_DIST_M


class RobotState:
    """Định nghĩa hệt như enum RobotState trong Config.h"""
    IDLE                = 0
    INIT_DELAY          = 1
    ATK_STRIKE          = 2
    ATK_LIFT            = 3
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
    ATK_FIRST_FLANK     = 17

    _NAMES = {
        0: "IDLE",                1: "INIT_DELAY",
        2: "ATK_STRIKE",          3: "ATK_LIFT",
                                  5: "ATK_DELAY_RUSH",
        6: "ATK_LOCK",            7: "ATK_STALEMATE_BRAKE",
        8: "DEF_ANTI_PUSH",       9: "DEF_SIDE_GUARD",
        10: "DEF_REAR_GUARD",    11: "DEF_EDGE_AVOID",
        12: "DEF_ANTI_LIFT",     13: "DEF_LAST_STAND",
        14: "REC_RECOVER",       15: "SEARCH_ENEMY",
        16: "CALIBRATION",       17: "FIRST_FLANK",
    }

    @classmethod
    def name(cls, state_int):
        return cls._NAMES.get(state_int, f"STATE_{state_int}")


class SystemData:
    """Mô phỏng struct SystemData từ Config.h"""
    def __init__(self):
        # Sensor readings (normalized 0..1)
        self.dist = [1.0] * 5   # 5 ToF sensors: [-90,-45,0,45,90]
        self.line = [0.0] * 4   # 4 TCRT edge:   [RR, FR, FL, RL]

        # IMU (degrees / normalized)
        self.pitch   = 0.0
        self.roll    = 0.0
        self.accelX  = 0.0
        self.accelY  = 0.0
        self.yaw = 0.0
        self.imu_v_x = 0.0  # Estimated IMU velocity (mm/s)

        # Kinematics
        self.enemy_angle = 0.0  # degrees, pos=left, neg=right (matching C++)
        self.v_0         = 0.0  # own forward speed (normalized)
        self.v_e         = 0.0  # estimated enemy closing speed

        # Boolean flags
        self.closingFast    = False
        self.flkPossible    = False
        self.fallOut        = False
        self.liftDetected   = False
        self.impactDetected = False
        self.sideDanger     = False
        self.edgeDetect     = False
        self.isTargetLost   = True
        self.liftedFront    = False
        self.liftedRear     = False
        self.beingLifted    = False
        self.hardwareFailure = False
        
        # ---- FSM Memories (Từ các biến static trong C++) ----
        self.failed_strike_count = 0
        self.lock_retries = 0
        self.stalemate_cycles = 0
        self.target_lost_start_time = 0
        self.clean_edge_time = 0
        self.dodge_dir = 1
        self.turn_dir = 1
        self.esc_l = -255  # Default: full reverse (equivalent to -PWM_MAX)
        self.esc_r = -255


# ============================================================
# Observation layout (OBS_SIZE = 16):
#   [0]  v_fwd   (normalized -1..1)
#   [1]  omega   (normalized -1..1)
#   [2]  accel_x (normalized -1..1,  MAX_ACCEL_OBS = 10G)
#   [3]  accel_y (normalized -1..1,  MAX_ACCEL_OBS = 10G)
#   [4]  pitch   (normalized -1..1 = -90..90°)
#   [5]  roll    (normalized -1..1 = -90..90°)
#   [6]  impact  (0 or 1)
#   [7]  sensor[-90°]   (0=contact, 1=nothing)
#   [8]  sensor[-45°]
#   [9]  sensor[0°]     (front)
#   [10] sensor[45°]
#   [11] sensor[90°]
#   [12] edge_RR        (0=safe, 1=danger)
#   [13] edge_FR
#   [14] edge_FL
#   [15] edge_RL
# ============================================================


class FSMAgent:
    def __init__(self):
        # ---- Thresholds (đơn vị: cm, tương ứng với dist đã quy đổi ×80) ----
        self.CONF_ENY    = 79   # cm — Bắt được mục tiêu (bao trọn dải 80cm)
        self.WARN_DIST   = 55   # cm — Vùng cảnh báo nguy hiểm (~550mm)
        self.STRIKE_DIST = 45   # cm — Ngưỡng lao vào tấn công (~450mm)
        self.DIST_CLOSE  = 30   # cm — Vùng tiếp xúc gần (~300mm)
        self.DIST_CORNER_SCAN_MAX = 15.0  # cm — Địch vào tầm 150mm mới đủ điều kiện check hình học
        self.TOF_SLID_MISMATCH_TH = 9.0   # cm — Lệch > 90mm nghĩa là d1/d2 đã trượt hoàn toàn ra không khí
        self.PITCH_TH = 12.0              # Ngưỡng pitch (độ) cho lật và che mắt TCRT

        # ---- PWM ----
        self.PWM_MAX         = 255
        self.PWM_STRIKE_HOLD = 240
        self.PWM_HIGH        = 220
        self.PWM_JIGGLE      = 197
        self.PWM_MED         = 170
        self.PWM_LOW         = 150
        self.PWM_TURN_MIN    = 130
        self.PWM_PIVOT       = 50

        self.KP_STEERING     = 7.5

        # ---- Timing ----
        self.DT_MS = 1000.0 / AI_HZ  # AI Frequency Tick duration in ms
        self.TIMEOUT_MAX = 500

        # ---- History Buffer for VL53L1X ToF delay simulation ----
        self.observation_history = []

        # ---- First Flank controls ----
        self.has_first_flanked = False
        self.stored_first_angle = 0.0
        self.flank_scenario = 0
        self.first_flank_turn_dir = 1

        # ---- Stalemate / Push-back controls ----
        self.forced_brake_count = 0
        self.super_brake_count = 0
        self.is_super_brake = False
        self.is_ultra_brake = False

        # ---- FSM state ----
        self.current_state       = RobotState.INIT_DELAY
        self.previous_state      = RobotState.IDLE
        self.state_start_time    = 0
        self.abs_strike_start    = 0
        self.current_time        = 0
        self.state_just_entered  = True
        self._last_executed_state = None  # C++ pattern: detect entry bằng cách so sánh state trước/sau

        # ---- Internal memory ----
        self.sys_data    = SystemData()
        self.search_dir  = 1
        self.prev_d = 8190.0
        self.real_v_e = 0.0
        self.real_closingFast = False
        self.fast_trigger_time = 0
        self.last_kinematic_time = 0
        self.estimated_vx = 0.0

        # ---- FSM Memories (mirrors static vars in C++ FSMTask) ----
        self.failed_strike_count    = 0
        self.lock_retries           = 0
        self.stalemate_cycles       = 0
        self.target_lost_start_time = 0
        self.clean_edge_time        = 0
        self.side_danger_start_time = 0
        self.flk_start_time         = 0
        self.dodge_dir              = 1
        self.turn_dir               = 1
        self.enemy_is_dangerously_close = False
        self.esc_l                  = -self.PWM_MAX
        self.esc_r                  = -self.PWM_MAX
        self.has_confirmed_first_strike = False
        self.strike_edge_count      = 0
        self.edge_ignore_start      = 0
        self.should_ignore_edge     = False
        self.edge_avoid_clear_time  = 0
        self.edge_avoid_last_esc_l  = 0
        self.edge_avoid_last_esc_r  = 0

        # ---- Traction Control Memories ----
        self.current_pwm_L          = 0
        self.current_pwm_R          = 0

        # Dynamic memory attributes reset
        self.ema_horizontal_accel   = 0.0
        self.side_turn_left         = True
        self.safe_ground_time       = 0
        self.last_stand_stable_time = 0
        self.lift_front_start_time  = 0
        self.lift_rear_start_time   = 0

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
        """Trả về tên state dạng string để renderer hiển thị"""
        return RobotState.name(self.current_state)

    # ----------------------------------------------------------
    def reset(self):
        """Gọi trước mỗi ván mới"""
        self.__init__()

    # ==========================================================
    # PUBLIC API
    # ==========================================================
    def select_action(self, observation):
        self.current_time += self.DT_MS

        # Lưu trữ observation vào lịch sử
        self.observation_history.append(np.copy(observation))

        # Số lượng frame trễ tương ứng với 33ms timing budget của VL53L1X
        delay_frames = int(round(33.0 / self.DT_MS))

        # Trích xuất và trì hoãn dữ liệu ToF (chỉ số 7..11 trong obs 16 phần tử)
        delayed_obs = np.copy(observation)
        if len(self.observation_history) > delay_frames:
            hist_obs = self.observation_history[-delay_frames - 1]
            delayed_obs[7:12] = hist_obs[7:12]
            # Giới hạn dung lượng hàng đợi
            self.observation_history = self.observation_history[-delay_frames - 2:]

        self._run_sensor_task(delayed_obs)
        self._check_global_safety()

        # ---- Entry detection (C++ last_processed_state pattern) ----
        # state_just_entered = True ngay và chỉ ngay frame đầu tiên chạy state mới.
        # Việc chuyển state có thể xảy ra trong _check_global_safety() (frame hiện tại)
        # hoặc trong _run_current_state() (frame trước) — cả hai đều được detect đúng.
        self.state_just_entered   = (self.current_state != self._last_executed_state)
        self._last_executed_state = self.current_state

        action_pwm = self._run_current_state()
        return self._convert_pwm_to_action(action_pwm)

    # ==========================================================
    # CORE 0 – SENSOR TASK
    # ==========================================================
    def _run_sensor_task(self, obs):
        data = self.sys_data

        # --- 1. Parse raw observation ---
        max_dist_cm = SENSOR_MAX_DIST_M * 100.0
        data.dist = [float(obs[7 + k]) * max_dist_cm for k in range(5)]  # 5 ToF → cm
        data.line = [float(obs[12 + k]) for k in range(4)]   # 4 edge (0/1)
        data.pitch  = float(obs[4]) * 90.0   # restore degrees
        data.roll   = float(obs[5]) * 90.0
        data.accelX = float(obs[2])
        data.accelY = float(obs[3])
        # Quy đổi v_0 từ normalized sang m/s theo V_MAX_MPS thực tế của cấu hình
        data.v_0    = float(obs[0]) * V_MAX_MPS
        
        # Tích phân tương đối góc Yaw từ vận tốc góc Gyro (omega là rad/physics_tick → nhân STEPS_PER_AI)
        omega_deg_ai_step = math.degrees(float(obs[1]) * ROTATE_SPEED) * STEPS_PER_AI
        data.yaw    = (data.yaw + omega_deg_ai_step + 180) % 360 - 180
        # Sửa lỗi map ngược trục X của cảm biến quang học:
        # Sumo Env gửi về: [-90(R), -45(FR), 0(F), +45(FL), +90(L)]
        # Nhưng C++ FSM ngầm định: Âm = Trái (Left), Dương = Phải (Right).
        s_ll    = data.dist[4]   # LEFT (+90 trong Env)
        s_left  = data.dist[3]   # FRONT LEFT (+45 trong Env)
        s_front = data.dist[2]   # FRONT  (0)
        s_right = data.dist[1]   # FRONT RIGHT (-45 trong Env)
        s_rr    = data.dist[0]   # RIGHT (-90 trong Env)

        # Ước lượng góc địch bằng thuật toán trung bình có trọng số lượng giác giống hệt cpp
        sum_x = 0.0
        sum_y = 0.0
        sum_weights = 0.0
        # Lookup tables theo thứ tự cảm biến Python: [s_rr (Right_Flank), s_right (Front-Right), s_front (Front), s_left (Front-Left), s_ll (Left-Flank)]
        # Map về đúng hệ quy chiếu C++: Left = Âm (-), Right = Dương (+)
        SENSOR_SIN = [1.0, 0.7071, 0.0, -0.7071, -1.0]
        SENSOR_COS = [0.0, 0.7071, 1.0, 0.7071, 0.0]
        
        for i in range(5):
            if data.dist[i] < self.CONF_ENY:
                d_mm = data.dist[i] * 10.0  # cm → mm (dist đã là cm, ×10 để ra mm)
                d_val = 1.0 if d_mm < 1.0 else d_mm
                weight = 1000000.0 / (d_val * d_val)
                sum_x += SENSOR_SIN[i] * weight
                sum_y += SENSOR_COS[i] * weight
                sum_weights += weight
                
        if sum_weights > 0.0:
            data.enemy_angle = math.degrees(math.atan2(sum_x, sum_y))

        # Cập nhật cờ mất mục tiêu trước khi tính vận tốc tiếp cận v_e
        data.isTargetLost = all(dist_cm >= self.CONF_ENY for dist_cm in data.dist)

        # Kinematic calculations (matching SensorTask.cpp)
        # d is closest distance in mm
        d = min(data.dist) * 10.0  # cm -> mm
        dt_seconds = 1.0 / AI_HZ
        
        if not data.isTargetLost and self.prev_d < 8190.0:
            delta_d = d - self.prev_d
            # Lọc Deadband (V_DEADBAND_MM = 5.0)
            if abs(delta_d) <= 5.0:
                delta_d = 0.0
            
            v_raw = -delta_d / dt_seconds  # mm/s: Positive = closing
            
            # EMA filter (V_EMA_ALPHA = 0.25)
            self.real_v_e = (0.25 * v_raw) + (0.75 * self.real_v_e)
            
            # Phân loại closingFast
            if self.real_v_e > 450.0:
                self.real_closingFast = True
                self.fast_trigger_time = self.current_time
            elif self.real_v_e < 350.0:
                if (self.current_time - self.fast_trigger_time) >= 500:
                    self.real_closingFast = False
        else:
            self.real_v_e = 0.0
            self.real_closingFast = False
            self.fast_trigger_time = 0

        self.prev_d = 8190.0 if data.isTargetLost else d
        data.v_e = self.real_v_e / 1000.0  # mm/s -> m/s
        data.closingFast = self.real_closingFast

        # TÍCH PHÂN VẬN TỐC TỪ IMU (Leaky Integrator)
        dt_kinematic = (self.current_time - self.last_kinematic_time) / 1000.0
        if self.last_kinematic_time == 0:
            dt_kinematic = 0.040
            self.last_kinematic_time = self.current_time

        if dt_kinematic >= 0.040:
            # Đổi gia tốc từ G sang mm/s^2 (1G ~ 9810 mm/s^2)
            # data.accelX * 10.0 là gia tốc dạng G
            accel_mm_s2 = (data.accelX * 10.0) * 9810.0
            
            # Hệ số 0.92 giúp xả trôi dạt về 0 nhanh chóng khi xe đứng yên
            self.estimated_vx = (self.estimated_vx * 0.92) + (accel_mm_s2 * dt_kinematic)
            data.imu_v_x = self.estimated_vx
            self.last_kinematic_time = self.current_time

        # --- 3. Boolean flags ---
        # THUẬT TOÁN NHẬN DIỆN VA CHẠM (IMPACT DETECTION)
        # 1. Lấy Vector 2D (Mặt phẳng XY), phục hồi scale (nhân 10.0 theo config MAX_ACCEL_OBS)
        horizontal_accel = math.sqrt((data.accelX * 10.0)**2 + (data.accelY * 10.0)**2)
        
        self.ema_horizontal_accel = (0.43 * horizontal_accel) + (0.57 * self.ema_horizontal_accel)
        
        # 3. Xung lực va chạm (Jolt) là chênh lệch đột ngột giữa tức thời và EMA
        impact_jolt = abs(horizontal_accel - self.ema_horizontal_accel)
        
        # 4. Kích hoạt cờ nếu giật cục vượt ngưỡng
        ACC_IMPACT_TH = 0.45
        data.impactDetected = (impact_jolt > ACC_IMPACT_TH)
        data.edgeDetect     = self._compute_edge()
        data.liftedFront    = self._compute_lifted_front()
        data.liftedRear     = self._compute_lifted_rear()
        data.liftDetected   = data.liftedFront or data.liftedRear
        data.beingLifted    = data.liftDetected
        data.sideDanger     = self._compute_side_danger()
        data.fallOut        = self._compute_fallout()
        raw_flk = (
            not data.isTargetLost and
            s_front >= self.WARN_DIST and
            (s_ll < self.CONF_ENY or s_rr < self.CONF_ENY)
        )
        if raw_flk:
            if self.flk_start_time == 0:
                self.flk_start_time = self.current_time
            data.flkPossible = (self.current_time - self.flk_start_time) >= 100.0
        else:
            self.flk_start_time = 0
            data.flkPossible = False

        # --- 4. Expose flat attrs cho renderer ---
        self.v_e            = data.v_e
        self.v_0            = data.v_0
        self.enemy_angle    = data.enemy_angle
        self.closingFast    = data.closingFast
        self.flkPossible    = data.flkPossible
        self.sideDanger     = data.sideDanger
        self.impactDetected = data.impactDetected

    # ----------------------------------------------------------
    # _compute_* helpers
    # ----------------------------------------------------------
    def _compute_edge(self):
        """True nếu ≥1 góc xe thực sự chạm vạch trắng (có lọc IMU).

        Khi mũi xe hếch lên (pitch > PITCH_TH) do chui được xuống gầm địch,
        mắt TCRT phía trước chĩa vào không khí → đọc ra vạch trắng giả.
        Tương tự cho đuôi xe khi bị nêm từ phía sau.
        Mirrors: ignore_front / ignore_rear trong FSMTask.cpp (Core 1).
        """
        data = self.sys_data

        # Mũi hếch lên → TCRT trước (FL, FR) không đáng tin
        ignore_front = (data.pitch >  self.PITCH_TH)
        # Đuôi hếch lên → TCRT sau  (RL, RR) không đáng tin
        ignore_rear  = (data.pitch < -self.PITCH_TH)

        # Mapping chuẩn từ SumoEnv: [0]=RR, [1]=FR, [2]=FL, [3]=RL
        rr_hit = (data.line[0] > 0.5) and not ignore_rear  # Rear Right
        fr_hit = (data.line[1] > 0.5) and not ignore_front # Front Right
        fl_hit = (data.line[2] > 0.5) and not ignore_front # Front Left
        rl_hit = (data.line[3] > 0.5) and not ignore_rear  # Rear Left

        return rr_hit or fr_hit or fl_hit or rl_hit


    def _compute_lifted_front(self):
        """Mũi xe bị nâng: pitch dương > ngưỡng và duy trì ít nhất 80ms"""
        raw_lift = self.sys_data.pitch > self.PITCH_TH
        if raw_lift:
            if self.lift_front_start_time == 0:
                self.lift_front_start_time = self.current_time
            return (self.current_time - self.lift_front_start_time) >= 80.0
        else:
            self.lift_front_start_time = 0
            return False

    def _compute_lifted_rear(self):
        """Đuôi xe bị nâng: pitch âm < ngưỡng và duy trì ít nhất 80ms"""
        raw_lift = self.sys_data.pitch < -self.PITCH_TH
        if raw_lift:
            if self.lift_rear_start_time == 0:
                self.lift_rear_start_time = self.current_time
            return (self.current_time - self.lift_rear_start_time) >= 80.0
        else:
            self.lift_rear_start_time = 0
            return False

    def _compute_side_danger(self):
        """Địch áp sát hông (sensor ±90°) - Yêu cầu ổn định 80ms"""
        raw_danger = self.sys_data.dist[0] < self.WARN_DIST or self.sys_data.dist[4] < self.WARN_DIST
        
        if raw_danger:
            if self.side_danger_start_time == 0:
                self.side_danger_start_time = self.current_time
            return (self.current_time - self.side_danger_start_time) >= 80.0
        else:
            self.side_danger_start_time = 0
            return False

    def _compute_fallout(self):
        """Lật xe / rớt đài cực đoan"""
        return abs(self.sys_data.pitch) > 45.0 or \
               abs(self.sys_data.roll)  > 45.0

    # ==========================================================
    # CORE 1 – FSM LOGIC
    # ==========================================================
    def _check_global_safety(self):
        data = self.sys_data
        original_state = self.current_state
        is_self_jerk   = (self.current_time - self.state_start_time < 80)

        self.should_ignore_edge = False
        if self.edge_ignore_start > 0:
            if self.current_time - self.edge_ignore_start < 5000:
                self.should_ignore_edge = True
            else:
                self.edge_ignore_start = 0      # Hết 5s, mở lại cảm biến vạch
                self.strike_edge_count = 0      # Xóa nợ, đếm lại từ đầu

        if data.hardwareFailure:
            if self.current_state != RobotState.DEF_LAST_STAND:
                self._enter_state(RobotState.DEF_LAST_STAND)
                return True

        elif data.fallOut:
            if self.current_state != RobotState.DEF_LAST_STAND:
                self._enter_state(RobotState.DEF_LAST_STAND)

        elif data.beingLifted:
            if self.current_state != RobotState.DEF_ANTI_LIFT:
                self._enter_state(RobotState.DEF_ANTI_LIFT)

        elif data.edgeDetect and not self.should_ignore_edge:
            # KIỂM TRA NGOẠI LỆ: Đang tấn công mà bị đẩy lùi chạm vạch đuôi (mũi không chạm)
            rr_hit = data.line[0] > 0.5
            fr_hit = data.line[1] > 0.5
            fl_hit = data.line[2] > 0.5
            rl_hit = data.line[3] > 0.5
            
            is_pushed_to_edge = (self.current_state == RobotState.ATK_STRIKE) and \
                                (rr_hit or rl_hit) and \
                                not (fr_hit or fl_hit) and \
                                (not data.isTargetLost and -10.0 <= data.enemy_angle <= 10.0) and \
                                (data.dist[2] < self.STRIKE_DIST)

            if is_pushed_to_edge:
                # KHÔNG LÀM GÌ CẢ Ở ĐÂY. 
                # Bỏ qua Edge Avoid để nhường quyền cho Anchor Brake bên trong STATE_ATK_STRIKE tự xử lý.
                pass
            elif self.current_state not in [RobotState.DEF_EDGE_AVOID, RobotState.DEF_LAST_STAND]:
                # Nếu đang đâm thẳng mà chạm vạch mũi -> Tăng bộ đếm Kamikaze
                if self.current_state == RobotState.ATK_STRIKE:
                    self.strike_edge_count += 1
                    
                    if self.strike_edge_count >= 5:
                        self.edge_ignore_start = self.current_time
                        self.should_ignore_edge = True
                # Nếu đang lảng vảng đi tìm hoặc recover mà dẫm vạch thì reset đếm
                elif self.current_state not in [RobotState.ATK_LOCK, RobotState.ATK_DELAY_RUSH]:
                    self.strike_edge_count = 0

                # Nếu chưa đủ điều kiện khô máu thì vẫn vào né vạch bình thường
                if not self.should_ignore_edge:
                    self._enter_state(RobotState.DEF_EDGE_AVOID)

        elif data.impactDetected and not is_self_jerk and \
             self.current_state not in [RobotState.ATK_STRIKE, RobotState.ATK_LIFT,
                                        RobotState.DEF_REAR_GUARD,
                                        RobotState.DEF_SIDE_GUARD]:
            blind_hit = all(d > self.WARN_DIST for d in data.dist)
            side_hit  = (data.dist[0] < self.DIST_CLOSE or data.dist[4] < self.DIST_CLOSE)
            if blind_hit:
                self._enter_state(RobotState.DEF_REAR_GUARD)
            elif side_hit and self.current_state == RobotState.SEARCH_ENEMY:
                self._enter_state(RobotState.DEF_SIDE_GUARD)
            elif data.dist[2] < self.DIST_CLOSE or data.dist[1] < self.DIST_CLOSE or data.dist[3] < self.DIST_CLOSE:
                self._enter_state(RobotState.ATK_STRIKE)

        return original_state != self.current_state

    def _enter_state(self, new_state):
        if self.current_state == new_state:
            return False

        # Thời gian tối thiểu giữ 1 state (MIN_STT_TIME trong C++)
        MIN_STT_TIME = 50.0 

        # Danh sách các trạng thái khẩn cấp được phép ngắt ngang lập tức
        emergency_states = (
            RobotState.DEF_LAST_STAND,
            RobotState.DEF_EDGE_AVOID,
            RobotState.DEF_ANTI_LIFT,
            RobotState.REC_RECOVER
        )

        # --- LỌC NHIỄU (DEBOUNCE) STATE ---
        if new_state not in emergency_states:
            if (self.current_time - self.state_start_time) < MIN_STT_TIME:
                return False  # Từ chối chuyển state

        # --- THỰC THI CHUYỂN STATE ---
        self.previous_state   = self.current_state
        self.current_state    = new_state
        self.state_start_time = self.current_time
        return True

    def _run_current_state(self):
        method = getattr(self, f"_state_{self.current_state}", self._state_unknown)
        return method()

    # ==========================================================
    # STATE IMPLEMENTATIONS (Chuyển đổi từ FSMTask.cpp)
    # ==========================================================

    def _state_0(self):  # IDLE
        self.has_first_flanked = False
        self.super_brake_count = 0
        self.has_confirmed_first_strike = False
        return [0, 0]

    def _state_1(self):  # INIT_DELAY
        data = self.sys_data
        pwm_out = [0, 0]
        
        target_angle = data.enemy_angle if not data.isTargetLost else 999.0

        # NẾU LÀ LẦN ĐẦU TIÊN VÀ NHÌN THẤY ĐỊCH -> KÍCH HOẠT FIRST FLANK
        if not self.has_first_flanked and target_angle != 999.0:
            if self._enter_state(RobotState.ATK_FIRST_FLANK):
                self.stored_first_angle = target_angle
                self.has_first_flanked = True
        else:
            if data.dist[2] < self.CONF_ENY:
                self._enter_state(RobotState.ATK_LOCK)
            elif (data.dist[1] < self.CONF_ENY or data.dist[3] < self.CONF_ENY or
                  data.dist[0] < self.CONF_ENY or data.dist[4] < self.CONF_ENY):
                self._enter_state(RobotState.ATK_LOCK)
            else:
                self._enter_state(RobotState.SEARCH_ENEMY)
            
        return pwm_out

    def _state_17(self):  # ATK_FIRST_FLANK
        # --- KAIZEN: KHỬ MAGIC NUMBERS ---
        ANGLE_UNKNOWN = 999.0
        ANGLE_FRONT_TH = 15.0 
        ANGLE_DIAG_TH = 60.0  
        
        # TĂNG MẠNH THỜI GIAN ĐỂ XE KỊP DI CHUYỂN
        BLIND_TIME_MS      = 233   # Thời gian mù ân hạn chống nhiễu ToF
        TIME_PIVOT_45      = 60   # Thời gian vả mâm 45 độ
        TIME_RUSH_BLIND    = 400   # Thời gian càn quét điểm mù (Scenario 2)
        TIME_RUSH_STRAIGHT = 350   # Thời gian phi thẳng sau khi né (Scenario 1, 3)
        TIME_RUSH_END = TIME_PIVOT_45 + TIME_RUSH_STRAIGHT

        data = self.sys_data
        elapsed = self.current_time - self.state_start_time

        # ENTRY ACTION: Phân loại 4 trường hợp chiến thuật khi vừa bước vào State
        if self.state_just_entered:
            if self.stored_first_angle == ANGLE_UNKNOWN:
                self.flank_scenario = 4  # Mù hoàn toàn
            elif abs(self.stored_first_angle) <= ANGLE_FRONT_TH:
                self.flank_scenario = 1  # Chính diện
                self.first_flank_turn_dir = 1 if np.random.rand() > 0.5 else -1
            elif abs(self.stored_first_angle) <= ANGLE_DIAG_TH:
                self.flank_scenario = 2  # Góc chéo
                self.first_flank_turn_dir = -1 if self.stored_first_angle < 0 else 1
            else:
                self.flank_scenario = 3  # Ngang sườn
                self.first_flank_turn_dir = -1 if self.stored_first_angle < 0 else 1

        # 1. GLOBAL SAFETY (Early Exit)
        if data.edgeDetect and not self.should_ignore_edge:
            self._enter_state(RobotState.DEF_EDGE_AVOID)
            return [0, 0]

        # 2. TRIGGER NGẮT KHẨN CẤP (Đã siết lại dung sai)
        if elapsed > BLIND_TIME_MS:
            # Rút mốc Bailout xuống 35cm (350mm). 
            # Địch phải thực sự sát mặt mới bỏ dở đòn lách để đâm.
            if data.dist[2] < 35.0:
                self._enter_state(RobotState.ATK_STRIKE)
                return [self.PWM_MAX, self.PWM_MAX]
            # Các mắt hông cũng phải ép cực gần (30cm) mới được hoảng loạn
            # Python: dist[1]=FR, dist[3]=FL, dist[0]=Side-R, dist[4]=Side-L
            elif (data.dist[1] < 45.0 or data.dist[3] < 45.0 or
                  data.dist[0] < 45.0 or data.dist[4] < 45.0):
                self._enter_state(RobotState.ATK_LOCK)
                return [0, 0]

        # 3. THỰC THI 4 KỊCH BẢN ĐỘNG HỌC
        td = self.first_flank_turn_dir
        pwm_out = [0, 0]

        if self.flank_scenario == 1:
            # TRƯỜNG HỢP 1: d0 = min -> Trượt chéo góc 45 độ rồi đi thẳng
            if elapsed < TIME_PIVOT_45:
                pwm_out = [self.PWM_MAX * td, -self.PWM_MAX * td]
            elif elapsed < TIME_RUSH_END:
                pwm_out = [self.PWM_MAX, self.PWM_MAX]
            else:
                self._enter_state(RobotState.ATK_LOCK)

        elif self.flank_scenario == 2:
            # TRƯỜNG HỢP 2: +-45 độ = min -> Lao thẳng càn quét điểm mù
            if elapsed < TIME_RUSH_BLIND:
                pwm_out = [self.PWM_MAX, self.PWM_MAX]
            else:
                self._enter_state(RobotState.ATK_LOCK)

        elif self.flank_scenario == 3:
            # TRƯỜNG HỢP 3: +-90 độ = min -> Xoay kịch sàn 45 độ rồi phi thẳng
            if elapsed < TIME_PIVOT_45:
                pwm_out = [self.PWM_MAX * td, -self.PWM_MAX * td]
            elif elapsed < TIME_RUSH_END:
                pwm_out = [self.PWM_MAX, self.PWM_MAX]
            else:
                self._enter_state(RobotState.ATK_LOCK)

        else:
            # TRƯỜNG HỢP 4: Cả 5 ToF mù -> Chuyển Search quét vòng
            self._enter_state(RobotState.SEARCH_ENEMY)

        return pwm_out

    def _state_2(self):  # ATK_STRIKE
        data = self.sys_data
        elapsed = self.current_time - self.state_start_time

        # Khai báo các biến đếm tĩnh (static variables) nếu chưa tồn tại
        if not hasattr(self, 'pushed_back_start'):
            self.pushed_back_start = 0
        if not hasattr(self, 'continuous_v0_start'):
            self.continuous_v0_start = 0
        if not hasattr(self, 'rear_safe_timer'):
            self.rear_safe_timer = 0
        if not hasattr(self, 'edge_anchor_active'):
            self.edge_anchor_active = False

        # ---------------------------------------------------------
        # NEW LOGIC: ANCHOR BRAKE TẠI MÉP VỰC (WORM GEAR LOCK)
        # ---------------------------------------------------------
        REAR_SAFE_TIMEOUT = 150

        # Đọc cảm biến line sau kết hợp điều kiện góc chính diện VÀ khoảng cách d0 nằm trong STRIKE_DIST
        # Python SumoEnv: [0]=RR, [3]=RL. Trắng > 0.5. C++ dist[0] maps to Python dist[2]
        rear_on_edge = ((data.line[0] > 0.5) or (data.line[3] > 0.5)) and \
                       (not data.isTargetLost and -10.0 <= data.enemy_angle <= 10.0) and \
                       (data.dist[2] < self.STRIKE_DIST)

        if rear_on_edge:
            self.edge_anchor_active = True
            self.rear_safe_timer = 0  # Đang đè vạch thì liên tục reset đồng hồ an toàn

        if self.edge_anchor_active:
            if not rear_on_edge:
                if self.rear_safe_timer == 0:
                    self.rear_safe_timer = self.current_time

                # Nếu đuôi xe đã sạch vạch liên tục trong 150ms -> Thoát mỏ neo, húc tiếp!
                if (self.current_time - self.rear_safe_timer) >= REAR_SAFE_TIMEOUT:
                    self.edge_anchor_active = False
            
            # QUAN TRỌNG: Ngắt luồng tại đây, không cho phép chạy các lệnh xả PWM phía dưới
            if self.edge_anchor_active:
                return [0, 0]  # Khoá cứng bánh răng trục vít
        # ---------------------------------------------------------

        # Reset cờ khi vừa bước vào State
        if self.state_just_entered:
            self.abs_strike_start = self.current_time
            self.pushed_back_start = 0  # Đặt lại mốc thời gian lùi
            self.continuous_v0_start = 0
            self.edge_anchor_active = False # Reset mỏ neo nếu bị đẩy sang state khác rồi quay lại
            
        abs_elapsed = self.current_time - self.abs_strike_start

        # 0. THEO DÕI VÀ BYPASS KHẨN CẤP NẾU BỊ ĐẨY LÙI THỰC TẾ (imu_v_x < -50 mm/s)
        if data.imu_v_x < -50.0:
            if self.pushed_back_start == 0:
                self.pushed_back_start = self.current_time
        else:
            self.pushed_back_start = 0
            
        # Cắt cầu dao: Nếu bị cày lùi liên tục 100ms -> Bỏ qua toàn bộ timer, Force Brake!
        if self.pushed_back_start > 0 and (self.current_time - self.pushed_back_start) > 100:
            self.forced_brake_count += 1
            self._enter_state(RobotState.ATK_STALEMATE_BRAKE)
            return [0, 0]

        if not self.has_confirmed_first_strike:
            if data.impactDetected or (data.accelX * 10.0) < -0.15:
                self.has_confirmed_first_strike = True
                self.abs_strike_start = self.current_time
                abs_elapsed = 0
            elif elapsed > 7000:
                self.has_confirmed_first_strike = True
                self.abs_strike_start = self.current_time
                abs_elapsed = 0
            else:
                abs_elapsed = 0
                if data.isTargetLost and elapsed > 1500:
                    self.has_confirmed_first_strike = True
                    self._enter_state(RobotState.SEARCH_ENEMY)
                    return [0, 0]

        # TIMEOUT 3S GIẬT NHẢ THOÁT ĐÈ TRẬN ĐẤU
        if abs_elapsed > 3000:
            if abs_elapsed < 4100:
                return [-self.PWM_MAX, -self.PWM_MAX]
            elif abs_elapsed < 4200:
                return [self.PWM_MAX, self.PWM_MAX]
            else:
                self.forced_brake_count += 1
                self._enter_state(RobotState.ATK_STALEMATE_BRAKE)
                return [0, 0]

        # 1. NGẮT ĐÒN KHI MẤT DẤU TUYỆT ĐỐI (Lọc nhiễu ToF 80ms)
        if data.isTargetLost and elapsed > 80:
            self._enter_state(RobotState.DEF_REAR_GUARD)
            return [0, 0]

        # 2. ĐIỀU HƯỚNG CHỦ ĐỘNG CƯỜNG ĐỘ CAO (High-Torque Active Homing)
        err_angle = data.enemy_angle
        pwm_out = [0, 0]
        
        # Thu hẹp vùng mù xuống +-7 độ
        if abs(err_angle) <= 7.0:
            pwm_out = [self.PWM_MAX, self.PWM_MAX]
        else:
            # Ép tâm kịch liệt với Gain 4.5
            steer = int(max(0.0, min(185.0, abs(err_angle) * 4.5)))
            if err_angle > 0:
                pwm_out = [self.PWM_MAX, self.PWM_MAX - steer]
            else:
                pwm_out = [self.PWM_MAX - steer, self.PWM_MAX]

        # 3. CỬA SỔ TRƯỢT GÓC (Slipped Window) - NỚI RỘNG ĐỂ KHÔNG BAILOUT SỚM
        if elapsed > 200:
            if abs(err_angle) > 45.0:
                if data.dist[2] < self.STRIKE_DIST: 
                    self.forced_brake_count += 1
                    self._enter_state(RobotState.ATK_STALEMATE_BRAKE)
                    return [0, 0]
                else:
                    self._enter_state(RobotState.ATK_LOCK)
                    self.failed_strike_count += 1
                    return pwm_out

        # (ĐÃ XÓA KHỐI 3.5 BỊ ĐẨY LÙI BẰNG IMU CŨ TẠI ĐÂY)

        # 3.8 ĐÒN CÀY XOẮN CHẺ NÊM ÁP SÁT (Aggressive Offensive Grind)
        if data.dist[2] < self.DIST_CLOSE and (data.pitch > 2.5 or (data.accelX * 10.0) < -0.2) and data.pitch < self.PITCH_TH:
            inner_grind_pwm = self.PWM_PIVOT if abs(err_angle) > 30.0 else 75
            if data.enemy_angle > 0:
                return [self.PWM_MAX, inner_grind_pwm]
            else:
                return [inner_grind_pwm, self.PWM_MAX]

        # --- TRACKING ĐÀ TIẾN LIÊN TỤC THEO LỆNH (v_0 > 0.15 m/s) ---
        if data.v_0 > 0.15:
            if self.continuous_v0_start == 0:
                self.continuous_v0_start = self.current_time
        else:
            self.continuous_v0_start = 0

        # TIMEOUT BẾ TẮC THỰC SỰ CHỜ PHANH HOẶC LAO TIẾP
        if elapsed > 1200:
            has_continuous_v0 = (self.continuous_v0_start > 0 and (self.current_time - self.continuous_v0_start) > 150)

            if has_continuous_v0 or (data.accelX * 10.0) > 0.1:
                self.state_start_time = self.current_time - 500.0
            else:
                if data.v_e < 0.05:
                    self.failed_strike_count += 1
                self.forced_brake_count += 1
                self._enter_state(RobotState.ATK_STALEMATE_BRAKE)
                return [0, 0]

        return pwm_out
    def _state_6(self):  # ATK_LOCK
        data = self.sys_data
        elapsed = self.current_time - self.state_start_time
        
        if self.state_just_entered:
            self.stalemate_cycles = 0

        # Phản xạ khi mất dấu
        if data.isTargetLost:
            if self.target_lost_start_time == 0:
                self.target_lost_start_time = self.current_time
            lost_duration = self.current_time - self.target_lost_start_time
            
            if lost_duration < 200:
                self._enter_state(RobotState.ATK_LOCK)
            else:
                self.lock_retries += 1
                if self.lock_retries >= 3: 
                    self._enter_state(RobotState.SEARCH_ENEMY)
                    self.lock_retries = 0
                else:
                    self.state_start_time = self.current_time
            return [0, 0]
        else:
            self.target_lost_start_time = 0

        # THOÁT KHẨN CẤP KHI GÓC QUÁ GẮT (> 60 ĐỘ)
        if abs(data.enemy_angle) > 60.0:
            if data.dist[0] < self.WARN_DIST or data.dist[4] < self.WARN_DIST:
                self._enter_state(RobotState.DEF_SIDE_GUARD)
            else:
                self._enter_state(RobotState.SEARCH_ENEMY)
            return [0, 0]

        # Điều hướng PID
        angle = data.enemy_angle
        if abs(angle) <= 5.0:  
            pwm_out = [self.PWM_HIGH, self.PWM_HIGH]
        else:
            turn_pwm = int(min(self.PWM_HIGH, max(100, abs(angle) * 3.0)))
            forward_pwm = self.PWM_MED if abs(angle) < 25.0 else 0
            if angle > 0: # C++: > 0 is Right -> Turn Right
                pwm_out = [forward_pwm + turn_pwm, forward_pwm - turn_pwm]
            else: # C++: < 0 is Left -> Turn Left
                pwm_out = [forward_pwm - turn_pwm, forward_pwm + turn_pwm]

        # Phát hiện bế tắc: địch sát mặt nhưng không tiến triển (150mm = 15cm, 50mm/s = 0.05m/s)
        if data.dist[2] < 15 and abs(data.v_e) < 0.05 and elapsed > 500:
            self._enter_state(RobotState.ATK_STRIKE)
            return pwm_out

        # --- TÍNH TOÁN KHOẢNG CÁCH TẤN CÔNG ĐỘNG ---
        dynamic_strike_dist = self.STRIKE_DIST
        if data.closingFast:
            dynamic_strike_dist = 65  # cm (≈650mm)
        elif abs(data.v_e) < 0.05:
            dynamic_strike_dist = 35  # cm (≈350mm)

        # CƠ CHẾ MỚI: BẮT BÀI ĐỊCH HỞ GÓC 45 ĐỘ (EXPOSED CORNER/FLANK)
        # d0 -> data.dist[2], d1 -> data.dist[1], d2 -> data.dist[3]
        # d1 và d2 > d0 + TOF_SLID_MISMATCH_TH cm
        is_exposing_corner = (data.dist[2] < self.DIST_CORNER_SCAN_MAX) and \
                              (data.dist[1] > data.dist[2] + self.TOF_SLID_MISMATCH_TH) and \
                              (data.dist[3] > data.dist[2] + self.TOF_SLID_MISMATCH_TH)

        # Kiểm tra điều kiện lao lên
        ready_to_strike = False
        if data.dist[2] < dynamic_strike_dist and abs(angle) <= 15.0:
            ready_to_strike = True
        elif is_exposing_corner:
            ready_to_strike = True
        elif data.dist[2] < self.DIST_CLOSE and abs(angle) > 15.0:
            # Tuyệt đối không được STRIKE khi quá gần nhưng lệch góc nặng.
            # Ép giữ LOCK để tiếp tục xoay người bắt lại góc thẳng.
            self._enter_state(RobotState.ATK_LOCK)
            return pwm_out

        if ready_to_strike:
            if not data.sideDanger:
                if data.closingFast:
                    self._enter_state(RobotState.ATK_DELAY_RUSH)
                    self.lock_retries = 0
                else:
                    if self.failed_strike_count >= 2 or self.lock_retries >= 2:
                        if abs(data.v_e) < 0.05:
                            self._enter_state(RobotState.REC_RECOVER)
                        else:
                            self._enter_state(RobotState.ATK_STRIKE)
                        self.failed_strike_count = 0
                        self.lock_retries = 0
                    else:
                        self._enter_state(RobotState.ATK_STRIKE)
                        self.lock_retries = 0

        # Bổ sung: Thoát khẩn cấp sang RECOVER nếu địch hoàn toàn ở bên hông (90 độ) mà trước mặt trống
        if data.dist[2] >= self.CONF_ENY and (data.dist[0] < self.CONF_ENY or data.dist[4] < self.CONF_ENY):
            self._enter_state(RobotState.REC_RECOVER)
            return [0, 0]

        # Ưu tiên cao: tránh rơi khỏi sàn
        if data.edgeDetect and not self.should_ignore_edge and data.dist[2] < self.WARN_DIST:
            self._enter_state(RobotState.DEF_EDGE_AVOID)
            return pwm_out

        # --- FIX 4a: DYNAMIC TIMEOUT (Ép nhịp sinh học, 200ms..700ms theo khoảng cách chuẩn hóa) ---
        min_dist_norm = min(data.dist) / (SENSOR_MAX_DIST_M * 100.0)
        dynamic_timeout = 200.0 + (min_dist_norm * 500.0)
        
        if elapsed > dynamic_timeout: 
            if data.dist[2] < self.CONF_ENY:
                self._enter_state(RobotState.ATK_STRIKE)
            else:
                self._enter_state(RobotState.SEARCH_ENEMY)
            self.lock_retries = 0

        return pwm_out

    def _state_7(self):  # ATK_STALEMATE_BRAKE
        data = self.sys_data
        elapsed = self.current_time - self.state_start_time
        pwm_out = [0, 0]  # Phanh cứng Worm Gear
        
        # ENTRY ACTION: Quyết định loại phanh dựa trên lịch sử chịu đòn
        if self.state_just_entered:
            if self.forced_brake_count >= 4:
                self.is_super_brake = True
                self.forced_brake_count = 0  # Xóa nợ cấp 1
                self.super_brake_count += 1  # Tích lũy điểm để lên cấp 2
                
                if self.super_brake_count >= 4:
                    self.is_ultra_brake = True
                else:
                    self.is_ultra_brake = False
            else:
                self.is_super_brake = False
                self.is_ultra_brake = False

        # Chọn thời gian phanh: Ultra = 30000ms, Super = 1500ms, Thường = 250ms
        current_brake_target = 30000 if self.is_ultra_brake else (1500 if self.is_super_brake else 250)

        # XẢ LỰC ÉP SỚM NẾU PHANH THƯỜNG VẪN BỊ CÀY LÙI MẠNH SAU 100ms
        if not self.is_super_brake and not self.is_ultra_brake and elapsed > 100 and (data.accelX * 10.0) < -0.4:
            self._enter_state(RobotState.ATK_STRIKE)
            return pwm_out

        if elapsed >= current_brake_target:
            if self.is_ultra_brake:
                self.super_brake_count = 0  # Xả đơ xong thì reset lại bộ đếm
                self._enter_state(RobotState.ATK_STRIKE)
            elif self.is_super_brake:
                self._enter_state(RobotState.ATK_STRIKE)
            else:
                # Logic Brake chớp nhoáng 250ms nguyên bản
                if data.dist[2] <= self.WARN_DIST and abs(data.enemy_angle) <= 15.0:
                    self.stalemate_cycles += 1
                    if self.stalemate_cycles >= 2:
                        self.stalemate_cycles = 0
                    self._enter_state(RobotState.ATK_STRIKE)
                else:
                    self.stalemate_cycles = 0 
                    self._enter_state(RobotState.ATK_LOCK)

        return pwm_out

    def _state_3(self):  # ATK_LIFT
        self.forced_brake_count = 0  # Đã nhấc được địch thì xóa nợ, không tính là bị ép nữa
        self.super_brake_count = 0
        data = self.sys_data
        elapsed = self.current_time - self.state_start_time
        
        # 1. Chống tự sát: Thấy vạch trắng phải dừng nhấc và lo giữ mạng
        if data.edgeDetect and not self.should_ignore_edge:
            self._enter_state(RobotState.DEF_EDGE_AVOID)
            return [0, 0]

        # 2. Chống kẹt / Timeout: Nếu nhấc đối thủ quá 2000ms hoặc mục tiêu bị rớt thì buông ra
        if not data.liftDetected or elapsed > 2000:
            if data.dist[2] < self.WARN_DIST:
                self._enter_state(RobotState.ATK_STRIKE)
            else:
                self._enter_state(RobotState.SEARCH_ENEMY)
            return [0, 0]
            
        return [self.PWM_MAX, self.PWM_MAX]

    def _state_5(self):  # ATK_DELAY_RUSH
        data = self.sys_data
        elapsed = self.current_time - self.state_start_time
        pwm_out = [80, 80]  # Giữ ga nhẹ
        
        # Ngay khi địch lọt vào 150, hoặc IMU CẢM NHẬN ĐƯỢC LỰC ÉP VẬT LÝ từ trước mặt
        if data.dist[2] <= 15 or (data.accelX * 10.0) < -0.2 or data.impactDetected:  # 15cm ≈ 150mm
            self._enter_state(RobotState.ATK_STRIKE)
        elif abs(data.enemy_angle) > 20.0:
            self._enter_state(RobotState.ATK_LOCK)
        elif data.v_e <= 0.1:  # Địch chậm lại (v_e <= 100mm/s)
            self._enter_state(RobotState.ATK_STRIKE)
        elif elapsed > 600:
            self._enter_state(RobotState.ATK_STRIKE)
            
        return pwm_out

    def _state_11(self):  # DEF_EDGE_AVOID
        data = self.sys_data
        elapsed = self.current_time - self.state_start_time

        if self.state_just_entered:
            self.edge_avoid_clear_time = 0

        # Mapping TCRT: [0]=RR, [1]=FR, [2]=FL, [3]=RL
        ignore_front = (data.pitch >  self.PITCH_TH)
        ignore_rear  = (data.pitch < -self.PITCH_TH)
        
        rr = (data.line[0] > 0.5) and not ignore_rear
        fr = (data.line[1] > 0.5) and not ignore_front
        fl = (data.line[2] > 0.5) and not ignore_front
        rl = (data.line[3] > 0.5) and not ignore_rear

        # ---- Tính hướng thoát (sensor-driven) ----
        if data.edgeDetect:
            self.edge_avoid_clear_time = 0 # Đang đạp vạch -> reset đồng hồ "sạch vạch"
            
            # CẤP ĐỘ 1: MATADOR DODGE — địch đang lao vào trong lúc đang ở vạch
            if data.dist[2] < self.WARN_DIST or data.closingFast:
                if fl or rl:
                    self.esc_l, self.esc_r = -self.PWM_MED, -self.PWM_MAX
                else:
                    self.esc_l, self.esc_r = -self.PWM_MAX, -self.PWM_MED
            # CẤP ĐỘ 2: Giẫm 3-4 mắt (Tận thế)
            elif (fl and fr and rl) or (fl and fr and rr):
                self.esc_l, self.esc_r = -self.PWM_MAX, -self.PWM_MAX
            elif (rl and rr and fl) or (rl and rr and fr):
                self.esc_l, self.esc_r = self.PWM_MAX, self.PWM_MAX
            # CẤP ĐỘ 3: Thoát cơ bản theo góc chạm
            else:
                if   fl and fr: self.esc_l, self.esc_r = -self.PWM_MAX, -self.PWM_MAX
                elif rl and rr: self.esc_l, self.esc_r =  self.PWM_MAX,  self.PWM_MAX
                
                # [ĐÃ FIX LỖI KINEMATICS]
                # CỰC KỲ NGUY HIỂM - TUYỆT ĐỐI KHÔNG XOAY TẠI CHỖ
                # Giẫm FL (Trước Trái) và RR (Sau Phải) -> Lùi bẻ mũi sang Phải, đuôi văng sang Trái.
                # Bánh Phải lùi kịch ga (-255), bánh Trái lùi vừa (-170)
                elif fl and rr: self.esc_l, self.esc_r = -self.PWM_MED, -self.PWM_MAX
                
                # Giẫm FR (Trước Phải) và RL (Sau Trái) -> Lùi bẻ mũi sang Trái, đuôi văng sang Phải.
                # Bánh Trái lùi kịch ga (-255), bánh Phải lùi vừa (-170)
                elif fr and rl: self.esc_l, self.esc_r = -self.PWM_MAX, -self.PWM_MED
                
                elif fl:        self.esc_l, self.esc_r = -self.PWM_HIGH, -self.PWM_MAX
                elif fr:        self.esc_l, self.esc_r = -self.PWM_MAX, -self.PWM_HIGH
                elif rl:        self.esc_l, self.esc_r =  self.PWM_HIGH,  self.PWM_MAX
                elif rr:        self.esc_l, self.esc_r =  self.PWM_MAX,  self.PWM_HIGH
                else:           self.esc_l, self.esc_r = -self.PWM_MAX, -self.PWM_MAX
            
            self.edge_avoid_last_esc_l = self.esc_l
            self.edge_avoid_last_esc_r = self.esc_r
            pwm_out = [self.esc_l, self.esc_r]
            
        else:
            if self.edge_avoid_clear_time == 0:
                self.edge_avoid_clear_time = self.current_time
            time_since_clear = self.current_time - self.edge_avoid_clear_time

            # PHẢN XẠ SÁT THỦ: Sạch vạch mà địch lù lù trước mặt -> Bỏ xoay, MÚC LUÔN!
            if data.dist[2] < self.WARN_DIST:
                self._enter_state(RobotState.ATK_STRIKE)
                return [0, 0]

            # ÉP BUỘC XOAY MÌNH (200ms) ĐỂ ĐƯA ĐẦU VÀO GIỮA SÀN ĐẤU
            if time_since_clear < 200:
                if self.edge_avoid_last_esc_l < self.edge_avoid_last_esc_r:
                    pwm_out = [-self.PWM_MAX, self.PWM_MAX] # Xoay gắt trái
                elif self.edge_avoid_last_esc_l > self.edge_avoid_last_esc_r:
                    pwm_out = [self.PWM_MAX, -self.PWM_MAX] # Xoay gắt phải
                else:
                    pwm_out = [self.PWM_MAX, -self.PWM_MAX] # Đang lùi thẳng thì mặc định vả phải
            else:
                self._enter_state(RobotState.REC_RECOVER)
                return [0, 0]

        # Ngắt khẩn cấp khi bị đâm văng trong lúc đang né vạch
        if elapsed > 80 and data.impactDetected:
            self._enter_state(RobotState.ATK_STRIKE)
            return pwm_out

        # TIMEOUT FIX: Tránh lặp vô chậm hoặc lặp vô tận
        if elapsed > 600:
            self._enter_state(RobotState.SEARCH_ENEMY)

        return pwm_out

    def _state_14(self):  # REC_RECOVER
        data = self.sys_data
        elapsed = self.current_time - self.state_start_time
        
        if self.state_just_entered:
            # Ưu tiên quay về phía vừa mất dấu, nếu mù hoàn toàn thì tung đồng xu
            if not data.isTargetLost and data.enemy_angle < 0:
                self.turn_dir = 1
            elif not data.isTargetLost:
                self.turn_dir = -1
            else:
                self.turn_dir = 1 if np.random.rand() > 0.5 else -1

        # 1. EARLY EXIT 1: BỊ ĐÂM - LẤY CÔNG LÀM THỦ
        # Đang recover mà bị húc -> Không nhân nhượng, tràn ga húc lại ngay
        if elapsed > 50 and data.impactDetected:
            self._enter_state(RobotState.ATK_STRIKE)
            return [0, 0]

        # 2. EARLY EXIT 2: ĐẠP VẠCH TRƯỚC
        # Vì bây giờ ta liên tục lao lên, rủi ro giẫm vạch trước cao hơn vạch đuôi
        if data.edgeDetect and not self.should_ignore_edge:
            self._enter_state(RobotState.DEF_EDGE_AVOID)
            return [0, 0]

        # 3. EARLY EXIT 3: PHẢN XẠ CHỚP NHOÁNG (Chỉ quét sau 50ms chống nhiễu)
        if elapsed > 50:
            # Địch lọt vào chính diện -> Khoá mục tiêu
            if data.dist[2] < self.WARN_DIST:
                self._enter_state(RobotState.ATK_LOCK)
                return [0, 0]
            # Địch lọt vào 2 bên hông -> Khoá mục tiêu ngay
            elif data.dist[0] < self.WARN_DIST or data.dist[1] < self.WARN_DIST or data.dist[3] < self.WARN_DIST or data.dist[4] < self.WARN_DIST:
                self._enter_state(RobotState.ATK_LOCK)
                return [0, 0]

        # 4. EARLY EXIT 4: MÙ LÀ ĐỊCH Ở SAU LƯNG
        # Nếu xoay gắt 150ms rồi mà ToF vẫn không thấy ai -> Khả năng cao địch bám đuôi
        if elapsed > 150 and data.isTargetLost:
            self._enter_state(RobotState.DEF_REAR_GUARD)
            return [0, 0]

        # 5. ĐIỀU KHIỂN MOTOR (Kinematics bám đuổi)
        MAX_RECOVER_TIME = 800
        
        # Pha 1 (0 -> 150ms): Pivot tại chỗ MAX tốc độ để xé góc mù
        if elapsed < 150:
            pwm_out = [self.PWM_MAX * self.turn_dir, -self.PWM_MAX * self.turn_dir]
        # Pha 2 (150ms -> MAX_RECOVER_TIME): Forward Arc - Tiến tới lượn vòng chiếm sân
        elif elapsed < MAX_RECOVER_TIME:
            # Vi sai: 1 bánh đẩy full ga, 1 bánh đẩy ga trung bình (150)
            if self.turn_dir == 1:
                pwm_out = [self.PWM_MAX, self.PWM_MED]
            else:
                pwm_out = [self.PWM_MED, self.PWM_MAX]
        # 6. TIMEOUT DỰ PHÒNG
        else:
            self._enter_state(RobotState.SEARCH_ENEMY)
            pwm_out = [0, 0]
            
        return pwm_out

    def _state_15(self):  # SEARCH_ENEMY
        data = self.sys_data
        elapsed = self.current_time - self.state_start_time

        if self.state_just_entered:
            self.search_dir = -1 if data.enemy_angle < 0 else 1

        # ======================================================================
        # PHẢN XẠ SĂN ĐUÔI: ĐỊCH CHẮC CHẮN Ở SAU LƯNG KHI MÙ HOÀN TOÀN
        # ======================================================================
        if data.isTargetLost and self.previous_state != RobotState.DEF_REAR_GUARD:
            # KỊCH BẢN 1: Vừa rớt khỏi chuỗi TẤN CÔNG mà mất dấu ngay lập tức
            if self.previous_state in [RobotState.ATK_LOCK, RobotState.ATK_STRIKE]:
                self._enter_state(RobotState.DEF_REAR_GUARD)
                return [0, 0]
            
            # KỊCH BẢN 2: Đang quét tìm kiếm bình thường mà hoàn toàn mù suốt 150ms
            elif elapsed > 150:
                self._enter_state(RobotState.DEF_REAR_GUARD)
                return [0, 0]

        # ======================================================================
        # Hành động quét xoay ốc
        # ======================================================================
        if elapsed < 600:
            pwm_out = [150 * self.search_dir, -150 * self.search_dir]
        elif elapsed < 1500:
            pwm_out = [200 * self.search_dir, 50 * self.search_dir]
        else:
            self.search_dir = -self.search_dir
            self.state_start_time = self.current_time
            pwm_out = [0, 0]

        # ======================================================================
        # Tìm thấy mục tiêu (Giữ nguyên phản xạ phản công)
        # ======================================================================
        # Map C++ dist[0] -> Python data.dist[2] (Front)
        if data.dist[2] < self.CONF_ENY:
            # [FIX 1]: Địch ở gần nhưng lệch tâm (d0 kết hợp với bất kỳ mắt hông nào báo đỏ)
            if (data.dist[1] < self.WARN_DIST or data.dist[3] < self.WARN_DIST or 
                data.dist[0] < self.WARN_DIST or data.dist[4] < self.WARN_DIST):
                self._enter_state(RobotState.ATK_LOCK)
            # Địch ở chính diện hoàn hảo hoặc đang rồ ga lao tới
            elif data.dist[2] <= self.WARN_DIST or data.closingFast:
                self._enter_state(RobotState.ATK_STRIKE)
            # Địch ở xa
            else:
                self._enter_state(RobotState.ATK_LOCK)

        return pwm_out

    def _state_9(self):  # DEF_SIDE_GUARD
        data = self.sys_data
        elapsed = self.current_time - self.state_start_time

        # ENTRY ACTION: Hướng nào có địch thì chuẩn bị xoay gắt về hướng đó
        if self.state_just_entered:
            self.turn_dir = -1 if (data.enemy_angle < 0 or data.dist[4] < data.dist[0]) else 1

        # SAFETY NET: Cắt đứt chuỗi nếu đạp vạch trắng
        if data.edgeDetect and not self.should_ignore_edge:
            self._enter_state(RobotState.DEF_EDGE_AVOID)
            return [0, 0]

        # Xoay đầu tại chỗ (Pivot) kịch sàn để vả mặt đối phương
        pwm_out = [self.PWM_MAX * self.turn_dir, -self.PWM_MAX * self.turn_dir]

        # PHẢN XẠ: Mắt trước (d0 -> Python dist[2]) bắt được địch -> Chuyển sang ĐÂM (STRIKE) ngay cho nhẹ đầu!
        if data.dist[2] < self.WARN_DIST:
            self._enter_state(RobotState.ATK_STRIKE)
        # Timeout dự phòng: Quay 400ms mà không thấy ai (địch đã chạy) thì chuyển sang quét
        elif elapsed > 400:
            self._enter_state(RobotState.SEARCH_ENEMY)

        return pwm_out

    def _state_10(self):  # DEF_REAR_GUARD
        data = self.sys_data
        elapsed = self.current_time - self.state_start_time

        # ENTRY ACTION: Xác định hướng xoay để đối mặt ngay với đối thủ
        if self.state_just_entered:
            self.turn_dir = -1 if data.enemy_angle < 0 else 1
            self.start_yaw = data.yaw

        # 1. PHẢN XẠ SỚM: Nếu trong lúc xoay mà mắt trước (d2) đã bắt được địch
        if data.dist[2] < self.WARN_DIST:
            self._enter_state(RobotState.ATK_LOCK)
            return [0, 0]

        # 2. VÒNG LẶP XOAY GẮT (PIVOT TẠI CHỖ)
        angle_diff = (data.yaw - self.start_yaw + 180) % 360 - 180
        
        # Theo dõi IMU để xoay cho đến khi góc lệch đạt gần 180 độ
        if abs(angle_diff) < 175.0:
            # Pivot tại chỗ: 1 bánh tiến full ga, 1 bánh lùi full ga
            pwm_out = [self.PWM_MAX * self.turn_dir, -self.PWM_MAX * self.turn_dir]
            
            # Timeout dự phòng nếu xe bị kẹt lực ma sát với đối thủ không xoay được
            if elapsed > 800:
                self._enter_state(RobotState.REC_RECOVER)
                pwm_out = [0, 0]
            
            return pwm_out
        else:
            # Đã xoay đủ 180 độ nhưng địch đã lách đi chỗ khác (hụt mặt trước)
            if data.dist[1] < self.CONF_ENY or data.dist[3] < self.CONF_ENY or data.dist[0] < self.CONF_ENY or data.dist[4] < self.CONF_ENY:
                self._enter_state(RobotState.ATK_LOCK)
            else:
                self._enter_state(RobotState.SEARCH_ENEMY)
            return [0, 0]

    def _state_12(self):  # DEF_ANTI_LIFT
        data = self.sys_data
        elapsed = self.current_time - self.state_start_time
        
        # ĐIỀU KIỆN THOÁT 1: Xe đã hạ xuống sàn thành công
        if not data.liftedFront and not data.liftedRear and abs(data.pitch) <= 5.0 and abs(data.roll) <= 5.0:
            if self.safe_ground_time == 0:
                self.safe_ground_time = self.current_time

            # Bắt buộc phải ổn định liên tục 150ms để lọc nhiễu giật cục của IMU
            if self.current_time - self.safe_ground_time > 150:
                self._enter_state(RobotState.REC_RECOVER)
                self.safe_ground_time = 0  # Reset cờ
                return [0, 0]
        else:
            self.safe_ground_time = 0  # Nếu bị hếch lên lại hoặc đang giật cục -> Hủy đếm
            
        # ĐIỀU KIỆN THOÁT 2 (TIMEOUT): Chết lâm sàng do bế tắc
        if elapsed > 1200:
            self._enter_state(RobotState.DEF_LAST_STAND)
            return [0, 0]

        # Xác định hướng thoát: hếch mũi thì LÙI (-), hếch đít thì TIẾN (+)
        # Nếu không rõ ràng (hoặc lỗi cảm biến) thì mặc định lùi cho an toàn.
        if data.liftedRear and not data.liftedFront:
            escape_pwm = self.PWM_MAX
            jiggle_pwm = 177  # Tương đương PWM_JIGGLE
        else:
            escape_pwm = -self.PWM_MAX
            jiggle_pwm = -177

        # ==========================================
        # PHA THỰC THI (Timing Phases giống C++)
        # ==========================================
        # Phase 1 (0 - 200ms): Thúc ga mạnh nhất để cố tuột ra
        if elapsed < 200:
            return [escape_pwm, escape_pwm]
            
        # Phase 2 (200 - 800ms): Lắc lư đánh võng phá ma sát nêm
        elif elapsed < 800:
            # Lắc xen kẽ mỗi 100ms
            phase = int((elapsed - 200) / 100) % 2
            if phase == 0:
                return [escape_pwm, jiggle_pwm]
            else:
                return [jiggle_pwm, escape_pwm]
                
        # Phase 3 (> 800ms): Xả ga đều 80% chờ thời cơ hoặc chờ rớt đài
        else:
            return [int(escape_pwm * 0.8), int(escape_pwm * 0.8)]

    def _state_13(self):  # DEF_LAST_STAND
        data = self.sys_data
        
        # Ngưỡng lật xe lấy từ C++ (PITCH_TH = 8.5)
        PITCH_TH = 8.5 

        if self.state_just_entered:
            self.last_stand_stable_time = 0

        # 1. Cơ chế vặn motor ngược chiều đổ (Counter-torque)
        if data.pitch < -PITCH_TH:
            pwm_out = [-self.PWM_MAX, -self.PWM_MAX]
        elif data.pitch > PITCH_TH:
            pwm_out = [self.PWM_MAX, self.PWM_MAX]
        elif data.roll < -PITCH_TH:
            pwm_out = [-self.PWM_LOW, -self.PWM_MAX]
        elif data.roll > PITCH_TH:
            pwm_out = [-self.PWM_MAX, -self.PWM_LOW]
        else:
            # Gồng cứng 2 bánh lùi nếu không rõ hướng lật (fallback)
            pwm_out = [-200, -200]

        # 2. Kiểm tra điều kiện phục hồi thăng bằng
        if abs(data.pitch) <= 5.0 and abs(data.roll) <= 5.0 and not data.fallOut:
            if self.last_stand_stable_time == 0:
                self.last_stand_stable_time = self.current_time
            elif self.current_time - self.last_stand_stable_time >= 100:
                self._enter_state(RobotState.REC_RECOVER)
                self.last_stand_stable_time = 0
        else:
            self.last_stand_stable_time = 0

        return pwm_out


        
    def _state_unknown(self):
        self._enter_state(RobotState.SEARCH_ENEMY)
        return [0, 0]

    # ==========================================================
    # OUTPUT CONVERSION
    # ==========================================================
    def _convert_pwm_to_action(self, pwm_list):
        """Normalize PWM -255..255 → action -1..1 cho SumoEnv"""
        pwm_l, pwm_r = pwm_list
        elapsed = self.current_time - self.state_start_time

        # --- KICKSTART (STATIC FRICTION COMPENSATOR) ---
        # Bơm xung lực 15ms đầu tiên của mỗi State để thắng sức ỳ worm gear.
        # Mô phỏng KICKSTART_MS trong MotorControl.cpp.
        # MOTOR_DEADBAND = 0.31 (~PWM 79) → mọi PWM thấp hơn sẽ bị sim nuốt mất.
        KICKSTART_MS       = 15
        SLOW_TURN_THRESHOLD = 120   # PWM thấp hơn ngưỡng này mới cần kick
        KICK_PWM           = 220    # Xung lực thay thế tạm thời

        if elapsed < KICKSTART_MS:
            if 0 < abs(pwm_l) < SLOW_TURN_THRESHOLD:
                pwm_l = KICK_PWM if pwm_l > 0 else -KICK_PWM
            if 0 < abs(pwm_r) < SLOW_TURN_THRESHOLD:
                pwm_r = KICK_PWM if pwm_r > 0 else -KICK_PWM

        # --- TRACTION CONTROL (VUỐT GA CHỐNG TRƯỢT TIRE SLIP) ---
        dt = self.DT_MS
        if dt > 50: dt = 5
        max_step = dt * 3

        def smart_ramp(target, current, step):
            if target == 0 or (target > 0 and current < 0) or (target < 0 and current > 0):
                return target
            if target > 0 and target > current:
                return min(target, current + step)
            if target < 0 and target < current:
                return max(target, current - step)
            return target

        pwm_l = smart_ramp(pwm_l, self.current_pwm_L, max_step)
        pwm_r = smart_ramp(pwm_r, self.current_pwm_R, max_step)

        self.current_pwm_L = pwm_l
        self.current_pwm_R = pwm_r

        # Convert sang hệ quy chiếu của Environment
        pwm_l_norm = np.clip(pwm_l / 255.0, -1.0, 1.0)
        pwm_r_norm = np.clip(pwm_r / 255.0, -1.0, 1.0)
        thrust = (pwm_l_norm + pwm_r_norm) / 2.0
        # Sửa lỗi ngược cơ học: Right lấn Left thì xe rẽ Trái (Positive Pivot)
        pivot  = (pwm_r_norm - pwm_l_norm) / 2.0

        return [thrust, pivot]