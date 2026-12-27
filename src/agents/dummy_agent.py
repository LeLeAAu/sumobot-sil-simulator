import math
import numpy as np
from src.env.config import AI_HZ, SENSOR_MAX_DIST_M, V_MAX_MPS

class RobotState:
    """Các trạng thái tối giản cần thiết cho logic chiến đấu cơ bản"""
    ATK_STRIKE     = 2
    ATK_LOCK       = 6
    DEF_EDGE_AVOID = 11
    SEARCH_ENEMY   = 15

    _NAMES = {
        2: "ATK_STRIKE", 6: "ATK_LOCK", 
        11: "DEF_EDGE_AVOID", 15: "SEARCH_ENEMY"
    }

    @classmethod
    def name(cls, state_int):
        return cls._NAMES.get(state_int, f"STATE_{state_int}")

class SystemData:
    """Dữ liệu cảm biến được tối giản"""
    def __init__(self):
        self.dist = [1.0] * 5 
        self.line = [0.0] * 4 
        self.enemy_angle = 0.0  
        self.isTargetLost = True
        self.edgeDetect = False

class DummyAgent:
    def __init__(self, power_scale: float = 1.0):
        self.power_scale = max(0.25, min(1.0, float(power_scale)))
        # ---- Cấu hình ngưỡng ----
        self.CONF_ENY    = 79   # cm — Ngưỡng thấy địch
        self.STRIKE_DIST = 40   # cm — Ngưỡng lao vào tấn công
        
        # ---- Giới hạn công lực (hỗ trợ Curriculum Learning: 0.5 = Easy, 1.0 = Full) ----
        self.PWM_MAX       = 255
        self.PWM_HALF      = int(round(255 * self.power_scale))
        self.PWM_TURN      = max(90, int(round(128 * self.power_scale)))   # Tốc độ xoay tìm kiếm

        # ---- FSM state ----
        self.current_state    = RobotState.SEARCH_ENEMY
        self.current_time     = 0
        self.state_start_time = 0
        self.DT_MS            = 1000.0 / AI_HZ  # Đồng bộ đúng tần số AI_HZ của môi trường
        self.edge_escape_pwm  = [-self.PWM_HALF, -int(self.PWM_HALF * 0.8)]

        self.sys_data = SystemData()

        # Flat attrs cho renderer
        self.enemy_angle = 0.0
        self.v_0 = 0.0

    @property
    def current_state_name(self):
        return RobotState.name(self.current_state)

    def reset(self):
        self.__init__(power_scale=self.power_scale)

    # ==========================================================
    # VÒNG LẶP CHÍNH
    # ==========================================================
    def select_action(self, observation):
        self.current_time += self.DT_MS
        self._run_sensor_task(observation)
        self._check_global_safety()
        action_pwm = self._run_current_state()
        return self._convert_pwm_to_action(action_pwm)

    # ==========================================================
    # CẬP NHẬT CẢM BIẾN
    # ==========================================================
    def _run_sensor_task(self, obs):
        data = self.sys_data

        # 1. Đọc cảm biến khoảng cách (ToF) và lề (TCRT)
        data.dist = [float(obs[7 + k]) * (SENSOR_MAX_DIST_M * 100.0) for k in range(5)]
        data.line = [float(obs[12 + k]) for k in range(4)]
        self.v_0 = float(obs[0]) * V_MAX_MPS

        # 2. Phát hiện vạch
        data.edgeDetect = any(l > 0.5 for l in data.line)

        # 3. Ước lượng góc địch
        sum_x, sum_y, sum_weights = 0.0, 0.0, 0.0
        SENSOR_SIN = [1.0, 0.7071, 0.0, -0.7071, -1.0]
        SENSOR_COS = [0.0, 0.7071, 1.0, 0.7071, 0.0]
        
        for i in range(5):
            if data.dist[i] < self.CONF_ENY:
                weight = 1.0 / max(0.1, data.dist[i])
                sum_x += SENSOR_SIN[i] * weight
                sum_y += SENSOR_COS[i] * weight
                sum_weights += weight

        if sum_weights > 0.0:
            data.enemy_angle = math.degrees(math.atan2(sum_x, sum_y))
            data.isTargetLost = False
        else:
            data.isTargetLost = True

        self.enemy_angle = data.enemy_angle

    # ==========================================================
    # LOGIC CHUYỂN TRẠNG THÁI (SAFETY & OVERRIDES)
    # ==========================================================
    def _check_global_safety(self):
        data = self.sys_data

        # Ưu tiên cao nhất: Tránh biên
        if data.edgeDetect:
            if self.current_state != RobotState.DEF_EDGE_AVOID:
                self._enter_state(RobotState.DEF_EDGE_AVOID)
            return

        # Nếu đang tránh biên mà hết chạm vạch thì không ngắt ngang (đợi timeout của state)
        if self.current_state == RobotState.DEF_EDGE_AVOID:
            return

        # Logic chiến đấu cơ bản
        if data.isTargetLost:
            self._enter_state(RobotState.SEARCH_ENEMY)
        elif data.dist[2] < self.STRIKE_DIST and abs(data.enemy_angle) <= 15.0:
            self._enter_state(RobotState.ATK_STRIKE)
        else:
            self._enter_state(RobotState.ATK_LOCK)

    def _enter_state(self, new_state):
        if self.current_state != new_state:
            self.current_state = new_state
            self.state_start_time = self.current_time

    def _run_current_state(self):
        method = getattr(self, f"_state_{self.current_state}", self._state_15)
        return method()

    # ==========================================================
    # TRIỂN KHAI CÁC TRẠNG THÁI
    # ==========================================================
    def _state_15(self):  # SEARCH_ENEMY
        """Xoay vòng tại chỗ để tìm mục tiêu"""
        return [self.PWM_TURN, -self.PWM_TURN]

    def _state_6(self):  # ATK_LOCK
        """Xoay hướng về phía mục tiêu (Khóa mục tiêu)"""
        data = self.sys_data
        angle = data.enemy_angle

        turn_pwm = int(min(self.PWM_HALF, abs(angle) * 2.5))
        forward_pwm = int(self.PWM_HALF * 0.6) if abs(angle) < 30.0 else 0

        # C++ logic: Góc dương (+) là bên Phải -> Cần rẽ phải (Bánh trái mạnh hơn)
        if angle > 0:
            return [forward_pwm + turn_pwm, forward_pwm - turn_pwm]
        else:
            return [forward_pwm - turn_pwm, forward_pwm + turn_pwm]

    def _state_2(self):  # ATK_STRIKE
        """Lao thẳng tấn công (Fix < 50% công lực)"""
        # Trả về tối đa 127 để thỏa mãn điều kiện "dưới 50% công lực"
        return [self.PWM_HALF, self.PWM_HALF]

    def _state_11(self):  # DEF_EDGE_AVOID
        """Thoát khỏi vạch trắng theo hướng an toàn (trước -> lùi, sau -> tiến)"""
        data = self.sys_data
        elapsed = self.current_time - self.state_start_time

        # Cập nhật hướng thoát dựa trên góc chạm vạch: [0]=RR, [1]=FR, [2]=FL, [3]=RL
        if data.edgeDetect:
            rr, fr, fl, rl = [x > 0.5 for x in data.line]
            front_hit = fl or fr
            rear_hit = rl or rr
            if rear_hit and not front_hit:
                # Chạm vạch sau -> tiến lên để không tự lùi rơi khỏi sàn
                self.edge_escape_pwm = [self.PWM_HALF, int(self.PWM_HALF * 0.8)]
            elif fl and not fr:
                self.edge_escape_pwm = [-int(self.PWM_HALF * 0.8), -self.PWM_HALF]
            else:
                self.edge_escape_pwm = [-self.PWM_HALF, -int(self.PWM_HALF * 0.8)]
        
        # Nếu đã thoát được 400ms (và không còn đạp vạch) thì chuyển sang tìm kiếm
        if elapsed > 400 and not data.edgeDetect:
            self._enter_state(RobotState.SEARCH_ENEMY)
            return [0, 0]

        return self.edge_escape_pwm

    # ==========================================================
    # XUẤT TÍN HIỆU
    # ==========================================================
    def _convert_pwm_to_action(self, pwm_list):
        """Chuyển đổi PWM (-255..255) thành Action Matrix (-1..1)"""
        pwm_l, pwm_r = pwm_list
        pwm_l_norm = np.clip(pwm_l / 255.0, -1.0, 1.0)
        pwm_r_norm = np.clip(pwm_r / 255.0, -1.0, 1.0)
        
        thrust = (pwm_l_norm + pwm_r_norm) / 2.0
        pivot  = (pwm_r_norm - pwm_l_norm) / 2.0
        
        return [thrust, pivot]