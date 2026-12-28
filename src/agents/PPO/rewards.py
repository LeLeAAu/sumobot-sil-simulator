from src.env.config import ARENA_INNER_DIAMETER_M, M_TO_PX


def get_reward(env, info, done, state_vec, is_collision, max_steps: float = 1000.0):
    # ==========================================
    # 1. KẾT QUẢ TRẬN ĐẤU (SCALED TERMINAL REWARDS)
    # ==========================================
    # Giữ thang điểm terminal vừa phải (~±25..35) để Critic học ổn định (không nổ MSE)
    if done:
        winner = info.get("winner", 0)
        steps = float(info.get("steps", max_steps))
        time_ratio = min(1.0, steps / max(1.0, float(max_steps)))

        if winner == 1:
            return float(20.0 + 15.0 * (1.0 - time_ratio))
        if winner == 2:
            return -25.0
        # Hết giờ (Hòa) bị phạt nặng để triệt tiêu chiến thuật "nằm ườn câu giờ"
        return -12.0

    r = 0.0

    # ==========================================
    # 2. BÓC TÁCH STATE VECTOR (OBS_SIZE = 16)
    # ==========================================
    # [0]: v_fwd_norm (-1..1), [1]: omega_norm (-1..1; dương tăng góc -> về phía +45/+90)
    # [2..6]: IMU (ax, ay, pitch, roll, impact)
    # [7..11]: ToF [-90°, -45°, 0°(F), +45°, +90°] (0=sát, 1=mù)
    # [12..15]: Edge [RR, FR, FL, RL] (1=trắng, 0=an toàn)
    v_fwd = float(state_vec[0])
    omega = float(state_vec[1])
    abs_omega = abs(omega)

    imu_accel_y = abs(float(state_vec[3]))

    tof_m90 = float(state_vec[7])
    tof_m45 = float(state_vec[8])
    tof_front = float(state_vec[9])
    tof_p45 = float(state_vec[10])
    tof_p90 = float(state_vec[11])
    min_tof = min(tof_m90, tof_m45, tof_front, tof_p45, tof_p90)
    sees_opponent = min_tof < 0.99

    edge_rr = float(state_vec[12]) > 0.5
    edge_fr = float(state_vec[13]) > 0.5
    edge_fl = float(state_vec[14]) > 0.5
    edge_rl = float(state_vec[15]) > 0.5
    front_edge = edge_fr or edge_fl
    rear_edge = edge_rr or edge_rl

    # ==========================================
    # 3. SĂN MỤC TIÊU, XOAY ĐÚNG HƯỚNG & CHỐNG ĐỨNG IM
    # ==========================================
    if sees_opponent:
        neg_side = min(tof_m90, tof_m45)  # Địch ở góc âm (-45/-90) -> cần omega < 0
        pos_side = min(tof_p45, tof_p90)  # Địch ở góc dương (+45/+90) -> cần omega > 0

        if tof_front < 0.99:
            # Địch đang trước mũi: thưởng mạnh khi lao thẳng vào húc
            if v_fwd > 0.15:
                r += 0.045 * v_fwd * (1.0 - tof_front)
            # Thưởng giữ thẳng mũi CHỈ KHI đang tiến tới (không thưởng đứng im nhìn nhau)
            if abs_omega < 0.35 and v_fwd > 0.12:
                r += 0.02 * (1.0 - tof_front)
            # Phạt lùi vô cớ khi đang thấy địch trước mặt mà không chạm vạch
            if v_fwd < -0.15 and not front_edge:
                r -= 0.02
        elif neg_side < pos_side:
            # Địch ở phía góc âm -> thưởng xoay theo chiều âm (omega < 0)
            if omega < -0.10:
                r += 0.03 * min(1.0, -omega)
            elif omega > 0.10:
                r -= 0.015
        else:
            # Địch ở phía góc dương -> thưởng xoay theo chiều dương (omega > 0)
            if omega > 0.10:
                r += 0.03 * min(1.0, omega)
            elif omega < -0.10:
                r -= 0.015
    else:
        # Mất dấu mục tiêu -> phạt nhẹ mỗi tick, nhưng thưởng nếu chủ động xoay radar tìm
        r -= 0.015
        if abs_omega > 0.25:
            r += 0.012

    # Phạt cứng hành vi "đứng im như tượng" giữa sân (Anti-Camping)
    if abs(v_fwd) < 0.08 and abs_omega < 0.08 and not is_collision:
        r -= 0.025

    # ==========================================
    # 4. GIAO TRANH, ĐẨY LÙI & CHUI GẦM
    # ==========================================
    self_dot = float(info.get("r1_dot", 0.0))
    opp_dot_raw = float(info.get("r2_dot", 0.0))

    if is_collision:
        # Tiến độ đẩy địch ra xa tâm sàn vs bị địch đẩy lùi (m/step)
        r2_dist = info.get("r2_dist")
        r2_dist_prev = info.get("r2_dist_prev")
        if r2_dist is not None and r2_dist_prev is not None:
            delta_opp_m = (r2_dist - r2_dist_prev) / M_TO_PX
            r += max(-0.12, min(0.30, 12.0 * delta_opp_m))

        r1_dist = info.get("r1_dist")
        r1_dist_prev = info.get("r1_dist_prev")
        if r1_dist is not None and r1_dist_prev is not None:
            delta_self_m = (r1_dist - r1_dist_prev) / M_TO_PX
            if delta_self_m > 0.0:
                r -= min(0.20, 8.0 * delta_self_m)

        # Thưởng ép ga đâm trực diện và húc ngang hông đối thủ
        if self_dot > 0.6 and v_fwd > 0.2:
            r += 0.025
        if self_dot > 0.5 and abs(opp_dot_raw) < 0.4:
            r += 0.03

        # Phạt bị húc hông / sau lưng
        if opp_dot_raw > 0.4:
            if self_dot < -0.3:
                r -= 0.06
            elif self_dot < 0.2:
                r -= 0.035

        if imu_accel_y > 0.35:
            r -= min(0.10, 0.08 * imu_accel_y)

        # Hiệu ứng mặt nêm
        if info.get("r1_lifting", False):
            r += 0.05
        if info.get("r1_lifted_front", False):
            r -= 0.05

    # ==========================================
    # 5. SINH TỒN BIÊN SÀN (EDGE AVOIDANCE)
    # ==========================================
    if front_edge:
        if v_fwd > 0.05:
            r -= 0.25 * min(1.0, v_fwd + 0.3)
        elif v_fwd < -0.10:
            r += 0.04

    if rear_edge:
        if v_fwd < -0.05:
            r -= 0.25 * min(1.0, abs(v_fwd) + 0.3)
        elif v_fwd > 0.10:
            r += 0.04

    # ==========================================
    # 6. KIỂM SOÁT KHÔNG GIAN & BẢO VỆ NHIỆT NHẸ
    # ==========================================
    r1_dist = info.get("r1_dist")
    if r1_dist is not None:
        r_inner_px = (ARENA_INNER_DIAMETER_M / 2.0) * M_TO_PX
        dist_norm = min(1.2, r1_dist / max(1.0, r_inner_px))
        if sees_opponent and dist_norm < 1.0:
            r += 0.003 * (1.0 - dist_norm)
        elif dist_norm > 0.90:
            r -= 0.02

    # Bảo vệ nhiệt & Traction Control thực tế:
    # Khi đang ghìm kẹt mặt đối mặt (|v| < 0.15), đè 100% ga lúc bánh trượt chỉ đốt nóng motor mà không tăng lực đẩy.
    # Khuyến khích PPO điều tiết ga hợp lý (~35–68%) hoặc đổi góc thay vì tự nướng chín motor lên 100%.
    stall_heat = float(info.get("r1_stall_heat", 0.0))
    if stall_heat > 0.60:
        r -= 0.025 * ((stall_heat - 0.60) / 0.40)

    r1_act = info.get("r1_action")
    if is_collision and abs(v_fwd) < 0.15 and r1_act is not None:
        throt = float(r1_act[0])
        if info.get("r1_slipping", False) and abs(throt) > 0.72 and stall_heat > 0.30:
            r -= 0.015
        elif self_dot > 0.6 and 0.25 <= throt <= 0.68 and stall_heat < 0.55:
            r += 0.010

    return float(r)
