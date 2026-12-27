from src.env.config import ARENA_INNER_DIAMETER_M, M_TO_PX


def get_reward(env, info, done, state_vec, is_collision):
    # ==========================================
    # 1. KẾT QUẢ TRẬN ĐẤU (TERMINAL REWARDS)
    # ==========================================
    if done:
        winner = info.get("winner")
        steps = info.get("steps", 1000)
        max_steps = 1000.0
        
        time_ratio = min(1.0, steps / max_steps)
        
        if winner == 1:
            return float(150.0 + 250.0 * (1.0 - time_ratio))
        if winner == 2:
            return -200.0
        return -150.0

    r = 0.0

    # ==========================================
    # 2. BÓC TÁCH STATE VECTOR
    # ==========================================
    v_fwd = state_vec[0]
    omega = abs(state_vec[1])
    
    imu_accel_x = state_vec[2]
    imu_accel_y = abs(state_vec[3]) 
    
    tof_front = state_vec[9] 
    sees_opponent = min(state_vec[7:12]) < 1.0 
    
    edge_sensors = state_vec[12:16]
    near_edge = sum(edge_sensors) > 0 

    # ==========================================
    # 3. LOGIC DI CHUYỂN & BÁM ĐUỔI
    # ==========================================
    if v_fwd > 0.2 and tof_front < 0.8:
        r += 0.03 * v_fwd * (1.0 - tof_front)

    # [FIXED] TUYỆT ĐỐI KHÔNG PHẠT KHI XOAY ĐẦU (Quét Radar)
    # Xóa hoàn toàn: if omega > 0.5 and v_fwd < 0.2 and not sees_opponent...

    # [FIXED] Tăng hình phạt khi mất dấu để ép AI phải liên tục động não và xoay xe tìm kiếm
    if not sees_opponent:
        r -= 0.03

    # Chỉ thưởng bám thẳng khi robot thực sự đang tiến lên (tránh bẫy đứng yên nhìn địch)
    if tof_front < 1.0 and omega < 0.3 and v_fwd > 0.1:
        r += 0.04 * (1.0 - tof_front)

    # ==========================================
    # 4. GIAO TRANH, PHÒNG THỦ & ĐẨY LÙI (FULL COMBAT)
    # ==========================================
    if is_collision:
        # Bị húc ngang hông (T-Bone) -> Trừ điểm dựa trên chấn động IMU
        if imu_accel_y > 0.2:
            r -= min(0.3, 0.2 * imu_accel_y)
            
        r2_dist = info.get("r2_dist")
        r2_dist_prev = info.get("r2_dist_prev")
        if r2_dist is not None and r2_dist_prev is not None:
            delta_dist_px = r2_dist - r2_dist_prev
            
            # Khuyến khích cày ủi thực tế (ở 120Hz mỗi step đẩy địch được ~0.3–1.8px)
            if delta_dist_px > 0.2:
                delta_dist_m = delta_dist_px / M_TO_PX
                r += 5.0 * delta_dist_m

        self_dot = info.get("r1_dot", 0.0)
        opp_dot_raw = info.get("r2_dot", 0.0)

        # PHẠT BỊ ĐÂM GÓC YẾU (Ép AI phản xạ lách góc khi FSM lao tới)
        if opp_dot_raw > 0.3:
            if self_dot < -0.3:
                r -= 0.10  # Bị đâm sau lưng
            elif self_dot < 0.3:
                r -= 0.05  # Bị đâm sườn

        # THƯỞNG TẤN CÔNG GÓC YẾU (Sườn & 45 độ)
        opp_dot = abs(opp_dot_raw)
        if self_dot > 0.5:
            if opp_dot < 0.3:
                r += 0.03  
            elif 0.3 <= opp_dot < 0.8:
                r += 0.01

    # ==========================================
    # 5. SINH TỒN (EDGE AVOIDANCE)
    # ==========================================
    if near_edge:
        front_edge = (edge_sensors[1] > 0.5) or (edge_sensors[2] > 0.5)
        rear_edge = (edge_sensors[0] > 0.5) or (edge_sensors[3] > 0.5)

        if (front_edge and v_fwd > 0.0) or (rear_edge and v_fwd < 0.0):
            r -= 0.15

    # ==========================================
    # 6. KIỂM SOÁT ĐỘNG CƠ CƠ ĐIỆN TỬ (BẢO VỆ PHẦN CỨNG)
    # ==========================================
    # 6.1 Phạt quá nhiệt (Stall Heat Penalty)
    stall_heat = info.get("r1_stall_heat", 0.0)
    if stall_heat > 0.85:
        current_dot = info.get("r1_dot", 0.0)
        # Tha bổng nếu đang húc đúng góc và sinh công có ích
        is_doing_useful_work = (current_dot >= 0.5) and is_collision
        
        if not is_doing_useful_work:
            r -= 0.03

    # 6.2 Phạt trượt lốp (Ép AI học throttle control, không đè ga thô bạo)
    if info.get("r1_slipping", False):
        r -= 0.01

    # 6.3 Phạt giật cục (Action Smoothing) bảo vệ driver BTS7960
    action = info.get("r1_action")
    action_prev = info.get("r1_action_prev")
    if action is not None and action_prev is not None:
        delta_throttle = abs(action[0] - action_prev[0])
        r -= 0.002 * delta_throttle

    # ==========================================
    # 7. HIỆU ỨNG MẶT NÊM (PITCH ANGLE)
    # ==========================================
    # Khuyến khích chui gầm, phạt khi bị nhấc bổng mũi
    if info.get("r1_lifted_front", False):
        r -= 0.2
    elif info.get("r1_lifted_rear", False):
        r += 0.05 
    
    # ==========================================
    # 8. CHIẾN THUẬT KIỂM SOÁT KHÔNG GIAN (RING CONTROL)
    # ==========================================
    r1_dist = info.get("r1_dist")
    if r1_dist is not None:
        r_inner_px = (ARENA_INNER_DIAMETER_M / 2.0) * M_TO_PX
        dist_norm = min(1.0, r1_dist / r_inner_px)
        
        # [FIXED] Chống "Nằm ườn": Chỉ cấp phát điểm Ring Control khi ĐANG CHỈ MẶT VỀ PHÍA ĐỐI THỦ
        if sees_opponent:
            r += 0.005 * (1.0 - dist_norm)
        
    return float(r)