# elo_tournament.py

import os
import argparse
from datetime import datetime

import numpy as np
import torch
from tqdm import tqdm

from src.agents.PPO.agent import create_agent
from src.common.cross_play import ROBOT_1_STATS, ROBOT_2_STATS, apply_robot_stats
from src.common.tournament_plots import save_tournament_plots
from src.env.sumo_env import SumoEnv
from src.env.config import OBS_SIZE

# Load module ELO vừa được cô lập
from src.metrics.elo import EloSystem

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MAX_STEPS = 1000

def load_ai_model(path, arch, device):
    try:
        if arch == "ppo":
            model = create_agent(OBS_SIZE, 128).to(device)
        else:
            return None

        state_dict = torch.load(path, map_location=device)

        model.load_state_dict(state_dict)
        model.eval()
        return model
    except Exception as e:
        print(f"[!] Load Error {path}: {e}")
        return None

def get_tournament_action(model, arch, obs, device):
    with torch.no_grad():
        if arch == "ppo":
            obs_t = torch.FloatTensor(obs).to(device).unsqueeze(0)
            action_params, _ = model(obs_t)
            mu, _ = torch.chunk(action_params, 2, dim=-1)
            return torch.tanh(mu).cpu().numpy().flatten()
    return np.zeros(2)

def main():
    # --- THIẾT LẬP COMMAND LINE INTERFACE (CLI) ---
    parser = argparse.ArgumentParser(description="SumoBot AI Tournament System")
    parser.add_argument("--ppo", nargs='*', default=[], help="Danh sách thư mục chứa model PPO")
    parser.add_argument("--fights", type=int, default=50, help="Số trận đối đầu giữa mỗi cặp (default: 50)")
    parser.add_argument("--base-elo", type=float, default=1200.0, help="ELO khởi điểm (default: 1200)")
    parser.add_argument("--k-factor", type=float, default=32.0, help="Hệ số biến động K-Factor (default: 32)")
    parser.add_argument("--out-dir", type=str, default="results/tournaments", help="Thư mục lưu kết quả")
    args = parser.parse_args()

    # Xây dựng Directory Map động từ các tham số CLI
    dir_map = {}
    for path in args.ppo: dir_map[path] = "PPO"

    if not dir_map:
        print("\n[!] Lỗi: Bạn chưa cung cấp bất kỳ thư mục model nào.")
        print("Sử dụng tham số --help để xem cú pháp. Ví dụ:")
        print("python elo_tournament.py --ppo path/to/ppo_models\n")
        return

    TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
    CURRENT_TOURNAMENT_DIR = os.path.join(args.out_dir, f"tournament_elo_{TIMESTAMP}")
    LEADERBOARD_PATH = os.path.join(CURRENT_TOURNAMENT_DIR, "leaderboard.txt")
    os.makedirs(CURRENT_TOURNAMENT_DIR, exist_ok=True)

    # Khởi tạo class ELO
    elo_sys = EloSystem(base_elo=args.base_elo, k_factor=args.k_factor)

    # Quét model (bỏ qua file optimizer_*.pt)
    models_metadata = []
    for directory, arch_name in dir_map.items():
        if os.path.exists(directory):
            for f in os.listdir(directory):
                if f.endswith(".pt") and not f.startswith("optimizer"):
                    models_metadata.append({
                        "name": f,
                        "path": os.path.join(directory, f),
                        "arch": arch_name,
                    })
        else:
            print(f"[!] Cảnh báo: Không tìm thấy thư mục {directory}")

    if len(models_metadata) < 2:
        print("\n[!] Cần ít nhất 2 model để tổ chức tournament.")
        return

    print(f"Đang nạp {len(models_metadata)} models lên {DEVICE}...")
    loaded_models = {}
    elo_ratings = {}

    for m in models_metadata:
        model_obj = load_ai_model(m["path"], m["arch"].lower(), DEVICE)
        if model_obj:
            model_id = f"{m['arch']}_{m['name']}"
            loaded_models[model_id] = {
                "model": model_obj,
                "arch": m["arch"].lower(),
                "display_name": m["name"],
                "type": m["arch"],
            }
            elo_ratings[model_id] = elo_sys.base_elo

    if len(loaded_models) < 2:
        print("\n[!] Không đủ 2 model hợp lệ sau khi nạp để tổ chức tournament.")
        return

    model_ids = list(loaded_models.keys())
    env = SumoEnv(render_mode=False)

    pairs = [(model_ids[i], model_ids[j]) for i in range(len(model_ids)) for j in range(i + 1, len(model_ids))]
    total_matches = len(pairs) * args.fights
    print(f"\nBắt đầu giải đấu: {len(model_ids)} models, tổng cộng {total_matches} trận.")

    # Chạy mô phỏng
    with tqdm(total=total_matches, desc="Tournament Progress", unit="trận") as pbar:
        for id_a, id_b in pairs:
            m_a_data = loaded_models[id_a]
            m_b_data = loaded_models[id_b]

            for fight_idx in range(args.fights):
                env.reset(randPositions=True)
                apply_robot_stats(env, ROBOT_1_STATS, ROBOT_2_STATS)
                state = env._get_all_state_vecs()
                env.last_state_vecs = state

                # Đảo bên luân phiên để tránh thiên vị vị trí xuất phát
                swap_sides = (fight_idx % 2 == 1)
                r1_data = m_b_data if swap_sides else m_a_data
                r2_data = m_a_data if swap_sides else m_b_data

                done, steps = False, 0
                while not done and steps < MAX_STEPS:
                    act_1 = get_tournament_action(r1_data["model"], r1_data["arch"], state[0], DEVICE)
                    act_2 = get_tournament_action(r2_data["model"], r2_data["arch"], state[1], DEVICE)
                    
                    state, _, done, info = env.step(act_1, act_2)
                    if isinstance(state, tuple): state = state[0]
                    steps += 1

                # Phân định kết quả theo góc nhìn của id_a và cập nhật ELO qua class EloSystem
                winner = info.get("winner")
                if winner == 1:
                    score = 0.0 if swap_sides else 1.0
                elif winner == 2:
                    score = 1.0 if swap_sides else 0.0
                else:
                    score = 0.5
                
                elo_ratings[id_a], elo_ratings[id_b] = elo_sys.update_ratings(
                    elo_ratings[id_a], elo_ratings[id_b], score
                )
                pbar.update(1)

    # Xuất báo cáo
    sorted_ranking = sorted(elo_ratings.items(), key=lambda item: item[1], reverse=True)
    header_fmt = "{:<5} | {:<10} | {:<30} | {:<5}"
    row_fmt = "{:<5} | {:<10} | {:<30} | {:<5}"

    output = [
        "=" * 65,
        f"🏆 KẾT QUẢ GIẢI ĐẤU - {TIMESTAMP}",
        f"Số trận/Cặp: {args.fights} | K-Factor: {args.k_factor}",
        "=" * 65,
        header_fmt.format("Hạng", "Kiến trúc", "Tên Model", "ELO"),
        "-" * 65
    ]

    for i, (m_id, score) in enumerate(sorted_ranking):
        m_info = loaded_models[m_id]
        output.append(row_fmt.format(i + 1, m_info["type"], m_info["display_name"][:28], int(score)))

    result_text = "\n".join(output)
    print("\n" + result_text)

    with open(LEADERBOARD_PATH, "w", encoding="utf-8") as f:
        f.write(result_text)

    save_tournament_plots(sorted_ranking, loaded_models, CURRENT_TOURNAMENT_DIR, TIMESTAMP)
    print(f"\n✅ Dữ liệu và biểu đồ đã lưu tại: {CURRENT_TOURNAMENT_DIR}")

if __name__ == "__main__":
    main()