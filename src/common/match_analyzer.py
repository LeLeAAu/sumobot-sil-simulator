"""
Headless Match Telemetry & Replay Analyzer for SumoBot SIL Simulator.

Chạy N trận mô phỏng headless, ghi lại đầy đủ diễn biến (chuyển trạng thái FSM,
va chạm, chui gầm, góc pitch/roll, vị trí bánh, nguyên nhân thắng/thua) ra JSON/TXT
và vẽ biểu đồ quỹ đạo + telemetry cho trận tiêu biểu để phân tích lỗi vật lý hoặc thuật toán.

Cách chạy:
    $env:PYTHONPATH="$PWD;$PWD\src\common"
    .\venv\Scripts\python.exe src\common\match_analyzer.py --rounds 12 --max-steps 1800
"""

import argparse
import json
import math
import os
import sys
import io

if sys.stdout.encoding != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.env.config import (
    AI_HZ,
    ARENA_DIAMETER_M,
    ARENA_INNER_DIAMETER_M,
    M_TO_PX,
    OBS_SIZE,
    TIP_OVER_ANGLE_DEG,
)
from src.env.sumo_env import SumoEnv
from src.agents.FSM_Agent.fsm_agent import FSMAgent
from src.agents.dummy_agent import DummyAgent
from src.agents.real_dummy_agent import RealDummyAgent
from src.common.cross_play import ROBOT_1_STATS, ROBOT_2_STATS, apply_robot_stats, load_ai_model
from src.env.opponent_profiles import (
    get_opponent_profile,
    list_opponent_profiles,
    sample_utc_opponent_profile,
)


class _PPOEvalWrapper:
    def __init__(self, model_path: str):
        import torch
        from src.agents.PPO.agent import create_agent

        self.torch = torch
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = create_agent(OBS_SIZE, 128).to(self.device)
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"PPO checkpoint not found: {model_path}")
        self.model.load_state_dict(torch.load(model_path, map_location=self.device, weights_only=True))
        self.model.eval()
        self.current_state_name = "PPO_POLICY"

    def reset(self):
        pass

    def select_action(self, obs):
        with self.torch.no_grad():
            obs_t = self.torch.as_tensor(obs, dtype=self.torch.float32, device=self.device).unsqueeze(0)
            action_params, _ = self.model(obs_t)
            mu, _ = self.torch.chunk(action_params, 2, dim=-1)
            return self.torch.tanh(mu).cpu().numpy().flatten()


def _make_agent(kind: str, model_path: str = "", power_scale: float = 1.0):
    if kind == "fsm":
        return FSMAgent()
    if kind == "dummy":
        return DummyAgent(power_scale=power_scale)
    if kind == "real_dummy":
        return RealDummyAgent()
    if kind == "ppo":
        path = model_path or "models/checkpoints/PPO/model_best.pt"
        return _PPOEvalWrapper(path)
    if kind == "sac":
        import torch
        path = model_path or "auto"
        wrapper = load_ai_model(path, "sac", torch.device("cpu"))
        if wrapper is None:
            raise FileNotFoundError(f"SAC checkpoint not found: {path}")
        wrapper.current_state_name = "SAC_POLICY"
        return wrapper
    raise ValueError(f"Unsupported agent type for analyzer: {kind}")


def run_analysis(
    rounds: int = 12,
    max_steps: int = 1800,
    p1_kind: str = "fsm",
    p2_kind: str = "dummy",
    p1_model: str = "",
    p2_model: str = "",
    p2_power: float = 1.0,
    domain_rand: bool = True,
    seed: int = 42,
    out_dir: str = "results/analysis",
    equal_hardware: bool = False,
    p2_profile: str = "default",
):
    os.makedirs(out_dir, exist_ok=True)
    np.random.seed(seed)

    env = SumoEnv(render_mode=False, domain_randomization=domain_rand)
    a1_agent = _make_agent(p1_kind, model_path=p1_model)
    a2_agent = _make_agent(p2_kind, model_path=p2_model, power_scale=p2_power)

    stats1 = ROBOT_1_STATS

    round_reports = []
    worst_loss_trace = None

    for rnd in range(1, rounds + 1):
        if p2_profile == "utc_pool":
            stats2 = sample_utc_opponent_profile()
        elif p2_profile != "default":
            stats2 = get_opponent_profile(p2_profile)
        else:
            stats2 = ROBOT_1_STATS if equal_hardware else ROBOT_2_STATS
        sc_idx = env.scenario_index
        env.reset(randPositions=True)
        apply_robot_stats(env, stats1, stats2)
        obs = env._get_all_state_vecs()
        env.last_state_vecs = obs

        if hasattr(a1_agent, "reset"):
            a1_agent.reset()
        if hasattr(a2_agent, "reset"):
            a2_agent.reset()

        start_info = {
            "scenario_index": sc_idx,
            "r1_start": [round(env.robot1.x / M_TO_PX, 3), round(env.robot1.y / M_TO_PX, 3), round(env.robot1.angle, 1)],
            "r2_start": [round(env.robot2.x / M_TO_PX, 3), round(env.robot2.y / M_TO_PX, 3), round(env.robot2.angle, 1)],
            "arena_friction_scale": round(env.arena_friction_scale, 3),
        }

        events = []
        last_s1 = getattr(a1_agent, "current_state_name", p1_kind.upper())
        last_s2 = getattr(a2_agent, "current_state_name", p2_kind.upper())
        events.append({"t_s": 0.0, "step": 0, "event": f"START R1={last_s1}, R2={last_s2}"})

        trace = {
            "t": [], "r1_x": [], "r1_y": [], "r2_x": [], "r2_y": [],
            "r1_dist": [], "r2_dist": [],
            "r1_pitch": [], "r1_roll": [], "r2_pitch": [], "r2_roll": [],
            "r1_state": [], "r2_state": [], "collision": [], "r1_load": [], "r2_load": [],
        }

        peak_r1_pitch = 0.0
        peak_r1_roll = 0.0
        peak_r2_pitch = 0.0
        peak_r2_roll = 0.0
        coll_steps = 0
        r1_lift_steps = 0
        r2_lift_steps = 0
        first_coll_step = None

        env_done = False
        info = {"winner": 0, "win_reason": "TIMEOUT"}

        for step in range(1, max_steps + 1):
            act1 = a1_agent.select_action(obs[0])
            act2 = a2_agent.select_action(obs[1])

            s1 = getattr(a1_agent, "current_state_name", p1_kind.upper())
            s2 = getattr(a2_agent, "current_state_name", p2_kind.upper())
            t_s = step / AI_HZ

            if s1 != last_s1:
                events.append({"t_s": round(t_s, 3), "step": step, "event": f"R1_STATE {last_s1} -> {s1}"})
                last_s1 = s1
            if s2 != last_s2:
                events.append({"t_s": round(t_s, 3), "step": step, "event": f"R2_STATE {last_s2} -> {s2}"})
                last_s2 = s2

            obs, _, env_done, info = env.step(act1, act2)

            r1, r2 = env.robot1, env.robot2
            if abs(r1.pitch) > abs(peak_r1_pitch): peak_r1_pitch = r1.pitch
            if abs(r1.roll)  > abs(peak_r1_roll):  peak_r1_roll  = r1.roll
            if abs(r2.pitch) > abs(peak_r2_pitch): peak_r2_pitch = r2.pitch
            if abs(r2.roll)  > abs(peak_r2_roll):  peak_r2_roll  = r2.roll

            if info.get("is_collision"):
                coll_steps += 1
                if first_coll_step is None:
                    first_coll_step = step
                    events.append({
                        "t_s": round(t_s, 3), "step": step,
                        "event": f"FIRST_COLLISION (r1_dot={info['r1_dot']:.2f}, r2_dot={info['r2_dot']:.2f})"
                    })
            if info.get("r1_lifting"):
                r1_lift_steps += 1
            if info.get("r2_lifting"):
                r2_lift_steps += 1

            trace["t"].append(t_s)
            trace["r1_x"].append(r1.x / M_TO_PX)
            trace["r1_y"].append(r1.y / M_TO_PX)
            trace["r2_x"].append(r2.x / M_TO_PX)
            trace["r2_y"].append(r2.y / M_TO_PX)
            trace["r1_dist"].append(math.hypot(r1.x, r1.y) / M_TO_PX)
            trace["r2_dist"].append(math.hypot(r2.x, r2.y) / M_TO_PX)
            trace["r1_pitch"].append(r1.pitch)
            trace["r1_roll"].append(r1.roll)
            trace["r2_pitch"].append(r2.pitch)
            trace["r2_roll"].append(r2.roll)
            trace["r1_state"].append(s1)
            trace["r2_state"].append(s2)
            trace["collision"].append(1 if info.get("is_collision") else 0)
            trace["r1_load"].append(r1.normal_load_scale)
            trace["r2_load"].append(r2.normal_load_scale)

            if env_done:
                events.append({
                    "t_s": round(t_s, 3), "step": step,
                    "event": f"END winner={info['winner']} reason={info.get('win_reason')} "
                             f"R1_dist={trace['r1_dist'][-1]:.3f}m R1_pitch={r1.pitch:.1f}deg R1_roll={r1.roll:.1f}deg "
                             f"R2_dist={trace['r2_dist'][-1]:.3f}m R2_pitch={r2.pitch:.1f}deg R2_roll={r2.roll:.1f}deg"
                })
                break

        win_reason = info.get("win_reason", "TIMEOUT") if env_done else "TIMEOUT"
        winner = info.get("winner", 0) if env_done else 0

        report = {
            "round": rnd,
            "winner": winner,
            "win_reason": win_reason,
            "duration_s": round(len(trace["t"]) / AI_HZ, 2),
            "steps": len(trace["t"]),
            "start": start_info,
            "stats": {
                "collision_steps": coll_steps,
                "first_collision_s": round(first_coll_step / AI_HZ, 3) if first_coll_step else None,
                "r1_lifting_steps": r1_lift_steps,
                "r2_lifting_steps": r2_lift_steps,
                "r1_final_dist_m": round(trace["r1_dist"][-1], 3),
                "r2_final_dist_m": round(trace["r2_dist"][-1], 3),
                "r1_peak_pitch_deg": round(peak_r1_pitch, 1),
                "r1_peak_roll_deg": round(peak_r1_roll, 1),
                "r2_peak_pitch_deg": round(peak_r2_pitch, 1),
                "r2_peak_roll_deg": round(peak_r2_roll, 1),
            },
            "events": events[:40],
        }
        round_reports.append(report)

        # Lưu trace trận tiêu biểu (ưu tiên trận R1 thua nhanh hoặc trận đầu tiên)
        if worst_loss_trace is None or (winner == 2 and report["steps"] < worst_loss_trace[0]["steps"]):
            worst_loss_trace = (report, trace)

    # Tổng hợp thống kê
    wins_r1 = sum(1 for r in round_reports if r["winner"] == 1)
    wins_r2 = sum(1 for r in round_reports if r["winner"] == 2)
    draws   = sum(1 for r in round_reports if r["winner"] == 0)
    reasons_count = {}
    for r in round_reports:
        key = r["win_reason"].split("(")[0]
        reasons_count[key] = reasons_count.get(key, 0) + 1

    summary = {
        "matchup": f"{p1_kind.upper()} vs {p2_kind.upper()}",
        "equal_hardware": equal_hardware,
        "rounds": rounds,
        "score": {"R1": wins_r1, "R2": wins_r2, "Draw": draws},
        "win_reasons_breakdown": reasons_count,
        "rounds_detail": round_reports,
    }

    json_path = os.path.join(out_dir, "latest_match_report.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    # Xuất bản tóm tắt dễ đọc
    lines = [
        "=" * 78,
        f"MATCH ANALYSIS: {summary['matchup']} | Equal HW: {equal_hardware} | Score R1={wins_r1} R2={wins_r2} Draw={draws}",
        f"Win Reasons: {reasons_count}",
        "=" * 78,
    ]
    for r in round_reports:
        st = r["stats"]
        lines.append(
            f"Rnd {r['round']:02d} (Sc{r['start']['scenario_index']:02d}) | W={r['winner']} | {r['win_reason']:28s} | "
            f"t={r['duration_s']:5.2f}s | R1_d={st['r1_final_dist_m']:.2f}m pitch={st['r1_peak_pitch_deg']:5.1f}° roll={st['r1_peak_roll_deg']:5.1f}° | "
            f"R2_d={st['r2_final_dist_m']:.2f}m pitch={st['r2_peak_pitch_deg']:5.1f}° | scoop(R1/R2)={st['r1_lifting_steps']}/{st['r2_lifting_steps']}"
        )

    if worst_loss_trace is not None:
        rep, tr = worst_loss_trace
        lines.append("\n--- FEATURED ROUND TIMELINE (Round %02d: %s) ---" % (rep["round"], rep["win_reason"]))
        for ev in rep["events"]:
            lines.append(f"  t={ev['t_s']:6.3f}s (step {ev['step']:4d}): {ev['event']}")

        # Vẽ biểu đồ trực quan 2x2 để nhìn rõ nguyên nhân
        plot_path = os.path.join(out_dir, "latest_match_plot.png")
        _save_diagnostic_plot(rep, tr, plot_path, p1_label=p1_kind.upper(), p2_label=p2_kind.upper())

    txt_report = "\n".join(lines)
    txt_path = os.path.join(out_dir, "latest_match_report.txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(txt_report)

    print(txt_report)
    print(f"\nSaved report -> {txt_path}")
    print(f"Saved JSON   -> {json_path}")


def _save_diagnostic_plot(rep, tr, plot_path, p1_label="R1", p2_label="R2"):
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle(
        f"Round {rep['round']} Diagnosis ({p1_label} vs {p2_label}) | Winner: R{rep['winner']} ({rep['win_reason']}) | Duration: {rep['duration_s']}s",
        fontsize=12, fontweight="bold",
    )

    # 1. Top-down Arena Trajectory
    ax = axes[0, 0]
    r_out = ARENA_DIAMETER_M / 2.0
    r_in  = ARENA_INNER_DIAMETER_M / 2.0
    th = np.linspace(0, 2 * np.pi, 200)
    ax.plot(r_out * np.cos(th), r_out * np.sin(th), "k-", lw=2, label="Outer Edge (50cm)")
    ax.plot(r_in  * np.cos(th), r_in  * np.sin(th), "k--", lw=1, label="Inner Core (45cm)")
    ax.plot(tr["r1_x"], tr["r1_y"], color="#E16E23", lw=2, label=f"R1 ({p1_label})")
    ax.plot(tr["r2_x"], tr["r2_y"], color="#4191DC", lw=2, label=f"R2 ({p2_label})")
    ax.scatter([tr["r1_x"][0]], [tr["r1_y"][0]], color="#E16E23", marker="o", s=50)
    ax.scatter([tr["r2_x"][0]], [tr["r2_y"][0]], color="#4191DC", marker="o", s=50)
    ax.scatter([tr["r1_x"][-1]], [tr["r1_y"][-1]], color="#E16E23", marker="X", s=90)
    ax.scatter([tr["r2_x"][-1]], [tr["r2_y"][-1]], color="#4191DC", marker="X", s=90)
    ax.set_aspect("equal")
    ax.set_xlim(-0.6, 0.6)
    ax.set_ylim(-0.6, 0.6)
    ax.set_title("Arena Trajectory (m)")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(True, linestyle=":", alpha=0.5)

    # 2. Pitch & Roll over time
    ax = axes[0, 1]
    t = tr["t"]
    ax.plot(t, tr["r1_pitch"], color="#E16E23", lw=1.8, label="R1 Pitch")
    ax.plot(t, tr["r1_roll"],  color="#E16E23", lw=1.2, ls="--", label="R1 Roll")
    ax.plot(t, tr["r2_pitch"], color="#4191DC", lw=1.5, alpha=0.8, label="R2 Pitch")
    ax.axhline(TIP_OVER_ANGLE_DEG, color="red", ls=":", label=f"Tip-over ({TIP_OVER_ANGLE_DEG}°)")
    ax.axhline(-TIP_OVER_ANGLE_DEG, color="red", ls=":")
    ax.set_title("Pitch & Roll Angles (deg)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Degrees")
    ax.legend(fontsize=8)
    ax.grid(True, linestyle=":", alpha=0.5)

    # 3. Distance to Arena Center over time
    ax = axes[1, 0]
    ax.plot(t, tr["r1_dist"], color="#E16E23", lw=1.8, label="R1 Dist from Center")
    ax.plot(t, tr["r2_dist"], color="#4191DC", lw=1.8, label="R2 Dist from Center")
    ax.axhline(r_in,  color="gray", ls="--", label="White Line Start (0.45m)")
    ax.axhline(r_out, color="red",  ls="-",  label="Ring Edge (0.50m)")
    ax.set_title("Distance to Arena Center (m)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Meters")
    ax.legend(fontsize=8)
    ax.grid(True, linestyle=":", alpha=0.5)

    # 4. Normal Load Scale & Collisions
    ax = axes[1, 1]
    ax.plot(t, tr["r1_load"], color="#E16E23", lw=1.8, label="R1 Normal Load Scale")
    ax.plot(t, tr["r2_load"], color="#4191DC", lw=1.8, label="R2 Normal Load Scale")
    ax.fill_between(t, 0, tr["collision"], color="gray", alpha=0.18, label="Collision Active")
    ax.set_title("Normal Load Transfer (Scoop Effect) & Contact")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Load Multiplier")
    ax.legend(fontsize=8)
    ax.grid(True, linestyle=":", alpha=0.5)

    plt.tight_layout()
    plt.savefig(plot_path, dpi=130)
    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SumoBot Match Telemetry & Replay Analyzer")
    parser.add_argument("--rounds", type=int, default=12)
    parser.add_argument("--max-steps", type=int, default=1800)
    parser.add_argument("--p1", type=str, default="fsm")
    parser.add_argument("--p2", type=str, default="dummy")
    parser.add_argument("--p1-model", type=str, default="")
    parser.add_argument("--p2-model", type=str, default="")
    parser.add_argument("--p2-power", type=float, default=1.0, help="Power scale for DummyAgent P2 (0.25..1.0)")
    parser.add_argument("--equal-hw", action="store_true", help="Use identical ROBOT_1_STATS for both bots")
    parser.add_argument(
        "--p2-profile",
        type=str,
        default="default",
        help=f"Opponent hardware profile: 'default', 'utc_pool', or one of {list_opponent_profiles()}",
    )
    parser.add_argument("--out-dir", type=str, default="results/analysis")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    run_analysis(
        rounds=args.rounds,
        max_steps=args.max_steps,
        p1_kind=args.p1,
        p2_kind=args.p2,
        p1_model=args.p1_model,
        p2_model=args.p2_model,
        p2_power=args.p2_power,
        equal_hardware=args.equal_hw,
        p2_profile=args.p2_profile,
        out_dir=args.out_dir,
        seed=args.seed,
    )
