"""
SumoBot SIL Simulator — Unified Control Center UI (Bilingual VI / EN)
=====================================================================
Unified desktop launcher replacing individual .bat scripts:
  - Tab 1: Arena & Pygame Viewer (1-click presets + custom P1/P2 + 7 UTC motor profiles)
  - Tab 2: AI Training Manager (SAC BC -> Fine-Tune, PPO Curriculum / UTC Pool / Self-Play + Safe Stop STOP_TRAIN)
  - Tab 3: Telemetry Analyzer (match_analyzer.py), MLflow Dashboard & Checkpoint Status
  - Instant VI / EN language toggle in the top header (or pass --lang en / --lang vi).

Run directly:
    .\venv\Scripts\python.exe src\common\launcher_ui.py
    .\venv\Scripts\python.exe src\common\launcher_ui.py --lang en
Or double-click START_SIMULATOR.bat in the repository root.
"""

import argparse
import datetime
import os
import queue
import subprocess
import sys
import threading
import webbrowser
import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext, ttk

# Resolve repository root (sumobot-sil-simulator)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from src.env.opponent_profiles import UTC_OPPONENT_PROFILES, UTC_PROFILE_ORDER


# --- Dark Slate Color Palette ---
BG_DARK = "#12161f"
BG_CARD = "#1b2230"
BG_INPUT = "#242e42"
FG_TEXT = "#e6edf7"
FG_MUTED = "#94a3b8"
ACCENT = "#3b82f6"
ACCENT_HOVER = "#2563eb"
SUCCESS = "#10b981"
WARNING = "#f59e0b"
DANGER = "#ef4444"
BORDER = "#2d3a52"


# --- Bilingual Dictionary (VI / EN) ---
I18N = {
    "vi": {
        "win_title": "SumoBot SIL Simulator — Control Center",
        "header_title": "SUMOBOT SIL SIMULATOR — TRUNG TÂM ĐIỀU KHIỂN",
        "lang_btn": "🌐 English",
        "status_ready": "● SẴN SÀNG",
        "status_running": "● ĐANG CHẠY: {title}",
        "status_stopping": "● ĐANG DỪNG AN TOÀN...",
        "tab_arena": "  ⚔  Đấu & Xem UI (Arena)  ",
        "tab_train": "  🧠  Huấn luyện AI (Train)  ",
        "tab_tools": "  📊  Phân tích & Model  ",
        "sec_presets": "⚡ KÈO ĐẤU NHANH (1-CLICK)",
        "sec_custom": "🎮 TÙY CHỈNH TRẬN ĐẤU (CHỈ XEM UI — KHÔNG ẢNH HƯỞNG DATA TRAIN)",
        "lbl_p1": "Robot 1 (Cam - Xe bạn):",
        "lbl_p2": "Robot 2 (Xanh - Đối thủ):",
        "lbl_hw": "Phần cứng đối thủ (P2):",
        "lbl_p1_model": "File model P1 (mặc định auto):",
        "lbl_p2_model": "File model P2 (mặc định auto):",
        "lbl_steps": "Thời lượng trận (steps @120Hz):",
        "chk_no_mlflow": "Tắt MLflow khi chỉ xem UI (khởi động nhanh hơn)",
        "btn_run_arena": "▶  CHẠY TRẬN ĐẤU (PYGAME UI)",
        "tip_human": "  Mẹo: Khi chọn Human, dùng phím mũi tên ↑ ↓ ← → để lái xe.",
        "sec_train": "🚀 CHẾ ĐỘ HUẤN LUYỆN AI (GPU RTX / CPU)",
        "lbl_eps": "Episodes:",
        "lbl_max_steps": "Max Steps:",
        "lbl_lr": "LR (PPO/SAC Actor):",
        "chk_render": "Bật UI Pygame (chỉ PPO, chậm hơn)",
        "btn_start_train": "▶  BẮT ĐẦU HUẤN LUYỆN",
        "btn_safe_stop": "🛑  DỪNG AN TOÀN (Tạo cờ STOP_TRAIN — Không mất dữ liệu)",
        "btn_kill": "✖  Ngắt ngay",
        "sec_ckpts": "📦 TRẠNG THÁI MODEL CHECKPOINT HIỆN CÓ",
        "btn_refresh": "↻ Làm mới",
        "btn_open_models": "📂 Mở thư mục models",
        "col_model": "Checkpoint",
        "col_status": "Trạng thái",
        "col_size": "Dung lượng",
        "col_updated": "Cập nhật gần nhất",
        "ckpt_ok": "✅ Có sẵn",
        "ckpt_missing": "— Chưa có",
        "sec_analyzer": "📈 PHÂN TÍCH TELEMETRY (HEADLESS MATCH ANALYZER) & MLFLOW",
        "lbl_an_hw": "Phần cứng P2:",
        "lbl_an_rounds": "Số ván:",
        "btn_run_analyzer": "▶ Chạy Match Analyzer (Xuất biểu đồ PNG)",
        "btn_open_results": "📂 Mở thư mục results/analysis",
        "btn_mlflow": "🌐 Bật MLflow Dashboard (localhost:5000)",
        "sec_console": "💻 LOG TRỰC TIẾP",
        "btn_clear": "Xóa log",
        "init_log": "Sẵn sàng! Chọn kèo nhanh 1-click ở tab Đấu & Xem UI hoặc cấu hình Huấn luyện AI.\n",
        "dlg_pick_model": "Chọn file checkpoint (.pt)",
        "warn_busy_title": "Đang có tiến trình chạy",
        "warn_busy_msg": "Đang có một trận đấu hoặc luồng train đang chạy.\nHãy dừng tiến trình hiện tại trước khi chạy tác vụ mới.",
        "info_no_train_title": "Thông báo",
        "info_no_train_msg": "Hiện không có luồng train nào đang chạy.",
        "confirm_exit_title": "Xác nhận thoát",
        "confirm_exit_msg": "Đang có tiến trình chạy (Arena/Train).\nBạn có muốn đóng Control Center và dừng tiến trình đó không?",
        "err_mlflow_title": "Lỗi MLflow",
        "err_mlflow_msg": "Không thể bật MLflow UI:\n{err}",
        "log_safe_stop": "\n[SAFE STOP] Đã tạo cờ {path} — đang đợi hết tập hiện tại để lưu checkpoint và dừng sạch...\n",
        "log_terminated": "\n[STOP] Đã gửi lệnh ngắt tiến trình.\n",
        "log_done": "\n[DONE] '{title}' kết thúc với mã thoát {rc}.\n",
        "log_mlflow_on": "\n[MLFLOW] Đã bật MLflow UI tại http://localhost:5000\n",
        "bots": [
            ("SAC League (model_best)", "ai", "sac", "models/checkpoints/SAC_League/model_best.pt"),
            ("SAC (model_best)", "ai", "sac", "auto"),
            ("PPO (model_best)", "ai", "ppo", "auto"),
            ("FSM (C++ Port)", "fsm", "fsm", ""),
            ("Dummy (100%)", "dummy", "dummy", ""),
            ("RealDummy (Đứng yên)", "real_dummy", "real_dummy", ""),
            ("Human (Phím mũi tên)", "human", "human", ""),
        ],
        "hw_base": [
            ("Cùng xác CAD (5840-Worm | EqualHW)", "equal_hw"),
            ("Pool 7 động cơ UTC (Random mỗi ván)", "utc_pool"),
            ("BOSS mặc định (ROBOT_2_STATS 30°)", "default_boss"),
        ],
        "presets": [
            ("SAC League vs SAC (Vô địch mới vs cũ)", 0, 1, 0),
            ("SAC League vs FSM (Cùng xác CAD)", 0, 3, 0),
            ("SAC vs FSM (Cùng xác CAD)", 1, 3, 0),
            ("SAC vs PPO (Đại chiến AI)", 1, 2, 0),
            ("SAC vs Pool 7 động cơ UTC", 1, 4, 1),
            ("FSM vs Pool 7 động cơ UTC", 3, 4, 1),
        ],
        "train_modes": [
            ("sac_league", "SAC Self-Play League: AI vs Quá khứ (PFSP) + FSM + Tankers + Pool 7 động cơ UTC (Nâng cao)"),
            ("sac_full", "SAC Trọn bộ: Phase 1 BC (clone FSM ~2p) → Phase 2 SAC trên Pool 7 động cơ UTC"),
            ("sac_bc", "SAC Phase 1: Chỉ chạy Behavior Cloning từ FSM (tạo model_bc.pt ~2 phút)"),
            ("sac_finetune", "SAC Phase 2: Tiếp tục Fine-Tune SAC từ model_best.pt / model_bc.pt trên Pool 7 động cơ UTC"),
            ("ppo_utc", "PPO Curriculum Stage 3: Fine-Tune PPO từ model_best.pt trên Pool 7 động cơ UTC"),
            ("ppo_resume", "PPO Curriculum: Tiếp tục train từ checkpoint gần nhất (model_final_interrupt / model_best)"),
            ("ppo_dummy", "PPO Stage 2: Chỉ train đấu với DummyAgent (khóa Stage 2)"),
            ("ppo_fresh", "PPO Curriculum: Train mới hoàn toàn từ Stage 0 (--fresh)"),
            ("ppo_selfplay", "PPO Self-Play: AI vs chính các phiên bản quá khứ của nó"),
        ],
    },
    "en": {
        "win_title": "SumoBot SIL Simulator — Control Center",
        "header_title": "SUMOBOT SIL SIMULATOR — CONTROL CENTER",
        "lang_btn": "🌐 Tiếng Việt",
        "status_ready": "● READY",
        "status_running": "● RUNNING: {title}",
        "status_stopping": "● STOPPING SAFELY...",
        "tab_arena": "  ⚔  Arena & UI Viewer  ",
        "tab_train": "  🧠  AI Training  ",
        "tab_tools": "  📊  Analytics & Models  ",
        "sec_presets": "⚡ QUICK PRESETS (1-CLICK)",
        "sec_custom": "🎮 CUSTOM MATCHUP (INFERENCE-ONLY — DOES NOT AFFECT TRAINING DATA)",
        "lbl_p1": "Robot 1 (Orange - Yours):",
        "lbl_p2": "Robot 2 (Blue - Opponent):",
        "lbl_hw": "Opponent Hardware (P2):",
        "lbl_p1_model": "P1 Model Path (default auto):",
        "lbl_p2_model": "P2 Model Path (default auto):",
        "lbl_steps": "Match Limit (steps @120Hz):",
        "chk_no_mlflow": "Disable MLflow in viewer mode (faster startup)",
        "btn_run_arena": "▶  LAUNCH MATCH (PYGAME UI)",
        "tip_human": "  Tip: When Human is selected, use arrow keys ↑ ↓ ← → to drive.",
        "sec_train": "🚀 AI TRAINING MODES (RTX GPU / CPU)",
        "lbl_eps": "Episodes:",
        "lbl_max_steps": "Max Steps:",
        "lbl_lr": "LR (PPO/SAC Actor):",
        "chk_render": "Enable Pygame UI (PPO only, slower)",
        "btn_start_train": "▶  START TRAINING",
        "btn_safe_stop": "🛑  SAFE STOP (Create STOP_TRAIN flag — Zero data loss)",
        "btn_kill": "✖  Force Stop",
        "sec_ckpts": "📦 SAVED MODEL CHECKPOINTS",
        "btn_refresh": "↻ Refresh",
        "btn_open_models": "📂 Open models folder",
        "col_model": "Checkpoint",
        "col_status": "Status",
        "col_size": "Size",
        "col_updated": "Last Modified",
        "ckpt_ok": "✅ Ready",
        "ckpt_missing": "— Not found",
        "sec_analyzer": "📈 HEADLESS TELEMETRY ANALYZER & MLFLOW",
        "lbl_an_hw": "P2 Hardware:",
        "lbl_an_rounds": "Rounds:",
        "btn_run_analyzer": "▶ Run Match Analyzer (Export PNG Plots)",
        "btn_open_results": "📂 Open results/analysis",
        "btn_mlflow": "🌐 Open MLflow Dashboard (localhost:5000)",
        "sec_console": "💻 LIVE CONSOLE OUTPUT",
        "btn_clear": "Clear Log",
        "init_log": "Ready! Pick a 1-click preset in Arena & UI Viewer or configure a job in AI Training.\n",
        "dlg_pick_model": "Select checkpoint file (.pt)",
        "warn_busy_title": "Process Already Running",
        "warn_busy_msg": "A match or training job is already running.\nPlease stop it before launching a new task.",
        "info_no_train_title": "Notice",
        "info_no_train_msg": "No active training process is currently running.",
        "confirm_exit_title": "Confirm Exit",
        "confirm_exit_msg": "A simulation or training process is still running.\nClose Control Center and terminate it?",
        "err_mlflow_title": "MLflow Error",
        "err_mlflow_msg": "Failed to launch MLflow UI:\n{err}",
        "log_safe_stop": "\n[SAFE STOP] Created {path} — waiting for the current episode to save checkpoint and exit cleanly...\n",
        "log_terminated": "\n[STOP] Termination signal sent.\n",
        "log_done": "\n[DONE] '{title}' exited with code {rc}.\n",
        "log_mlflow_on": "\n[MLFLOW] Started MLflow UI at http://localhost:5000\n",
        "bots": [
            ("SAC League (model_best)", "ai", "sac", "models/checkpoints/SAC_League/model_best.pt"),
            ("SAC (model_best)", "ai", "sac", "auto"),
            ("PPO (model_best)", "ai", "ppo", "auto"),
            ("FSM (C++ Port)", "fsm", "fsm", ""),
            ("Dummy (100%)", "dummy", "dummy", ""),
            ("RealDummy (Stationary)", "real_dummy", "real_dummy", ""),
            ("Human (Arrow Keys)", "human", "human", ""),
        ],
        "hw_base": [
            ("Equal CAD Hardware (5840-Worm | EqualHW)", "equal_hw"),
            ("UTC 7-Motor Opponent Pool (Random per round)", "utc_pool"),
            ("Default Boss (ROBOT_2_STATS 30°)", "default_boss"),
        ],
        "presets": [
            ("SAC League vs SAC (New vs Old)", 0, 1, 0),
            ("SAC League vs FSM (Equal CAD)", 0, 3, 0),
            ("SAC vs FSM (Equal CAD)", 1, 3, 0),
            ("SAC vs PPO (AI Showdown)", 1, 2, 0),
            ("SAC vs UTC 7-Motor Pool", 1, 4, 1),
            ("FSM vs UTC 7-Motor Pool", 3, 4, 1),
        ],
        "train_modes": [
            ("sac_league", "SAC Self-Play League: AI vs Past Snapshots (PFSP) + FSM + Tankers + UTC 7-Motor Pool (Advanced)"),
            ("sac_full", "SAC Full Pipeline: Phase 1 BC (clone FSM ~2m) → Phase 2 SAC on UTC 7-Motor Pool"),
            ("sac_bc", "SAC Phase 1 Only: Behavior Cloning from FSM (creates model_bc.pt ~2 min)"),
            ("sac_finetune", "SAC Phase 2: Continue SAC Fine-Tuning from model_best.pt / model_bc.pt on UTC 7-Motor Pool"),
            ("ppo_utc", "PPO Stage 3: Fine-Tune PPO from model_best.pt on UTC 7-Motor Pool"),
            ("ppo_resume", "PPO Curriculum: Resume training from latest checkpoint (model_final_interrupt / model_best)"),
            ("ppo_dummy", "PPO Stage 2: Train against DummyAgent only (locked Stage 2)"),
            ("ppo_fresh", "PPO Curriculum: Train from scratch starting at Stage 0 (--fresh)"),
            ("ppo_selfplay", "PPO Self-Play: Train AI against past versions of itself"),
        ],
    },
}


def build_hw_options(lang: str) -> list[tuple[str, str]]:
    return list(I18N[lang]["hw_base"]) + [
        (f"{UTC_OPPONENT_PROFILES[k]['short_label']} ({UTC_OPPONENT_PROFILES[k]['rarity']}) — {k}", k)
        for k in UTC_PROFILE_ORDER
    ]


def find_python_exe() -> str:
    venv_py = os.path.join(REPO_ROOT, "venv", "Scripts", "python.exe")
    if os.path.exists(venv_py):
        return venv_py
    return sys.executable


def make_env() -> dict:
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{REPO_ROOT}{os.pathsep}{os.path.join(REPO_ROOT, 'src', 'common')}"
    env["MLFLOW_DISABLE_AGENT_HINT"] = "1"
    env["PYTHONUTF8"] = "1"
    return env


class SumoLauncherApp:
    def __init__(self, root: tk.Tk, lang: str = "vi"):
        self.root = root
        self.lang = lang if lang in I18N else "vi"
        self.root.geometry("1000x750")
        self.root.minsize(900, 660)
        self.root.configure(bg=BG_DARK)

        self.py_exe = find_python_exe()
        self.active_proc: subprocess.Popen | None = None
        self.active_task_kind: str = ""
        self.active_title: str = ""
        self.status_mode: str = "ready"  # "ready" | "running" | "stopping"
        self.mlflow_proc: subprocess.Popen | None = None
        self.log_queue: queue.Queue[str] = queue.Queue()
        self._pipeline_queue: list[tuple[str, list[str], str]] = []

        self._configure_styles()
        self._build_header()
        self._build_notebook()
        self._build_console()
        self.apply_language()

        self._append_log(self.t("init_log"))
        self.refresh_checkpoint_status()
        self.root.after(100, self._poll_logs)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def t(self, key: str, **kwargs):
        val = I18N[self.lang][key]
        return val.format(**kwargs) if (isinstance(val, str) and kwargs) else val

    # ------------------------------------------------------------------
    # Styling
    # ------------------------------------------------------------------
    def _configure_styles(self):
        style = ttk.Style()
        style.theme_use("clam")

        style.configure(".", background=BG_DARK, foreground=FG_TEXT, font=("Segoe UI", 10))
        style.configure("TFrame", background=BG_DARK)
        style.configure("Card.TFrame", background=BG_CARD)
        style.configure("TLabel", background=BG_DARK, foreground=FG_TEXT)
        style.configure("Card.TLabel", background=BG_CARD, foreground=FG_TEXT)
        style.configure("Muted.TLabel", background=BG_CARD, foreground=FG_MUTED, font=("Segoe UI", 9))
        style.configure("Title.TLabel", background=BG_DARK, foreground=FG_TEXT, font=("Segoe UI", 14, "bold"))
        style.configure("SubTitle.TLabel", background=BG_DARK, foreground=FG_MUTED, font=("Segoe UI", 9))
        style.configure("Section.TLabel", background=BG_CARD, foreground="#93c5fd", font=("Segoe UI", 10, "bold"))

        style.configure("TNotebook", background=BG_DARK, borderwidth=0)
        style.configure(
            "TNotebook.Tab",
            background=BG_CARD,
            foreground=FG_MUTED,
            padding=(16, 8),
            font=("Segoe UI", 10, "bold"),
        )
        style.map(
            "TNotebook.Tab",
            background=[("selected", ACCENT)],
            foreground=[("selected", "#ffffff")],
        )

        style.configure(
            "TCombobox",
            fieldbackground=BG_INPUT,
            background=BG_INPUT,
            foreground=FG_TEXT,
            arrowcolor=FG_TEXT,
            bordercolor=BORDER,
        )
        style.map(
            "TCombobox",
            fieldbackground=[("readonly", BG_INPUT)],
            foreground=[("readonly", FG_TEXT)],
        )
        style.configure("TEntry", fieldbackground=BG_INPUT, foreground=FG_TEXT, insertcolor=FG_TEXT)
        style.configure("TCheckbutton", background=BG_CARD, foreground=FG_TEXT)
        style.map("TCheckbutton", background=[("active", BG_CARD)])

        style.configure(
            "Primary.TButton",
            background=ACCENT,
            foreground="#ffffff",
            font=("Segoe UI", 10, "bold"),
            padding=(14, 9),
            borderwidth=0,
        )
        style.map("Primary.TButton", background=[("active", ACCENT_HOVER)])

        style.configure(
            "Success.TButton",
            background=SUCCESS,
            foreground="#ffffff",
            font=("Segoe UI", 10, "bold"),
            padding=(14, 9),
            borderwidth=0,
        )
        style.map("Success.TButton", background=[("active", "#059669")])

        style.configure(
            "Warn.TButton",
            background=WARNING,
            foreground="#111827",
            font=("Segoe UI", 10, "bold"),
            padding=(12, 8),
            borderwidth=0,
        )
        style.map("Warn.TButton", background=[("active", "#d97706")])

        style.configure(
            "Danger.TButton",
            background=DANGER,
            foreground="#ffffff",
            font=("Segoe UI", 10, "bold"),
            padding=(12, 8),
            borderwidth=0,
        )
        style.map("Danger.TButton", background=[("active", "#dc2626")])

        style.configure(
            "Preset.TButton",
            background=BG_INPUT,
            foreground=FG_TEXT,
            font=("Segoe UI", 9, "bold"),
            padding=(10, 7),
            borderwidth=0,
        )
        style.map("Preset.TButton", background=[("active", "#334155")])

        style.configure(
            "Treeview",
            background=BG_INPUT,
            fieldbackground=BG_INPUT,
            foreground=FG_TEXT,
            rowheight=26,
            borderwidth=0,
        )
        style.configure(
            "Treeview.Heading",
            background=BG_CARD,
            foreground="#93c5fd",
            font=("Segoe UI", 9, "bold"),
        )

    # ------------------------------------------------------------------
    # Header
    # ------------------------------------------------------------------
    def _build_header(self):
        hdr = ttk.Frame(self.root, padding=(16, 12, 16, 6))
        hdr.pack(fill=tk.X)

        left = ttk.Frame(hdr)
        left.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.lbl_header_title = ttk.Label(left, text="", style="Title.TLabel")
        self.lbl_header_title.pack(anchor=tk.W)
        ttk.Label(
            left,
            text=f"Python: {os.path.basename(os.path.dirname(os.path.dirname(self.py_exe)))} ({self.py_exe})  |  UTC 1.5kg / 15x15cm",
            style="SubTitle.TLabel",
        ).pack(anchor=tk.W)

        right = ttk.Frame(hdr)
        right.pack(side=tk.RIGHT)

        self.btn_lang = ttk.Button(right, text="", style="Preset.TButton", command=self.toggle_language)
        self.btn_lang.pack(side=tk.LEFT, padx=(0, 8))

        self.status_badge = tk.Label(
            right,
            text="",
            bg="#14332a",
            fg="#34d399",
            font=("Segoe UI", 9, "bold"),
            padx=12,
            pady=6,
        )
        self.status_badge.pack(side=tk.LEFT)

    # ------------------------------------------------------------------
    # Notebook Tabs
    # ------------------------------------------------------------------
    def _build_notebook(self):
        self.nb = ttk.Notebook(self.root)
        self.nb.pack(fill=tk.BOTH, expand=True, padx=14, pady=(4, 6))

        self.tab_arena = ttk.Frame(self.nb, padding=10)
        self.tab_train = ttk.Frame(self.nb, padding=10)
        self.tab_tools = ttk.Frame(self.nb, padding=10)

        self.nb.add(self.tab_arena, text="")
        self.nb.add(self.tab_train, text="")
        self.nb.add(self.tab_tools, text="")

        self._build_arena_tab()
        self._build_train_tab()
        self._build_tools_tab()

    # ------------------------------------------------------------------
    # Tab 1: Arena / Cross-Play
    # ------------------------------------------------------------------
    def _build_arena_tab(self):
        preset_card = ttk.Frame(self.tab_arena, style="Card.TFrame", padding=12)
        preset_card.pack(fill=tk.X, pady=(0, 10))

        self.lbl_sec_presets = ttk.Label(preset_card, text="", style="Section.TLabel")
        self.lbl_sec_presets.pack(anchor=tk.W, pady=(0, 8))
        grid = ttk.Frame(preset_card, style="Card.TFrame")
        grid.pack(fill=tk.X)

        self.preset_buttons: list[ttk.Button] = []
        for idx in range(6):
            r, c = divmod(idx, 3)
            btn = ttk.Button(
                grid,
                text="",
                style="Preset.TButton",
                command=lambda i=idx: self._apply_preset_index_and_run(i),
            )
            btn.grid(row=r, column=c, sticky="ew", padx=4, pady=4)
            grid.columnconfigure(c, weight=1)
            self.preset_buttons.append(btn)

        cfg_card = ttk.Frame(self.tab_arena, style="Card.TFrame", padding=14)
        cfg_card.pack(fill=tk.BOTH, expand=True)

        self.lbl_sec_custom = ttk.Label(cfg_card, text="", style="Section.TLabel")
        self.lbl_sec_custom.pack(anchor=tk.W, pady=(0, 10))

        form = ttk.Frame(cfg_card, style="Card.TFrame")
        form.pack(fill=tk.X)
        form.columnconfigure(1, weight=1)
        form.columnconfigure(3, weight=1)

        self.lbl_p1 = ttk.Label(form, text="", style="Card.TLabel")
        self.lbl_p1.grid(row=0, column=0, sticky=tk.W, padx=(0, 8), pady=6)
        self.p1_cb = ttk.Combobox(form, state="readonly")
        self.p1_cb.grid(row=0, column=1, sticky="ew", padx=(0, 16), pady=6)

        self.lbl_p2 = ttk.Label(form, text="", style="Card.TLabel")
        self.lbl_p2.grid(row=0, column=2, sticky=tk.W, padx=(0, 8), pady=6)
        self.p2_cb = ttk.Combobox(form, state="readonly")
        self.p2_cb.grid(row=0, column=3, sticky="ew", pady=6)

        self.lbl_hw = ttk.Label(form, text="", style="Card.TLabel")
        self.lbl_hw.grid(row=1, column=0, sticky=tk.W, padx=(0, 8), pady=6)
        self.hw_cb = ttk.Combobox(form, state="readonly")
        self.hw_cb.grid(row=1, column=1, columnspan=3, sticky="ew", pady=6)

        self.lbl_p1_model = ttk.Label(form, text="", style="Card.TLabel")
        self.lbl_p1_model.grid(row=2, column=0, sticky=tk.W, padx=(0, 8), pady=6)
        p1m_box = ttk.Frame(form, style="Card.TFrame")
        p1m_box.grid(row=2, column=1, sticky="ew", padx=(0, 16), pady=6)
        self.p1_model_var = tk.StringVar(value="auto")
        ttk.Entry(p1m_box, textvariable=self.p1_model_var).pack(side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Button(p1m_box, text="...", width=3, style="Preset.TButton", command=lambda: self._pick_model(self.p1_model_var)).pack(
            side=tk.RIGHT, padx=(4, 0)
        )

        self.lbl_p2_model = ttk.Label(form, text="", style="Card.TLabel")
        self.lbl_p2_model.grid(row=2, column=2, sticky=tk.W, padx=(0, 8), pady=6)
        p2m_box = ttk.Frame(form, style="Card.TFrame")
        p2m_box.grid(row=2, column=3, sticky="ew", pady=6)
        self.p2_model_var = tk.StringVar(value="auto")
        ttk.Entry(p2m_box, textvariable=self.p2_model_var).pack(side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Button(p2m_box, text="...", width=3, style="Preset.TButton", command=lambda: self._pick_model(self.p2_model_var)).pack(
            side=tk.RIGHT, padx=(4, 0)
        )

        self.lbl_steps = ttk.Label(form, text="", style="Card.TLabel")
        self.lbl_steps.grid(row=3, column=0, sticky=tk.W, padx=(0, 8), pady=6)
        self.arena_steps_var = tk.StringVar(value="3600")
        ttk.Combobox(form, textvariable=self.arena_steps_var, values=["900", "1200", "1800", "3600", "21600"], width=12).grid(
            row=3, column=1, sticky=tk.W, pady=6
        )

        self.arena_no_mlflow = tk.BooleanVar(value=True)
        self.chk_no_mlflow = ttk.Checkbutton(form, text="", variable=self.arena_no_mlflow)
        self.chk_no_mlflow.grid(row=3, column=2, columnspan=2, sticky=tk.W, pady=6)

        act_row = ttk.Frame(cfg_card, style="Card.TFrame")
        act_row.pack(fill=tk.X, pady=(14, 0))
        self.btn_run_arena = ttk.Button(act_row, text="", style="Primary.TButton", command=self._launch_arena)
        self.btn_run_arena.pack(side=tk.LEFT)
        self.lbl_tip_human = ttk.Label(act_row, text="", style="Muted.TLabel")
        self.lbl_tip_human.pack(side=tk.LEFT, padx=8)

        # Default combobox indices: SAC (1) vs FSM (3), EqualHW (0)
        self._init_p1_idx = 1
        self._init_p2_idx = 3
        self._init_hw_idx = 0

    # ------------------------------------------------------------------
    # Tab 2: Training Manager
    # ------------------------------------------------------------------
    def _build_train_tab(self):
        top = ttk.Frame(self.tab_train, style="Card.TFrame", padding=14)
        top.pack(fill=tk.BOTH, expand=True)

        self.lbl_sec_train = ttk.Label(top, text="", style="Section.TLabel")
        self.lbl_sec_train.pack(anchor=tk.W, pady=(0, 8))

        self.train_mode_var = tk.StringVar(value="sac_finetune")
        self.train_radios: list[tuple[str, tk.Radiobutton]] = []
        for val, _ in I18N["vi"]["train_modes"]:
            rb = tk.Radiobutton(
                top,
                text="",
                variable=self.train_mode_var,
                value=val,
                bg=BG_CARD,
                fg=FG_TEXT,
                selectcolor=BG_INPUT,
                activebackground=BG_CARD,
                activeforeground="#ffffff",
                anchor="w",
                font=("Segoe UI", 9),
            )
            rb.pack(fill=tk.X, pady=2)
            self.train_radios.append((val, rb))

        pbar = ttk.Frame(top, style="Card.TFrame")
        pbar.pack(fill=tk.X, pady=(10, 8))

        self.lbl_eps = ttk.Label(pbar, text="", style="Card.TLabel")
        self.lbl_eps.pack(side=tk.LEFT, padx=(0, 4))
        self.tr_eps_var = tk.StringVar(value="3000")
        ttk.Entry(pbar, textvariable=self.tr_eps_var, width=8).pack(side=tk.LEFT, padx=(0, 14))

        self.lbl_max_steps = ttk.Label(pbar, text="", style="Card.TLabel")
        self.lbl_max_steps.pack(side=tk.LEFT, padx=(0, 4))
        self.tr_steps_var = tk.StringVar(value="1200")
        ttk.Entry(pbar, textvariable=self.tr_steps_var, width=8).pack(side=tk.LEFT, padx=(0, 14))

        self.lbl_lr = ttk.Label(pbar, text="", style="Card.TLabel")
        self.lbl_lr.pack(side=tk.LEFT, padx=(0, 4))
        self.tr_lr_var = tk.StringVar(value="8e-5")
        ttk.Entry(pbar, textvariable=self.tr_lr_var, width=9).pack(side=tk.LEFT, padx=(0, 14))

        self.tr_render_var = tk.BooleanVar(value=False)
        self.chk_render = ttk.Checkbutton(pbar, text="", variable=self.tr_render_var)
        self.chk_render.pack(side=tk.LEFT)

        brow = ttk.Frame(top, style="Card.TFrame")
        brow.pack(fill=tk.X, pady=(8, 0))

        self.btn_start_train = ttk.Button(brow, text="", style="Success.TButton", command=self._launch_training)
        self.btn_start_train.pack(side=tk.LEFT, padx=(0, 8))
        self.btn_safe_stop = ttk.Button(brow, text="", style="Warn.TButton", command=self._safe_stop_training)
        self.btn_safe_stop.pack(side=tk.LEFT, padx=(0, 8))
        self.btn_kill = ttk.Button(brow, text="", style="Danger.TButton", command=self._kill_active_process)
        self.btn_kill.pack(side=tk.LEFT)

    # ------------------------------------------------------------------
    # Tab 3: Tools, Telemetry & Checkpoint Status
    # ------------------------------------------------------------------
    def _build_tools_tab(self):
        ckpt_card = ttk.Frame(self.tab_tools, style="Card.TFrame", padding=12)
        ckpt_card.pack(fill=tk.X, pady=(0, 10))

        hdr = ttk.Frame(ckpt_card, style="Card.TFrame")
        hdr.pack(fill=tk.X, pady=(0, 6))
        self.lbl_sec_ckpts = ttk.Label(hdr, text="", style="Section.TLabel")
        self.lbl_sec_ckpts.pack(side=tk.LEFT)
        self.btn_refresh = ttk.Button(hdr, text="", style="Preset.TButton", command=self.refresh_checkpoint_status)
        self.btn_refresh.pack(side=tk.RIGHT, padx=(6, 0))
        self.btn_open_models = ttk.Button(
            hdr,
            text="",
            style="Preset.TButton",
            command=lambda: self._open_folder(os.path.join(REPO_ROOT, "models", "checkpoints")),
        )
        self.btn_open_models.pack(side=tk.RIGHT)

        cols = ("model", "status", "size", "updated")
        self.ckpt_tree = ttk.Treeview(ckpt_card, columns=cols, show="headings", height=5)
        self.ckpt_tree.column("model", width=330)
        self.ckpt_tree.column("status", width=120, anchor="center")
        self.ckpt_tree.column("size", width=100, anchor="e")
        self.ckpt_tree.column("updated", width=180, anchor="center")
        self.ckpt_tree.pack(fill=tk.X)

        tool_card = ttk.Frame(self.tab_tools, style="Card.TFrame", padding=12)
        tool_card.pack(fill=tk.BOTH, expand=True)

        self.lbl_sec_analyzer = ttk.Label(tool_card, text="", style="Section.TLabel")
        self.lbl_sec_analyzer.pack(anchor=tk.W, pady=(0, 8))

        row1 = ttk.Frame(tool_card, style="Card.TFrame")
        row1.pack(fill=tk.X, pady=4)
        ttk.Label(row1, text="P1:", style="Card.TLabel").pack(side=tk.LEFT, padx=(0, 4))
        self.an_p1_var = tk.StringVar(value="sac")
        ttk.Combobox(row1, textvariable=self.an_p1_var, values=["sac", "fsm", "ppo", "dummy"], state="readonly", width=10).pack(
            side=tk.LEFT, padx=(0, 12)
        )
        ttk.Label(row1, text="P2:", style="Card.TLabel").pack(side=tk.LEFT, padx=(0, 4))
        self.an_p2_var = tk.StringVar(value="fsm")
        ttk.Combobox(row1, textvariable=self.an_p2_var, values=["fsm", "dummy", "sac", "ppo"], state="readonly", width=10).pack(
            side=tk.LEFT, padx=(0, 12)
        )
        self.lbl_an_hw = ttk.Label(row1, text="", style="Card.TLabel")
        self.lbl_an_hw.pack(side=tk.LEFT, padx=(0, 4))
        self.an_hw_var = tk.StringVar(value="utc_pool")
        ttk.Combobox(
            row1,
            textvariable=self.an_hw_var,
            values=["utc_pool", "default"] + UTC_PROFILE_ORDER,
            state="readonly",
            width=20,
        ).pack(side=tk.LEFT, padx=(0, 12))
        self.lbl_an_rounds = ttk.Label(row1, text="", style="Card.TLabel")
        self.lbl_an_rounds.pack(side=tk.LEFT, padx=(0, 4))
        self.an_rounds_var = tk.StringVar(value="12")
        ttk.Entry(row1, textvariable=self.an_rounds_var, width=6).pack(side=tk.LEFT)

        row2 = ttk.Frame(tool_card, style="Card.TFrame")
        row2.pack(fill=tk.X, pady=(10, 0))
        self.btn_run_analyzer = ttk.Button(row2, text="", style="Primary.TButton", command=self._launch_analyzer)
        self.btn_run_analyzer.pack(side=tk.LEFT, padx=(0, 8))
        self.btn_open_results = ttk.Button(
            row2,
            text="",
            style="Preset.TButton",
            command=lambda: self._open_folder(os.path.join(REPO_ROOT, "results", "analysis")),
        )
        self.btn_open_results.pack(side=tk.LEFT, padx=(0, 8))
        self.btn_mlflow = ttk.Button(row2, text="", style="Preset.TButton", command=self._launch_mlflow)
        self.btn_mlflow.pack(side=tk.LEFT)

    # ------------------------------------------------------------------
    # Console Output Area
    # ------------------------------------------------------------------
    def _build_console(self):
        con_frame = ttk.Frame(self.root, style="Card.TFrame", padding=(12, 8, 12, 10))
        con_frame.pack(fill=tk.BOTH, expand=False, padx=14, pady=(0, 12))

        bar = ttk.Frame(con_frame, style="Card.TFrame")
        bar.pack(fill=tk.X, pady=(0, 4))
        self.lbl_sec_console = ttk.Label(bar, text="", style="Section.TLabel")
        self.lbl_sec_console.pack(side=tk.LEFT)
        self.btn_clear = ttk.Button(bar, text="", style="Preset.TButton", command=self._clear_log)
        self.btn_clear.pack(side=tk.RIGHT)

        self.console = scrolledtext.ScrolledText(
            con_frame,
            height=11,
            bg="#0b0f17",
            fg="#cbd5e1",
            insertbackground="#ffffff",
            font=("Consolas", 9),
            relief=tk.FLAT,
            wrap=tk.WORD,
        )
        self.console.pack(fill=tk.BOTH, expand=True)

    # ------------------------------------------------------------------
    # Live Bilingual Switching (VI <-> EN)
    # ------------------------------------------------------------------
    def toggle_language(self):
        self.lang = "en" if self.lang == "vi" else "vi"
        self.apply_language()

    def apply_language(self):
        # Preserve current combobox indices before replacing labels
        p1_idx = self.p1_cb.current()
        p2_idx = self.p2_cb.current()
        hw_idx = self.hw_cb.current()
        if p1_idx < 0:
            p1_idx = self._init_p1_idx
        if p2_idx < 0:
            p2_idx = self._init_p2_idx
        if hw_idx < 0:
            hw_idx = self._init_hw_idx

        self.root.title(self.t("win_title"))
        self.lbl_header_title.configure(text=self.t("header_title"))
        self.btn_lang.configure(text=self.t("lang_btn"))
        self._refresh_status_badge()

        # Notebook tab titles
        self.nb.tab(0, text=self.t("tab_arena"))
        self.nb.tab(1, text=self.t("tab_train"))
        self.nb.tab(2, text=self.t("tab_tools"))

        # Tab 1: Arena
        self.lbl_sec_presets.configure(text=self.t("sec_presets"))
        for btn, preset in zip(self.preset_buttons, self.t("presets")):
            btn.configure(text=preset[0])
        self.lbl_sec_custom.configure(text=self.t("sec_custom"))
        self.lbl_p1.configure(text=self.t("lbl_p1"))
        self.lbl_p2.configure(text=self.t("lbl_p2"))
        self.lbl_hw.configure(text=self.t("lbl_hw"))
        self.lbl_p1_model.configure(text=self.t("lbl_p1_model"))
        self.lbl_p2_model.configure(text=self.t("lbl_p2_model"))
        self.lbl_steps.configure(text=self.t("lbl_steps"))
        self.chk_no_mlflow.configure(text=self.t("chk_no_mlflow"))
        self.btn_run_arena.configure(text=self.t("btn_run_arena"))
        self.lbl_tip_human.configure(text=self.t("tip_human"))

        bot_labels = [b[0] for b in self.t("bots")]
        hw_labels = [h[0] for h in build_hw_options(self.lang)]
        self.p1_cb.configure(values=bot_labels)
        self.p2_cb.configure(values=bot_labels)
        self.hw_cb.configure(values=hw_labels)
        self.p1_cb.current(min(p1_idx, len(bot_labels) - 1))
        self.p2_cb.current(min(p2_idx, len(bot_labels) - 1))
        self.hw_cb.current(min(hw_idx, len(hw_labels) - 1))

        # Tab 2: Training
        self.lbl_sec_train.configure(text=self.t("sec_train"))
        mode_map = dict(self.t("train_modes"))
        for val, rb in self.train_radios:
            rb.configure(text=mode_map[val])
        self.lbl_eps.configure(text=self.t("lbl_eps"))
        self.lbl_max_steps.configure(text=self.t("lbl_max_steps"))
        self.lbl_lr.configure(text=self.t("lbl_lr"))
        self.chk_render.configure(text=self.t("chk_render"))
        self.btn_start_train.configure(text=self.t("btn_start_train"))
        self.btn_safe_stop.configure(text=self.t("btn_safe_stop"))
        self.btn_kill.configure(text=self.t("btn_kill"))

        # Tab 3: Tools
        self.lbl_sec_ckpts.configure(text=self.t("sec_ckpts"))
        self.btn_refresh.configure(text=self.t("btn_refresh"))
        self.btn_open_models.configure(text=self.t("btn_open_models"))
        self.ckpt_tree.heading("model", text=self.t("col_model"))
        self.ckpt_tree.heading("status", text=self.t("col_status"))
        self.ckpt_tree.heading("size", text=self.t("col_size"))
        self.ckpt_tree.heading("updated", text=self.t("col_updated"))
        self.refresh_checkpoint_status()

        self.lbl_sec_analyzer.configure(text=self.t("sec_analyzer"))
        self.lbl_an_hw.configure(text=self.t("lbl_an_hw"))
        self.lbl_an_rounds.configure(text=self.t("lbl_an_rounds"))
        self.btn_run_analyzer.configure(text=self.t("btn_run_analyzer"))
        self.btn_open_results.configure(text=self.t("btn_open_results"))
        self.btn_mlflow.configure(text=self.t("btn_mlflow"))

        # Console
        self.lbl_sec_console.configure(text=self.t("sec_console"))
        self.btn_clear.configure(text=self.t("btn_clear"))

    def _refresh_status_badge(self):
        if self.status_mode == "running":
            self.status_badge.configure(text=self.t("status_running", title=self.active_title), bg="#1e3a5f", fg="#60a5fa")
        elif self.status_mode == "stopping":
            self.status_badge.configure(text=self.t("status_stopping"), bg="#422006", fg="#fbbf24")
        else:
            self.status_badge.configure(text=self.t("status_ready"), bg="#14332a", fg="#34d399")

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _pick_model(self, target_var: tk.StringVar):
        init_dir = os.path.join(REPO_ROOT, "models", "checkpoints")
        path = filedialog.askopenfilename(
            title=self.t("dlg_pick_model"),
            initialdir=init_dir if os.path.exists(init_dir) else REPO_ROOT,
            filetypes=[("PyTorch Checkpoint", "*.pt"), ("All files", "*.*")],
        )
        if path:
            try:
                rel = os.path.relpath(path, REPO_ROOT).replace("\\", "/")
            except ValueError:
                rel = path
            target_var.set(rel)

    def _open_folder(self, folder: str):
        os.makedirs(folder, exist_ok=True)
        if os.name == "nt":
            os.startfile(folder)
        else:
            webbrowser.open(f"file://{folder}")

    def _clear_log(self):
        self.console.delete("1.0", tk.END)

    def _append_log(self, text: str):
        self.console.insert(tk.END, text)
        self.console.see(tk.END)

    def refresh_checkpoint_status(self):
        for item in self.ckpt_tree.get_children():
            self.ckpt_tree.delete(item)
        watch = [
            "models/checkpoints/SAC_League/model_best.pt",
            "models/checkpoints/SAC/model_best.pt",
            "models/checkpoints/SAC/model_bc.pt",
            "models/checkpoints/PPO/model_best.pt",
            "models/checkpoints/PPO/model_stage2_master.pt",
            "models/checkpoints/PPO_SelfPlay/ppo_master.pt",
        ]
        for rel in watch:
            full = os.path.join(REPO_ROOT, rel)
            if os.path.exists(full):
                sz = f"{os.path.getsize(full) / 1024:.1f} KB"
                ts = datetime.datetime.fromtimestamp(os.path.getmtime(full)).strftime("%Y-%m-%d %H:%M:%S")
                self.ckpt_tree.insert("", tk.END, values=(rel, self.t("ckpt_ok"), sz, ts))
            else:
                self.ckpt_tree.insert("", tk.END, values=(rel, self.t("ckpt_missing"), "-", "-"))

    # ------------------------------------------------------------------
    # Process Runner
    # ------------------------------------------------------------------
    def _run_subprocess(self, title: str, cmd: list[str], task_kind: str):
        if self.active_proc is not None and self.active_proc.poll() is None:
            messagebox.showwarning(self.t("warn_busy_title"), self.t("warn_busy_msg"))
            return

        self.active_task_kind = task_kind
        self.active_title = title
        self.status_mode = "running"
        self._refresh_status_badge()
        self._append_log(f"\n==================== {title} ====================\n")
        self._append_log(f"$ {' '.join(cmd)}\n")

        def worker():
            try:
                creationflags = subprocess.CREATE_NO_WINDOW if (os.name == "nt" and task_kind != "arena") else 0
                proc = subprocess.Popen(
                    cmd,
                    cwd=REPO_ROOT,
                    env=make_env(),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    bufsize=1,
                    creationflags=creationflags,
                )
                self.active_proc = proc
                assert proc.stdout is not None
                for line in proc.stdout:
                    self.log_queue.put(line)
                rc = proc.wait()
                self.log_queue.put(self.t("log_done", title=title, rc=rc))
            except Exception as e:
                self.log_queue.put(f"\n[ERROR] {e}\n")
            finally:
                self.root.after(0, self._on_process_finished)

        threading.Thread(target=worker, daemon=True).start()

    def _on_process_finished(self):
        self.active_proc = None
        self.active_task_kind = ""
        self.active_title = ""
        self.refresh_checkpoint_status()
        if self._pipeline_queue:
            next_title, next_cmd, next_kind = self._pipeline_queue.pop(0)
            self._run_subprocess(next_title, next_cmd, next_kind)
            return
        self.status_mode = "ready"
        self._refresh_status_badge()

    def _poll_logs(self):
        try:
            while True:
                line = self.log_queue.get_nowait()
                self._append_log(line)
        except queue.Empty:
            pass
        self.root.after(80, self._poll_logs)

    # ------------------------------------------------------------------
    # Actions: Tab 1 (Arena)
    # ------------------------------------------------------------------
    def _apply_preset_index_and_run(self, preset_idx: int):
        _, p1_i, p2_i, hw_i = self.t("presets")[preset_idx]
        self.p1_cb.current(p1_i)
        self.p2_cb.current(p2_i)
        self.hw_cb.current(hw_i)
        self.p1_model_var.set("auto")
        self.p2_model_var.set("auto")
        self._launch_arena()

    def _launch_arena(self):
        bots = self.t("bots")
        hws = build_hw_options(self.lang)
        p1_label, p1_type, p1_arch, p1_def_m = bots[self.p1_cb.current()]
        p2_label, p2_type, p2_arch, p2_def_m = bots[self.p2_cb.current()]
        _, hw_key = hws[self.hw_cb.current()]

        cmd = [
            self.py_exe,
            "-u",
            os.path.join("src", "common", "cross_play.py"),
            "--p1-type", p1_type,
            "--p1-arch", p1_arch,
            "--p2-type", p2_type,
            "--p2-arch", p2_arch,
            "--max-steps", self.arena_steps_var.get().strip() or "3600",
        ]
        if p1_type == "ai":
            m1_val = self.p1_model_var.get().strip()
            cmd += ["--p1-model", p1_def_m if (not m1_val or (m1_val == "auto" and p1_def_m != "auto")) else m1_val]
        if p2_type == "ai":
            m2_val = self.p2_model_var.get().strip()
            cmd += ["--p2-model", p2_def_m if (not m2_val or (m2_val == "auto" and p2_def_m != "auto")) else m2_val]

        if hw_key == "equal_hw":
            cmd.append("--equal-hw")
        elif hw_key != "default_boss":
            cmd += ["--p2-profile", hw_key]

        if self.arena_no_mlflow.get():
            cmd.append("--no-mlflow")

        self._run_subprocess(f"{p1_label} vs {p2_label}", cmd, task_kind="arena")

    # ------------------------------------------------------------------
    # Actions: Tab 2 (Training)
    # ------------------------------------------------------------------
    def _launch_training(self):
        mode = self.train_mode_var.get()
        eps = self.tr_eps_var.get().strip() or "3000"
        steps = self.tr_steps_var.get().strip() or "1200"
        lr = self.tr_lr_var.get().strip() or "8e-5"
        self._pipeline_queue.clear()

        sac_best = os.path.join(REPO_ROOT, "models", "checkpoints", "SAC", "model_best.pt")
        ppo_best = os.path.join(REPO_ROOT, "models", "checkpoints", "PPO", "model_best.pt")

        if mode == "sac_league":
            league_best = os.path.join(REPO_ROOT, "models", "checkpoints", "SAC_League", "model_best.pt")
            init_path = "models/checkpoints/SAC_League/model_best.pt" if os.path.exists(league_best) else "models/checkpoints/SAC/model_best.pt"
            cmd = [
                self.py_exe, "-u", os.path.join("src", "agents", "SAC", "trainer_league.py"),
                "--init-from", init_path,
                "--episodes", eps,
                "--max-steps", steps,
                "--actor-lr", lr,
            ]
            self._run_subprocess("SAC Self-Play League (PFSP + UTC)", cmd, task_kind="sac_league")
            return

        if mode == "sac_full":
            bc_cmd = [self.py_exe, "-u", os.path.join("src", "agents", "SAC", "train_bc.py"), "--episodes", "90", "--epochs", "40"]
            sac_cmd = [
                self.py_exe, "-u", os.path.join("src", "agents", "SAC", "trainer.py"),
                "--init-from", "models/checkpoints/SAC/model_bc.pt",
                "--episodes", eps,
                "--max-steps", steps,
                "--actor-lr", lr,
            ]
            self._pipeline_queue.append(("SAC Phase 2 (UTC Pool)", sac_cmd, "sac"))
            self._run_subprocess("SAC Phase 1 (BC clone FSM)", bc_cmd, task_kind="sac")
            return

        if mode == "sac_bc":
            cmd = [self.py_exe, "-u", os.path.join("src", "agents", "SAC", "train_bc.py"), "--episodes", "90", "--epochs", "40"]
            self._run_subprocess("SAC Phase 1 (BC clone FSM)", cmd, task_kind="sac")
            return

        if mode == "sac_finetune":
            init_path = "models/checkpoints/SAC/model_best.pt" if os.path.exists(sac_best) else "models/checkpoints/SAC/model_bc.pt"
            cmd = [
                self.py_exe, "-u", os.path.join("src", "agents", "SAC", "trainer.py"),
                "--init-from", init_path,
                "--episodes", eps,
                "--max-steps", steps,
                "--actor-lr", lr,
            ]
            self._run_subprocess("SAC Phase 2 (UTC Pool)", cmd, task_kind="sac")
            return

        if mode == "ppo_utc":
            cmd = [
                self.py_exe, "-u", os.path.join("src", "agents", "PPO", "trainer.py"),
                "--stage", "3", "--utc-pool",
                "--episodes", eps,
                "--max-steps", steps,
                "--lr", lr,
                "--max-std", "0.15",
                "--entropy-coef", "0.0005",
            ]
            if os.path.exists(ppo_best):
                cmd += ["--init-from", "models/checkpoints/PPO/model_best.pt"]
            if self.tr_render_var.get():
                cmd.append("--render")
            self._run_subprocess("PPO Stage 3 (UTC Pool)", cmd, task_kind="ppo")
            return

        if mode == "ppo_resume":
            cmd = [self.py_exe, "-u", os.path.join("src", "agents", "PPO", "trainer.py"), "--episodes", eps]
            if self.tr_render_var.get():
                cmd.append("--render")
            self._run_subprocess("PPO Curriculum (Resume)", cmd, task_kind="ppo")
            return

        if mode == "ppo_dummy":
            cmd = [
                self.py_exe, "-u", os.path.join("src", "agents", "PPO", "trainer.py"),
                "--stage", "2", "--lock-stage", "--equal-hw",
                "--episodes", eps,
            ]
            if self.tr_render_var.get():
                cmd.append("--render")
            self._run_subprocess("PPO vs Dummy (Stage 2)", cmd, task_kind="ppo")
            return

        if mode == "ppo_fresh":
            cmd = [self.py_exe, "-u", os.path.join("src", "agents", "PPO", "trainer.py"), "--fresh", "--episodes", eps]
            if self.tr_render_var.get():
                cmd.append("--render")
            self._run_subprocess("PPO Curriculum (Fresh)", cmd, task_kind="ppo")
            return

        if mode == "ppo_selfplay":
            cmd = [self.py_exe, "-u", os.path.join("src", "agents", "PPO", "trainer_self_play.py")]
            self._run_subprocess("PPO Self-Play", cmd, task_kind="ppo")

    def _safe_stop_training(self):
        self._pipeline_queue.clear()
        if self.active_proc is None or self.active_proc.poll() is not None:
            messagebox.showinfo(self.t("info_no_train_title"), self.t("info_no_train_msg"))
            return
        if self.active_task_kind in ("sac", "sac_league", "ppo"):
            sub_map = {"sac": "SAC", "sac_league": "SAC_League", "ppo": "PPO"}
            sub = sub_map[self.active_task_kind]
            flag_path = os.path.join(REPO_ROOT, "models", "checkpoints", sub, "STOP_TRAIN")
            os.makedirs(os.path.dirname(flag_path), exist_ok=True)
            with open(flag_path, "w", encoding="utf-8") as f:
                f.write("stop\n")
            self._append_log(self.t("log_safe_stop", path=flag_path))
            self.status_mode = "stopping"
            self._refresh_status_badge()
        else:
            self._kill_active_process()

    def _kill_active_process(self):
        self._pipeline_queue.clear()
        if self.active_proc is not None and self.active_proc.poll() is None:
            try:
                self.active_proc.terminate()
                self._append_log(self.t("log_terminated"))
            except Exception as e:
                self._append_log(f"\n[ERROR] {e}\n")

    # ------------------------------------------------------------------
    # Actions: Tab 3 (Analyzer & MLflow)
    # ------------------------------------------------------------------
    def _launch_analyzer(self):
        cmd = [
            self.py_exe, "-u", os.path.join("src", "common", "match_analyzer.py"),
            "--p1", self.an_p1_var.get(),
            "--p2", self.an_p2_var.get(),
            "--p2-profile", self.an_hw_var.get(),
            "--rounds", self.an_rounds_var.get().strip() or "12",
        ]
        self._run_subprocess("Match Analyzer (Telemetry)", cmd, task_kind="tool")

    def _launch_mlflow(self):
        if self.mlflow_proc is None or self.mlflow_proc.poll() is not None:
            cmd = [self.py_exe, "-m", "mlflow", "ui", "--port", "5000"]
            try:
                creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
                self.mlflow_proc = subprocess.Popen(cmd, cwd=REPO_ROOT, env=make_env(), creationflags=creationflags)
                self._append_log(self.t("log_mlflow_on"))
            except Exception as e:
                messagebox.showerror(self.t("err_mlflow_title"), self.t("err_mlflow_msg", err=e))
                return
        webbrowser.open("http://localhost:5000")

    def _on_close(self):
        if self.active_proc is not None and self.active_proc.poll() is None:
            if not messagebox.askyesno(self.t("confirm_exit_title"), self.t("confirm_exit_msg")):
                return
            self._kill_active_process()
        if self.mlflow_proc is not None and self.mlflow_proc.poll() is None:
            try:
                self.mlflow_proc.terminate()
            except Exception:
                pass
        self.root.destroy()


def main():
    parser = argparse.ArgumentParser(description="SumoBot SIL Simulator Control Center UI")
    parser.add_argument("--lang", type=str, default="vi", choices=["vi", "en"], help="Initial UI language (vi or en)")
    args = parser.parse_args()

    root = tk.Tk()
    SumoLauncherApp(root, lang=args.lang)
    root.mainloop()


if __name__ == "__main__":
    main()
