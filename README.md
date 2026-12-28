# Non-Magnetic Sumobot V2 — SIL Physics Simulator

A high-fidelity **Software-in-the-Loop (SIL)** 2D physics simulator built to validate, stress-test, and refine the firmware control logic of **[Non-magnetic-Sumobot-V2](https://github.com)** under realistic **UTC Sumobot** competition rules and hardware constraints.

Instead of running slow, wear-inducing physical hardware tests, this simulator lets you iterate on Finite State Machine (FSM) or Reinforcement Learning (RL) controllers with realistic electro-mechanical physics: DC motor RL current dynamics, battery voltage sag, worm-gear self-locking, thermal derating, Shore-A tire slip, dynamic CoM weight transfer, wedge/scoop interactions, and offset ToF/TCRT sensor geometry extracted directly from CAD (`test_fixed.step`).

---

## Table of Contents

1. [Quick Start](#quick-start)
2. [Project Structure](#project-structure)
3. [How to Customize the Simulation](#how-to-customize-the-simulation)
   - [1. Matchup, Player Types & Match Settings](#1-matchup-player-types--match-settings)
   - [2. Arena Dimensions, Surface Friction & UTC Rules](#2-arena-dimensions-surface-friction--utc-rules)
   - [3. Referee Starting Scenarios](#3-referee-starting-scenarios)
   - [4. Robot Mechanical, Chassis & Wedge Parameters](#4-robot-mechanical-chassis--wedge-parameters)
   - [5. Motor, Gearbox, H-Bridge Driver & Battery](#5-motor-gearbox-h-bridge-driver--battery)
   - [6. Sensors & Hardware Noise](#6-sensors--hardware-noise)
   - [7. Observation Vector Layout (`OBS_SIZE = 16`)](#7-observation-vector-layout-obs_size--16)
   - [8. Tuning the C++ Ported FSM Agent](#8-tuning-the-c-ported-fsm-agent)
4. [RL Pipeline Status](#rl-pipeline-status)
5. [Human-AI Co-Development Disclosure](#human-ai-co-development-disclosure)
6. [Acknowledgments & Attribution](#acknowledgments--attribution)

---

## Quick Start

### 1. Environment Setup (Windows, Python 3.11+ recommended)

```powershell
# Create virtual environment
python -m venv venv
.\venv\Scripts\activate

# Install core packages
pip install pygame numpy matplotlib mlflow PyYAML tqdm scipy

# Install PyTorch (CUDA example — or omit --index-url for CPU)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

### 2. Run the Simulator

Use the unified desktop **Control Center UI** (bilingual **Vietnamese / English**, replaces all legacy `.bat` scripts):

| Launcher | Purpose |
| :--- | :--- |
| `START_SIMULATOR.bat` | Opens the unified **Control Center UI** (`src/common/launcher_ui.py`) for 1-click Arena presets, custom P1/P2 + 7 UTC motor profiles, SAC/PPO training with Safe Stop (`STOP_TRAIN`), Match Analyzer, and MLflow Dashboard |
| `START_SIMULATOR.bat --lang en` | Opens the Control Center directly in **English** (or toggle VI/EN live via the top-right button) |

Or run directly from a terminal:

```powershell
$env:PYTHONPATH = "$PWD;$PWD\src\common"
.\venv\Scripts\python.exe src\common\cross_play.py
```

---

## Project Structure

```text
sumobot-sil-simulator/
├── src/
│   ├── env/
│   │   ├── config.py             # All global arena, physics, robot, motor, driver, battery & sensor defaults
│   │   ├── opponent_profiles.py  # 7 realistic UTC opponent motor/driver/battery hardware profiles
│   │   ├── robot.py              # SumoRobot electro-mechanical & traction dynamics
│   │   ├── sumo_env.py         # Arena rules, 12 UTC start scenarios, collisions, wedge/scoop & raycasting
│   │   ├── collisions.py       # SAT OBB collision, contact points & 2D ray-segment intersection
│   │   └── renderer.py         # Pygame 2D arena, Shikiri lines, offset ToF cones & live hardware telemetry
│   ├── agents/
│   │   ├── FSM_Agent/
│   │   │   └── fsm_agent.py    # 1-to-1 Python SIL port of Non-magnetic-Sumobot-V2 C++ firmware
│   │   ├── PPO/                # Actor-Critic PPO agent, reward shaping, Curriculum & Self-Play trainers
│   │   ├── SAC/                # Multi-Scale Frame-Stacked SAC (0 extra GPIO), BC pretrainer & UTC Pool trainer
│   │   ├── dummy_agent.py      # Baseline competitive opponent (SEARCH / LOCK / STRIKE / EDGE_AVOID)
│   │   └── real_dummy_agent.py # Stationary target for basic locomotion tests
│   ├── common/
│   │   ├── launcher_ui.py      # Unified bilingual (VI/EN) Tkinter Control Center UI
│   │   ├── cross_play.py       # Main interactive match runner & per-robot hardware presets
│   │   ├── match_analyzer.py   # Headless telemetry & PNG replay plotter
│   │   ├── elo_tournament.py   # Round-robin ELO tournament evaluator for PPO checkpoints
│   │   ├── tournament_plots.py # Matplotlib ELO charts
│   │   └── mlflow_utils.py     # MLflow experiment/metric/artifact logger
│   └── metrics/
│       └── elo.py              # Standard ELO rating math
└── models/checkpoints/         # Saved PPO checkpoints
```

---

## How to Customize the Simulation

### 1. Matchup, Player Types & Match Settings

Edit **`src/common/cross_play.py`**:

```python
# Types: "fsm" | "dummy" | "real_dummy" | "human" | "ai"
# Arch:  "fsm" | "dummy" | "ppo"
PLAYER_1_TYPE = "fsm"
PLAYER_1_ARCH = "fsm"
MODEL_1_PATH  = ""

PLAYER_2_TYPE = "dummy"
PLAYER_2_ARCH = "dummy"
MODEL_2_PATH  = ""

MAX_STEPS = 3600  # 30 seconds at AI_HZ = 120 Hz (use 21600 for full 3-minute UTC round)
```

In `main()` of `src/common/cross_play.py`, you can also configure arena randomness and the UTC 3-second start countdown:

```python
env = SumoEnv(
    render_mode=True,
    domain_randomization=True,  # Randomizes floor dust/grip (0.85x–1.10x) each round
    start_delay_s=0.0,          # Set to 3.0 to enforce the UTC 3-second start countdown
)
```

> **Keyboard controls when `PLAYER_*_TYPE = "human"`:** Arrow keys (`↑ / ↓ / ← / →`) control throttle and steering.

---

### 2. Arena Dimensions, Surface Friction & UTC Rules

Edit **`src/env/config.py`**:

| Constant | Default | Description |
| :--- | :--- | :--- |
| `ARENA_INNER_DIAMETER_M` | `0.90` | Black inner ring diameter in meters (UTC rule: 90 cm) |
| `ARENA_EDGE_WIDTH_M` | `0.05` | White border width in meters (UTC rule: 5 cm) |
| `ARENA_DIAMETER_M` | `1.00` | Total arena diameter (`inner + 2 * edge`) |
| `SHIKIRI_HALF_DIST_M` | `0.10` | Half-distance between starting lines (20 cm apart) |
| `STATIC_FRICTION_COEFF` | `1.25` | Base tire-to-wood-arena static friction coefficient |
| `WHITE_LINE_FRICTION_MULT` | `0.85` | Friction multiplier when wheels roll onto glossy white border paint |
| `CONTACT_FRICTION_COEFF` | `0.50` | Robot-to-robot tangential friction during collisions |
| `TIP_OVER_ANGLE_DEG` | `65.0` | Pitch or roll angle (deg) at which a robot counts as tipped over (UTC loss) |
| `PHYSICS_HZ` / `AI_HZ` | `240` / `120` | Physics integration frequency and agent control frequency |
| `RENDER_FPS` | `120` | Pygame display refresh rate |

To change to a **Mini-Sumo (77 cm)** or **Mega-Sumo (154 cm)** arena, simply update `ARENA_INNER_DIAMETER_M`, `ARENA_EDGE_WIDTH_M`, and `M_TO_PX` (pixel scale factor) in `src/env/config.py`.

---

### 3. Referee Starting Scenarios

Edit `scenarios` inside `SumoEnv._generate_start_positions()` in **`src/env/sumo_env.py`**:

By default, the simulator cycles through **12 official UTC referee placements** (`(r1_angle_deg, r2_angle_deg)`):
- Front-to-front `(0, 180)` and ±45° front offsets `(0, 225)`, `(0, 135)`, `(45, 180)`, `(-45, 180)`, `(45, 135)`, `(-45, 225)`
- Back-to-back `(180, 0)`
- Side-to-side parallel `(90, 90)` and opposite `(90, -90)`
- Rear diagonals `(135, -45)` and `(-135, 45)`

Pass `randPositions=False` to `env.reset()` to disable random behind-the-line offset shifts while keeping the scenario angles deterministic.

---

### 4. Robot Mechanical, Chassis & Wedge Parameters

Per-robot hardware specs are configured in **`ROBOT_1_STATS`** and **`ROBOT_2_STATS`** in **`src/common/cross_play.py`** (and default values live in `MotorConfig` in **`src/env/config.py`**):

| Parameter | Default (`ROBOT_1`) | Description |
| :--- | :--- | :--- |
| `mass` | `1.33` kg | Total robot mass (UTC limit: ≤ 1.5 kg) |
| `ROBOT_SIDE` / `width_scale` | `0.149` m / `1.0` | Robot chassis footprint (`149 × 149 mm` from CAD; UTC limit: 150 mm) |
| `wheel_diameter_m` | `0.065` m | Tire outer diameter (65 mm) |
| `wheel_width_m` | `0.027` m | Tire tread width (27 mm, scales grip via diminishing-returns exponent) |
| `shore_A` | `33.0` | Tire rubber hardness (`10A`–`90A`; softer = higher grip + higher rolling resistance) |
| `wheel_track_m` | `0.1186` m | Center-to-center distance between left & right wheels (yaw lever arm) |
| `wheel_pos_offset` | `-0.2225` | Wheel axle longitudinal offset relative to chassis center (`-` = rear-biased) |
| `com_height_m` | `0.052` m | Center-of-Mass height above floor (drives acceleration wheelie & braking nose-dive) |
| `com_fwd_from_axle_m` | `0.0097` m | Longitudinal CoM distance ahead of wheel axle |
| `wedge_angle_deg` | `45.75`° | Lower front wedge slope angle (sharper angle = easier scooping) |
| `wedge_clearance_mm` | `2.06` mm | Gap between front blade tip and floor (lower = easier scooping) |

> **Tip for fair algorithm benchmarking:** `ROBOT_2_STATS` currently models a tough opponent with a lower `30°` / `1.5 mm` wedge to stress-test `ROBOT_1`. To compare pure control algorithms on identical hardware, copy `ROBOT_1_STATS["motor_cfg"]` into `ROBOT_2_STATS["motor_cfg"]` and set both `mass` and `width_scale` equal.

---

### 5. Motor, Gearbox, H-Bridge Driver & Battery

Configure inside `MotorConfig`, `DriverConfig`, and `BatteryConfig` in **`src/env/config.py`** or per-robot in **`src/common/cross_play.py`**:

- **`MotorConfig` (default: 2× 5840-31ZY Worm-Gear 12V 260 RPM):**
  - Speed & torque: `nominal_voltage` (`12.0 V`), `no_load_rpm` (`260`), `rated_rpm` (`200`), `rated_torque_nm` (`0.49`), `stall_torque_nm` (`2.45`), `starting_voltage_v` (`2.0 V`)
  - Electrical: `no_load_current_a` (`0.3 A`), `stall_current_a` (`6.5 A`), `inductance_h` (`0.002 H`), `r_motor_ohm` (`None` = auto `V/I_stall`)
  - Gearbox: `worm_gear=True` (instant mechanical self-locking brake at 0 PWM); set `worm_gear=False` + `gear_backdrive_friction` (`0.0` spur, `0.3` planetary, `0.5` helical) to simulate non-worm gearboxes
  - Thermal derating: `stall_heat_rate` (`0.006`), `cool_rate` (`0.002`), `thermal_derating_start` (`0.65`)
- **`DriverConfig` (default: 2× BTS7960 43A H-Bridge):**
  - `undervoltage_lockout_v` (`6.0 V`), `overvoltage_lockout_v` (`27.0 V`), `peak_current_a` (`43.0 A`), `bridge_resistance_ohm` (`0.016 Ω`), `pwm_resolution` (`255`)
- **`BatteryConfig` (default: 3S LiPo 1500mAh 45C):**
  - `nominal_voltage` (`12.2 V` typical match charge; test `12.6 V` fresh or `11.1 V` low), `r_internal_ohm` (`0.05 Ω` voltage sag), `max_discharge_a` (`45.0 A`)
- **UTC Opponent Hardware Pool (`src/env/opponent_profiles.py`):**
  - Includes 7 realistic UTC competition builds (`my_5840_worm`, `utc_32gp_bts`, `utc_32gp_l298n`, `utc_jgy370_worm`, `utc_jgb37_24v`, `utc_36gp_planetary`, `utc_speeder_330rpm`) modeling worm vs planetary/spur gearboxes, BTS7960 vs L298N driver thermal foldback, and 3S LiPo/Li-ion vs 6S 24V batteries.
  - Pass `--p2-profile utc_pool` (or a specific profile ID) to `cross_play.py` / `match_analyzer.py`, or `--utc-pool` to `src/agents/PPO/trainer.py`.

---

### 6. Sensors & Hardware Noise

- **ToF Sensor Geometry (`src/env/config.py`):**
  - `SENSOR_ANGLES = [-90, -45, 0, 45, 90]` (order: `R, FR, F, FL, L`)
  - `SENSOR_MOUNT_OFFSETS_M`: physical `(forward_m, left_m)` mount coordinates relative to chassis center (default measured from `test_fixed.step` so front ToF sits 28 mm behind the blade tip instead of the robot center).
  - `SENSOR_MAX_DIST_M = 0.8`, `SENSOR_FOV = 27.0` (VL53L1X cone), `SENSOR_RAYS = 5`.
- **Hardware Imperfections (`MotorConfig` in `cross_play.py` / `config.py`):**
  - `motor_lr_mismatch`: e.g. `0.03` (±3% random left/right motor torque mismatch per match — set `0.0` for ideal symmetry).
  - `imu_noise_g`: e.g. `0.04` (Gaussian vibration noise in `G` RMS on IMU `accelX`/`accelY` — set `0.0` for noiseless IMU).
  - `SumoRobot.latency_ticks` (`src/env/robot.py`): microcontroller command latency in physics ticks (default `1` tick ≈ `4.17 ms`).

---

### 7. Observation Vector Layout (`OBS_SIZE = 16`)

Every agent's `select_action(obs)` receives a 16-element `float32` vector and returns `[thrust, pivot]` in `[-1.0, 1.0]`:

| Index | Signal | Range / Meaning |
| :--- | :--- | :--- |
| `0` | `v_fwd` | Normalized forward speed (`v / MAX_SPEED`) |
| `1` | `omega` | Normalized actual angular rate (`measured_omega / ROTATE_SPEED`) |
| `2`, `3` | `accel_x`, `accel_y` | Normalized IMU acceleration (`±1.0 = ±10 G`) |
| `4`, `5` | `pitch`, `roll` | Normalized Euler angles (`±1.0 = ±90°`) |
| `6` | `impact` | `1.0` if collision impulse exceeded threshold, else `0.0` |
| `7..11` | ToF `[-90°, -45°, 0°, +45°, +90°]` | Normalized distance `0.0..1.0` (`1.0` = no target / ≥ `SENSOR_MAX_DIST_M`) |
| `12..15` | Edge TCRT `[RR, FR, FL, RL]` | `1.0` = on white border, `0.0` = black arena or off-arena |

---

### 8. Tuning the C++ Ported FSM Agent

`src/agents/FSM_Agent/fsm_agent.py` mirrors the ESP32 dual-core C++ firmware (`Config.h`, `config.cpp`, `SensorTask.cpp`, `MotorControl.cpp`, `FSMTask.cpp`), including VL53L1X 33 ms timing budget + spike filter, 20 ms TCRT edge hold, 12 ms H-bridge deadtime, 15 ms kickstart (bypassing ramp), and `smartRamp` traction control.

Key tunable parameters in `FSMAgent.__init__()` (all in C++ units: `mm`, `ms`, `deg`, `G`):
- `start_delay_ms=0.0` — set to `3000.0` alongside `SumoEnv(start_delay_s=3.0)` to test the full 3-second countdown + angle histogram.
- Detection & attack thresholds: `CONF_ENY` (`1300`), `WARN_DIST` (`550`), `STRIKE_DIST` (`450`), `DIST_CLOSE` (`300`).
- Steering & timeouts: `KP_STEERING` (`7.5`), `ATK_LOCK_TIME` (`250`), `PITCH_TH` (`8.5`), `ACC_IMPACT_TH` (`0.45`).

---

## RL Pipeline Status

The repository includes a PPO training pipeline (`src/agents/PPO/trainer.py` and `trainer_self_play.py`) plus an ELO tournament runner (`src/common/elo_tournament.py`). Core bugs in the PPO loop, reward thresholds, and physics scaling have been fixed, though **hyperparameter tuning and reward shaping for the high-nonlinearity physics engine remain experimental**.

The primary objective of this simulator—**validating and stress-testing the deterministic C++ FSM firmware**—is fully operational. Contributions and RL training experiments are welcome!

---

## Human-AI Co-Development Disclosure

To maximize engineering velocity, this simulator was built using an **AI-assisted development workflow**. The division of labor was managed as follows:

* **System Architect & Quality Assurance (Human):** Formulated the underlying physical/mathematical equations, defined hardware constraint parameters, designed the C++ FSM decision trees, and handled hyperparameter tuning, physics verification, and edge-case debugging.
* **Implementation & Syntax Translation (AI):** Accelerated boilerplate code generation, translated structural logic from the C++ firmware into Python/Pygame, assisted with CAD inspection/patching, and verified simulator edge cases.

---

## Acknowledgments & Attribution

This project is a heavily modified and physics-extended version derived from the original work by **Sebastian Brzustowicz**. The baseline environment scaffolding and reinforcement learning integration were built upon their repository:

> **Brzustowicz, S. (2026).** *Robot-Sumo-RL: Reinforcement Learning for sumo robots using SAC, PPO, A2C algorithms* (Version 1.0.0) [Source code]. Available at: [https://github.com/sebastianbrzustowicz/Robot-Sumo-RL](https://github.com/sebastianbrzustowicz/Robot-Sumo-RL)

We highly appreciate the original author's contribution for providing the foundational framework that made this hardware-fidelity SIL simulation possible.
