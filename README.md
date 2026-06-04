# Non-Magnetic Sumobot V2 - SIL Physics Simulator

This high-fidelity simulation environment serves as a virtual testbed developed specifically to validate, stress-test, and refine the core firmware logic of the main hardware project: **Non-magnetic-Sumobot-V2**.

## Core Purpose (Software-in-the-Loop)
Instead of executing slow, high-maintenance, and wear-inducing physical hardware tests, this Software-in-the-Loop (SIL) simulator allows for rapid, 0ms-latency control logic debugging. 

It is built to pit the main project's complex C++ Finite State Machine (FSM) agent against baseline competitive dummy behaviors (`LOCK`, `SEARCH`, `ATK`, `AVOID_EDGE`) under harsh, simulated real-world physics constraints—such as battery voltage sag, motor thermal derating, tire slip dynamics, and worm-gear locking.

## Human-AI Co-Development Disclosure
To maximize engineering velocity, this simulator was built using an **AI-assisted development workflow**. The division of labor was strictly managed as follows:

* **System Architect & Quality Assurance (Human):** Formulated the underlying physical/mathematical equations, defined hardware constraint parameters, and designed the fundamental C++ FSM decision trees. Handled all hyperparameter tuning, physics verification, and edge-case debugging.
* **Implementation & Syntax Translation (AI):** Leveraged to accelerate boilerplate code generation and efficiently translate structural logic from the main C++ codebase into the Python/Pygame simulation environment.

## !!!Current Status & The RL Elephant in the Room
While the repository includes foundational structural scaffolding for Reinforcement Learning algorithms (A2C, PPO, SAC), **the RL training pipeline is currently frozen and non-functional.**

**Why is it disabled?** 
The extreme non-linearities introduced into the physics engine (e.g., motor thermal derating, tire slip, and micro-controller delay) created an incredibly harsh, sparse-reward environment. Without highly meticulous reward-shaping, the RL agents consistently fall into local minima traps—resulting in the robot standing completely still during training loops.

Since the primary objective of this project was successfully achieved—which is **validating the deterministic C++ FSM logic** for the real robot—fixing the RL hyperparameter tuning has been pushed to the long-term backlog. Contributions to revive the neural network training are welcome!

## 📜 Acknowledgments & Attribution

This project is a heavily modified and physics-extended version derived from the original work by **Sebastian Brzustowicz**. The baseline environment structural scaffolding and reinforcement learning integration were built upon their repository:

> **Brzustowicz, S. (2026).** *Robot-Sumo-RL: Reinforcement Learning for sumo robots using SAC, PPO, A2C algorithms* (Version 1.0.0) [Source code]. Available at: [https://github.com/sebastianbrzustowicz/Robot-Sumo-RL](https://github.com/sebastianbrzustowicz/Robot-Sumo-RL)

We highly appreciate the original author's contribution for providing the foundational framework that allowed this complex, hardware-fidelity simulation expansion to be possible.
