# Project Context

## 1. Hackathon Overview

- **Event**: Hebbian x Gemini Robotics and Physical AI Hackathon 2026
- **Event Page**: <https://luma.com/1u8sl5mg?tk=BGBVfg>
- **Date & Time**: Sunday, November 29, 2026, 9:00 AM – 7:00 PM SGT (**Hard submission deadline: 5:00 PM SGT**)
- **Location**: Lorong AI @ One-North, 69 Ayer Rajah Cres., Level 3 Vidacity, Singapore 139961
- **Hosts**: Hebbian Robotics (YC S26) and Google DeepMind, in partnership with EAIC and Lorong AI
- **Team & Hardware**: 4 people per team; an **SO-101** robot arm (5-DoF + gripper) is provided on-site
- **Tech Stack Mandate**: Must use **Hebbian RUA SDK (`hebbian-rua`)** and **Google Gemini**
- **Submission Deliverables**:
  1. One-liner team background
  2. One-paragraph project narrative
  3. 1-minute live demo video (public YouTube link)
  4. GitHub repository link
- **Finals Format**: 3-minute live pitch + 2-minute Q&A
- **Judging Criteria**: Innovation & Creativity, Reliability, X-Factor, Style

---

## 2. Hebbian RUA Repository

- **GitHub Repository**: <https://github.com/Hebbian-Robotics/rua>
- **Pinned Package Version**: `hebbian-rua[gemini]==0.1.8` (prebuilt wheels for Apple Silicon macOS 14+ and Linux x86-64 glibc 2.39+)
- **Core Concept (Robot-Use Agents)**:
  - **Station (`rua serve`, Rust)**: Manages hardware/MuJoCo plant interfaces, control leases, the Robot Use Compiler & Runtime, FK/IK, Ruckig trajectory planning (speed/accel/jerk caps), collision/limit guards, and the motor control loop.
  - **Media Companion**: Serves local USB / simulator JPEG snapshots and LiveKit remote camera streams (e.g., phone overhead camera) + recordings.
  - **Browser Viewer**: React + 3D URDF viewer (`http://127.0.0.1:8793/viewer/`) for manual testing, calibration checks, and agent runs.
  - **Python SDK (`hebbian_rua`)**:
    - Direct control API (`StationClient`, `lease.arm(...)`) uses **SI units (metres, radians)**.
    - Model-facing `RobotTools` uses **millimetres and degrees** (convert with `position_metres` / `angular_radians`).
    - Standard SO-101 world frame: `+X` forward, `+Y` left (facing `+X`), `+Z` up.
    - Default model tools: `action_sequence`, `preview_pose`, `observe`, `stop`.
    - Gemini adapters (`hebbian_rua.client.llm.gemini`): `GeminiInteractionRobotTools` (server-managed Interactions) and `GeminiRobotTools` (standard `generate_content`).
    - Gemini models in RUA catalog: `gemini-4-neon`, `gemini-4-hydrogen`, `gemini-4-carbon`, `gemini-4-argon`.
    - Optional learned control: Station supports ONNX pose-reaching policies (`controller = "policy"`), and custom Python `RobotTools` subclasses can freely combine deterministic action sequences, vision models (YOLO/GroundingDINO/OpenCV/Gemini grounding), event-driven `asyncio` watchers (`station.arm(...).stop()`), and custom RL/IL policies.

---

## 3. Repository & Environment Status

### Local Workspace (Mac, Apple Silicon macOS 15.5)
- **Source of truth**: `/Users/luciex/desktop/Hebbian-Hackathon/project`
- **Virtual environment**: `.venv` (Python 3.12, `hebbian-rua[gemini]==0.1.8`, `google-genai`, `mujoco`, `opencv-python-headless`)
- **Starter code**:
  - `src/hackathon/skills.py`: `HackathonRobotTools(RobotTools)` with modular `pick_at`, `place_at`, and `finish` tools
  - `src/hackathon/agent.py`: Minimal Gemini Interactions loop (`GEMINI_MODEL` env var supported, default `gemini-4-neon`)
  - `scripts/sync_to_cluster.sh`: `rsync` code sync to `soc-cluster`
  - `slurm/train_template.sbatch`: GPU Slurm job template
- **Verified**: Local MuJoCo SO-101 simulation (`sim_overview`, `sim_wrist`), RUA Station (`127.0.0.1:8792`), and Browser Viewer (`127.0.0.1:8793/viewer/`) manual control are working.

### Compute Cluster (`soc-cluster`, NUS SoC Slurm, Ubuntu GLIBC 2.39)
- **Code sync**: `~/projects/hebbian-hackathon`
- **Data / logs / artifacts**: `~/data/hebbian-hackathon` (`logs/`, `artifacts/`)
- **Python environment**: `~/software/rua-stack/.venv` (Python 3.12, `hebbian-rua==0.1.8`, `google-genai`, `mujoco`, `opencv-python-headless`, `torch`, `torchvision`, `onnx`, `onnxruntime`)
- **Slurm partitions**: `gpu` (3h), `gpu-long` (3d), `normal` (3h), `long` (3d)
- **Login-node caveats**: `xlogin2` has a ~40MB `/tmp` user quota and 1GB virtual memory cap (`ulimit -v`); set `TMPDIR=~/data/hebbian-hackathon/tmp` for large `pip` installs, and run `torch`/`mujoco`/`cv2` workloads on Slurm compute nodes.
