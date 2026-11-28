# AGENTS.md

## Scope and context

This Mac repository is the source of truth for the **Hebbian x Gemini Robotics and Physical AI Hackathon 2026** (Sunday, Nov 29, 2026, Singapore; submission deadline 5:00 PM SGT).

- **Stack mandate**: Every deliverable must use the **Hebbian RUA SDK** (`hebbian-rua`) and **Google Gemini** targeting an **SO-101** robot arm (on-site hardware; MuJoCo simulation for pre-event development).
- **Compute split**: Run local dev, RUA station/viewer, Gemini API calls, and physical SO-101 control on Mac; run compute-heavy workloads (vision/policy training, headless MuJoCo rollouts, ONNX export, batch evaluation) on **NUS SoC Slurm** via `soc-cluster`.

## Cluster operations

- Use the `soc-cluster` SSH alias only for lightweight login-node work: inspect files and jobs, sync code/configuration, submit Slurm jobs, and read logs or small results. Submit simulation, training, GPU work, and large analyses through Slurm. Do not SSH directly into compute nodes.
- Use only non-interactive SSH from the agent:

  ```bash
  ssh -o BatchMode=yes -o PasswordAuthentication=no -o KbdInteractiveAuthentication=no soc-cluster '<remote command>'
  ```

  The first cluster operation in a task may check `hostname` and `squeue -u "$USER"` this way. A header-only queue means no active jobs. If the check fails, report the failure and continue with local work; do not request credentials or alter authentication settings. Never read, print, store, or attempt to obtain credentials or private keys.
- Keep login-node work lightweight. Inspect active jobs with `squeue -u "$USER"`; inspect finished jobs with a job-scoped `sacct -j <JOB_ID>` and their stdout/stderr. Submit with `sbatch` only when the task authorizes that run. Cancel only a specific job belonging to the current work when justified; broad cancellation requires explicit user instruction.
- Before syncing source files over the cluster copy, inspect both sides if remote edits may exist. Preserve completed results and checkpoints. Keep large outputs outside Git in cluster scratch/data directories.
- **Cluster layout (`soc-cluster`, Ubuntu GLIBC 2.39)**:
  - Code sync: `~/projects/hebbian-hackathon`
  - Large data, checkpoints, logs, recordings: `~/data/hebbian-hackathon` (`logs/`, `artifacts/`)
  - Python environment: `~/software/rua-stack`
  - Slurm partitions: `gpu` (3h) / `gpu-long` (3d) for GPU workloads; `normal` (3h) / `long` (3d) for CPU workloads.

## RUA and robot control

- **Units**: Direct Python SDK calls (`StationClient`, `lease.arm(...)`) use **SI units (metres, radians)**; model-facing `RobotTools` use **millimetres and degrees**. Use `position_metres` and `angular_radians` helpers instead of manual scaling.
- **World frame**: Standard SO-101 layout has `+X` forward, `+Y` left (facing `+X`), `+Z` up.
- **Lease and safety**: Only one client holds a motion lease at a time (release Viewer manual mode before starting an agent). Check `preview_pose` and physical clearance before real-arm moves, inspect `CommandResult` (`completed`, `was_limited`, `stopped_short`), and pass `expected_revisions` when executing model tool turns. `station.arm(name).stop()` requires no lease.
- **Gemini adapters**: Use `hebbian_rua.client.llm.gemini` (`GeminiInteractionRobotTools` or `GeminiRobotTools`). Keep custom skills as modular `RobotTools` subclasses backed by `lease.arm(...)` calls or local vision/policy modules.

## Cluster job execution

1. Define the target script, configuration, resource request, acceptance criteria, and cluster output path before submitting a job.
2. Review the local diff and run lightweight local checks. Sync only required files. Submit via `sbatch`, record the job ID, and confirm submission succeeded.
3. Treat jobs as asynchronous. Do not occupy a terminal with `tail -f` or a long sleep while jobs run. On a later turn, inspect `sacct`, stdout/stderr, metrics, and output artifacts before marking a result complete.
4. Diagnose failures by layer: SSH/network, Slurm/resources, code/runtime, sim/model, or evaluation. Inspect evidence before resubmitting. `COMPLETED`, `FAILED`, `TIMEOUT`, `OUT_OF_MEMORY`, and `CANCELLED` require different responses.

## Code and reporting

- Inspect relevant code and conventions before editing. Keep changes scoped and verify behavior after edits. Distinguish existing failures from new ones.
- Store code, configuration, small result summaries, and provenance in Git. Keep `.env`, API keys, private SO-101 calibration/profiles, `.npy`/`.pth`/`.onnx` artifacts, recordings, full logs, and caches out of Git. Check staged files before committing.
- Cite the job ID and artifact path for any cluster completion claim. A submitted job or written script alone is not a completed result.

## Save Context to Memory
Sessions stay one task long. When a task finishes and context is past ~100k, or the next request is unrelated to it, end the reply by suggesting `/clear`. Mid-task past ~200k, save the state and suggest `/clear`. Keep multi-step plans in a file so each step can start in a fresh session. Before suggesting `/clear`, first save the state yourself in the same turn (project memory's state note for done/next/decisions; a file for a plan too big for it), then say it is saved; never make the user ask. Suggest `/clear` only at those moments, once, not after every reply, so state is written only when it is needed.
