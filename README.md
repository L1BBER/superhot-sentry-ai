# SUPERHOT Sentry AI

**A computer vision agent that observes SUPERHOT, plans actions, and learns from gameplay feedback.**

Python · OpenCV · NumPy · PySide6 · Windows desktop automation

> **Source-only portfolio snapshot.** The public repository intentionally excludes `reference/` and `models/` (game imagery, OCR data, and trained classifier artifacts). Features and fixture-based tests that depend on those assets require a separately supplied, permitted local asset set. See [asset requirements](docs/ASSET_REQUIREMENTS.md).

[Architecture](#architecture) · [Quick start](#quick-start) · [Validation](#validation) · [Українська документація](README_UA.md)

## Overview

SUPERHOT Sentry AI is an experimental desktop agent for the single-player game SUPERHOT. It captures the game window, estimates the scene from pixels, selects actions through a hybrid planning and learning system, and sends keyboard and mouse input through Windows APIs.

The project brings together perception, temporal state tracking, imitation learning, reinforcement learning, and a desktop control interface. Version **5.3.0** adds an estimated active-game clock alongside elapsed real time, allowing the agent to compare routes without treating all movement as equally costly.

This is a research and portfolio project. The presence of learning algorithms does not establish a measured completion rate or general gameplay competence.

## Features

| Area | Implementation |
| --- | --- |
| Visual perception | Red-target detection, projectile tracking, weapon and crosshair state, reference-image matching, and a small learned classifier |
| Scene state | Temporal context, a local scene graph, level identification, route memory, and a world model |
| Action planning | Combat planning, movement, weapon interactions, and recovery from stalled behavior |
| Learning | Human demonstrations, corrective takeover, video examples, persistent Q-values, and a recurrent policy with PPO-style updates |
| Policy evaluation | Champion/challenger selection gates that consider survival, completion, and time objectives |
| Timing | Wall-clock timing plus an estimate of active game time derived from observed motion and actions |
| Desktop controls | PySide6 dashboard, live preview, overlay, configurable profiles, pause, and emergency stop |
| Diagnostics | Local event logs, regression fixtures, and version-specific offline checks |

## Architecture

```mermaid
flowchart LR
    A[Game window] --> B[DXCam or MSS capture]
    B --> C[OpenCV perception]
    C --> D[Temporal context and world model]
    D --> E[Planner and learned policy]
    E --> F[Windows input]
    F --> A
    D --> G[PySide6 dashboard]
    H[Human demonstrations] --> E
    E --> I[Episode feedback and policy evaluation]
    I --> E
```

The runtime operates on captured frames and input events. It does not need a Unity project or access to the game's internal state. In particular, **active game time is an estimate**, not an internal Unity timer.

### Code map

```text
main.py                     Desktop entry point
superhot_sentry/
  capture.py                DXCam/MSS capture backends
  vision.py                 Visual detection and tracking
  engine.py                 Perception/action loop and coordination
  brain.py                  High-level decisions
  learning_core.py           Episode learning and policy evaluation
  rl_agent.py               Persistent reinforcement-learning agent
  imitation.py              Demonstration-based learning
  active_game_time.py        Estimated active-game clock
  input_win.py              Windows input adapter
  ui.py                     Dashboard and overlay
configs/                    Default configuration
profiles/                   Resolution and scene profiles
models/                     Local classifier assets (not distributed)
reference/                  Local recognition fixtures (not distributed)
tools/                      Bootstrap, validation, and offline checks
```

## Quick start

### Windows launcher

1. Clone or download this repository into a writable directory and supply the required permitted local assets described in `docs/ASSET_REQUIREMENTS.md`.
2. Launch your own copy of SUPERHOT.
3. Run `START_BOT.bat`.
4. Select the game window, inspect the preview and configuration, and start only when ready.

The launcher can download Python 3.11.9 and install dependencies. It stores its managed environment and persistent learning state under `%LOCALAPPDATA%\SHSentryAI`. Review `tools/bootstrap.ps1` before running it on a new machine.

### Manual development setup

Use Python 3.11 on Windows:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py
```

OCR support uses `pytesseract` and a separate Tesseract installation. If the executable is unavailable, OCR-dependent features are limited; the Python package alone is not the OCR engine.

### Default controls

| Key | Action |
| --- | --- |
| F5 | Corrective human takeover |
| F6 | Start/stop learning from human gameplay |
| F7 | Start the agent |
| F8 | Pause |
| F9 | Emergency stop and release held inputs |

Keep the emergency-stop control accessible. The agent can move the mouse and press keys; do not leave it unattended or switch it to unrelated applications.

## Validation

After installing the launcher environment, `RUN_OFFLINE_TESTS.bat` runs compilation checks and the version-specific regression scripts. For an isolated development environment:

```powershell
.\.venv\Scripts\python.exe -m compileall -q superhot_sentry tools main.py
foreach ($test in '460','461','470','480','490','500','510','520','530') {
    & .\.venv\Scripts\python.exe "tools/test_v$test.py"
    if ($LASTEXITCODE -ne 0) { throw "Regression suite failed: $test" }
}
```

The full source package was checked with its original local assets. This public source-only snapshot does not include those fixtures; asset-dependent checks are not expected to pass until the required local files are supplied. Offline checks validate implementation behavior and fixtures. They do not replace a live Windows/SUPERHOT session or prove that the agent completes a level. See [validation notes](docs/VALIDATION.md) for the checks performed when preparing this repository.

## Limitations and responsible use

- Perception depends on resolution, camera position, occlusion, motion blur, and the supplied reference data.
- Timing and scene understanding are approximations; speed objectives are subordinate to the configured safety and completion checks.
- Use only with an owned copy of the game in permitted single-player experiments.
- This project is unofficial and is not affiliated with the creators of SUPERHOT.
- Generated logs, captured sessions, videos, and learned runtime state are excluded from Git. No game executable is included.

## Source and notices

Prepared from the supplied **v5.3.0** source snapshot. The duplicate installer payload, installation markers, session logs, and generated reports were omitted; the runtime source is retained, while models and reference fixtures are not distributed in this public repository.

The supplied [LICENSE.txt](LICENSE.txt) is preserved. If you supply OCR or other third-party assets locally, keep their original license and attribution notices with them. Game names and imagery remain associated with their respective rights holders.
