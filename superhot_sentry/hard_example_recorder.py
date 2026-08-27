from __future__ import annotations

import json
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from .models import ActionPlan, WorldState


class EventClipRecorder:
    """Stores short before/after clips for uncertain or failed decisions.

    Frames are JPEGs rather than video to avoid codec dependencies. Each event directory contains a
    manifest with predictions, chosen action and consequence, so future patches can target exact
    failures without scanning a long recording.
    """

    def __init__(self, folder: str | Path, pre_frames: int = 12, post_frames: int = 8, max_events: int = 500) -> None:
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.pre_frames = max(3, int(pre_frames))
        self.post_frames = max(2, int(post_frames))
        self.max_events = max(50, int(max_events))
        self.buffer: deque[tuple[float, np.ndarray]] = deque(maxlen=self.pre_frames)
        self.pending: list[dict] = []
        self.cooldowns: dict[str, float] = {}

    @staticmethod
    def _small(frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        scale = min(1.0, 960.0 / max(1.0, float(w)))
        return frame.copy() if scale >= 0.999 else cv2.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

    def observe(self, frame: np.ndarray, world: WorldState, plan: ActionPlan | None = None) -> None:
        if frame is None or frame.size == 0:
            return
        image = self._small(frame)
        now = float(world.timestamp)
        self.buffer.append((now, image))
        for event in list(self.pending):
            idx = len(event["post"])
            event["post"].append((now, image.copy()))
            if idx + 1 >= self.post_frames:
                self._write(event)
                self.pending.remove(event)

    def mark(self, reason: str, world: WorldState, plan: ActionPlan | None = None, metadata: dict | None = None, cooldown_s: float = 1.0) -> None:
        now = float(world.timestamp)
        if now - self.cooldowns.get(reason, -1e9) < float(cooldown_s):
            return
        self.cooldowns[reason] = now
        self.pending.append({
            "reason": str(reason),
            "timestamp": now,
            "pre": [(ts, frame.copy()) for ts, frame in self.buffer],
            "post": [],
            "world": {
                "enemies": len(world.enemies), "items": len(world.items), "threats": len(world.threats),
                "held_weapon": world.held_weapon_kind, "variant": world.held_weapon_variant,
                "weapon_state": world.weapon_state, "crosshair": world.crosshair_state,
                "attack_outcome": world.last_attack_outcome,
                "enemy_status": world.enemy_status_state,
                "enemy_status_target_id": world.enemy_status_target_id,
                "enemy_combo_hits": world.enemy_status_combo_hits,
                "enemy_disarmed": world.enemy_status_disarmed,
                "enemy_recovery_probability": world.enemy_status_recovery_probability,
                "enemy_weapon_target_id": world.enemy_weapon_target_id,
                "enemy_weapon_variant": world.enemy_weapon_variant,
                "enemy_weapon_state": world.enemy_weapon_state,
                "enemy_weapon_ready_in": world.enemy_weapon_ready_in_seconds,
                "enemy_weapon_aiming_score": world.enemy_weapon_aiming_score,
                "enemy_weapon_firing_score": world.enemy_weapon_firing_score,
                "enemy_weapon_target_item_id": world.enemy_weapon_target_item_id,
                "pipeline_fps": world.combat_pipeline_capture_fps,
                "projectile_tti": world.projectile_time_to_impact,
                "map_node": world.local_map_node_id,
            },
            "plan": None if plan is None else {
                "state": plan.state.value, "reason": plan.reason,
                "mouse_dx": plan.mouse_dx, "mouse_dy": plan.mouse_dy,
                "left_click": plan.left_click, "right_click": plan.right_click,
                "hold_keys": list(plan.hold_keys),
            },
            "metadata": metadata or {},
        })

    def _write(self, event: dict) -> None:
        stamp = int(time.time() * 1000)
        safe = "".join(ch if ch.isalnum() or ch in "_-" else "_" for ch in event["reason"])
        target = self.folder / f"{stamp}_{safe}"
        target.mkdir(parents=True, exist_ok=True)
        rows = []
        sequence = [("pre", *item) for item in event["pre"]] + [("post", *item) for item in event["post"]]
        for index, (phase, ts, frame) in enumerate(sequence):
            name = f"{index:03d}_{phase}.jpg"
            cv2.imwrite(str(target / name), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
            rows.append({"file": name, "phase": phase, "timestamp": ts})
        manifest = {k: v for k, v in event.items() if k not in {"pre", "post"}}
        manifest["frames"] = rows
        (target / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        self._trim()

    def _trim(self) -> None:
        dirs = sorted((p for p in self.folder.iterdir() if p.is_dir()), key=lambda p: p.stat().st_mtime)
        for path in dirs[:max(0, len(dirs) - self.max_events)]:
            for file in path.iterdir():
                file.unlink(missing_ok=True)
            path.rmdir()
