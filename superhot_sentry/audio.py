from __future__ import annotations

import json
import logging
import math
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np

from .config import AppConfig
from .models import AudioState


_FEATURE_NAMES = (
    "rms", "peak", "onset", "low", "mid", "high", "centroid", "zcr"
)


class AudioPrototypeMemory:
    """Tiny online audio-event learner.

    The listener does not assume that a particular sound file is used by every SUPERHOT build.
    Instead it stores the average feature vector that occurred shortly before a visually confirmed
    kill, death or level completion. Future chunks are compared against those prototypes.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.counts: dict[str, int] = {}
        self.means: dict[str, np.ndarray] = {}
        self._load()

    def _load(self) -> None:
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            for label, item in raw.get("events", {}).items():
                vec = np.asarray(item.get("mean", []), dtype=np.float32)
                if vec.size == len(_FEATURE_NAMES):
                    self.means[label] = vec
                    self.counts[label] = int(item.get("count", 1))
        except Exception:
            self.means = {}
            self.counts = {}

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "feature_names": list(_FEATURE_NAMES),
            "events": {
                label: {"count": self.counts.get(label, 0), "mean": vec.tolist()}
                for label, vec in self.means.items()
            },
        }
        self.path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def update(self, label: str, vector: np.ndarray) -> None:
        vector = np.asarray(vector, dtype=np.float32)
        if vector.size != len(_FEATURE_NAMES) or not np.all(np.isfinite(vector)):
            return
        count = self.counts.get(label, 0)
        if count <= 0 or label not in self.means:
            self.means[label] = vector.copy()
            self.counts[label] = 1
        else:
            new_count = min(5000, count + 1)
            rate = 1.0 / min(64.0, float(new_count))
            self.means[label] = self.means[label] * (1.0 - rate) + vector * rate
            self.counts[label] = new_count
        self.save()

    def classify(self, vector: np.ndarray) -> tuple[str, float, dict[str, float]]:
        vector = np.asarray(vector, dtype=np.float32)
        if not self.means:
            return "none", 0.0, {}
        scales = np.asarray([0.12, 0.3, 0.2, 0.16, 0.16, 0.16, 0.28, 0.2], dtype=np.float32)
        scores: dict[str, float] = {}
        for label, mean in self.means.items():
            distance = float(np.linalg.norm((vector - mean) / scales) / math.sqrt(len(scales)))
            scores[label] = float(math.exp(-0.5 * distance * distance))
        label = max(scores, key=scores.get)
        score = scores[label]
        if score < 0.42:
            return "none", score, scores
        return label, score, scores


class AudioListener:
    """WASAPI loopback listener using the optional ``soundcard`` package."""

    def __init__(self, config: AppConfig, logger: logging.Logger | None = None) -> None:
        self.config = config
        self.log = logger or logging.getLogger("superhot_sentry.audio")
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._state = AudioState(enabled=False, status="audio not started")
        self._history: deque[tuple[float, np.ndarray]] = deque(maxlen=180)
        self._last_rms = 0.0
        self._memory = AudioPrototypeMemory(config.audio.model_path)
        self._recorder = None

    def start(self) -> None:
        if not self.config.audio.enabled or self._thread is not None:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="SHSentryAudio", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        thread = self._thread
        if thread and thread.is_alive():
            thread.join(timeout=1.2)
        self._thread = None

    def snapshot(self) -> AudioState:
        with self._lock:
            s = self._state
            return AudioState(
                enabled=s.enabled, device_name=s.device_name, rms=s.rms, peak=s.peak,
                onset=s.onset, low_energy=s.low_energy, mid_energy=s.mid_energy,
                high_energy=s.high_energy, spectral_centroid=s.spectral_centroid,
                event=s.event, event_confidence=s.event_confidence,
                gunshot_score=s.gunshot_score, impact_score=s.impact_score,
                death_score=s.death_score, completion_score=s.completion_score,
                status=s.status,
            )

    def reinforce(self, label: str, seconds_back: float = 0.45) -> None:
        """Associate recent sound with a visually confirmed event."""
        now = time.perf_counter()
        vectors = [vec for ts, vec in self._history if 0.0 <= now - ts <= max(0.08, seconds_back)]
        if not vectors:
            return
        # Loudest recent chunk generally contains the useful transient.
        vector = max(vectors, key=lambda v: float(v[1]))
        self._memory.update(label, vector)

    @staticmethod
    def _feature_vector(samples: np.ndarray, sample_rate: int, previous_rms: float) -> tuple[np.ndarray, dict[str, float]]:
        x = np.asarray(samples, dtype=np.float32)
        if x.ndim > 1:
            x = x.mean(axis=1)
        if x.size < 64:
            x = np.pad(x, (0, max(0, 64 - x.size)))
        x = np.nan_to_num(x)
        peak = float(np.max(np.abs(x)))
        rms = float(np.sqrt(np.mean(x * x) + 1e-12))
        onset = max(0.0, rms - previous_rms) / max(0.01, previous_rms + 0.01)
        onset = float(min(1.0, onset))
        zcr = float(np.mean(np.abs(np.diff(np.signbit(x))).astype(np.float32)))
        window = np.hanning(x.size).astype(np.float32)
        spectrum = np.abs(np.fft.rfft(x * window))
        power = spectrum * spectrum
        freqs = np.fft.rfftfreq(x.size, d=1.0 / sample_rate)
        total = float(power.sum() + 1e-9)
        def band(lo: float, hi: float) -> float:
            mask = (freqs >= lo) & (freqs < hi)
            return float(power[mask].sum() / total)
        low = band(20, 350)
        mid = band(350, 2400)
        high = band(2400, min(sample_rate / 2.0, 12000))
        centroid = float((freqs * power).sum() / total / max(1.0, sample_rate / 2.0))
        vector = np.asarray([rms, peak, onset, low, mid, high, centroid, zcr], dtype=np.float32)
        return vector, {
            "rms": rms, "peak": peak, "onset": onset, "low": low, "mid": mid,
            "high": high, "centroid": centroid, "zcr": zcr,
        }

    def _run(self) -> None:
        try:
            import soundcard as sc
            speaker = sc.default_speaker()
            if speaker is None:
                raise RuntimeError("default Windows speaker was not found")
            microphone = sc.get_microphone(id=str(speaker.name), include_loopback=True)
            sample_rate = max(16000, int(self.config.audio.sample_rate))
            frames = max(256, int(sample_rate * max(20, self.config.audio.chunk_ms) / 1000.0))
            with microphone.recorder(samplerate=sample_rate, channels=2, blocksize=frames) as recorder:
                self._recorder = recorder
                with self._lock:
                    self._state = AudioState(True, speaker.name, status="WASAPI loopback ready")
                while not self._stop.is_set():
                    data = recorder.record(numframes=frames)
                    vector, f = self._feature_vector(data, sample_rate, self._last_rms)
                    self._last_rms = f["rms"]
                    now = time.perf_counter()
                    self._history.append((now, vector))
                    event, confidence, learned = self._memory.classify(vector)

                    # Useful default transient scores before any event prototypes have been learned.
                    gunshot = min(1.0, f["onset"] * 0.62 + f["high"] * 0.52 + min(1.0, f["peak"] * 2.5) * 0.28)
                    impact = min(1.0, f["onset"] * 0.52 + f["mid"] * 0.35 + f["low"] * 0.30)
                    death = learned.get("death", 0.0)
                    completion = learned.get("completion", 0.0)
                    if event == "none":
                        if gunshot > 0.72:
                            event, confidence = "gunshot", gunshot
                        elif impact > 0.74:
                            event, confidence = "impact", impact
                    with self._lock:
                        self._state = AudioState(
                            enabled=True, device_name=speaker.name,
                            rms=f["rms"], peak=f["peak"], onset=f["onset"],
                            low_energy=f["low"], mid_energy=f["mid"], high_energy=f["high"],
                            spectral_centroid=f["centroid"], event=event,
                            event_confidence=float(confidence), gunshot_score=gunshot,
                            impact_score=impact, death_score=death,
                            completion_score=completion, status="listening",
                        )
        except Exception as exc:
            self.log.warning("Audio listener disabled: %s", exc)
            with self._lock:
                self._state = AudioState(False, status=f"audio unavailable: {exc}")
        finally:
            self._recorder = None
