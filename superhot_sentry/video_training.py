from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

from .config import AppConfig
from .perception_ml import FEATURE_NAMES, RedLiveClassifier, TrainingSummary
from .vision import VisionEngine


@dataclass(slots=True)
class VideoTrainingReport:
    files_found: int = 0
    files_processed: int = 0
    frames_read: int = 0
    frames_sampled: int = 0
    positive_samples: int = 0
    negative_samples: int = 0
    skipped_samples: int = 0
    training_accuracy: float = 0.0
    loss: float = 0.0
    message: str = ""


class VideoFolderTrainer:
    """Train the LIVE-vs-DEBRIS visual classifier from gameplay videos.

    Plain video does not contain keyboard/mouse labels, so this trainer intentionally learns
    perception. Exact action imitation still uses the live F6 teacher recorder.
    """

    VIDEO_EXTENSIONS = {".mp4", ".mkv", ".avi", ".mov", ".webm", ".m4v"}

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.folder = Path(config.learning.video_folder)
        self.classifier = RedLiveClassifier(config.learning.video_model_path)

    def ensure_folder(self) -> Path:
        self.folder.mkdir(parents=True, exist_ok=True)
        readme = self.folder / "README_UA.txt"
        if not readme.exists():
            readme.write_text(
                "SUPERHOT Sentry AI — навчання з відео\n\n"
                "Скопіюй сюди відео SUPERHOT: MP4, MKV, AVI, MOV або WEBM.\n"
                "Кнопка 'Навчити з папки' вибере кадри з живими ворогами та уламками, "
                "після чого оновить візуальний класифікатор.\n\n"
                "Важливо: звичайне відео не містить натиснутих клавіш. Тому воно навчає зір, "
                "а точні дії миші/клавіатури записуються режимом учителя F6.\n",
                encoding="utf-8",
            )
        return self.folder

    def files(self) -> list[Path]:
        self.ensure_folder()
        return sorted(p for p in self.folder.iterdir() if p.is_file() and p.suffix.lower() in self.VIDEO_EXTENSIONS)

    @staticmethod
    def _append_samples(world, positives: list[tuple[float, ...]], negatives: list[tuple[float, ...]]) -> tuple[int, int]:
        prompt = world.hotswitch_prompt_score
        p_count = n_count = 0
        # Strong prompt is the best positive pseudo-label. For downscaled/cropped recordings the
        # pixel-font prompt can become unreadable, so a hard-geometry LIVE track that survives at
        # least three sampled frames is also accepted. Training-mode enemies have already passed
        # the anatomical and fragmentation corpse guards.
        for blob in world.enemies:
            stable_shape = (
                blob.track_age >= 3
                and blob.fragmentation <= 0.42
                and blob.h / max(1.0, world.frame_height) >= 0.22
                and blob.confidence >= 0.58
            )
            if blob.feature_vector and (prompt >= 0.48 or stable_shape):
                positives.append(blob.feature_vector)
                p_count += 1
        # Prompt-free rejected shapes are reliable negatives. Large explosion frames contribute
        # multiple negatives and are exactly the failure mode the user wants eliminated.
        if prompt < 0.22:
            for blob in world.ignored_red:
                if blob.feature_vector:
                    negatives.append(blob.feature_vector)
                    n_count += 1
            if len(world.ignored_red) >= 2 and world.motion_fraction > 0.01:
                for blob in world.ignored_red:
                    if blob.feature_vector:
                        negatives.append(blob.feature_vector)
                        n_count += 1
        return p_count, n_count

    def train(self, progress=None) -> VideoTrainingReport:
        report = VideoTrainingReport()
        files = self.files()
        report.files_found = len(files)
        if not files:
            report.message = f"У папці {self.folder} немає відео"
            return report

        positives: list[tuple[float, ...]] = []
        negatives: list[tuple[float, ...]] = []
        max_frames = max(100, int(self.config.learning.video_max_frames_per_file))
        sample_fps = max(1.0, float(self.config.learning.video_sample_fps))

        # Use a fresh temporal tracker for each video, but the same configuration/model feature set.
        for file_index, path in enumerate(files, 1):
            cap = cv2.VideoCapture(str(path))
            if not cap.isOpened():
                continue
            source_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
            stride = max(1, int(round(source_fps / sample_fps)))
            vision = VisionEngine(self.config)
            frame_index = 0
            sampled = 0
            while frame_index < max_frames:
                ok, frame = cap.read()
                if not ok:
                    break
                report.frames_read += 1
                if frame_index % stride == 0:
                    timestamp = sampled / sample_fps
                    world = vision.analyze(frame, timestamp=timestamp, training_mode=True)
                    p, n = self._append_samples(world, positives, negatives)
                    report.positive_samples += p
                    report.negative_samples += n
                    report.frames_sampled += 1
                    sampled += 1
                    if progress and sampled % 30 == 0:
                        progress(
                            f"{path.name}: {sampled} кадрів • LIVE {len(positives)} • DEBRIS {len(negatives)}"
                        )
                frame_index += 1
            cap.release()
            report.files_processed += 1
            if progress:
                progress(f"Оброблено {file_index}/{len(files)}: {path.name}")

        # Keep training bounded and balanced so hours of debris do not erase rare LIVE examples.
        rng = np.random.default_rng(20260803)
        if len(positives) > 18000:
            positives = [positives[i] for i in rng.choice(len(positives), 18000, replace=False)]
        max_neg = max(600, min(24000, len(positives) * 3))
        if len(negatives) > max_neg:
            negatives = [negatives[i] for i in rng.choice(len(negatives), max_neg, replace=False)]
        if len(positives) < 4 or len(negatives) < 4:
            report.message = (
                f"Недостатньо надійних прикладів: LIVE {len(positives)}, DEBRIS {len(negatives)}. "
                "Додай відео, де видно і живих ворогів з Hotswitch-написом, і розбиті тіла."
            )
            return report

        x = np.asarray(positives + negatives, dtype=np.float32)
        y = np.asarray([1.0] * len(positives) + [0.0] * len(negatives), dtype=np.float32)
        summary: TrainingSummary = self.classifier.fit(
            x, y, epochs=900, learning_rate=0.05,
            meta={
                "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "files": [p.name for p in files],
                "source": "video_folder_pseudo_labels",
            },
        )
        report.positive_samples = summary.positives
        report.negative_samples = summary.negatives
        report.training_accuracy = summary.accuracy
        report.loss = summary.final_loss
        report.message = (
            f"Модель оновлено: {summary.positives} LIVE, {summary.negatives} DEBRIS, "
            f"training accuracy {summary.accuracy:.1%}"
        )
        report_path = self.folder / "last_training_report.json"
        report_path.write_text(json.dumps(asdict(report), ensure_ascii=False, indent=2), encoding="utf-8")
        return report
