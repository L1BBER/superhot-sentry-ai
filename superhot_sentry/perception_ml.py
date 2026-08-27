from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


FEATURE_NAMES = (
    "height_fraction",
    "area_fraction",
    "aspect_ratio",
    "fill_ratio",
    "active_rows",
    "upper_density",
    "pca_vertical_ratio",
    "upper_support",
    "head_torso_ratio",
    "fragmentation",
    "track_age_norm",
    "motion_score",
    "prompt_score",
    "center_distance",
    "lower_mass_ratio",
)



# These values describe observation context, not body anatomy. Keeping them out of the
# classifier prevents a stationary living enemy from becoming "dead" merely because its track
# age increased, and prevents the Hotswitch prompt from becoming a shortcut for classification.
# Temporal age, motion and prompt are still used by VisionEngine as independent safety gates.
CONTEXT_FEATURE_INDICES = (10, 11, 12)

@dataclass(slots=True)
class TrainingSummary:
    positives: int
    negatives: int
    epochs: int
    final_loss: float
    accuracy: float


class RedLiveClassifier:
    """Small standardised logistic model trained without a heavyweight ML framework."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.mean = np.zeros(len(FEATURE_NAMES), dtype=np.float32)
        self.scale = np.ones(len(FEATURE_NAMES), dtype=np.float32)
        self.weights = np.zeros(len(FEATURE_NAMES), dtype=np.float32)
        self.bias = 0.0
        self.ready = False
        self.meta: dict[str, object] = {}
        if not self.load():
            # A learned runtime model always has priority. Clean installs use a read-only baseline
            # model shipped outside runtime, so corpse filtering is safe before the first video/F6
            # training session without overwriting any user learning.
            baseline = Path(__file__).resolve().parent.parent / "models" / "default_red_live_classifier.npz"
            requested_path = self.path
            if baseline.exists() and baseline != requested_path:
                self.path = baseline
                self.load()
                self.path = requested_path
                if self.ready:
                    self.meta = dict(self.meta)
                    self.meta["loaded_from_baseline"] = True

    @staticmethod
    def _sigmoid(x: np.ndarray | float) -> np.ndarray | float:
        return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))

    def load(self) -> bool:
        if not self.path.exists():
            return False
        try:
            data = np.load(self.path, allow_pickle=False)
            mean = np.asarray(data["mean"], dtype=np.float32)
            scale = np.asarray(data["scale"], dtype=np.float32)
            weights = np.asarray(data["weights"], dtype=np.float32)
            bias = float(np.asarray(data["bias"]).reshape(-1)[0])
            if mean.size != len(FEATURE_NAMES) or weights.size != len(FEATURE_NAMES):
                return False
            self.mean, self.scale, self.weights, self.bias = mean, np.maximum(scale, 1e-5), weights, bias
            self.ready = True
            meta_path = self.path.with_suffix(".json")
            if meta_path.exists():
                self.meta = json.loads(meta_path.read_text(encoding="utf-8"))
            return True
        except Exception:
            self.ready = False
            return False

    def save(self, meta: dict[str, object] | None = None) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            self.path,
            mean=self.mean,
            scale=self.scale,
            weights=self.weights,
            bias=np.asarray([self.bias], dtype=np.float32),
        )
        if meta is not None:
            self.meta = dict(meta)
        self.path.with_suffix(".json").write_text(
            json.dumps(self.meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def predict_proba(self, features: tuple[float, ...] | list[float] | np.ndarray) -> float:
        if not self.ready:
            return 0.5
        x = np.asarray(features, dtype=np.float32)
        if x.size != len(FEATURE_NAMES) or not np.all(np.isfinite(x)):
            return 0.5
        z = (x - self.mean) / self.scale
        z = np.clip(z, -6.0, 6.0)
        # Context is evaluated outside the shape classifier. Neutralise it here so repeated static
        # frames and language/UI changes cannot flip a coherent body into debris.
        z[list(CONTEXT_FEATURE_INDICES)] = 0.0
        return float(self._sigmoid(float(z @ self.weights + self.bias)))

    def fit(
        self,
        x: np.ndarray,
        y: np.ndarray,
        *,
        epochs: int = 800,
        learning_rate: float = 0.055,
        l2: float = 0.003,
        seed: int = 1337,
        meta: dict[str, object] | None = None,
    ) -> TrainingSummary:
        x = np.asarray(x, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32).reshape(-1)
        if x.ndim != 2 or x.shape[1] != len(FEATURE_NAMES) or len(x) != len(y):
            raise ValueError("Invalid visual training matrix")
        positives = int(np.count_nonzero(y >= 0.5))
        negatives = int(len(y) - positives)
        if positives < 4 or negatives < 4:
            raise ValueError("Need at least four LIVE and four DEBRIS samples")

        rng = np.random.default_rng(seed)
        order = rng.permutation(len(x))
        x, y = x[order], y[order]
        # Train body shape independently from prompt/motion/track context. Those three signals are
        # valuable safety gates but are bad classification features because they change over time.
        x = x.copy()
        x[:, list(CONTEXT_FEATURE_INDICES)] = 0.0
        self.mean = x.mean(axis=0)
        self.scale = np.maximum(x.std(axis=0), 1e-3)
        z = (x - self.mean) / self.scale
        self.weights = np.zeros(z.shape[1], dtype=np.float32)
        prior = np.clip(y.mean(), 1e-3, 1 - 1e-3)
        self.bias = float(np.log(prior / (1.0 - prior)))

        positive_weight = len(y) / max(1.0, 2.0 * positives)
        negative_weight = len(y) / max(1.0, 2.0 * negatives)
        sample_weight = np.where(y > 0.5, positive_weight, negative_weight).astype(np.float32)
        final_loss = 0.0
        for epoch in range(max(50, int(epochs))):
            logits = z @ self.weights + self.bias
            pred = self._sigmoid(logits).astype(np.float32)
            error = (pred - y) * sample_weight
            grad_w = (z.T @ error) / len(z) + l2 * self.weights
            grad_b = float(error.mean())
            rate = learning_rate / (1.0 + epoch * 0.0015)
            self.weights -= rate * grad_w
            self.bias -= rate * grad_b
            if epoch == epochs - 1:
                eps = 1e-6
                final_loss = float(
                    -np.mean(sample_weight * (y * np.log(pred + eps) + (1 - y) * np.log(1 - pred + eps)))
                    + 0.5 * l2 * float(self.weights @ self.weights)
                )
        accuracy = float(np.mean((self._sigmoid(z @ self.weights + self.bias) >= 0.5) == (y >= 0.5)))
        self.ready = True
        full_meta = dict(meta or {})
        full_meta.update({
            "feature_names": list(FEATURE_NAMES),
            "positives": positives,
            "negatives": negatives,
            "epochs": int(epochs),
            "loss": final_loss,
            "training_accuracy": accuracy,
        })
        self.save(full_meta)
        return TrainingSummary(positives, negatives, int(epochs), final_loss, accuracy)
