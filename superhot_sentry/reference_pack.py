from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np


@dataclass(slots=True)
class ReferencePrediction:
    tactical_kind: str = "unknown"  # firearm | melee | throwable | unknown
    variant: str = "unknown"
    confidence: float = 0.0
    margin: float = 0.0
    similarity: float = 0.0
    source: str = "none"


class VisualReferencePack:
    """Lightweight classifier built from the user's labelled SUPERHOT screenshots.

    It is deliberately a weak visual prior, not an authoritative detector. Runtime geometry still
    decides whether a candidate is a held object or floor object. The pack then helps separate
    black throwables from firearms and refines pistol/shotgun/rifle or bat/katana/pipe identity.
    """

    _FIREARM_VARIANTS = {"pistol", "shotgun", "rifle"}
    _MELEE_VARIANTS = {"baseball_bat", "katana", "pipe"}

    def __init__(self, manifest_path: str | Path) -> None:
        self.manifest_path = Path(manifest_path)
        self.ready = False
        self.sample_count = 0
        self.pack_name = "none"
        self._samples: dict[str, list[tuple[str, str, np.ndarray]]] = {"held": [], "floor": []}
        self._broad_centroids: dict[tuple[str, str], np.ndarray] = {}
        self._variant_centroids: dict[tuple[str, str], np.ndarray] = {}
        self._crosshair: list[tuple[str, np.ndarray]] = []
        self._scene_samples: list[tuple[str, np.ndarray]] = []
        self._scene_centroids: dict[str, np.ndarray] = {}
        self._negative_samples: list[np.ndarray] = []
        self._negative_object_centroid: np.ndarray | None = None
        self._fist_samples: list[np.ndarray] = []
        # v4.9 labelled third-person enemy weapon/pose references.
        self._enemy_weapon_samples: list[tuple[str, str, np.ndarray]] = []
        self._load()

    @staticmethod
    def resolve_path(raw_path: str | Path, project_root: str | Path) -> Path:
        path = Path(raw_path)
        if not path.is_absolute():
            path = Path(project_root) / path
        return path

    @staticmethod
    def _normalise_canvas(image: np.ndarray, size: int = 64) -> np.ndarray:
        h, w = image.shape[:2]
        if h <= 0 or w <= 0:
            return np.full((size, size, 3), 242, dtype=np.uint8)
        scale = min((size - 4) / max(1, w), (size - 4) / max(1, h))
        nw = max(1, int(round(w * scale)))
        nh = max(1, int(round(h * scale)))
        resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA)
        canvas = np.full((size, size, 3), 242, dtype=np.uint8)
        x = (size - nw) // 2
        y = (size - nh) // 2
        canvas[y:y + nh, x:x + nw] = resized
        return canvas

    @staticmethod
    def dark_mask(image: np.ndarray) -> np.ndarray:
        if image is None or image.size == 0:
            return np.zeros((1, 1), dtype=np.uint8)
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        hue, saturation, value = cv2.split(hsv)
        red = (((hue <= 14) | (hue >= 165)) & (saturation >= 75) & (value >= 35))
        dark = ((value <= 125) & (~red)).astype(np.uint8) * 255
        dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((2, 2), np.uint8), iterations=1)
        # Ignore isolated compression dust while retaining thin katana/dart silhouettes.
        count, labels, stats, _ = cv2.connectedComponentsWithStats((dark > 0).astype(np.uint8), 8)
        clean = np.zeros_like(dark)
        min_area = max(4, int(dark.size * 0.00035))
        for idx in range(1, count):
            if int(stats[idx, cv2.CC_STAT_AREA]) >= min_area:
                clean[labels == idx] = 255
        return clean

    @classmethod
    def object_feature(cls, image: np.ndarray) -> np.ndarray | None:
        if image is None or image.size == 0:
            return None
        canvas = cls._normalise_canvas(image, 64)
        hsv = cv2.cvtColor(canvas, cv2.COLOR_BGR2HSV)
        _hue, saturation, value = cv2.split(hsv)
        dark = cls.dark_mask(canvas)
        gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 40, 120)

        dark_small = cv2.resize(dark, (16, 16), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        inv_gray = cv2.resize(255 - gray, (16, 16), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        edge_small = cv2.resize(edges, (16, 16), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        binary = dark.astype(np.float32) / 255.0
        hproj = cv2.resize(binary.mean(axis=1)[:, None], (1, 16), interpolation=cv2.INTER_AREA).reshape(-1)
        vproj = cv2.resize(binary.mean(axis=0)[None, :], (16, 1), interpolation=cv2.INTER_AREA).reshape(-1)

        scalars = np.zeros(12, dtype=np.float32)
        ys, xs = np.nonzero(dark)
        if len(xs) >= 8:
            x1, x2 = int(xs.min()), int(xs.max()) + 1
            y1, y2 = int(ys.min()), int(ys.max()) + 1
            crop = dark[y1:y2, x1:x2]
            contours, _ = cv2.findContours((crop > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                contour = max(contours, key=cv2.contourArea)
                area = float(cv2.contourArea(contour))
                _x, _y, bw, bh = cv2.boundingRect(contour)
                hull_area = max(1.0, float(cv2.contourArea(cv2.convexHull(contour))))
                perimeter = max(1.0, float(cv2.arcLength(contour, True)))
                hu = cv2.HuMoments(cv2.moments(contour)).reshape(-1)
                hu = np.sign(hu) * np.log10(np.abs(hu) + 1e-12)
                hu = np.clip(hu, -12.0, 12.0) / 12.0
                scalars = np.asarray([
                    math.log((bw + 1.0) / (bh + 1.0)) / 4.0,
                    area / max(1.0, float(bw * bh)),
                    area / hull_area,
                    4.0 * math.pi * area / (perimeter * perimeter),
                    min(1.0, len(contours) / 20.0),
                    float(np.mean(dark > 0)),
                    *hu[:6],
                ], dtype=np.float32)

        color = np.asarray([
            float(np.mean(value < 80)),
            float(np.mean(value < 125)),
            float(np.mean(saturation > 80)),
        ], dtype=np.float32)
        feature = np.concatenate([
            dark_small.reshape(-1) * 1.50,
            inv_gray.reshape(-1) * 0.50,
            edge_small.reshape(-1) * 0.70,
            hproj * 2.0,
            vproj * 2.0,
            scalars * 2.0,
            color,
        ]).astype(np.float32)
        norm = float(np.linalg.norm(feature))
        if norm <= 1e-8 or not np.all(np.isfinite(feature)):
            return None
        return feature / norm

    @staticmethod
    def _crosshair_feature(image: np.ndarray) -> np.ndarray | None:
        if image is None or image.size == 0:
            return None
        canvas = VisualReferencePack._normalise_canvas(image, 64)
        gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
        top_hat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11)))
        threshold = max(18.0, float(np.percentile(top_hat, 88.0)))
        mask = (top_hat >= threshold).astype(np.float32)
        edge = cv2.Canny(gray, 35, 105).astype(np.float32) / 255.0
        feature = np.concatenate([
            cv2.resize(mask, (24, 24), interpolation=cv2.INTER_AREA).reshape(-1),
            cv2.resize(edge, (24, 24), interpolation=cv2.INTER_AREA).reshape(-1) * 0.55,
        ]).astype(np.float32)
        norm = float(np.linalg.norm(feature))
        return None if norm <= 1e-8 else feature / norm

    @staticmethod
    def _red_content_crop(image: np.ndarray, pad_fraction: float = 0.10) -> np.ndarray:
        if image is None or image.size == 0:
            return image
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        hue, saturation, value = cv2.split(hsv)
        red = (((hue <= 18) | (hue >= 160)) & (saturation >= 45) & (value >= 30)).astype(np.uint8)
        ys, xs = np.nonzero(red)
        if len(xs) < 8:
            return image
        h, w = image.shape[:2]
        x1, x2 = int(xs.min()), int(xs.max()) + 1
        y1, y2 = int(ys.min()), int(ys.max()) + 1
        pad = max(4, int(round(max(x2 - x1, y2 - y1) * pad_fraction)))
        return image[max(0, y1-pad):min(h, y2+pad), max(0, x1-pad):min(w, x2+pad)]

    @classmethod
    def scene_entity_feature(cls, image: np.ndarray) -> np.ndarray | None:
        if image is None or image.size == 0:
            return None
        crop = cls._red_content_crop(image)
        canvas = cls._normalise_canvas(crop, 64)
        hsv = cv2.cvtColor(canvas, cv2.COLOR_BGR2HSV)
        hue, saturation, value = cv2.split(hsv)
        red = ((((hue <= 18) | (hue >= 160)) & (saturation >= 45) & (value >= 30)).astype(np.uint8) * 255)
        red = cv2.morphologyEx(red, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8), iterations=1)
        gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 45, 130)
        red_small = cv2.resize(red, (20, 20), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        edge_small = cv2.resize(edges, (16, 16), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        sat_small = cv2.resize(saturation, (12, 12), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        binary = red.astype(np.float32) / 255.0
        hproj = cv2.resize(binary.mean(axis=1)[:, None], (1, 20), interpolation=cv2.INTER_AREA).reshape(-1)
        vproj = cv2.resize(binary.mean(axis=0)[None, :], (20, 1), interpolation=cv2.INTER_AREA).reshape(-1)
        scalars = np.zeros(16, dtype=np.float32)
        contours, _ = cv2.findContours((red > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            total_area = float(sum(cv2.contourArea(c) for c in contours))
            contour = max(contours, key=cv2.contourArea)
            area = float(cv2.contourArea(contour))
            x, y, bw, bh = cv2.boundingRect(contour)
            fill = area / max(1.0, bw * bh)
            perimeter = max(1.0, float(cv2.arcLength(contour, True)))
            hull = max(1.0, float(cv2.contourArea(cv2.convexHull(contour))))
            eroded = cv2.erode(red, np.ones((3, 3), np.uint8), iterations=1)
            count, _labels, stats, _ = cv2.connectedComponentsWithStats((eroded > 0).astype(np.uint8), 8)
            meaningful = sum(1 for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] >= max(3, total_area * 0.01))
            row_widths = np.count_nonzero(red[y:y+bh, x:x+bw], axis=1).astype(np.float32) / max(1.0, bw)
            upper = float(np.mean(row_widths[:max(1, int(bh*.22))])) if len(row_widths) else 0.0
            torso = float(np.mean(row_widths[max(0,int(bh*.25)):max(1,int(bh*.58))])) if len(row_widths) else 0.0
            lower = float(np.mean(row_widths[max(0,int(bh*.65)):])) if len(row_widths) else 0.0
            hu = cv2.HuMoments(cv2.moments(contour)).reshape(-1)
            hu = np.sign(hu) * np.log10(np.abs(hu) + 1e-12)
            hu = np.clip(hu, -12.0, 12.0) / 12.0
            scalars = np.asarray([
                math.log((bh + 1.0)/(bw + 1.0))/4.0, fill, area/hull,
                4.0*math.pi*area/(perimeter*perimeter), min(1.0, meaningful/8.0),
                upper, torso, lower, upper/max(.05,torso), lower/max(.05,torso),
                min(1.0,total_area/(64.0*64.0)), *hu[:5],
            ], dtype=np.float32)
        feature = np.concatenate([
            red_small.reshape(-1)*1.6, edge_small.reshape(-1)*0.45, sat_small.reshape(-1)*0.35,
            hproj*2.0, vproj*2.0, scalars*2.2,
        ]).astype(np.float32)
        norm = float(np.linalg.norm(feature))
        return None if norm <= 1e-8 or not np.all(np.isfinite(feature)) else feature/norm


    @staticmethod
    def _enemy_weapon_label(entry: dict[str, object]) -> tuple[str, str]:
        text = (str(entry.get("id", "")) + " " + str(entry.get("label_uk", ""))).lower()
        if str(entry.get("domain", "")) == "enemy_attack" or "postril" in text or "постр" in text:
            return "unknown_firearm", "firing"
        if "tyahnetsya" in text or "тягн" in text:
            return "unarmed", "running_to_weapon"
        if "bez_zbroyi" in text or "без збро" in text:
            return "unarmed", "unarmed"
        if "avtomat" in text or "автомат" in text:
            return "rifle", "armed"
        if "drobov" in text or "дробов" in text:
            return "shotgun", "armed"
        if "pistolet" in text or "пістолет" in text:
            return "pistol", "armed"
        if "bytoyu" in text or "битою" in text:
            return "baseball_bat", "armed"
        return "unknown", "unknown"

    def classify_enemy_weapon(self, image: np.ndarray) -> tuple[str, str, float, float]:
        """Return (weapon_variant, state_hint, confidence, margin) for a red enemy crop.

        This is a weak labelled prior. Temporal confirmation, bullet association and disarm status
        remain authoritative in EnemyWeaponStateTracker.
        """
        if not self._enemy_weapon_samples or image is None or image.size == 0:
            return "unknown", "unknown", 0.0, 0.0
        crop = self._red_content_crop(image, 0.34)
        feature = self.object_feature(crop)
        if feature is None:
            return "unknown", "unknown", 0.0, 0.0
        rows = [(variant, state, float(feature @ ref)) for variant, state, ref in self._enemy_weapon_samples]
        rows.sort(key=lambda row: row[2], reverse=True)
        variant, state, top = rows[0]
        second = rows[1][2] if len(rows) > 1 else 0.0
        confidence, margin = self._confidence(top, second, floor=0.46)
        return variant, state, confidence, margin

    @staticmethod
    def _canonical_variant(entry: dict[str, object]) -> str:
        raw = str(entry.get("class", "unknown"))
        if raw.endswith("_firing"):
            raw = raw[:-7]
        if raw in VisualReferencePack._FIREARM_VARIANTS | VisualReferencePack._MELEE_VARIANTS:
            return raw
        if str(entry.get("domain")) in {"held_weapon", "floor_item"}:
            return "throwable"
        return raw

    @staticmethod
    def _centroid(vectors: Iterable[np.ndarray]) -> np.ndarray | None:
        rows = list(vectors)
        if not rows:
            return None
        centroid = np.mean(np.stack(rows), axis=0).astype(np.float32)
        norm = float(np.linalg.norm(centroid))
        return None if norm <= 1e-8 else centroid / norm

    def _load(self) -> None:
        if not self.manifest_path.exists():
            return
        try:
            raw = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            entries = raw.get("entries", [])
            project_root = self.manifest_path.parents[2]
            for entry in entries:
                domain = str(entry.get("domain", ""))
                path = project_root / str(entry.get("file", ""))
                image = cv2.imread(str(path))
                if image is None:
                    continue
                if domain in {"held_weapon", "floor_item"}:
                    feature = self.object_feature(image)
                    if feature is None:
                        continue
                    context = "held" if domain == "held_weapon" else "floor"
                    broad = str(entry.get("tactical_kind", "unknown"))
                    if broad not in {"firearm", "melee", "throwable"}:
                        continue
                    variant = self._canonical_variant(entry)
                    self._samples[context].append((broad, variant, feature))
                elif domain == "crosshair":
                    feature = self._crosshair_feature(image)
                    state = str((entry.get("expected") or {}).get("crosshair_state", "unknown"))
                    if feature is not None and state in {"ready", "reloading"}:
                        self._crosshair.append((state, feature))
                elif domain == "held_fist":
                    # Use only the lower hand band; the full screenshots also contain enemies and cars.
                    h, w = image.shape[:2]
                    hand_crop = image[int(h * 0.52):h, int(w * 0.05):int(w * 0.95)]
                    feature = self.object_feature(hand_crop)
                    if feature is not None:
                        self._fist_samples.append(feature)
                elif domain == "environment":
                    feature = self.object_feature(image)
                    if feature is not None:
                        self._negative_samples.append(feature)
                elif domain in {"enemy", "enemy_attack", "debris", "spawn_glow"}:
                    if domain in {"enemy", "enemy_attack"}:
                        variant, state = self._enemy_weapon_label(entry)
                        if variant != "unknown" or state != "unknown":
                            enemy_feature = self.object_feature(self._red_content_crop(image, 0.34))
                            if enemy_feature is not None:
                                self._enemy_weapon_samples.append((variant, state, enemy_feature))
                    if domain != "enemy_attack":
                        feature = self.scene_entity_feature(image)
                        label = {"enemy": "live", "debris": "debris", "spawn_glow": "spawn_glow"}[domain]
                        if feature is not None:
                            self._scene_samples.append((label, feature))

            for context, samples in self._samples.items():
                for broad in ("firearm", "melee", "throwable"):
                    centroid = self._centroid(feature for sample_broad, _variant, feature in samples if sample_broad == broad)
                    if centroid is not None:
                        self._broad_centroids[(context, broad)] = centroid
                variants = sorted({variant for _broad, variant, _feature in samples if variant != "throwable"})
                for variant in variants:
                    centroid = self._centroid(feature for _broad, sample_variant, feature in samples if sample_variant == variant)
                    if centroid is not None:
                        self._variant_centroids[(context, variant)] = centroid
            if self._negative_samples:
                self._negative_object_centroid = self._centroid(self._negative_samples)
            for label in {label for label, _feature in self._scene_samples}:
                centroid = self._centroid(feature for sample_label, feature in self._scene_samples if sample_label == label)
                if centroid is not None:
                    self._scene_centroids[label] = centroid
            self.sample_count = (sum(len(value) for value in self._samples.values()) + len(self._crosshair)
                                 + len(self._scene_samples) + len(self._negative_samples) + len(self._fist_samples)
                                 + len(self._enemy_weapon_samples))
            self.pack_name = str(raw.get("pack_name", self.manifest_path.stem))
            self.ready = bool(self._broad_centroids or self._scene_centroids)
        except Exception:
            self.ready = False

    @staticmethod
    def _confidence(top: float, second: float, *, floor: float = 0.50) -> tuple[float, float]:
        margin = max(0.0, top - second)
        score_part = np.clip((top - floor) / max(0.08, 0.90 - floor), 0.0, 1.0)
        margin_part = np.clip(margin / 0.18, 0.0, 1.0)
        confidence = float(np.clip(0.62 * score_part + 0.38 * margin_part, 0.0, 1.0))
        return confidence, margin

    def classify_object(self, image: np.ndarray, context: str) -> ReferencePrediction:
        if not self.ready or context not in {"held", "floor"}:
            return ReferencePrediction()
        feature = self.object_feature(image)
        if feature is None:
            return ReferencePrediction()
        broad_scores = {
            broad: float(feature @ centroid)
            for (sample_context, broad), centroid in self._broad_centroids.items()
            if sample_context == context
        }
        if not broad_scores:
            return ReferencePrediction()
        negative_similarity = 0.0
        if context == "floor" and self._negative_object_centroid is not None:
            negative_similarity = float(feature @ self._negative_object_centroid)
        broad_ranked = sorted(broad_scores.items(), key=lambda row: row[1], reverse=True)
        tactical_kind, top = broad_ranked[0]
        if context == "floor" and negative_similarity >= max(0.56, top - 0.015):
            return ReferencePrediction(
                tactical_kind="unknown",
                variant="environment",
                confidence=0.0,
                margin=max(0.0, negative_similarity - top),
                similarity=float(top),
                source=f"{self.pack_name}:environment"
            )
        second = broad_ranked[1][1] if len(broad_ranked) > 1 else 0.0
        confidence, margin = self._confidence(top, second, floor=0.48 if context == "floor" else 0.52)

        if tactical_kind == "throwable":
            variant = "throwable"
        else:
            allowed = self._FIREARM_VARIANTS if tactical_kind == "firearm" else self._MELEE_VARIANTS
            variant_scores = {
                variant: float(feature @ centroid)
                for (sample_context, variant), centroid in self._variant_centroids.items()
                if sample_context == context and variant in allowed
            }
            if variant_scores:
                variant_ranked = sorted(variant_scores.items(), key=lambda row: row[1], reverse=True)
                variant, variant_top = variant_ranked[0]
                variant_second = variant_ranked[1][1] if len(variant_ranked) > 1 else 0.0
                variant_conf, _ = self._confidence(variant_top, variant_second, floor=0.44)
                confidence = min(confidence, max(0.45, variant_conf))
            else:
                variant = "unknown"
        return ReferencePrediction(
            tactical_kind=tactical_kind,
            variant=variant,
            confidence=confidence,
            margin=margin,
            similarity=float(top),
            source=self.pack_name,
        )


    def classify_fist_pose(self, image: np.ndarray) -> tuple[float, float, float]:
        """Return (confidence, fist_similarity, strongest_weapon_similarity).

        Fists are evaluated as a full lower-screen pose instead of as one contour. This prevents
        the two polygonal forearms from being independently labelled shotgun/rifle.
        """
        if not self._fist_samples:
            return 0.0, 0.0, 0.0
        feature = self.object_feature(image)
        if feature is None:
            return 0.0, 0.0, 0.0
        fist_similarity = max(float(feature @ ref) for ref in self._fist_samples)
        weapon_similarity = max(
            (float(feature @ ref) for _broad, _variant, ref in self._samples.get("held", [])),
            default=0.0,
        )
        margin = fist_similarity - weapon_similarity
        score_part = float(np.clip((fist_similarity - 0.54) / 0.30, 0.0, 1.0))
        margin_part = float(np.clip((margin + 0.025) / 0.15, 0.0, 1.0))
        confidence = float(np.clip(0.68 * score_part + 0.32 * margin_part, 0.0, 1.0))
        return confidence, fist_similarity, weapon_similarity

    def classify_scene_entity(self, image: np.ndarray) -> tuple[str, float, float]:
        if not self._scene_centroids:
            return "unknown", 0.0, 0.0
        feature = self.scene_entity_feature(image)
        if feature is None:
            return "unknown", 0.0, 0.0
        scores = {label: float(feature @ centroid) for label, centroid in self._scene_centroids.items()}
        ranked = sorted(scores.items(), key=lambda row: row[1], reverse=True)
        label, top = ranked[0]
        second = ranked[1][1] if len(ranked) > 1 else 0.0
        confidence, margin = self._confidence(top, second, floor=0.48)
        return label, confidence, margin

    def classify_crosshair(self, image: np.ndarray) -> tuple[str, float]:
        if not self.ready or not self._crosshair:
            return "unknown", 0.0
        feature = self._crosshair_feature(image)
        if feature is None:
            return "unknown", 0.0
        scores: dict[str, float] = {}
        for state in {state for state, _feature in self._crosshair}:
            values = [float(feature @ ref) for sample_state, ref in self._crosshair if sample_state == state]
            scores[state] = max(values) if values else 0.0
        ranked = sorted(scores.items(), key=lambda row: row[1], reverse=True)
        state, top = ranked[0]
        second = ranked[1][1] if len(ranked) > 1 else 0.0
        confidence, _margin = self._confidence(top, second, floor=0.54)
        return state, confidence
