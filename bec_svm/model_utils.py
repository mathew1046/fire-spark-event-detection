"""Helpers for loading BEC-SVM models and matching feature extractors."""

from __future__ import annotations

import json
from pathlib import Path

from feature_config import feature_count, feature_flags_from_count
from extractor import FeatExtractor

RGB_FEATURE_TAIL = 6
EVENT_ONLY_FEATURE_COUNTS = {
    feature_count(extended=False, temporal=False),
    feature_count(extended=True, temporal=False),
    feature_count(extended=True, temporal=True),
}


def model_feature_count(model) -> int:
    if hasattr(model, "n_features_in_"):
        return int(model.n_features_in_)
    if hasattr(model, "steps"):
        for _, step in model.steps:
            if hasattr(step, "n_features_in_"):
                return int(step.n_features_in_)
    if hasattr(model, "calibrated_classifiers_"):
        return model_feature_count(model.calibrated_classifiers_[0].estimator)
    if hasattr(model, "estimator"):
        return model_feature_count(model.estimator)
    return 7


def model_uses_rgb_features(model, model_path: str | Path | None = None) -> bool:
    """Return True only when the saved model was trained with RGB HSV features."""
    if model_path is not None:
        manifest_path = Path(model_path).with_suffix(".manifest.json")
        if manifest_path.exists():
            data = json.loads(manifest_path.read_text())
            if "uses_rgb_features" in data:
                return bool(data["uses_rgb_features"])

    count = model_feature_count(model)
    if count in EVENT_ONLY_FEATURE_COUNTS:
        return False
    rgb_counts = {n + RGB_FEATURE_TAIL for n in EVENT_ONLY_FEATURE_COUNTS}
    if count in rgb_counts:
        return True
    return False


def make_feat_extractor(model, resolution, include_rgb_features: bool = False) -> FeatExtractor:
    count = model_feature_count(model)
    if include_rgb_features and count > 7:
        extended, temporal = feature_flags_from_count(count - 6)
    else:
        extended, temporal = feature_flags_from_count(count)
    return FeatExtractor(
        resolution,
        include_rgb_features=include_rgb_features,
        extended_features=extended,
        temporal_context=temporal,
    )


def model_classes(model):
    if hasattr(model, "classes_"):
        return model.classes_
    if hasattr(model, "calibrated_classifiers_"):
        est = model.calibrated_classifiers_[0].estimator
        if hasattr(est, "classes_"):
            return est.classes_
        if hasattr(est, "steps"):
            return est.steps[-1][1].classes_
    if hasattr(model, "steps"):
        return model.steps[-1][1].classes_
    raise RuntimeError("Could not resolve model classes")


def build_temporal_sample(events, window_ms_list=(33.4, 66.8, 100.0)):
    if events is None or len(events) == 0:
        return {"events": events}
    end_us = float(events[-1, 0])
    primary_ms = window_ms_list[0]
    start_us = end_us - primary_ms * 1000.0
    primary = events[events[:, 0] >= start_us]
    sample = {"events": primary}
    if len(window_ms_list) <= 1:
        return sample
    temporal = {}
    for idx, window_ms in enumerate(window_ms_list[1:], start=2):
        start = end_us - window_ms * 1000.0
        temporal[f"{idx}x"] = events[events[:, 0] >= start]
    sample["temporal_windows"] = temporal
    return sample
