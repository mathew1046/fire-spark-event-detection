"""Shared BEC-SVM feature name definitions."""

from __future__ import annotations

CORE_FEATURE_NAMES = [
    "event_output_rate",
    "aspect_ratio",
    "rectangularity",
    "circularity",
    "area_change_rate",
    "centroid_movement",
    "feature_corners",
]

EXTENDED_FEATURE_NAMES = [
    "polarity_ratio",
    "temporal_rate_variance",
    "event_density_std",
]

TEMPORAL_CONTEXT_NAMES = [
    "area_change_2x",
    "centroid_move_2x",
    "area_change_3x",
    "centroid_move_3x",
]


def build_feature_names(extended: bool = True, temporal: bool = True) -> list[str]:
    names = list(CORE_FEATURE_NAMES)
    if extended:
        names.extend(EXTENDED_FEATURE_NAMES)
    if temporal:
        names.extend(TEMPORAL_CONTEXT_NAMES)
    return names


def feature_count(extended: bool = True, temporal: bool = True) -> int:
    return len(build_feature_names(extended=extended, temporal=temporal))


def feature_flags_from_count(feature_count: int) -> tuple[bool, bool]:
    if feature_count <= len(CORE_FEATURE_NAMES):
        return False, False
    if feature_count <= len(CORE_FEATURE_NAMES) + len(EXTENDED_FEATURE_NAMES):
        return True, False
    return True, True
