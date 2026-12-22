"""Feature engineering utilities for AI-Watch-Kid dataset research notebooks."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


SEGMENTS = ("F1", "F2", "F3", "F4", "F5", "F6")


@dataclass(frozen=True)
class SessionRef:
    """Pointer to one recorded session."""

    class_label: str
    child_id: str
    session_id: str
    root: Path


def _iter_session_dirs(child_dir: Path) -> list[Path]:
    """Resolve possible session directories for one child folder.

    Dataset exports may store one session directly in `<child_dir>/raw|summary|meta`
    or in nested `<child_dir>/<session_id>/raw|summary|meta`.
    """
    candidates: list[Path] = []
    if (child_dir / "summary" / "segments_summary.csv").exists():
        candidates.append(child_dir)
    for sess_dir in sorted(p for p in child_dir.iterdir() if p.is_dir()):
        if (sess_dir / "summary" / "segments_summary.csv").exists():
            candidates.append(sess_dir)
    # Deduplicate while preserving order.
    seen: set[Path] = set()
    unique: list[Path] = []
    for cand in candidates:
        if cand in seen:
            continue
        seen.add(cand)
        unique.append(cand)
    return unique


def discover_sessions(data_root: Path | str) -> list[SessionRef]:
    """Find sessions under legacy or workflow-based ASD/TD folders."""
    root = Path(data_root)
    for workflow_dir in ("collection", "diagnosiz", "diagnosis"):
        if (root / workflow_dir).exists():
            root = root / workflow_dir
            break
    sessions: list[SessionRef] = []
    for class_label in ("ASD", "TD"):
        class_dir = root / class_label
        if not class_dir.exists():
            continue
        for child_dir in sorted(p for p in class_dir.iterdir() if p.is_dir()):
            for sess_dir in _iter_session_dirs(child_dir):
                sessions.append(
                    SessionRef(
                        class_label=class_label,
                        child_id=child_dir.name,
                        session_id=sess_dir.name,
                        root=sess_dir,
                    )
                )
    return sessions


def _read_csv(
    path: Path, usecols: list[str] | None = None, nrows: int | None = None
) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, usecols=usecols, nrows=nrows)


def _read_landmarks_sample(
    path: Path, stride: int = 40, chunksize: int = 220_000
) -> pd.DataFrame:
    """Read a sparse but stable subset of face landmarks for session features."""
    if not path.exists():
        return pd.DataFrame()

    keep_cols = ["ts_ms", "landmark_id", "x", "y", "z", "visibility", "presence"]
    step = max(1, int(stride))
    sampled_chunks: list[pd.DataFrame] = []
    try:
        reader = pd.read_csv(path, usecols=keep_cols, chunksize=chunksize)
    except ValueError:
        # Fallback for legacy files with reduced column sets.
        reader = pd.read_csv(path, chunksize=chunksize)

    for chunk in reader:
        if chunk.empty:
            continue
        local_cols = [c for c in keep_cols if c in chunk.columns]
        sampled_chunks.append(chunk.loc[::step, local_cols])

    if not sampled_chunks:
        return pd.DataFrame(columns=keep_cols)
    return pd.concat(sampled_chunks, ignore_index=True)


def _safe_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def _segment_pivot(summary_df: pd.DataFrame) -> dict[str, float]:
    """Build wide segment-level features from segments_summary.csv."""
    if summary_df.empty:
        return {}

    keep_cols = [
        c
        for c in summary_df.columns
        if c
        not in {
            "child_id",
            "child_age",
            "session_id",
            "protocol_id",
            "segment_id",
            "head_turn_direction",
        }
    ]
    feature_map: dict[str, float] = {}
    filtered = summary_df[summary_df["segment_id"].isin(SEGMENTS)].copy()
    if filtered.empty:
        return feature_map

    for col in keep_cols:
        filtered[col] = _safe_numeric(filtered[col])

    for _, row in filtered.iterrows():
        seg = str(row["segment_id"])
        for col in keep_cols:
            feature_map[f"{seg}_{col}"] = float(row[col]) if pd.notna(row[col]) else np.nan

    for col in keep_cols:
        values = _safe_numeric(filtered[col])
        feature_map[f"all_mean_{col}"] = float(values.mean()) if values.notna().any() else np.nan
        feature_map[f"all_std_{col}"] = float(values.std()) if values.notna().any() else np.nan
    return feature_map


def _build_gaze_object_features(gaze_df: pd.DataFrame, object_df: pd.DataFrame) -> dict[str, float]:
    feature_map: dict[str, float] = {}
    if gaze_df.empty:
        return feature_map

    gaze_df = gaze_df.copy()
    gaze_df["x"] = _safe_numeric(gaze_df["x"])
    gaze_df["y"] = _safe_numeric(gaze_df["y"])
    gaze_df["validity"] = _safe_numeric(gaze_df["validity"])
    gaze_df["ts_ms"] = _safe_numeric(gaze_df["ts_ms"])
    gaze_df = gaze_df.dropna(subset=["x", "y", "ts_ms"])

    if gaze_df.empty:
        return feature_map

    feature_map["gaze_validity_rate"] = float(gaze_df["validity"].fillna(0).mean())
    feature_map["gaze_x_std"] = float(gaze_df["x"].std())
    feature_map["gaze_y_std"] = float(gaze_df["y"].std())

    gaze_df = gaze_df.sort_values("ts_ms")
    dx = gaze_df["x"].diff()
    dy = gaze_df["y"].diff()
    dt = gaze_df["ts_ms"].diff().replace(0, np.nan) / 1000.0
    speed = np.sqrt(dx * dx + dy * dy) / dt
    speed = speed.replace([np.inf, -np.inf], np.nan).dropna()
    feature_map["gaze_speed_mean"] = float(speed.mean()) if not speed.empty else np.nan
    feature_map["gaze_speed_std"] = float(speed.std()) if not speed.empty else np.nan

    if object_df.empty:
        return feature_map

    object_df = object_df.copy()
    for col in ("center_x", "center_y", "width", "height", "ts_ms"):
        object_df[col] = _safe_numeric(object_df[col])
    object_df = object_df.dropna(subset=["center_x", "center_y", "ts_ms"]).sort_values("ts_ms")
    if object_df.empty:
        return feature_map

    merged = pd.merge_asof(
        gaze_df.sort_values("ts_ms"),
        object_df[["ts_ms", "center_x", "center_y", "width", "height", "segment_id"]].sort_values("ts_ms"),
        on="ts_ms",
        by="segment_id",
        direction="nearest",
        tolerance=120,
    )
    merged = merged.dropna(subset=["center_x", "center_y"])
    if merged.empty:
        return feature_map

    dist = np.sqrt((merged["x"] - merged["center_x"]) ** 2 + (merged["y"] - merged["center_y"]) ** 2)
    feature_map["gaze_object_distance_mean"] = float(dist.mean())
    feature_map["gaze_object_distance_std"] = float(dist.std())
    feature_map["gaze_object_distance_p25"] = float(dist.quantile(0.25))
    feature_map["gaze_object_distance_p75"] = float(dist.quantile(0.75))
    hit_threshold = np.maximum(merged["width"].fillna(0.12), merged["height"].fillna(0.12)) / 2.0
    hits = dist <= hit_threshold
    feature_map["gaze_object_hit_rate"] = float(hits.mean())
    feature_map["gaze_object_hit_count"] = float(hits.sum())
    return feature_map


def _build_face_features(face_df: pd.DataFrame) -> dict[str, float]:
    feature_map: dict[str, float] = {}
    if face_df.empty:
        return feature_map

    face_df = face_df.copy()
    numeric_cols = ("face_ok", "head_yaw", "head_pitch", "smile_prob", "au6", "au12", "ts_ms")
    for col in numeric_cols:
        if col in face_df.columns:
            face_df[col] = _safe_numeric(face_df[col])

    if "face_ok" in face_df.columns:
        feature_map["face_ok_rate_raw"] = float(face_df["face_ok"].fillna(0).mean())

    for col in ("head_yaw", "head_pitch", "smile_prob", "au6", "au12"):
        if col not in face_df.columns:
            continue
        series = face_df[col].dropna()
        if series.empty:
            continue
        feature_map[f"{col}_mean"] = float(series.mean())
        feature_map[f"{col}_std"] = float(series.std())
        feature_map[f"{col}_p90"] = float(series.quantile(0.90))

    if "smile_prob" in face_df.columns:
        smile = face_df["smile_prob"].fillna(0)
        feature_map["smile_ratio_above_0p6"] = float((smile >= 0.6).mean())

    if "head_yaw" in face_df.columns:
        yaw = face_df["head_yaw"].fillna(0)
        feature_map["head_left_ratio_raw"] = float((yaw <= -10).mean())
        feature_map["head_right_ratio_raw"] = float((yaw >= 10).mean())
        feature_map["head_center_ratio_raw"] = float(((yaw > -10) & (yaw < 10)).mean())
    return feature_map


def _pair_distance(df: pd.DataFrame, first: int, second: int) -> pd.Series:
    a = df[df["landmark_id"] == first][["ts_ms", "x", "y"]].rename(columns={"x": "x1", "y": "y1"})
    b = df[df["landmark_id"] == second][["ts_ms", "x", "y"]].rename(columns={"x": "x2", "y": "y2"})
    if a.empty or b.empty:
        return pd.Series(dtype=float)
    merged = pd.merge(a, b, on="ts_ms", how="inner")
    if merged.empty:
        return pd.Series(dtype=float)
    return np.sqrt((merged["x1"] - merged["x2"]) ** 2 + (merged["y1"] - merged["y2"]) ** 2)


def _build_landmark_features(landmarks_df: pd.DataFrame) -> dict[str, float]:
    feature_map: dict[str, float] = {}
    if landmarks_df.empty:
        return feature_map

    df = landmarks_df.copy()
    for col in ("ts_ms", "landmark_id", "x", "y", "z", "visibility", "presence"):
        if col in df.columns:
            df[col] = _safe_numeric(df[col])
    df = df.dropna(subset=["ts_ms", "landmark_id", "x", "y"])
    if df.empty:
        return feature_map

    if "visibility" in df.columns:
        feature_map["landmark_visibility_mean"] = float(df["visibility"].dropna().mean())
    if "presence" in df.columns:
        feature_map["landmark_presence_mean"] = float(df["presence"].dropna().mean())
    feature_map["landmark_x_std"] = float(df["x"].std())
    feature_map["landmark_y_std"] = float(df["y"].std())
    if "z" in df.columns:
        feature_map["landmark_z_std"] = float(df["z"].std())

    subset_ids = [1, 33, 61, 199, 263, 291]
    for lm_id in subset_ids:
        lm = df[df["landmark_id"] == lm_id]
        if lm.empty:
            continue
        feature_map[f"lm{lm_id}_x_std"] = float(lm["x"].std())
        feature_map[f"lm{lm_id}_y_std"] = float(lm["y"].std())
        feature_map[f"lm{lm_id}_z_std"] = float(lm["z"].std()) if "z" in lm.columns else np.nan

    # Mouth and eye geometric proxies.
    pairs = {
        "mouth_width": (61, 291),
        "mouth_open": (13, 14),
        "eye_left_open": (159, 145),
        "eye_right_open": (386, 374),
    }
    for name, (a, b) in pairs.items():
        dist = _pair_distance(df, a, b)
        if dist.empty:
            continue
        feature_map[f"{name}_mean"] = float(dist.mean())
        feature_map[f"{name}_std"] = float(dist.std())
    return feature_map


def _extract_t0_latencies(events_df: pd.DataFrame) -> dict[str, float]:
    feature_map: dict[str, float] = {}
    if events_df.empty:
        return feature_map
    df = events_df.copy()
    df["ts_ms"] = _safe_numeric(df["ts_ms"])
    df = df.dropna(subset=["ts_ms"])
    if df.empty:
        return feature_map

    t0_df = df[df["event_type"] == "NAME_CALL_T0"].copy()
    if t0_df.empty:
        feature_map["name_call_count"] = 0.0
        return feature_map

    feature_map["name_call_count"] = float(len(t0_df))
    # latency to first gaze-object event after each name-call.
    object_pos = df[df["event_type"] == "OBJECT_POS"][["ts_ms", "segment_id"]]
    latencies: list[float] = []
    for _, row in t0_df.iterrows():
        seg = row.get("segment_id")
        ts = row["ts_ms"]
        future = object_pos[(object_pos["segment_id"] == seg) & (object_pos["ts_ms"] >= ts)]
        if not future.empty:
            latencies.append(float(future["ts_ms"].iloc[0] - ts))
    if latencies:
        feature_map["name_call_to_object_latency_mean"] = float(np.mean(latencies))
        feature_map["name_call_to_object_latency_std"] = float(np.std(latencies))
    return feature_map


def _read_meta(session_root: Path) -> dict:
    meta_path = session_root / "meta" / "session_meta.json"
    if not meta_path.exists():
        return {}
    try:
        return json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def build_feature_row(session_ref: SessionRef) -> dict[str, float | str]:
    """Build one flat feature row per session."""
    session_root = session_ref.root

    summary_df = _read_csv(session_root / "summary" / "segments_summary.csv")
    gaze_df = _read_csv(session_root / "raw" / "gaze_timeseries.csv")
    face_df = _read_csv(session_root / "raw" / "face_timeseries.csv")
    object_df = _read_csv(session_root / "raw" / "object_timeseries.csv")
    landmarks_df = _read_landmarks_sample(session_root / "raw" / "face_landmarks.csv")
    events_df = _read_csv(session_root / "raw" / "events.csv")
    meta = _read_meta(session_root)

    row: dict[str, float | str] = {
        "class_label": session_ref.class_label,
        "target_asd": 1 if session_ref.class_label == "ASD" else 0,
        "child_id": session_ref.child_id,
        "session_id": session_ref.session_id,
        "session_path": str(session_root),
    }

    row.update(_segment_pivot(summary_df))
    row.update(_build_gaze_object_features(gaze_df, object_df))
    row.update(_build_face_features(face_df))
    row.update(_build_landmark_features(landmarks_df))
    row.update(_extract_t0_latencies(events_df))

    # Optional metadata fields.
    profile = meta.get("profile", {}) if isinstance(meta, dict) else {}
    if isinstance(profile, dict):
        row["child_age_meta"] = profile.get("age")
        row["official_name"] = profile.get("official_name")
        row["child_class_meta"] = profile.get("child_class")
        row["cartoon_id_meta"] = profile.get("cartoon_id")

    settings = meta.get("settings", {}) if isinstance(meta, dict) else {}
    app_settings = settings.get("app", {}) if isinstance(settings, dict) else {}
    row["protocol_id"] = (
        app_settings.get("protocol_id") if isinstance(app_settings, dict) else None
    )
    if row.get("protocol_id") is None and isinstance(meta, dict):
        row["protocol_id"] = meta.get("protocol_id")

    counts = meta.get("counts", {}) if isinstance(meta, dict) else {}
    if isinstance(counts, dict):
        for key in ("gaze_samples", "face_samples", "face_landmarks", "object_samples", "events"):
            row[f"meta_count_{key}"] = counts.get(key)
    return row


def build_feature_table(data_root: Path | str) -> pd.DataFrame:
    """Build full session-level feature table for ASD/TD classes."""
    rows = [build_feature_row(session) for session in discover_sessions(data_root)]
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    # Keep deterministic column order: ids first, then all other features.
    id_cols = [
        "class_label",
        "target_asd",
        "child_id",
        "session_id",
        "session_path",
        "child_age_meta",
        "official_name",
        "protocol_id",
    ]
    existing_ids = [c for c in id_cols if c in df.columns]
    rest = sorted(c for c in df.columns if c not in existing_ids)
    return df[existing_ids + rest]


def modality_feature_groups(columns: Iterable[str]) -> dict[str, list[str]]:
    """Map engineered features to modality groups used in interpretation."""
    cols = list(columns)
    groups = {
        "tobii": [
            c
            for c in cols
            if any(
                token in c.lower()
                for token in (
                    "gaze",
                    "aoi",
                    "gfollow",
                    "gsteady",
                    "treact",
                    "distance",
                    "balloon_pops",
                    "object_",
                )
            )
        ],
        "emotion": [c for c in cols if any(token in c.lower() for token in ("smile", "shappy"))],
        "mimic": [
            c
            for c in cols
            if any(token in c.lower() for token in ("au6", "au12", "head_", "face_ok"))
        ],
        "face_points": [
            c
            for c in cols
            if any(
                token in c.lower()
                for token in ("lm", "mouth_", "eye_", "rface", "landmark_")
            )
        ],
    }
    # Remove duplicates while preserving order.
    for key, group_cols in groups.items():
        dedup: list[str] = []
        seen: set[str] = set()
        for col in group_cols:
            if col in seen:
                continue
            seen.add(col)
            dedup.append(col)
        groups[key] = dedup
    return groups


def _build_one_sequence(session_ref: SessionRef, n_bins: int) -> tuple[np.ndarray, list[str]] | None:
    """Create one fixed-length temporal sequence from raw session files."""
    session_root = session_ref.root
    gaze_df = _read_csv(session_root / "raw" / "gaze_timeseries.csv")
    face_df = _read_csv(session_root / "raw" / "face_timeseries.csv")
    object_df = _read_csv(session_root / "raw" / "object_timeseries.csv")
    if gaze_df.empty and face_df.empty and object_df.empty:
        return None

    # Normalize timestamps to [0, 1] per session.
    ts_values: list[pd.Series] = []
    for df in (gaze_df, face_df, object_df):
        if not df.empty and "ts_ms" in df.columns:
            ts_values.append(_safe_numeric(df["ts_ms"]).dropna())
    if not ts_values:
        return None
    ts_all = pd.concat(ts_values, ignore_index=True)
    t_min = float(ts_all.min())
    t_max = float(ts_all.max())
    if not np.isfinite(t_min) or not np.isfinite(t_max) or t_max <= t_min:
        return None

    def _prepare_numeric(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
        if df.empty:
            return pd.DataFrame(columns=["bin"] + cols)
        local = df.copy()
        local["ts_ms"] = _safe_numeric(local["ts_ms"])
        local = local.dropna(subset=["ts_ms"])
        if local.empty:
            return pd.DataFrame(columns=["bin"] + cols)
        local["t_norm"] = (local["ts_ms"] - t_min) / (t_max - t_min)
        local["t_norm"] = local["t_norm"].clip(0.0, 1.0)
        local["bin"] = np.minimum((local["t_norm"] * n_bins).astype(int), n_bins - 1)
        for col in cols:
            if col in local.columns:
                local[col] = _safe_numeric(local[col])
            else:
                local[col] = np.nan
        return local[["bin"] + cols]

    gaze_cols = ["x", "y", "validity"]
    face_cols = ["face_ok", "head_yaw", "head_pitch", "smile_prob", "au6", "au12"]
    object_cols = ["center_x", "center_y"]

    gaze_local = _prepare_numeric(gaze_df, gaze_cols)
    face_local = _prepare_numeric(face_df, face_cols)
    object_local = _prepare_numeric(object_df, object_cols)
    if not object_df.empty:
        obj_state = object_df.copy()
        obj_state["ts_ms"] = _safe_numeric(obj_state["ts_ms"])
        obj_state = obj_state.dropna(subset=["ts_ms"])
        if not obj_state.empty:
            obj_state["t_norm"] = (obj_state["ts_ms"] - t_min) / (t_max - t_min)
            obj_state["t_norm"] = obj_state["t_norm"].clip(0.0, 1.0)
            obj_state["bin"] = np.minimum((obj_state["t_norm"] * n_bins).astype(int), n_bins - 1)
            state = obj_state.get("state", pd.Series(index=obj_state.index, dtype=object))
            state = state.fillna("unknown").astype(str).str.lower()
            obj_state["object_visible"] = (state == "visible").astype(float)
            obj_state["object_exploded"] = (state == "exploded").astype(float)
            state_grp = obj_state.groupby("bin", as_index=False)[
                ["object_visible", "object_exploded"]
            ].mean()
            object_local = object_local.merge(state_grp, on="bin", how="left")

    gaze_grp = gaze_local.groupby("bin", as_index=False).mean(numeric_only=True) if not gaze_local.empty else pd.DataFrame(columns=["bin"] + gaze_cols)
    face_grp = face_local.groupby("bin", as_index=False).mean(numeric_only=True) if not face_local.empty else pd.DataFrame(columns=["bin"] + face_cols)
    object_extra = ["object_visible", "object_exploded"]
    object_grp = (
        object_local.groupby("bin", as_index=False).mean(numeric_only=True)
        if not object_local.empty
        else pd.DataFrame(columns=["bin"] + object_cols + object_extra)
    )

    base = pd.DataFrame({"bin": np.arange(n_bins)})
    seq_df = base.merge(gaze_grp, on="bin", how="left").merge(face_grp, on="bin", how="left").merge(object_grp, on="bin", how="left")

    # Distance feature between gaze and object centers.
    if {"x", "y", "center_x", "center_y"}.issubset(seq_df.columns):
        seq_df["gaze_object_distance"] = np.sqrt((seq_df["x"] - seq_df["center_x"]) ** 2 + (seq_df["y"] - seq_df["center_y"]) ** 2)
    else:
        seq_df["gaze_object_distance"] = np.nan

    feature_cols = [
        "x",
        "y",
        "validity",
        "face_ok",
        "head_yaw",
        "head_pitch",
        "smile_prob",
        "au6",
        "au12",
        "center_x",
        "center_y",
        "object_visible",
        "object_exploded",
        "gaze_object_distance",
    ]
    for col in feature_cols:
        if col not in seq_df.columns:
            seq_df[col] = np.nan

    seq = seq_df[feature_cols].astype(float)
    # Fill missing smoothly for sequence models.
    seq = seq.ffill().bfill().fillna(0.0)
    return seq.to_numpy(dtype=np.float32), feature_cols


def build_sequence_dataset(data_root: Path | str, n_bins: int = 160) -> tuple[np.ndarray, np.ndarray, pd.DataFrame, list[str]]:
    """
    Build fixed-length time-series tensor per session.

    Returns:
        X_seq: shape [n_sessions, n_bins, n_features]
        y: shape [n_sessions]
        meta_df: session metadata (class_label, child_id, session_id, session_path)
        feature_names: ordered sequence feature names
    """
    sessions = discover_sessions(data_root)
    arrays: list[np.ndarray] = []
    labels: list[int] = []
    meta_rows: list[dict[str, str]] = []
    feature_names: list[str] = []
    for session in sessions:
        built = _build_one_sequence(session, n_bins=n_bins)
        if built is None:
            continue
        seq, cols = built
        if not feature_names:
            feature_names = cols
        arrays.append(seq)
        labels.append(1 if session.class_label == "ASD" else 0)
        meta_rows.append(
            {
                "class_label": session.class_label,
                "child_id": session.child_id,
                "session_id": session.session_id,
                "session_path": str(session.root),
            }
        )
    if not arrays:
        return np.empty((0, n_bins, 0), dtype=np.float32), np.empty((0,), dtype=int), pd.DataFrame(), feature_names
    return np.stack(arrays, axis=0), np.asarray(labels, dtype=int), pd.DataFrame(meta_rows), feature_names
