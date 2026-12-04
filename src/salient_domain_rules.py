"""Domain Knowledge Engine for continuous salient soccer actions (36-48s) and 6s event-log windows.

Implements deterministic physical, kinematic, and IFAB Laws-of-the-Game constraints
for the Alfheim dataset (first half, 105 x 68 m pitch):
- Tromso IL (TIL) defends the RIGHT goal (x = 105.0 m) and attacks the LEFT goal (x = 0.0 m).
- Tottenham Hotspur (TOT) defends the LEFT goal (x = 0.0 m) and attacks the RIGHT goal (x = 105.0 m).

All verification rules operate strictly on raw tracking telemetry (ball and ZXY player kinematics)
and the VLM prediction, with zero access to ground-truth labels or action identifiers.
"""

from __future__ import annotations

import json
import os
import xml.etree.ElementTree as ET
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Pitch geometry constants (Alfheim 1st half, meters)
# ---------------------------------------------------------------------------
PITCH_LEN = 105.0
PITCH_WID = 68.0
HALFWAY_X = 52.5

RBOX_X_MIN = 88.5
LBOX_X_MAX = 16.5
BOX_Y_MIN = 13.84
BOX_Y_MAX = 54.16

MID_X_MIN = 30.0
MID_X_MAX = 75.0

RCORNER_X_MIN = 97.0
LCORNER_X_MAX = 8.0
CORNER_TOP_Y_MAX = 12.0
CORNER_BOT_Y_MIN = 56.0
CORNER_STRICT_TOP_Y_MAX = 10.0
CORNER_STRICT_BOT_Y_MIN = 58.0

RULE_DESCRIPTIONS: dict[str, dict[str, str]] = {
    "DK-M1": {
        "level": "Macro",
        "name": "Corner Kick Polarity (IFAB Law 17)",
        "constraint": "Corner kick attacking/defending polarity fixed by pitch half (x vs 52.5 m) and target penalty box.",
    },
    "DK-M2": {
        "level": "Macro",
        "name": "Box-to-Box Counterattack Kinematics",
        "constraint": "Visits both penalty boxes, longitudinal range >= 75 m, <=20s span >= 60 m, sprint fraction >= 25%.",
    },
    "DK-M3": {
        "level": "Macro",
        "name": "Defensive Third vs Midfield Duels",
        "constraint": "Rejects Defensive_Action when >= 60% frames in midfield, < 5% in RBOX, median x < 70 m.",
    },
    "DK-M4": {
        "level": "Macro",
        "name": "Stationary Corner Delivery Fallback",
        "constraint": "Detects corner-kick set piece when ball stationary >= 45% with corner + single-box presence.",
    },
    "DK-W1": {
        "level": "Micro (6s)",
        "name": "Corner Kick Execution (IFAB Law 17)",
        "constraint": "Prior Set_Piece_Preparation + corner zone + enters box + net disp >= 15 m + p90 ball speed >= 15 m/s.",
    },
    "DK-W2": {
        "level": "Micro (6s)",
        "name": "Ballistic Velocity Bound on Dribbling",
        "constraint": "Reassigns Dribbling_or_Carry with p90 >= 30 m/s or net >= 40 m to Shot_or_Goal_Chance or Long_Pass.",
    },
    "DK-W3": {
        "level": "Micro (6s)",
        "name": "Defensive Clearance Kinematics",
        "constraint": "Reassigns Dribbling_or_Carry from own goal line (x >= 95 m), dx <= -20 m, player speed < 18 km/h.",
    },
    "DK-W4": {
        "level": "Micro (6s)",
        "name": "Counterattack Sprint Kinematics",
        "constraint": "Longitudinal run |dx| >= 35 m into penalty box with >= 50% sprint frames and peak >= 28 km/h.",
    },
    "DK-W5": {
        "level": "Micro (6s)",
        "name": "Active-Play Stationarity Check",
        "constraint": "Rejects non-corner Set_Piece_Preparation/Stoppage when median ball speed >= 4 m/s and net disp >= 12 m.",
    },
    "DK-W6": {
        "level": "Micro (6s)",
        "name": "Active-Play Sprint Violation",
        "constraint": "Rejects Set_Piece_Preparation when px_span >= 300 px, med speed >= 3 m/s, and sprint fraction >= 10%.",
    },
}


def _in_right_box(bx: np.ndarray, by: np.ndarray) -> np.ndarray:
    return (bx >= RBOX_X_MIN) & (by >= BOX_Y_MIN) & (by <= BOX_Y_MAX)


def _in_left_box(bx: np.ndarray, by: np.ndarray) -> np.ndarray:
    return (bx <= LBOX_X_MAX) & (by >= BOX_Y_MIN) & (by <= BOX_Y_MAX)


def _in_corner_zone(bx: np.ndarray, by: np.ndarray, strict: bool = False) -> tuple[np.ndarray, np.ndarray]:
    if strict:
        y_side = (by <= CORNER_STRICT_TOP_Y_MAX) | (by >= CORNER_STRICT_BOT_Y_MIN)
    else:
        y_side = (by <= CORNER_TOP_Y_MAX) | (by >= CORNER_BOT_Y_MIN)
    near_rc = (bx >= RCORNER_X_MIN) & y_side
    near_lc = (bx <= LCORNER_X_MAX) & y_side
    return near_rc, near_lc


def compute_action_kinematics(
    bdf: pd.DataFrame,
    pdf: pd.DataFrame,
    ball_xy_m: np.ndarray,
    fps: float = 25.0,
) -> dict[str, Any]:
    """Compute aggregate pitch-coordinate and player kinematics over an entire salient action."""
    bxy = np.asarray(ball_xy_m, dtype=float)
    n = min(len(bdf), len(bxy))
    bx = bxy[:n, 0]
    by = bxy[:n, 1]
    bx_s = pd.Series(bx)

    shift_15 = int(round(15.0 * fps))
    shift_20 = int(round(20.0 * fps))
    max_dx_15s = float((bx_s.shift(-shift_15) - bx_s).abs().max()) if n > shift_15 else 0.0
    max_dx_20s = float((bx_s.shift(-shift_20) - bx_s).abs().max()) if n > shift_20 else 0.0

    near_rc, near_lc = _in_corner_zone(bx, by, strict=True)
    in_rbox = _in_right_box(bx, by)
    in_lbox = _in_left_box(bx, by)
    in_mid = (bx >= MID_X_MIN) & (bx <= MID_X_MAX)

    shift_2s = int(round(2.0 * fps))
    bsub = bdf.iloc[:n]
    px_disp_2s = np.hypot(
        bsub["ball_x_px"].diff(shift_2s).fillna(0.0),
        bsub["ball_y_px"].diff(shift_2s).fillna(0.0),
    )
    still_frac = float((px_disp_2s <= 18.0).mean()) if n > 0 else 0.0

    p_valid = pdf[pdf["frame_idx"] < n] if len(pdf) else pdf
    if len(p_valid):
        max_player_spd = float(p_valid["speed_kmh"].max())
        sprint_frames = int(p_valid[p_valid["speed_kmh"] >= 20.0]["frame_idx"].nunique())
        hi_frames = int(p_valid[p_valid["speed_kmh"] >= 16.0]["frame_idx"].nunique())
        close_counts = p_valid.groupby("frame_idx")["dist_to_ball_px"].apply(lambda s: int((s <= 120.0).sum()))
        close_contest_frac = float((close_counts >= 1).sum() / max(1, n))
    else:
        max_player_spd = 0.0
        sprint_frames = 0
        hi_frames = 0
        close_contest_frac = 0.0

    in_rbox_frames = int(in_rbox.sum())
    in_lbox_frames = int(in_lbox.sum())
    in_mid_frames = int(in_mid.sum())

    return {
        "n_frames": int(n),
        "median_x": float(np.median(bx)) if n > 0 else HALFWAY_X,
        "min_x": float(np.min(bx)) if n > 0 else HALFWAY_X,
        "max_x": float(np.max(bx)) if n > 0 else HALFWAY_X,
        "dx_range": float(np.max(bx) - np.min(bx)) if n > 0 else 0.0,
        "max_dx_15s": max_dx_15s,
        "max_dx_20s": max_dx_20s,
        "near_rc_frames": int(near_rc.sum()),
        "near_lc_frames": int(near_lc.sum()),
        "in_rbox_frames": in_rbox_frames,
        "in_lbox_frames": in_lbox_frames,
        "in_mid_frames": in_mid_frames,
        "in_rbox_frac": float(in_rbox_frames / max(1, n)),
        "in_lbox_frac": float(in_lbox_frames / max(1, n)),
        "in_mid_frac": float(in_mid_frames / max(1, n)),
        "still_frac": still_frac,
        "max_player_speed_kmh": max_player_spd,
        "sprint_frac": float(sprint_frames / max(1, n)),
        "high_intensity_frac": float(hi_frames / max(1, n)),
        "close_contest_frac": close_contest_frac,
    }


def compute_window_kinematics(
    bdf: pd.DataFrame,
    pdf: pd.DataFrame,
    ball_xy_m: np.ndarray,
    start_s: float,
    end_s: float,
    fps: float = 25.0,
) -> dict[str, Any]:
    """Compute ball and player kinematics inside a single Process Mining window [start_s, end_s)."""
    bxy = np.asarray(ball_xy_m, dtype=float)
    f0 = max(0, int(round(start_s * fps)))
    f1 = min(len(bxy), len(bdf), int(round(end_s * fps)))
    if f1 <= f0:
        f1 = min(len(bxy), f0 + 1)

    bx = bxy[f0:f1, 0]
    by = bxy[f0:f1, 1]
    n = len(bx)
    bsub = bdf[(bdf["frame_idx"] >= f0) & (bdf["frame_idx"] < f1)]
    psub = pdf[(pdf["frame_idx"] >= f0) & (pdf["frame_idx"] < f1)]

    x_start = float(bx[0]) if n > 0 else HALFWAY_X
    x_end = float(bx[-1]) if n > 0 else HALFWAY_X
    dx_m = x_end - x_start
    x_span_m = float(np.max(bx) - np.min(bx)) if n > 1 else 0.0
    net_disp_m = float(np.hypot(bx[-1] - bx[0], by[-1] - by[0])) if n > 1 else 0.0

    # 5-frame (0.2 s at 25 fps) velocity estimation suppresses 1-frame annotation jitter
    step = 5
    dt = step / fps
    if n > step + 1:
        spd_ms = np.hypot(np.diff(bx[::step]), np.diff(by[::step])) / dt
        med_ball_spd_ms = float(np.median(spd_ms))
        p90_ball_spd_ms = float(np.percentile(spd_ms, 90))
    else:
        med_ball_spd_ms = 0.0
        p90_ball_spd_ms = 0.0

    if len(bsub) > 1:
        px_span = float(
            np.hypot(
                bsub["ball_x_px"].max() - bsub["ball_x_px"].min(),
                bsub["ball_y_px"].max() - bsub["ball_y_px"].min(),
            )
        )
    else:
        px_span = 0.0

    if len(psub):
        max_player_spd = float(psub["speed_kmh"].max())
        sprint_f = int(psub[psub["speed_kmh"] >= 20.0]["frame_idx"].nunique())
        sprint_frac = float(sprint_f / max(1, n))
    else:
        max_player_spd = 0.0
        sprint_frac = 0.0

    near_rc, near_lc = _in_corner_zone(bx, by, strict=False)
    in_rbox = _in_right_box(bx, by)
    in_lbox = _in_left_box(bx, by)

    return {
        "n_frames": int(n),
        "x_start": x_start,
        "x_end": x_end,
        "dx_m": float(dx_m),
        "x_span_m": x_span_m,
        "net_disp_m": net_disp_m,
        "med_ball_spd_ms": med_ball_spd_ms,
        "p90_ball_spd_ms": p90_ball_spd_ms,
        "px_span": px_span,
        "max_player_speed_kmh": max_player_spd,
        "sprint_frac": sprint_frac,
        "any_corner": bool(np.any(near_rc) or np.any(near_lc)),
        "enters_rbox": bool(np.any(in_rbox)),
        "enters_lbox": bool(np.any(in_lbox)),
        "enters_box": bool(np.any(in_rbox) or np.any(in_lbox)),
        "starts_near_rgoal": bool(x_start >= 95.0),
        "crosses_goal_line_left": bool(np.any(bx <= 0.5)),
        "crosses_goal_line_right": bool(np.any(bx >= 104.5)),
    }


def verify_macro_action(
    vlm_pred: str,
    kin: dict[str, Any],
    window_activities: list[str],
) -> dict[str, Any]:
    """Verify and repair macro-level VLM action classification using IFAB and kinematic rules."""
    pred = str(vlm_pred).strip()

    # DK-M1: IFAB Law 17 corner-kick polarity fixed by defended/attacked half
    if pred in ("Corner_Kick_Defensive_Scramble", "Corner_Kick_Offensive_Goal_Chance"):
        if kin["median_x"] < HALFWAY_X and kin["in_lbox_frames"] > kin["in_rbox_frames"]:
            verified = "Corner_Kick_Offensive_Goal_Chance"
            changed = verified != pred
            return {
                "verified_category": verified,
                "rule_id": "DK-M1" if changed else "DK-NONE",
                "reason": (
                    f"IFAB Law 17 orientation correction: median_x={kin['median_x']:.1f}m (<52.5m, TIL attacking left goal) "
                    f"with LBOX={kin['in_lbox_frames']}f > RBOX={kin['in_rbox_frames']}f."
                    if changed
                    else "VLM corner polarity consistent with pitch coordinates."
                ),
                "changed": changed,
            }
        if kin["median_x"] > HALFWAY_X and kin["in_rbox_frames"] > kin["in_lbox_frames"]:
            verified = "Corner_Kick_Defensive_Scramble"
            changed = verified != pred
            return {
                "verified_category": verified,
                "rule_id": "DK-M1" if changed else "DK-NONE",
                "reason": (
                    f"IFAB Law 17 orientation correction: median_x={kin['median_x']:.1f}m (>52.5m, TIL defending right goal) "
                    f"with RBOX={kin['in_rbox_frames']}f > LBOX={kin['in_lbox_frames']}f."
                    if changed
                    else "VLM corner polarity consistent with pitch coordinates."
                ),
                "changed": changed,
            }

    # DK-M4: Stationary set-piece corner delivery fallback when VLM misses the corner label
    if pred not in ("Corner_Kick_Defensive_Scramble", "Corner_Kick_Offensive_Goal_Chance") and kin["still_frac"] >= 0.45:
        if kin["near_rc_frames"] >= 150 and kin["in_rbox_frames"] >= 150 and kin["in_lbox_frames"] == 0:
            return {
                "verified_category": "Corner_Kick_Defensive_Scramble",
                "rule_id": "DK-M4",
                "reason": (
                    f"Stationary corner signature (still={kin['still_frac']:.2f}) at right corner "
                    f"({kin['near_rc_frames']}f) and RBOX ({kin['in_rbox_frames']}f)."
                ),
                "changed": True,
            }
        if kin["near_lc_frames"] >= 15 and kin["in_lbox_frames"] >= 150 and kin["in_rbox_frames"] == 0:
            return {
                "verified_category": "Corner_Kick_Offensive_Goal_Chance",
                "rule_id": "DK-M4",
                "reason": (
                    f"Stationary corner signature (still={kin['still_frac']:.2f}) at left corner "
                    f"({kin['near_lc_frames']}f) and LBOX ({kin['in_lbox_frames']}f)."
                ),
                "changed": True,
            }

    # DK-M2: Box-to-box counterattack kinematics
    if (
        pred not in ("Corner_Kick_Defensive_Scramble", "Corner_Kick_Offensive_Goal_Chance", "Counterattack_Goal_Threat")
        and kin["in_lbox_frames"] > 0
        and kin["in_rbox_frames"] > 0
        and kin["dx_range"] >= 75.0
        and kin["max_dx_20s"] >= 60.0
        and kin["sprint_frac"] >= 0.25
    ):
        return {
            "verified_category": "Counterattack_Goal_Threat",
            "rule_id": "DK-M2",
            "reason": (
                f"Box-to-box transition: visits LBOX ({kin['in_lbox_frames']}f) and RBOX ({kin['in_rbox_frames']}f), "
                f"range={kin['dx_range']:.1f}m, max_dx_20s={kin['max_dx_20s']:.1f}m, sprint_frac={kin['sprint_frac']:.2f}."
            ),
            "changed": True,
        }

    # DK-M3: Defensive third vs midfield duels spatial constraint
    if (
        pred == "Defensive_Action"
        and kin["in_mid_frac"] >= 0.60
        and kin["in_rbox_frac"] < 0.05
        and kin["median_x"] < 70.0
    ):
        duel_count = sum(1 for a in window_activities if a == "Tackle_or_Duel")
        if kin["high_intensity_frac"] >= 0.20 and (kin["close_contest_frac"] >= 0.20 or duel_count >= 2):
            return {
                "verified_category": "High_Intensity_Duels",
                "rule_id": "DK-M3",
                "reason": (
                    f"Spatial constraint rejected Defensive_Action: mid_frac={kin['in_mid_frac']:.2f}, "
                    f"RBOX_frac={kin['in_rbox_frac']:.3f}, median_x={kin['median_x']:.1f}m, "
                    f"hi_frac={kin['high_intensity_frac']:.2f}, contest={kin['close_contest_frac']:.2f}, duels={duel_count}."
                ),
                "changed": True,
            }
        return {
            "verified_category": "Midfield_Build_Up",
            "rule_id": "DK-M3",
            "reason": (
                f"Spatial constraint rejected Defensive_Action in midfield corridor "
                f"(mid_frac={kin['in_mid_frac']:.2f}, RBOX_frac={kin['in_rbox_frac']:.3f})."
            ),
            "changed": True,
        }

    return {
        "verified_category": pred,
        "rule_id": "DK-NONE",
        "reason": "VLM macro prediction satisfies spatial and kinematic constraints.",
        "changed": False,
    }


def verify_window_event(
    vlm_act: str,
    wkin: dict[str, Any],
    prev_verified_act: str | None,
) -> dict[str, Any]:
    """Verify and repair a single 6-second Process Mining event using kinematic and procedural rules."""
    act = str(vlm_act).strip()

    # DK-W1: Stationary set-piece preparation followed by corner delivery into penalty box
    if (
        prev_verified_act == "Set_Piece_Preparation"
        and wkin["any_corner"]
        and wkin["enters_box"]
        and wkin["net_disp_m"] >= 15.0
        and wkin["p90_ball_spd_ms"] >= 15.0
    ):
        verified = "Corner_Kick"
        changed = verified != act
        return {
            "verified_activity": verified,
            "rule_id": "DK-W1" if changed else "DK-NONE",
            "reason": (
                f"IFAB Law 17 corner kick delivery after Set_Piece_Preparation: corner->box, "
                f"net={wkin['net_disp_m']:.1f}m, p90_ball_spd={wkin['p90_ball_spd_ms']:.1f}m/s."
                if changed
                else "Corner kick verified."
            ),
            "changed": changed,
        }

    # DK-W4: High-speed box-to-box counterattack sprint
    if (
        act in ("Defensive_Clearance", "Pass", "Dribbling_or_Carry", "Tackle_or_Duel")
        and abs(wkin["dx_m"]) >= 35.0
        and wkin["enters_box"]
        and wkin["sprint_frac"] >= 0.50
        and wkin["max_player_speed_kmh"] >= 28.0
    ):
        return {
            "verified_activity": "Counterattack_Sprint",
            "rule_id": "DK-W4",
            "reason": (
                f"Counterattack sprint kinematics: |dx|={abs(wkin['dx_m']):.1f}m into penalty box, "
                f"sprint_frac={wkin['sprint_frac']:.2f}, max_player={wkin['max_player_speed_kmh']:.1f}km/h."
            ),
            "changed": True,
        }

    # DK-W2: Physical velocity bound on Dribbling_or_Carry
    if act == "Dribbling_or_Carry" and (wkin["p90_ball_spd_ms"] >= 30.0 or wkin["net_disp_m"] >= 40.0):
        # True shot/goal-chance happens inside/near penalty box (after corner/cross or short-range box finish)
        in_attacking_third = (wkin["x_start"] <= 25.0) or (wkin["x_start"] >= 80.0)
        is_box_finish = wkin["enters_box"] and (
            prev_verified_act in ("Corner_Kick", "Cross_into_Box")
            or (in_attacking_third and (wkin["crosses_goal_line_left"] or wkin["crosses_goal_line_right"]))
        )
        if is_box_finish:
            return {
                "verified_activity": "Shot_or_Goal_Chance",
                "rule_id": "DK-W2",
                "reason": (
                    f"Ballistic speed ({wkin['p90_ball_spd_ms']:.1f}m/s) in penalty box after delivery/box finish "
                    f"cannot be dribbling; reclassified as Shot_or_Goal_Chance."
                ),
                "changed": True,
            }
        if wkin["net_disp_m"] >= 30.0 and wkin["x_span_m"] >= 35.0:
            return {
                "verified_activity": "Long_Pass",
                "rule_id": "DK-W2",
                "reason": (
                    f"Ballistic displacement (net={wkin['net_disp_m']:.1f}m, x_span={wkin['x_span_m']:.1f}m, "
                    f"p90={wkin['p90_ball_spd_ms']:.1f}m/s) exceeds human dribbling bound; reclassified as Long_Pass."
                ),
                "changed": True,
            }

    # DK-W3: Defensive clearance from own goal line
    if (
        act == "Dribbling_or_Carry"
        and wkin["starts_near_rgoal"]
        and wkin["dx_m"] <= -20.0
        and wkin["max_player_speed_kmh"] < 18.0
    ):
        return {
            "verified_activity": "Defensive_Clearance",
            "rule_id": "DK-W3",
            "reason": (
                f"Ball launched {abs(wkin['dx_m']):.1f}m from own goal line (x0={wkin['x_start']:.1f}m) "
                f"without player sprint (max={wkin['max_player_speed_kmh']:.1f}km/h); reclassified as Defensive_Clearance."
            ),
            "changed": True,
        }

    # DK-W5: Non-corner Set_Piece_Preparation / Stoppage with sustained open-play ball motion
    if (
        act in ("Set_Piece_Preparation", "Ball_Out_or_Stoppage")
        and not wkin["any_corner"]
        and wkin["med_ball_spd_ms"] >= 4.0
        and wkin["net_disp_m"] >= 12.0
    ):
        verified = "Tackle_or_Duel" if wkin["max_player_speed_kmh"] >= 18.0 else "Pass"
        return {
            "verified_activity": verified,
            "rule_id": "DK-W5",
            "reason": (
                f"Ball in continuous active motion outside corner (med={wkin['med_ball_spd_ms']:.1f}m/s, "
                f"net={wkin['net_disp_m']:.1f}m); reclassified from {act} to {verified}."
            ),
            "changed": True,
        }

    # DK-W6: Active-play sprint violation inside Set_Piece_Preparation
    if (
        act == "Set_Piece_Preparation"
        and wkin["px_span"] >= 300.0
        and wkin["med_ball_spd_ms"] >= 3.0
        and wkin["sprint_frac"] >= 0.10
    ):
        return {
            "verified_activity": "Tackle_or_Duel",
            "rule_id": "DK-W6",
            "reason": (
                f"Set_Piece_Preparation contradicted by active kinematics (px_span={wkin['px_span']:.0f}px, "
                f"med={wkin['med_ball_spd_ms']:.1f}m/s, sprint_frac={wkin['sprint_frac']:.2f})."
            ),
            "changed": True,
        }

    return {
        "verified_activity": act,
        "rule_id": "DK-NONE",
        "reason": "Window event consistent with physical telemetry.",
        "changed": False,
    }


def apply_domain_knowledge_to_experiment(
    action_csv_path: str,
    event_csv_path: str,
    data_dir: str,
    condition_label: str = "Test_5_NeuroSymbolic",
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Run micro and macro Domain Knowledge verification on top of any VLM experiment CSV pair."""
    df_actions_in = pd.read_csv(action_csv_path)
    df_events_in = pd.read_csv(event_csv_path)

    with open(os.path.join(data_dir, "salient_roi_boxes.json"), "r", encoding="utf-8") as f:
        roi_actions = json.load(f)["actions"]

    # Cache telemetry per action_id
    telemetry_cache: dict[str, tuple[pd.DataFrame, pd.DataFrame, np.ndarray]] = {}
    for aid in df_actions_in["action_id"].tolist():
        bdf = pd.read_csv(os.path.join(data_dir, f"{aid}_ball_25fps.csv"))
        pdf = pd.read_csv(os.path.join(data_dir, f"{aid}_players_25fps.csv"))
        bxy = np.asarray(roi_actions[aid]["ball_xy_m"], dtype=float)
        telemetry_cache[aid] = (bdf, pdf, bxy)

    # 1) Verify micro-level windows sequentially per trace (case:concept:name)
    verified_event_rows: list[dict[str, Any]] = []
    micro_interventions: list[dict[str, Any]] = []

    for aid, grp in df_events_in.groupby("case:concept:name", sort=False):
        bdf, pdf, bxy = telemetry_cache[aid]
        prev_verified: str | None = None
        grp_sorted = grp.sort_values("window_idx")
        for _, row in grp_sorted.iterrows():
            wkin = compute_window_kinematics(
                bdf=bdf,
                pdf=pdf,
                ball_xy_m=bxy,
                start_s=float(row["window_start_s"]),
                end_s=float(row["window_end_s"]),
            )
            vlm_act = str(row["concept:name"]).strip()
            res = verify_window_event(vlm_act, wkin, prev_verified)
            new_row = row.to_dict()
            new_row["condition"] = condition_label
            new_row["vlm_original_activity"] = vlm_act
            new_row["concept:name"] = res["verified_activity"]
            new_row["dk_rule_id"] = res["rule_id"]
            new_row["dk_changed"] = bool(res["changed"])
            new_row["dk_reasoning"] = res["reason"]
            verified_event_rows.append(new_row)

            if res["changed"]:
                micro_interventions.append(
                    {
                        "action_id": aid,
                        "window_idx": int(row["window_idx"]),
                        "interval_s": f"{float(row['window_start_s']):.0f}-{float(row['window_end_s']):.0f}s",
                        "rule_id": res["rule_id"],
                        "from": vlm_act,
                        "to": res["verified_activity"],
                        "reason": res["reason"],
                    }
                )
            prev_verified = res["verified_activity"]

    df_events_out = pd.DataFrame(verified_event_rows)

    # 2) Verify macro-level actions using action kinematics + verified micro activities
    verified_action_rows: list[dict[str, Any]] = []
    macro_interventions: list[dict[str, Any]] = []

    for _, row in df_actions_in.iterrows():
        aid = str(row["action_id"])
        bdf, pdf, bxy = telemetry_cache[aid]
        kin = compute_action_kinematics(bdf, pdf, bxy)
        win_acts = df_events_out[df_events_out["case:concept:name"] == aid]["concept:name"].tolist()
        vlm_pred = str(row["qwen3_predicted_category"]).strip()
        mres = verify_macro_action(vlm_pred, kin, win_acts)

        new_row = row.to_dict()
        new_row["condition"] = condition_label
        new_row["vlm_original_category"] = vlm_pred
        new_row["qwen3_predicted_category"] = mres["verified_category"]
        new_row["exact_match"] = bool(mres["verified_category"] == str(row["expected_category"]).strip())
        new_row["dk_rule_id"] = mres["rule_id"]
        new_row["dk_changed"] = bool(mres["changed"])
        new_row["dk_reasoning"] = mres["reason"]
        verified_action_rows.append(new_row)

        if mres["changed"]:
            macro_interventions.append(
                {
                    "action_id": aid,
                    "rule_id": mres["rule_id"],
                    "from": vlm_pred,
                    "to": mres["verified_category"],
                    "reason": mres["reason"],
                }
            )

    df_actions_out = pd.DataFrame(verified_action_rows)

    n_actions = len(df_actions_out)
    vlm_acc = float((df_actions_in["qwen3_predicted_category"] == df_actions_in["expected_category"]).mean() * 100.0) if n_actions else 0.0
    dk_acc = float(df_actions_out["exact_match"].mean() * 100.0) if n_actions else 0.0

    audit = {
        "condition": condition_label,
        "n_actions": int(n_actions),
        "n_windows": int(len(df_events_out)),
        "vlm_macro_accuracy_pct": round(vlm_acc, 2),
        "dk_macro_accuracy_pct": round(dk_acc, 2),
        "macro_overrides": int(len(macro_interventions)),
        "micro_overrides": int(len(micro_interventions)),
        "macro_interventions": macro_interventions,
        "micro_interventions": micro_interventions,
        "activity_distribution": {str(k): int(v) for k, v in df_events_out["concept:name"].value_counts().items()},
    }
    return df_actions_out, df_events_out, audit


def export_ieee_xes(df_events: pd.DataFrame, out_path: str) -> None:
    """Export the verified event log to valid IEEE XES 1.0 XML format."""
    root = ET.Element(
        "log",
        attrib={
            "xes.version": "1.0",
            "xes.features": "nested-attributes",
            "openxes.version": "1.0RC7",
        },
    )
    ET.SubElement(root, "extension", attrib={"name": "Concept", "prefix": "concept", "uri": "http://www.xes-standard.org/concept.xesext"})
    ET.SubElement(root, "extension", attrib={"name": "Time", "prefix": "time", "uri": "http://www.xes-standard.org/time.xesext"})
    ET.SubElement(root, "extension", attrib={"name": "Lifecycle", "prefix": "lifecycle", "uri": "http://www.xes-standard.org/lifecycle.xesext"})

    g_trace = ET.SubElement(root, "global", attrib={"scope": "trace"})
    ET.SubElement(g_trace, "string", attrib={"key": "concept:name", "value": "DEFAULT"})
    g_event = ET.SubElement(root, "global", attrib={"scope": "event"})
    ET.SubElement(g_event, "string", attrib={"key": "concept:name", "value": "DEFAULT"})
    ET.SubElement(g_event, "date", attrib={"key": "time:timestamp", "value": "2013-11-28T19:00:00.000+00:00"})

    for aid, grp in df_events.groupby("case:concept:name", sort=False):
        trace = ET.SubElement(root, "trace")
        ET.SubElement(trace, "string", attrib={"key": "concept:name", "value": str(aid)})
        for _, row in grp.sort_values("window_idx").iterrows():
            ev = ET.SubElement(trace, "event")
            ET.SubElement(ev, "string", attrib={"key": "concept:name", "value": str(row["concept:name"])})
            ts_raw = str(row["time:timestamp"]).strip()
            try:
                ts_iso = datetime.strptime(ts_raw, "%Y-%m-%d %H:%M:%S").strftime("%Y-%m-%dT%H:%M:%S.000+00:00")
            except ValueError:
                ts_iso = ts_raw.replace(" ", "T")
                if "Z" not in ts_iso and "+" not in ts_iso:
                    ts_iso += "+00:00"
            ET.SubElement(ev, "date", attrib={"key": "time:timestamp", "value": ts_iso})
            ET.SubElement(ev, "string", attrib={"key": "lifecycle:transition", "value": "complete"})
            if "vlm_original_activity" in row:
                ET.SubElement(ev, "string", attrib={"key": "vlm:original_activity", "value": str(row["vlm_original_activity"])})
            if "dk_rule_id" in row:
                ET.SubElement(ev, "string", attrib={"key": "dk:rule_id", "value": str(row["dk_rule_id"])})
            if "dk_changed" in row:
                ET.SubElement(ev, "boolean", attrib={"key": "dk:verified", "value": "true" if bool(row["dk_changed"]) else "false"})

    tree = ET.ElementTree(root)
    ET.indent(tree, space="  ")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    tree.write(out_path, encoding="utf-8", xml_declaration=True)
