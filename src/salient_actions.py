"""
Modulo per l'estrazione e il Visual Prompting multi-agente (palla + calciatori)
di azioni salienti continue da 30-60 secondi dal dataset Alfheim (video panoramico,
ball tracking a 25fps e sensori indossabili ZXY a 20Hz).
"""

import glob
import json
import os
import shutil
import subprocess
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

from .config import PITCH_LENGTH_M, PITCH_WIDTH_M, VIDEO_HEIGHT_PX, VIDEO_WIDTH_PX
from .pitch_projection import PitchProjector

FPS_VIDEO: float = 25.0
VIDEO_OUT_SIZE: Tuple[int, int] = (1280, 576)
TRAIL_FRAMES_VIDEO: int = 50      # 2.0 secondi di scia animata
TRAIL_FRAMES_KEYFRAME: int = 75   # 3.0 secondi di scia sugli storyboard
SPRINT_LABEL_KMH: float = 18.0

# Tavolozza BGR ad alto contrasto distinta per gli ID dei calciatori attivi
PLAYER_COLORS_BGR: Dict[int, Tuple[int, int, int]] = {
    1: (255, 220, 60),    # Ciano brillante
    2: (255, 130, 255),   # Magenta chiaro
    4: (80, 255, 120),    # Verde lime
    5: (255, 255, 100),   # Azzurro ghiaccio
    6: (100, 220, 255),   # Giallo oro
    7: (200, 180, 255),   # Rosa pastello
    8: (255, 160, 80),    # Blu elettrico
    9: (140, 255, 220),   # Verde menta
    10: (255, 200, 160),  # Lavanda
    11: (90, 255, 255),   # Giallo limone
    12: (240, 120, 200),  # Viola acceso
    14: (160, 255, 170),  # Verde chiaro
}

# Le 5 azioni salienti selezionate dal primo tempo (durata 36-48 secondi ciascuna)
SALIENT_ACTIONS_5: List[Dict[str, Any]] = [
    {
        "action_id": "action_01_defensive_pressure_clearance",
        "title": "Azione 01: Pressione Difensiva e Rilancio Liberatorio",
        "category": "Defensive_Action",
        "start_clip": 63,
        "end_clip": 74,
        "duration_s": 36.0,
        "time_range": "19:07:03 - 19:07:39",
        "description": (
            "Pressione offensiva del Tottenham nell'area destra del Tromso "
            "con 7-8 difensori schierati e lungo rilancio liberatorio fino a centrocampo."
        ),
    },
    {
        "action_id": "action_02_midfield_duels_contrasti",
        "title": "Azione 02: Contrasti e Duelli ad Alta Intensita",
        "category": "High_Intensity_Duels",
        "start_clip": 152,
        "end_clip": 163,
        "duration_s": 36.0,
        "time_range": "19:11:30 - 19:12:06",
        "description": (
            "Sequenza serrata di contrasti e duelli a centrocampo e sulla fascia destra "
            "con continue inversioni di traiettoria della palla e scatti oltre 22 km/h."
        ),
    },
    {
        "action_id": "action_03_defensive_corner_scramble",
        "title": "Azione 03: Calcio d'Angolo Difensivo e Mischia in Area",
        "category": "Corner_Kick_Defensive_Scramble",
        "start_clip": 198,
        "end_clip": 209,
        "duration_s": 36.0,
        "time_range": "19:13:48 - 19:14:24",
        "description": (
            "Calcio d'angolo dalla bandierina superiore destra con tutti i 9 giocatori del Tromso "
            "raccolti nella propria area di rigore, battuta, contrasto aereo e mischia sotto porta."
        ),
    },
    {
        "action_id": "action_04_box_to_box_counterattack",
        "title": "Azione 04: Contropiede Veloce Box-to-Box",
        "category": "Counterattack_Goal_Threat",
        "start_clip": 536,
        "end_clip": 551,
        "duration_s": 48.0,
        "time_range": "19:30:42 - 19:31:30",
        "description": (
            "Transizione rapida lungo l'intero campo dall'area sinistra fino all'area di rigore "
            "del Tromso con picco di sprint collettivi oltre 22 km/h."
        ),
    },
    {
        "action_id": "action_05_offensive_corner_goal_chance",
        "title": "Azione 05: Calcio d'Angolo Offensivo e Occasione da Gol",
        "category": "Corner_Kick_Offensive_Goal_Chance",
        "start_clip": 720,
        "end_clip": 734,
        "duration_s": 45.0,
        "time_range": "19:39:54 - 19:40:39",
        "description": (
            "Calcio d'angolo offensivo del Tromso dalla bandierina superiore sinistra con 6 giocatori "
            "in area Tottenham, traversone davanti alla porta e ribattuta al limite dell'area."
        ),
    },
]


def _get_player_color(player_id: int) -> Tuple[int, int, int]:
    return PLAYER_COLORS_BGR.get(player_id, (200, 230, 255))


def _epoch_to_iso(epoch_val: float) -> str:
    return datetime.fromtimestamp(epoch_val, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S.%f")[:-4]


def _build_ball_sequence(
    start_clip: int,
    end_clip: int,
    pano_dir: str,
    track_dir: str,
) -> Tuple[List[Tuple[str, int]], pd.DataFrame]:
    """
    Costruisce la sequenza temporale del ball tracking senza mantenere i fotogrammi in RAM.
    Ritorna l'elenco (v_path, n_frames) per ciascuna clip e il DataFrame della palla a 25fps.
    """
    clip_specs: List[Tuple[str, int]] = []
    ball_rows: List[Dict[str, Any]] = []
    global_idx = 0

    for cid in range(start_clip, end_clip + 1):
        v_matches = sorted(glob.glob(os.path.join(pano_dir, f"{cid:04d}_*.h264")))
        t_matches = sorted(glob.glob(os.path.join(track_dir, f"{cid:04d}_*_track.txt")))
        if not v_matches or not t_matches:
            raise FileNotFoundError(
                f"Clip {cid:04d} mancante in '{pano_dir}' o '{track_dir}'."
            )

        v_path = v_matches[0]
        t_path = t_matches[0]
        clip_t0 = PitchProjector.parse_clip_start_epoch(v_path)

        trk = np.loadtxt(t_path)
        if trk.ndim == 1:
            trk = trk[None, :]

        n_frames = len(trk)
        clip_specs.append((v_path, n_frames))
        for local_i in range(n_frames):
            ep = clip_t0 + (local_i / FPS_VIDEO)
            ball_rows.append({
                "frame_idx": global_idx,
                "clip_id": f"{cid:04d}",
                "epoch": ep,
                "timestamp_iso": _epoch_to_iso(ep),
                "ball_x_px": float(trk[local_i, 1]),
                "ball_y_px": float(trk[local_i, 2]),
            })
            global_idx += 1

    ball_df = pd.DataFrame(ball_rows)
    return clip_specs, ball_df


def _attach_ball_player_proximity(
    ball_df: pd.DataFrame,
    players_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Calcola frame per frame la distanza pixel tra ciascun calciatore attivo e la palla,
    arricchendo ball_df con closest_player_id e closest_player_dist_px.
    """
    b_out = ball_df.copy()
    if players_df.empty:
        b_out["closest_player_id"] = -1
        b_out["closest_player_dist_px"] = np.nan
        p_out = players_df.copy()
        p_out["dist_to_ball_px"] = np.nan
        return b_out, p_out

    merged = players_df.merge(
        b_out[["frame_idx", "clip_id", "timestamp_iso", "ball_x_px", "ball_y_px"]],
        on="frame_idx",
        how="left",
    )
    merged["dist_to_ball_px"] = np.round(
        np.hypot(merged["u_px"] - merged["ball_x_px"], merged["v_px"] - merged["ball_y_px"]),
        1,
    )

    idx_min = merged.groupby("frame_idx")["dist_to_ball_px"].idxmin()
    closest = merged.loc[idx_min, ["frame_idx", "player_id", "dist_to_ball_px"]].rename(
        columns={"player_id": "closest_player_id", "dist_to_ball_px": "closest_player_dist_px"}
    )
    b_out = b_out.merge(closest, on="frame_idx", how="left")
    b_out["closest_player_id"] = b_out["closest_player_id"].fillna(-1).astype(int)

    p_cols = [
        "frame_idx", "clip_id", "timestamp_iso", "player_id",
        "x_m", "y_m", "u_px", "v_px", "speed_kmh", "dist_to_ball_px",
    ]
    return b_out, merged[p_cols].copy()


def _draw_tactical_minimap(
    canvas: np.ndarray,
    frame_players: pd.DataFrame,
    trail_players: pd.DataFrame,
    ball_row: pd.Series,
    projector: PitchProjector,
    margin_right: int = 16,
    margin_bottom: int = 16,
    map_w: int = 252,
    map_h: int = 164,
) -> None:
    """
    Disegna in basso a destra una mini-mappa tattica 2D del campo (105m x 68m)
    con le scie metriche dei calciatori attivi e la stima posizionale della palla.
    """
    h_can, w_can = canvas.shape[:2]
    x0 = w_can - map_w - margin_right
    y0 = h_can - map_h - margin_bottom
    if x0 < 0 or y0 < 0:
        return

    overlay = canvas[y0:y0 + map_h, x0:x0 + map_w].copy()
    cv2.rectangle(overlay, (0, 0), (map_w - 1, map_h - 1), (22, 65, 28), -1)
    cv2.addWeighted(overlay, 0.78, canvas[y0:y0 + map_h, x0:x0 + map_w], 0.22, 0, canvas[y0:y0 + map_h, x0:x0 + map_w])

    def m2map(xm: float, ym: float) -> Tuple[int, int]:
        px = x0 + 6 + int(round((xm / PITCH_LENGTH_M) * (map_w - 12)))
        py = y0 + 6 + int(round((ym / PITCH_WIDTH_M) * (map_h - 12)))
        return px, py

    # Linee del campo in miniatura
    cv2.rectangle(canvas, (x0, y0), (x0 + map_w - 1, y0 + map_h - 1), (210, 210, 210), 1)
    tl, br = m2map(0.0, 0.0), m2map(105.0, 68.0)
    cv2.rectangle(canvas, tl, br, (200, 220, 200), 1)
    cv2.line(canvas, m2map(52.5, 0.0), m2map(52.5, 68.0), (200, 220, 200), 1)
    cv2.circle(canvas, m2map(52.5, 34.0), int(round(9.15 / PITCH_LENGTH_M * (map_w - 12))), (200, 220, 200), 1)
    cv2.rectangle(canvas, m2map(0.0, 13.84), m2map(16.5, 54.16), (200, 220, 200), 1)
    cv2.rectangle(canvas, m2map(88.5, 13.84), m2map(105.0, 54.16), (200, 220, 200), 1)

    # Scie dei calciatori in metri
    if not trail_players.empty:
        for pid, grp in trail_players.groupby("player_id"):
            col = _get_player_color(int(pid))
            pts = np.array([m2map(r.x_m, r.y_m) for r in grp.itertuples()], dtype=np.int32).reshape((-1, 1, 2))
            if len(pts) >= 2:
                cv2.polylines(canvas, [pts], False, col, 1, cv2.LINE_AA)

    closest_pid = int(ball_row["closest_player_id"])
    for r in frame_players.itertuples():
        pid = int(r.player_id)
        col = _get_player_color(pid)
        pt = m2map(r.x_m, r.y_m)
        cv2.circle(canvas, pt, 4 if pid != closest_pid else 5, col, -1)
        if pid == closest_pid:
            cv2.circle(canvas, pt, 7, (0, 0, 255), 1)

    # Stima posizione campo della palla sul campo 2D
    bm = projector.unproject(np.array([ball_row["ball_x_px"], ball_row["ball_y_px"]]))
    b_map = m2map(float(bm[0]), float(bm[1]))
    cv2.circle(canvas, b_map, 4, (0, 140, 255), -1, cv2.LINE_AA)
    cv2.circle(canvas, b_map, 6, (255, 255, 255), 1, cv2.LINE_AA)

    cv2.putText(
        canvas,
        f"Tactical Map (105x68m) | Ball~({bm[0]:.0f}m,{bm[1]:.0f}m)",
        (x0 + 4, y0 - 5),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.37,
        (230, 230, 230),
        1,
        cv2.LINE_AA,
    )


def _render_joint_overlay(
    raw_frame: np.ndarray,
    frame_idx: int,
    ball_df: pd.DataFrame,
    players_df: pd.DataFrame,
    projector: PitchProjector,
    action_meta: Dict[str, Any],
    trail_len: int,
    crop_bbox: Optional[Tuple[int, int, int, int]] = None,
    target_size: Tuple[int, int] = VIDEO_OUT_SIZE,
    panel_tag: Optional[str] = None,
    neutral_hud: bool = False,
) -> np.ndarray:
    """
    Esegue il rendering del frame annotato combinato (traiettoria palla + traiettorie/ID giocatori)
    in scala sullo spazio target scelto (panorama intero per video oppure ROI dinamica per storyboard).
    """
    if crop_bbox is None:
        ox, oy, x2, y2 = 0, 0, VIDEO_WIDTH_PX, VIDEO_HEIGHT_PX
        canvas = cv2.resize(raw_frame, target_size, interpolation=cv2.INTER_AREA)
    else:
        ox, oy, x2, y2 = crop_bbox
        crop = raw_frame[oy:y2, ox:x2]
        canvas = cv2.resize(crop, target_size, interpolation=cv2.INTER_LINEAR)

    sx = target_size[0] / float(x2 - ox)
    sy = target_size[1] / float(y2 - oy)

    def to_canvas(ux: float, vy: float) -> Tuple[int, int]:
        return int(round((ux - ox) * sx)), int(round((vy - oy) * sy))

    start_idx = max(0, frame_idx - trail_len + 1)
    ball_win = ball_df[(ball_df["frame_idx"] >= start_idx) & (ball_df["frame_idx"] <= frame_idx)]
    play_win = players_df[(players_df["frame_idx"] >= start_idx) & (players_df["frame_idx"] <= frame_idx)]
    play_now = players_df[players_df["frame_idx"] == frame_idx]

    ball_now = ball_df.iloc[frame_idx]
    closest_pid = int(ball_now["closest_player_id"])

    # 1. Traiettorie dei calciatori attivi del Tromso IL
    if not play_win.empty:
        for pid, grp in play_win.groupby("player_id"):
            pid_int = int(pid)
            col = _get_player_color(pid_int)
            pts = np.array([to_canvas(r.u_px, r.v_px) for r in grp.itertuples()], dtype=np.int32).reshape((-1, 1, 2))
            if len(pts) >= 2:
                cv2.polylines(canvas, [pts], isClosed=False, color=col, thickness=2, lineType=cv2.LINE_AA)

    # 2. Marcatori e badge correnti dei calciatori
    for r in play_now.itertuples():
        pid = int(r.player_id)
        col = _get_player_color(pid)
        pt = to_canvas(r.u_px, r.v_px)
        cv2.circle(canvas, pt, 8, col, 2, cv2.LINE_AA)
        if pid == closest_pid:
            cv2.circle(canvas, pt, 13, (0, 0, 255), 2, cv2.LINE_AA)
        tag = f"P{pid} {r.speed_kmh:.0f}km/h" if r.speed_kmh >= SPRINT_LABEL_KMH else f"P{pid}"
        cv2.putText(
            canvas,
            tag,
            (pt[0] + 10, pt[1] - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (0, 0, 0),
            3,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            tag,
            (pt[0] + 10, pt[1] - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            col,
            1,
            cv2.LINE_AA,
        )

    # 3. Scia della palla (arancione), inizio finestra (verde) e posizione attuale (rosso)
    if len(ball_win) >= 2:
        b_pts = np.array([to_canvas(r.ball_x_px, r.ball_y_px) for r in ball_win.itertuples()], dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(canvas, [b_pts], isClosed=False, color=(0, 140, 255), thickness=3, lineType=cv2.LINE_AA)
        b_start = to_canvas(ball_win.iloc[0]["ball_x_px"], ball_win.iloc[0]["ball_y_px"])
        cv2.circle(canvas, b_start, 6, (0, 230, 0), -1, cv2.LINE_AA)

    b_cur = to_canvas(ball_now["ball_x_px"], ball_now["ball_y_px"])
    cv2.circle(canvas, b_cur, 7, (0, 0, 255), -1, cv2.LINE_AA)
    cv2.circle(canvas, b_cur, 11, (255, 255, 255), 2, cv2.LINE_AA)

    # 4. Barra HUD superiore compatta
    cv2.rectangle(canvas, (0, 0), (target_size[0], 34), (15, 18, 22), -1)
    t_sec = frame_idx / FPS_VIDEO
    if panel_tag:
        hud = (
            f"{panel_tag} | t={t_sec:4.1f}s (Clip {ball_now['clip_id']}) | "
            f"Nearest: P{closest_pid} ({ball_now['closest_player_dist_px']:.0f}px)"
        )
    elif neutral_hud:
        hud = (
            f"Action ROI | t={t_sec:4.1f}s / {len(ball_df)/FPS_VIDEO:.1f}s "
            f"(Clip {ball_now['clip_id']}) | Nearest Tromso: P{closest_pid} "
            f"({ball_now['closest_player_dist_px']:.0f}px)"
        )
    else:
        hud = (
            f"{action_meta['title']} [{action_meta['category']}] | "
            f"t={t_sec:4.1f}s / {len(ball_df)/FPS_VIDEO:.1f}s (Clip {ball_now['clip_id']}) | "
            f"Nearest Tromso: P{closest_pid}"
        )
    cv2.putText(canvas, hud, (12, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (245, 245, 245), 1, cv2.LINE_AA)

    # Legenda compatta in basso a sinistra
    cv2.rectangle(canvas, (10, target_size[1] - 30), (470, target_size[1] - 8), (15, 18, 22), -1)
    cv2.putText(
        canvas,
        "Orange/Red: Ball Trail | Colored Lines/IDs: Tromso Players (20Hz ZXY)",
        (16, target_size[1] - 14),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.39,
        (230, 230, 230),
        1,
        cv2.LINE_AA,
    )

    # 5. Mini-mappa tattica 2D
    _draw_tactical_minimap(
        canvas,
        play_now,
        play_win,
        ball_now,
        projector,
        map_w=236 if target_size[0] >= 1200 else 200,
        map_h=152 if target_size[0] >= 1200 else 130,
    )
    return canvas


def _compute_window_roi(
    frame_idx: int,
    ball_df: pd.DataFrame,
    players_df: pd.DataFrame,
    trail_len: int = TRAIL_FRAMES_KEYFRAME,
    min_w: int = 1900,
    min_h: int = 855,
) -> Tuple[int, int, int, int]:
    """
    Calcola una ROI panoramica a rapporto fisso (~2.22:1) centrata sulla finestra recente
    di palla e giocatori vicini, garantendo contesto tattico leggibile nello storyboard.
    """
    start_idx = max(0, frame_idx - trail_len + 1)
    b_win = ball_df[(ball_df["frame_idx"] >= start_idx) & (ball_df["frame_idx"] <= frame_idx)]
    xs = list(b_win["ball_x_px"].values)
    ys = list(b_win["ball_y_px"].values)

    p_win = players_df[
        (players_df["frame_idx"] >= start_idx)
        & (players_df["frame_idx"] <= frame_idx)
        & (players_df["dist_to_ball_px"] <= 950.0)
    ]
    if not p_win.empty:
        xs.extend(p_win["u_px"].values.tolist())
        ys.extend(p_win["v_px"].values.tolist())

    x_min, x_max = min(xs) - 220.0, max(xs) + 220.0
    y_min, y_max = min(ys) - 160.0, max(ys) + 160.0

    aspect = 960.0 / 432.0
    span_w = max(min_w, x_max - x_min)
    span_h = max(min_h, y_max - y_min)
    if span_w / span_h > aspect:
        span_h = span_w / aspect
    else:
        span_w = span_h * aspect

    span_w = min(span_w, float(VIDEO_WIDTH_PX))
    span_h = min(span_h, float(VIDEO_HEIGHT_PX))

    cx = 0.5 * (x_min + x_max)
    cy = 0.5 * (y_min + y_max)
    x1 = int(round(np.clip(cx - span_w / 2.0, 0.0, VIDEO_WIDTH_PX - span_w)))
    y1 = int(round(np.clip(cy - span_h / 2.0, 0.0, VIDEO_HEIGHT_PX - span_h)))
    x2 = int(round(min(float(VIDEO_WIDTH_PX), x1 + span_w)))
    y2 = int(round(min(float(VIDEO_HEIGHT_PX), y1 + span_h)))
    return x1, y1, x2, y2


def _open_ffmpeg_writer(out_mp4: str, crf: int = 25) -> subprocess.Popen:
    """Apre una pipe ffmpeg per codifica H.264 da frame BGR24 a VIDEO_OUT_SIZE."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("Eseguibile ffmpeg non trovato nel PATH di sistema.")
    w_out, h_out = VIDEO_OUT_SIZE
    cmd = [
        ffmpeg_bin,
        "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-pix_fmt", "bgr24",
        "-s", f"{w_out}x{h_out}",
        "-r", f"{FPS_VIDEO:.1f}",
        "-i", "-",
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", str(crf),
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        out_mp4,
    ]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def _close_ffmpeg_writer(proc: subprocess.Popen) -> None:
    """Chiude stdin della pipe ffmpeg e verifica il codice di uscita."""
    if proc.stdin is not None and not proc.stdin.closed:
        proc.stdin.close()
    stderr_bytes = proc.stderr.read() if proc.stderr else b""
    ret_code = proc.wait()
    if ret_code != 0:
        raise RuntimeError(
            f"ffmpeg ha restituito codice {ret_code}: {stderr_bytes.decode(errors='ignore')[-500:]}"
        )


def encode_raw_salient_video(
    clip_specs: List[Tuple[str, int]],
    out_mp4: str,
) -> str:
    """
    Codifica in streaming il video continuo H.264 dell'azione saliente ridimensionato a 1280x576
    senza alcun overlay o marcatore visivo (baseline senza visual prompting).
    """
    proc = _open_ffmpeg_writer(out_mp4, crf=24)
    assert proc.stdin is not None
    try:
        for v_path, n_expected in clip_specs:
            cap = cv2.VideoCapture(v_path)
            local_i = 0
            while local_i < n_expected and cap.isOpened():
                ret, raw_frame = cap.read()
                if not ret:
                    break
                resized = cv2.resize(raw_frame, VIDEO_OUT_SIZE, interpolation=cv2.INTER_AREA)
                proc.stdin.write(resized.tobytes())
                local_i += 1
            cap.release()
    finally:
        if proc.stdin is not None and not proc.stdin.closed:
            proc.stdin.close()
    _close_ffmpeg_writer(proc)
    return out_mp4


def _stream_render_action(
    clip_specs: List[Tuple[str, int]],
    ball_df: pd.DataFrame,
    players_df: pd.DataFrame,
    projector: PitchProjector,
    action_meta: Dict[str, Any],
    out_jpg: str,
    out_mp4: Optional[str],
) -> None:
    """
    Esegue in streaming frame-per-frame (a basso consumo di RAM) sia lo storyboard 2x2
    dei keyframe ad alta risoluzione sia la codifica H.264 del video continuo annotato.
    """
    n_tot = len(ball_df)
    ratios = [0.20, 0.45, 0.70, 0.90]
    kf_indices: List[int] = [min(n_tot - 1, max(0, int(round(r * (n_tot - 1))))) for r in ratios]
    kf_map: Dict[int, str] = {idx: f"Keyframe {int(r * 100)}%" for idx, r in zip(kf_indices, ratios)}
    kf_panels: Dict[int, np.ndarray] = {}

    proc = _open_ffmpeg_writer(out_mp4, crf=25) if out_mp4 is not None else None
    global_idx = 0
    try:
        for v_path, n_expected in clip_specs:
            cap = cv2.VideoCapture(v_path)
            local_i = 0
            while local_i < n_expected and cap.isOpened():
                ret, raw_frame = cap.read()
                if not ret:
                    break

                if global_idx in kf_map:
                    bbox = _compute_window_roi(
                        global_idx, ball_df, players_df, trail_len=TRAIL_FRAMES_KEYFRAME
                    )
                    kf_panels[global_idx] = _render_joint_overlay(
                        raw_frame=raw_frame,
                        frame_idx=global_idx,
                        ball_df=ball_df,
                        players_df=players_df,
                        projector=projector,
                        action_meta=action_meta,
                        trail_len=TRAIL_FRAMES_KEYFRAME,
                        crop_bbox=bbox,
                        target_size=(960, 432),
                        panel_tag=kf_map[global_idx],
                    )

                if proc is not None and proc.stdin is not None:
                    rendered = _render_joint_overlay(
                        raw_frame=raw_frame,
                        frame_idx=global_idx,
                        ball_df=ball_df,
                        players_df=players_df,
                        projector=projector,
                        action_meta=action_meta,
                        trail_len=TRAIL_FRAMES_VIDEO,
                        crop_bbox=None,
                        target_size=VIDEO_OUT_SIZE,
                    )
                    proc.stdin.write(rendered.tobytes())

                local_i += 1
                global_idx += 1
            cap.release()
    finally:
        if proc is not None and proc.stdin is not None and not proc.stdin.closed:
            proc.stdin.close()

    if proc is not None:
        _close_ffmpeg_writer(proc)

    ordered_panels = [kf_panels[idx] for idx in kf_indices if idx in kf_panels]
    if len(ordered_panels) == 4:
        grid = np.vstack([
            np.hstack([ordered_panels[0], ordered_panels[1]]),
            np.hstack([ordered_panels[2], ordered_panels[3]]),
        ])
        header = np.zeros((46, grid.shape[1], 3), dtype=np.uint8)
        header[:] = (18, 22, 28)
        cv2.putText(
            header,
            f"{action_meta['title']} ({action_meta['time_range']}, {action_meta['duration_s']:.0f}s) - Joint Ball + Player Visual Prompting",
            (18, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.72,
            (0, 230, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.imwrite(out_jpg, np.vstack([header, grid]), [int(cv2.IMWRITE_JPEG_QUALITY), 92])


def _compute_action_summary(
    action_meta: Dict[str, Any],
    ball_df: pd.DataFrame,
    players_df: pd.DataFrame,
    outputs: Dict[str, str],
) -> Dict[str, Any]:
    """Calcola statistiche aggregate per il catalogo delle azioni salienti."""
    bx, by = ball_df["ball_x_px"].values, ball_df["ball_y_px"].values
    ball_total_path = float(np.hypot(np.diff(bx), np.diff(by)).sum()) if len(bx) > 1 else 0.0
    ball_net_disp = float(np.hypot(bx[-1] - bx[0], by[-1] - by[0])) if len(bx) > 1 else 0.0

    player_summaries: List[Dict[str, Any]] = []
    if not players_df.empty:
        for pid, grp in players_df.groupby("player_id"):
            dx_m = np.diff(grp["x_m"].values)
            dy_m = np.diff(grp["y_m"].values)
            dist_m = float(np.hypot(dx_m, dy_m).sum()) if len(dx_m) > 0 else 0.0
            max_spd = float(grp["speed_kmh"].max())
            min_ball_dist = float(grp["dist_to_ball_px"].min())
            frames_closest = int((ball_df["closest_player_id"] == int(pid)).sum())
            player_summaries.append({
                "player_id": int(pid),
                "distance_covered_m": round(dist_m, 1),
                "max_speed_kmh": round(max_spd, 1),
                "min_ball_dist_px": round(min_ball_dist, 1),
                "frames_closest_to_ball": frames_closest,
            })
        player_summaries.sort(key=lambda d: d["frames_closest_to_ball"], reverse=True)

    return {
        "action_id": action_meta["action_id"],
        "title": action_meta["title"],
        "category": action_meta["category"],
        "clip_range": [action_meta["start_clip"], action_meta["end_clip"]],
        "time_range": action_meta["time_range"],
        "description": action_meta["description"],
        "total_frames": int(len(ball_df)),
        "duration_s": round(len(ball_df) / FPS_VIDEO, 2),
        "active_players_tracked": [p["player_id"] for p in player_summaries],
        "ball_total_path_px": round(ball_total_path, 1),
        "ball_net_displacement_px": round(ball_net_disp, 1),
        "top_involved_players": player_summaries[:4],
        "player_metrics": player_summaries,
        "files": outputs,
    }


def extract_and_map_salient_actions(
    repo_root: str,
    raw_dir: str,
    action_ids: Optional[List[str]] = None,
    generate_video: bool = True,
    with_raw_video: bool = False,
) -> Dict[str, Any]:
    """
    Esegue la calibrazione e genera dati sincronizzati a 25fps, storyboard keyframe
    e video annotati H.264 per le 5 azioni salienti selezionate.
    Se with_raw_video=True genera anche i rispettivi video puliti (*_raw.mp4).
    """
    pano_dir = os.path.join(raw_dir, "pano")
    track_dir = os.path.join(raw_dir, "Balltrack", "track")
    sensor_csv = os.path.join(raw_dir, "2013-11-28_tromso_tottenham.csv")

    data_out_dir = os.path.join(repo_root, "data", "salient_actions")
    res_out_dir = os.path.join(repo_root, "results", "salient_actions")
    os.makedirs(data_out_dir, exist_ok=True)
    os.makedirs(res_out_dir, exist_ok=True)

    projector = PitchProjector()

    # 1. Immagine di verifica calibrazione su clip 0000
    v0_matches = sorted(glob.glob(os.path.join(pano_dir, "0000_*.h264")))
    calib_img_path = os.path.join(res_out_dir, "calibration_check_clip0000.jpg")
    if v0_matches:
        cap = cv2.VideoCapture(v0_matches[0])
        ret, frame0 = cap.read()
        cap.release()
        if ret:
            t0_ep = projector.parse_clip_start_epoch(v0_matches[0])
            s0 = projector.load_window_sensors(sensor_csv, t0_ep - 1.0, t0_ep + 3.0)
            projector.save_calibration_check(frame0, s0, t0_ep, calib_img_path)

    selected = [
        a for a in SALIENT_ACTIONS_5
        if action_ids is None or a["action_id"] in action_ids
    ]

    catalog_entries: List[Dict[str, Any]] = []
    for meta in selected:
        aid = meta["action_id"]
        print(f"\n[Salient Action] Elaborazione {aid} (clip {meta['start_clip']:04d}-{meta['end_clip']:04d})...")

        clip_specs, ball_raw = _build_ball_sequence(meta["start_clip"], meta["end_clip"], pano_dir, track_dir)
        ep_arr = ball_raw["epoch"].values
        s_win = projector.load_window_sensors(sensor_csv, float(ep_arr[0]), float(ep_arr[-1]), pad_seconds=2.5)
        players_raw = projector.interpolate_players_to_frames(s_win, ep_arr, active_only=True)
        ball_df, players_df = _attach_ball_player_proximity(ball_raw, players_raw)

        ball_csv = os.path.join(data_out_dir, f"{aid}_ball_25fps.csv")
        players_csv = os.path.join(data_out_dir, f"{aid}_players_25fps.csv")
        ball_export = ball_df[
            ["frame_idx", "clip_id", "timestamp_iso", "ball_x_px", "ball_y_px", "closest_player_id", "closest_player_dist_px"]
        ]
        ball_export.to_csv(ball_csv, index=False)
        players_df.to_csv(players_csv, index=False)

        keyframe_jpg = os.path.join(res_out_dir, f"{aid}_keyframes.jpg")
        out_mp4 = os.path.join(res_out_dir, f"{aid}_annotated.mp4") if generate_video else None
        _stream_render_action(clip_specs, ball_df, players_df, projector, meta, keyframe_jpg, out_mp4)

        outputs = {
            "ball_csv": os.path.relpath(ball_csv, repo_root).replace("\\", "/"),
            "players_csv": os.path.relpath(players_csv, repo_root).replace("\\", "/"),
            "keyframes_jpg": os.path.relpath(keyframe_jpg, repo_root).replace("\\", "/"),
        }
        if out_mp4 is not None:
            outputs["annotated_mp4"] = os.path.relpath(out_mp4, repo_root).replace("\\", "/")

        if with_raw_video:
            raw_mp4 = os.path.join(res_out_dir, f"{aid}_raw.mp4")
            encode_raw_salient_video(clip_specs, raw_mp4)
            outputs["raw_mp4"] = os.path.relpath(raw_mp4, repo_root).replace("\\", "/")

        summary = _compute_action_summary(meta, ball_df, players_df, outputs)
        catalog_entries.append(summary)
        print(
            f"  -> {summary['total_frames']} frame ({summary['duration_s']}s), "
            f"{len(summary['active_players_tracked'])} giocatori attivi: {summary['active_players_tracked']}"
        )

    catalog = {
        "dataset": "Alfheim (2013-11-28 Tromso IL vs Tottenham Hotspur - 1st Half)",
        "fps": FPS_VIDEO,
        "calibration_check": os.path.relpath(calib_img_path, repo_root).replace("\\", "/"),
        "actions_count": len(catalog_entries),
        "actions": catalog_entries,
    }
    catalog_path = os.path.join(data_out_dir, "salient_actions_catalog.json")
    with open(catalog_path, "w", encoding="utf-8") as f:
        json.dump(catalog, f, indent=4)

    return catalog


def generate_raw_salient_videos(
    repo_root: str,
    raw_dir: str,
    action_ids: Optional[List[str]] = None,
) -> Dict[str, str]:
    """
    Genera i video continui puliti (*_raw.mp4, senza marks) per le azioni salienti
    e aggiorna salient_actions_catalog.json aggiungendo 'raw_mp4' in 'files'.
    """
    pano_dir = os.path.join(raw_dir, "pano")
    track_dir = os.path.join(raw_dir, "Balltrack", "track")
    data_out_dir = os.path.join(repo_root, "data", "salient_actions")
    res_out_dir = os.path.join(repo_root, "results", "salient_actions")
    os.makedirs(res_out_dir, exist_ok=True)

    selected = [
        a for a in SALIENT_ACTIONS_5
        if action_ids is None or a["action_id"] in action_ids
    ]

    generated: Dict[str, str] = {}
    for meta in selected:
        aid = meta["action_id"]
        print(f"[Raw Video] Codifica {aid}_raw.mp4 (clip {meta['start_clip']:04d}-{meta['end_clip']:04d})...")
        clip_specs, _ = _build_ball_sequence(meta["start_clip"], meta["end_clip"], pano_dir, track_dir)
        raw_mp4 = os.path.join(res_out_dir, f"{aid}_raw.mp4")
        encode_raw_salient_video(clip_specs, raw_mp4)
        rel_path = os.path.relpath(raw_mp4, repo_root).replace("\\", "/")
        generated[aid] = rel_path
        print(f"  -> Salvato {rel_path}")

    catalog_path = os.path.join(data_out_dir, "salient_actions_catalog.json")
    if os.path.exists(catalog_path):
        with open(catalog_path, "r", encoding="utf-8") as f:
            catalog = json.load(f)
        for entry in catalog.get("actions", []):
            aid = entry.get("action_id")
            if aid in generated:
                entry.setdefault("files", {})["raw_mp4"] = generated[aid]
        with open(catalog_path, "w", encoding="utf-8") as f:
            json.dump(catalog, f, indent=4)

    return generated


def export_salient_roi_metadata(repo_root: str) -> str:
    """
    Esporta in formato JSON compatto per ciascuna delle 5 azioni salienti:
    - roi_boxes: lista [x1, y1, x2, y2] per frame (crop fluido della Dynamic Action ROI)
    - ball_xy_m: lista [x_m, y_m] stimata sul campo 105x68m per frame
    Consente di mappare direttamente i giocatori su *_roi_raw.mp4 senza ri-leggere i video 4K.
    """
    data_out_dir = os.path.join(repo_root, "data", "salient_actions")
    projector = PitchProjector()
    payload: Dict[str, Any] = {
        "fps": FPS_VIDEO,
        "video_out_size": list(VIDEO_OUT_SIZE),
        "pano_size": [VIDEO_WIDTH_PX, VIDEO_HEIGHT_PX],
        "actions": {},
    }

    for meta in SALIENT_ACTIONS_5:
        aid = meta["action_id"]
        ball_csv = os.path.join(data_out_dir, f"{aid}_ball_25fps.csv")
        players_csv = os.path.join(data_out_dir, f"{aid}_players_25fps.csv")
        if not os.path.exists(ball_csv) or not os.path.exists(players_csv):
            raise FileNotFoundError(f"CSV mancanti per {aid} in '{data_out_dir}'.")

        ball_df = pd.read_csv(ball_csv)
        players_df = pd.read_csv(players_csv)
        roi_boxes = compute_smooth_roi_boxes(ball_df, players_df)
        ball_uv = ball_df[["ball_x_px", "ball_y_px"]].values.astype(float)
        ball_m = projector.unproject(ball_uv, clamp=True)

        payload["actions"][aid] = {
            "total_frames": int(len(ball_df)),
            "roi_boxes": [[int(b[0]), int(b[1]), int(b[2]), int(b[3])] for b in roi_boxes],
            "ball_xy_m": [[round(float(m[0]), 1), round(float(m[1]), 1)] for m in ball_m],
        }

    out_json = os.path.join(data_out_dir, "salient_roi_boxes.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"))
    return out_json


def compute_smooth_roi_boxes(
    ball_df: pd.DataFrame,
    players_df: pd.DataFrame,
    roi_w: int = 1600,
    roi_h: int = 720,
    smooth_sigma: float = 18.0,
) -> List[Tuple[int, int, int, int]]:
    """
    Calcola la sequenza fluida di finestre di ritaglio dinamiche (Dynamic Action ROI)
    combinando posizione della palla (peso 0.75) e baricentro dei giocatori vicini entro 850px (peso 0.25),
    con smoothing gaussiano temporale e vincolo morbido di inclusione della palla.
    """
    n_frames = len(ball_df)
    bx = ball_df["ball_x_px"].values.astype(float)
    by = ball_df["ball_y_px"].values.astype(float)

    near = players_df[players_df["dist_to_ball_px"] <= 850.0] if not players_df.empty else players_df
    mean_u = near.groupby("frame_idx")["u_px"].mean() if not near.empty else pd.Series(dtype=float)
    mean_v = near.groupby("frame_idx")["v_px"].mean() if not near.empty else pd.Series(dtype=float)

    target_cx = np.empty(n_frames, dtype=float)
    target_cy = np.empty(n_frames, dtype=float)
    for i in range(n_frames):
        if i in mean_u.index:
            target_cx[i] = 0.75 * bx[i] + 0.25 * float(mean_u.loc[i])
            target_cy[i] = 0.75 * by[i] + 0.25 * float(mean_v.loc[i])
        else:
            target_cx[i] = bx[i]
            target_cy[i] = by[i]

    cx = gaussian_filter1d(target_cx, sigma=smooth_sigma, mode="nearest")
    cy = gaussian_filter1d(target_cy, sigma=smooth_sigma, mode="nearest")

    # Vincolo morbido per mantenere sempre visibile la palla entro margini di sicurezza
    margin_x = 180.0
    margin_y = 120.0
    half_w = roi_w / 2.0
    half_h = roi_h / 2.0
    for i in range(n_frames):
        cx[i] = np.clip(cx[i], bx[i] - (half_w - margin_x), bx[i] + (half_w - margin_x))
        cy[i] = np.clip(cy[i], by[i] - (half_h - margin_y), by[i] + (half_h - margin_y))

    cx = gaussian_filter1d(cx, sigma=3.0, mode="nearest")
    cy = gaussian_filter1d(cy, sigma=3.0, mode="nearest")

    boxes: List[Tuple[int, int, int, int]] = []
    for i in range(n_frames):
        x1 = int(round(np.clip(cx[i] - half_w, 0.0, float(VIDEO_WIDTH_PX - roi_w))))
        y1 = int(round(np.clip(cy[i] - half_h, 0.0, float(VIDEO_HEIGHT_PX - roi_h))))
        boxes.append((x1, y1, x1 + roi_w, y1 + roi_h))
    return boxes


def _stream_encode_roi_pair(
    clip_specs: List[Tuple[str, int]],
    ball_df: pd.DataFrame,
    players_df: pd.DataFrame,
    projector: PitchProjector,
    action_meta: Dict[str, Any],
    roi_boxes: List[Tuple[int, int, int, int]],
    out_roi_raw_mp4: str,
    out_roi_marks_mp4: str,
) -> None:
    """
    Codifica in un singolo passaggio streaming sui frame .h264 entrambi i video accoppiati:
    - *_roi_raw.mp4 (Dynamic Action ROI senza marks)
    - *_roi_marks.mp4 (identica ROI con Visual Prompting congiunto palla + giocatori, HUD neutro)
    """
    proc_raw = _open_ffmpeg_writer(out_roi_raw_mp4, crf=24)
    proc_marks = _open_ffmpeg_writer(out_roi_marks_mp4, crf=24)
    global_idx = 0
    try:
        for v_path, n_expected in clip_specs:
            cap = cv2.VideoCapture(v_path)
            local_i = 0
            while local_i < n_expected and cap.isOpened():
                ret, raw_frame = cap.read()
                if not ret:
                    break
                bbox = roi_boxes[min(global_idx, len(roi_boxes) - 1)]
                x1, y1, x2, y2 = bbox

                crop_raw = cv2.resize(raw_frame[y1:y2, x1:x2], VIDEO_OUT_SIZE, interpolation=cv2.INTER_LINEAR)
                if proc_raw.stdin is not None:
                    proc_raw.stdin.write(crop_raw.tobytes())

                crop_marks = _render_joint_overlay(
                    raw_frame=raw_frame,
                    frame_idx=global_idx,
                    ball_df=ball_df,
                    players_df=players_df,
                    projector=projector,
                    action_meta=action_meta,
                    trail_len=TRAIL_FRAMES_VIDEO,
                    crop_bbox=bbox,
                    target_size=VIDEO_OUT_SIZE,
                    neutral_hud=True,
                )
                if proc_marks.stdin is not None:
                    proc_marks.stdin.write(crop_marks.tobytes())

                local_i += 1
                global_idx += 1
            cap.release()
    finally:
        if proc_raw.stdin is not None and not proc_raw.stdin.closed:
            proc_raw.stdin.close()
        if proc_marks.stdin is not None and not proc_marks.stdin.closed:
            proc_marks.stdin.close()

    _close_ffmpeg_writer(proc_raw)
    _close_ffmpeg_writer(proc_marks)


def generate_ablation_roi_videos(
    repo_root: str,
    raw_dir: str,
    action_ids: Optional[List[str]] = None,
) -> Dict[str, Dict[str, str]]:
    """
    Genera per ciascuna azione saliente la coppia di video con Dynamic Action ROI:
    Test 2 (*_roi_raw.mp4) e Test 3 (*_roi_marks.mp4), leggendo le traiettorie
    gia' sincronizzate dai CSV in data/salient_actions/.
    """
    pano_dir = os.path.join(raw_dir, "pano")
    track_dir = os.path.join(raw_dir, "Balltrack", "track")
    data_out_dir = os.path.join(repo_root, "data", "salient_actions")
    res_out_dir = os.path.join(repo_root, "results", "salient_actions")
    os.makedirs(res_out_dir, exist_ok=True)

    projector = PitchProjector()
    selected = [
        a for a in SALIENT_ACTIONS_5
        if action_ids is None or a["action_id"] in action_ids
    ]

    generated: Dict[str, Dict[str, str]] = {}
    for meta in selected:
        aid = meta["action_id"]
        ball_csv = os.path.join(data_out_dir, f"{aid}_ball_25fps.csv")
        players_csv = os.path.join(data_out_dir, f"{aid}_players_25fps.csv")
        if not os.path.exists(ball_csv) or not os.path.exists(players_csv):
            raise FileNotFoundError(
                f"CSV sincronizzati mancanti per {aid}. Eseguire prima 'python run_salient_mapping.py --skip-video'."
            )

        ball_df = pd.read_csv(ball_csv)
        players_df = pd.read_csv(players_csv)
        clip_specs, _ = _build_ball_sequence(meta["start_clip"], meta["end_clip"], pano_dir, track_dir)
        roi_boxes = compute_smooth_roi_boxes(ball_df, players_df)

        out_raw = os.path.join(res_out_dir, f"{aid}_roi_raw.mp4")
        out_marks = os.path.join(res_out_dir, f"{aid}_roi_marks.mp4")
        print(f"[Ablation ROI] Codifica dual-stream {aid} ({len(ball_df)} frame)...")
        _stream_encode_roi_pair(
            clip_specs, ball_df, players_df, projector, meta, roi_boxes, out_raw, out_marks
        )

        rel_raw = os.path.relpath(out_raw, repo_root).replace("\\", "/")
        rel_marks = os.path.relpath(out_marks, repo_root).replace("\\", "/")
        generated[aid] = {"roi_raw_mp4": rel_raw, "roi_marks_mp4": rel_marks}
        print(f"  -> {rel_raw} | {rel_marks}")

    catalog_path = os.path.join(data_out_dir, "salient_actions_catalog.json")
    if os.path.exists(catalog_path):
        with open(catalog_path, "r", encoding="utf-8") as f:
            catalog = json.load(f)
        for entry in catalog.get("actions", []):
            aid = entry.get("action_id")
            if aid in generated:
                entry.setdefault("files", {}).update(generated[aid])
        with open(catalog_path, "w", encoding="utf-8") as f:
            json.dump(catalog, f, indent=4)

    return generated


def export_salient_roi_metadata(repo_root: str) -> str:
    """
    Esporta in formato JSON compatto per ciascuna delle 5 azioni salienti:
    - roi_boxes: lista [x1, y1, x2, y2] per frame (crop fluido della Dynamic Action ROI)
    - ball_xy_m: lista [x_m, y_m] stimata sul campo 105x68m per frame
    Consente di mappare direttamente i giocatori su *_roi_raw.mp4 senza ri-leggere i video 4K.
    """
    data_out_dir = os.path.join(repo_root, "data", "salient_actions")
    projector = PitchProjector()
    payload: Dict[str, Any] = {
        "fps": FPS_VIDEO,
        "video_out_size": list(VIDEO_OUT_SIZE),
        "pano_size": [VIDEO_WIDTH_PX, VIDEO_HEIGHT_PX],
        "actions": {},
    }

    for meta in SALIENT_ACTIONS_5:
        aid = meta["action_id"]
        ball_csv = os.path.join(data_out_dir, f"{aid}_ball_25fps.csv")
        players_csv = os.path.join(data_out_dir, f"{aid}_players_25fps.csv")
        if not os.path.exists(ball_csv) or not os.path.exists(players_csv):
            raise FileNotFoundError(f"CSV mancanti per {aid} in '{data_out_dir}'.")

        ball_df = pd.read_csv(ball_csv)
        players_df = pd.read_csv(players_csv)
        roi_boxes = compute_smooth_roi_boxes(ball_df, players_df)
        ball_uv = ball_df[["ball_x_px", "ball_y_px"]].values.astype(float)
        ball_m = projector.unproject(ball_uv, clamp=True)

        payload["actions"][aid] = {
            "total_frames": int(len(ball_df)),
            "roi_boxes": [[int(b[0]), int(b[1]), int(b[2]), int(b[3])] for b in roi_boxes],
            "ball_xy_m": [[round(float(m[0]), 1), round(float(m[1]), 1)] for m in ball_m],
        }

    out_json = os.path.join(data_out_dir, "salient_roi_boxes.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"))
    return out_json
