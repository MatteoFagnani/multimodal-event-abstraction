"""
Modulo per il Visual Prompting bilanciato multi-squadra (Test 4):
combina detection visiva YOLO dei calciatori in campo (Tromso IL + Tottenham Hotspur),
classificazione cromatica simmetrica delle maglie, associazione opzionale agli ID ZXY,
analisi cinematica a corto raggio della palla e mini-mappa tattica 2D orientata.
"""

from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd

from .config import PITCH_LENGTH_M, PITCH_WIDTH_M

# Colori BGR ad alto contrasto per le due squadre (nessuna asimmetria visiva)
COLOR_TIL_BGR: Tuple[int, int, int] = (255, 220, 40)    # Ciano: Tromso IL (bianco/rosso)
COLOR_TOT_BGR: Tuple[int, int, int] = (0, 235, 255)     # Giallo: Tottenham Hotspur (scuro/nero)
COLOR_REF_BGR: Tuple[int, int, int] = (180, 180, 180)   # Grigio neutro: arbitro (se mantenuto)
COLOR_BALL_BGR: Tuple[int, int, int] = (0, 140, 255)    # Arancione: freccia palla
COLOR_BALL_DOT: Tuple[int, int, int] = (0, 0, 255)      # Rosso: posizione attuale palla


def classify_pitch_zone(x_m: float, y_m: float) -> str:
    """
    Restituisce un'etichetta neutra della zona di campo basata sulle coordinate metriche
    della palla (0=porta sinistra Tottenham, 105=porta destra Tromso).
    """
    if x_m <= 8.0 and (y_m <= 14.0 or y_m >= 54.0):
        return "LEFT_CORNER (Tottenham Box)"
    if x_m >= 97.0 and (y_m <= 14.0 or y_m >= 54.0):
        return "RIGHT_CORNER (Tromso Box)"
    if x_m <= 18.0 and 12.0 <= y_m <= 56.0:
        return "LEFT_PENALTY_BOX (Tottenham Defending)"
    if x_m >= 87.0 and 12.0 <= y_m <= 56.0:
        return "RIGHT_PENALTY_BOX (Tromso Defending)"
    if x_m < 38.0:
        return "LEFT_HALF (Tromso Attacking)"
    if x_m > 67.0:
        return "RIGHT_HALF (Tottenham Attacking)"
    return "MIDFIELD"


class MultiTeamPlayerDetector:
    """
    Rilevatore visivo su fotogrammi ROI basato su YOLO (classe person) con filtro
    spaziale del prato verde e classificazione cromatica Tromso IL vs Tottenham.
    """

    def __init__(
        self,
        model_candidates: Tuple[str, ...] = ("yolo11m.pt", "yolov8m.pt"),
        conf: float = 0.20,
        imgsz: int = 1280,
        device: Optional[str] = None,
    ) -> None:
        from ultralytics import YOLO

        self.conf = conf
        self.imgsz = imgsz
        self.device = device
        self.model = None
        last_err: Optional[Exception] = None
        for weights in model_candidates:
            try:
                self.model = YOLO(weights)
                self.weights_name = weights
                break
            except Exception as exc:
                last_err = exc
        if self.model is None:
            raise RuntimeError(f"Impossibile caricare pesi YOLO {model_candidates}: {last_err}")

    @staticmethod
    def _is_on_pitch(
        hsv_img: np.ndarray,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
    ) -> bool:
        """
        Filtra spettatori, steward e fotografi verificando proporzioni umane realistiche
        e presenza di prato verde attorno alla base e ai fianchi del bounding box.
        """
        h_img, w_img = hsv_img.shape[:2]
        bw = max(1, x2 - x1)
        bh = max(1, y2 - y1)
        if bh < 18 or bh > 220 or bw > 140:
            return False
        aspect = bh / float(bw)
        if aspect < 0.80 or aspect > 4.6:
            return False

        # Campiona un anello sotto e ai lati dei piedi per verificare il manto erboso
        pad_x = max(8, int(round(bw * 0.45)))
        rx1 = max(0, x1 - pad_x)
        rx2 = min(w_img, x2 + pad_x)
        ry1 = max(0, int(round(y1 + 0.55 * bh)))
        ry2 = min(h_img, y2 + max(8, int(round(0.25 * bh))))
        if ry2 <= ry1 or rx2 <= rx1:
            return False

        patch = hsv_img[ry1:ry2, rx1:rx2]
        # In OpenCV HSV, il verde del campo ha Hue ~[28..95], S>=35, V>=35
        h_ch, s_ch, v_ch = patch[:, :, 0], patch[:, :, 1], patch[:, :, 2]
        green_mask = (h_ch >= 26) & (h_ch <= 96) & (s_ch >= 32) & (v_ch >= 32)
        green_ratio = float(np.mean(green_mask))
        return green_ratio >= 0.18

    @staticmethod
    def _classify_torso(
        hsv_img: np.ndarray,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        nearest_zxy_dist: float,
    ) -> str:
        """
        Classifica la squadra analizzando la fascia busto del calciatore in HSV:
        - 'REF': maglia giallo vivo dell'arbitro
        - 'TIL': maglia bianco-rossa del Tromso IL
        - 'TOT': divisa scura/nera del Tottenham Hotspur
        """
        bh = max(1, y2 - y1)
        bw = max(1, x2 - x1)
        ty1 = y1 + int(round(0.16 * bh))
        ty2 = min(y2, y1 + int(round(0.62 * bh)))
        tx1 = x1 + int(round(0.18 * bw))
        tx2 = max(tx1 + 1, x2 - int(round(0.18 * bw)))

        torso = hsv_img[ty1:ty2, tx1:tx2]
        if torso.size == 0:
            return "TIL" if nearest_zxy_dist < 40.0 else "TOT"

        h_ch = torso[:, :, 0].astype(np.float32)
        s_ch = torso[:, :, 1].astype(np.float32)
        v_ch = torso[:, :, 2].astype(np.float32)

        # Arbitro: giallo acceso (H in [18..36], S>110, V>120) e lontano da sensori ZXY
        yellow_ratio = float(np.mean((h_ch >= 18) & (h_ch <= 36) & (s_ch >= 110) & (v_ch >= 120)))
        if yellow_ratio >= 0.25 and nearest_zxy_dist > 65.0:
            return "REF"

        # Tromso IL: bianco (V>=145 e S<=85) oppure rosso acceso (H<=12 o H>=168, S>=85, V>=75)
        white_ratio = float(np.mean((v_ch >= 145) & (s_ch <= 85)))
        red_ratio = float(np.mean(((h_ch <= 12) | (h_ch >= 168)) & (s_ch >= 85) & (v_ch >= 75)))
        til_score = white_ratio + 0.9 * red_ratio
        mean_v = float(np.mean(v_ch))

        if til_score >= 0.16 or mean_v >= 120.0:
            return "TIL"
        # Tie-breaker morbido solo se il busto non e' chiaramente nero e un sensore ZXY coincide coi piedi
        if nearest_zxy_dist <= 45.0 and mean_v >= 78.0 and til_score >= 0.08:
            return "TIL"
        return "TOT"

    def detect_and_classify(
        self,
        roi_frame_bgr: np.ndarray,
        roi_bbox: Tuple[int, int, int, int],
        zxy_players_frame: pd.DataFrame,
        target_size: Tuple[int, int] = (1280, 576),
    ) -> List[Dict[str, Any]]:
        """
        Rileva tutti i giocatori sul fotogramma ROI gia' ridimensionato a target_size,
        filtra il pubblico fuori dal campo, classifica TIL / TOT e abbina gli ID ZXY.
        """
        ox, oy, x2_r, y2_r = roi_bbox
        sx = target_size[0] / float(max(1, x2_r - ox))
        sy = target_size[1] / float(max(1, y2_r - oy))

        # Calcola le posizioni pixel dei sensori ZXY nello spazio target_size
        zxy_pts: List[Tuple[int, float, float, float]] = []
        if zxy_players_frame is not None and not zxy_players_frame.empty:
            for r in zxy_players_frame.itertuples():
                cx = (float(r.u_px) - ox) * sx
                cy = (float(r.v_px) - oy) * sy
                if -20.0 <= cx <= target_size[0] + 20.0 and -20.0 <= cy <= target_size[1] + 20.0:
                    zxy_pts.append((int(r.player_id), cx, cy, float(r.speed_kmh)))

        kwargs: Dict[str, Any] = {
            "conf": self.conf,
            "classes": [0],
            "imgsz": self.imgsz,
            "verbose": False,
        }
        if self.device is not None:
            kwargs["device"] = self.device

        res = self.model.predict(roi_frame_bgr, **kwargs)[0]
        if res.boxes is None or len(res.boxes) == 0:
            return []

        hsv_img = cv2.cvtColor(roi_frame_bgr, cv2.COLOR_BGR2HSV)
        xyxy = res.boxes.xyxy.cpu().numpy()
        confs = res.boxes.conf.cpu().numpy()

        candidates: List[Dict[str, Any]] = []
        for box, score in zip(xyxy, confs):
            bx1, by1, bx2, by2 = [int(round(v)) for v in box]
            bx1 = max(0, bx1)
            by1 = max(0, by1)
            bx2 = min(target_size[0] - 1, bx2)
            by2 = min(target_size[1] - 1, by2)
            if not self._is_on_pitch(hsv_img, bx1, by1, bx2, by2):
                continue

            foot_x = 0.5 * (bx1 + bx2)
            foot_y = float(by2)
            nearest_dist = 9999.0
            for _, zx, zy, _ in zxy_pts:
                d = float(np.hypot(foot_x - zx, foot_y - zy))
                if d < nearest_dist:
                    nearest_dist = d

            team = self._classify_torso(hsv_img, bx1, by1, bx2, by2, nearest_dist)
            if team == "REF":
                continue

            candidates.append({
                "bbox": (bx1, by1, bx2, by2),
                "conf": float(score),
                "team": team,
                "foot_xy": (foot_x, foot_y),
                "player_id": None,
                "speed_kmh": 0.0,
                "label": team,
            })

        # Abbinamento one-to-one greedy tra bbox TIL e sensori ZXY (< 60 px)
        til_indices = [i for i, c in enumerate(candidates) if c["team"] == "TIL"]
        pairs: List[Tuple[float, int, int, float]] = []
        for ci in til_indices:
            fx, fy = candidates[ci]["foot_xy"]
            for pid, zx, zy, spd in zxy_pts:
                d = float(np.hypot(fx - zx, fy - zy))
                if d <= 60.0:
                    pairs.append((d, ci, pid, spd))

        pairs.sort(key=lambda t: t[0])
        used_c = set()
        used_p = set()
        for _, ci, pid, spd in pairs:
            if ci in used_c or pid in used_p:
                continue
            candidates[ci]["player_id"] = pid
            candidates[ci]["speed_kmh"] = spd
            candidates[ci]["label"] = f"TIL_P{pid}"
            used_c.add(ci)
            used_p.add(pid)

        return candidates


def _draw_minimap_with_goals(
    canvas: np.ndarray,
    zxy_players_frame: pd.DataFrame,
    ball_xm: float,
    ball_ym: float,
    map_w: int = 236,
    map_h: int = 152,
    margin_right: int = 16,
    margin_bottom: int = 16,
) -> None:
    """Mini-mappa tattica 2D orientata con etichette esplicite delle porte TOT e TIL."""
    h_can, w_can = canvas.shape[:2]
    x0 = w_can - map_w - margin_right
    y0 = h_can - map_h - margin_bottom
    if x0 < 0 or y0 < 0:
        return

    overlay = canvas[y0:y0 + map_h, x0:x0 + map_w].copy()
    cv2.rectangle(overlay, (0, 0), (map_w - 1, map_h - 1), (20, 58, 25), -1)
    cv2.addWeighted(
        overlay, 0.80, canvas[y0:y0 + map_h, x0:x0 + map_w], 0.20, 0,
        canvas[y0:y0 + map_h, x0:x0 + map_w],
    )

    def m2map(xm: float, ym: float) -> Tuple[int, int]:
        px = x0 + 8 + int(round((np.clip(xm, 0.0, PITCH_LENGTH_M) / PITCH_LENGTH_M) * (map_w - 16)))
        py = y0 + 8 + int(round((np.clip(ym, 0.0, PITCH_WIDTH_M) / PITCH_WIDTH_M) * (map_h - 16)))
        return px, py

    cv2.rectangle(canvas, (x0, y0), (x0 + map_w - 1, y0 + map_h - 1), (220, 220, 220), 1)
    cv2.rectangle(canvas, m2map(0.0, 0.0), m2map(105.0, 68.0), (200, 220, 200), 1)
    cv2.line(canvas, m2map(52.5, 0.0), m2map(52.5, 68.0), (200, 220, 200), 1)
    cv2.circle(canvas, m2map(52.5, 34.0), int(round(9.15 / PITCH_LENGTH_M * (map_w - 16))), (200, 220, 200), 1)
    cv2.rectangle(canvas, m2map(0.0, 13.84), m2map(16.5, 54.16), (200, 220, 200), 1)
    cv2.rectangle(canvas, m2map(88.5, 13.84), m2map(105.0, 54.16), (200, 220, 200), 1)

    if zxy_players_frame is not None and not zxy_players_frame.empty:
        for r in zxy_players_frame.itertuples():
            cv2.circle(canvas, m2map(r.x_m, r.y_m), 4, COLOR_TIL_BGR, -1, cv2.LINE_AA)

    b_pt = m2map(ball_xm, ball_ym)
    cv2.circle(canvas, b_pt, 5, COLOR_BALL_DOT, -1, cv2.LINE_AA)
    cv2.circle(canvas, b_pt, 7, (255, 255, 255), 1, cv2.LINE_AA)

    cv2.putText(canvas, "TOT GOAL", (x0 + 6, y0 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.34, COLOR_TOT_BGR, 1, cv2.LINE_AA)
    cv2.putText(canvas, "TIL GOAL", (x0 + map_w - 58, y0 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.34, COLOR_TIL_BGR, 1, cv2.LINE_AA)
    cv2.putText(
        canvas,
        f"Map 105x68m | Ball=({ball_xm:.0f}m,{ball_ym:.0f}m)",
        (x0 + 4, y0 - 5),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.37,
        (235, 235, 235),
        1,
        cv2.LINE_AA,
    )


def annotate_balanced_frame(
    roi_frame_bgr: np.ndarray,
    frame_idx: int,
    roi_bbox: Tuple[int, int, int, int],
    detections: List[Dict[str, Any]],
    ball_df: pd.DataFrame,
    zxy_players_df: pd.DataFrame,
    ball_xy_m: Tuple[float, float],
    fps: float = 25.0,
    ball_trail_frames: int = 20,
    ball_still_thresh_px: float = 18.0,
) -> np.ndarray:
    """
    Applica il Visual Prompting bilanciato (Test 4) su un frame *_roi_raw.mp4 (1280x576):
    - Bounding box simmetrici per Tromso (ciano) e Tottenham (giallo).
    - Freccia corta (0.8s) della palla SOLO se spostamento > 18px, altrimenti tag BALL_STILL.
    - Breve freccia direzionale (0.4s) solo sui giocatori ZXY in sprint (>= 20 km/h).
    - HUD neutro senza label leakage e mini-mappa tattica 2D orientata.
    """
    canvas = roi_frame_bgr.copy()
    h_can, w_can = canvas.shape[:2]
    ox, oy, x2_r, y2_r = roi_bbox
    sx = w_can / float(max(1, x2_r - ox))
    sy = h_can / float(max(1, y2_r - oy))

    def to_canvas(ux: float, vy: float) -> Tuple[int, int]:
        return int(round((ux - ox) * sx)), int(round((vy - oy) * sy))

    ball_now = ball_df.iloc[frame_idx]
    b_cur = to_canvas(float(ball_now["ball_x_px"]), float(ball_now["ball_y_px"]))

    # 1. Traiettoria palla a corto raggio (ultimi 20 frame = 0.8s) e calcolo stato movimento 2s
    s_short = max(0, frame_idx - ball_trail_frames + 1)
    b_short = ball_df[(ball_df["frame_idx"] >= s_short) & (ball_df["frame_idx"] <= frame_idx)]
    s_2s = max(0, frame_idx - int(2.0 * fps) + 1)
    b_2s = ball_df[(ball_df["frame_idx"] >= s_2s) & (ball_df["frame_idx"] <= frame_idx)]

    disp_short = 0.0
    if len(b_short) >= 2:
        p0 = to_canvas(float(b_short.iloc[0]["ball_x_px"]), float(b_short.iloc[0]["ball_y_px"]))
        disp_short = float(np.hypot(b_cur[0] - p0[0], b_cur[1] - p0[1]))

    disp_2s = 0.0
    if len(b_2s) >= 2:
        disp_2s = float(np.hypot(
            float(b_2s.iloc[-1]["ball_x_px"]) - float(b_2s.iloc[0]["ball_x_px"]),
            float(b_2s.iloc[-1]["ball_y_px"]) - float(b_2s.iloc[0]["ball_y_px"]),
        ))

    # 2. Breve freccia direzionale solo per giocatori ZXY in sprint (>= 20 km/h)
    zxy_now = zxy_players_df[zxy_players_df["frame_idx"] == frame_idx] if not zxy_players_df.empty else zxy_players_df
    if not zxy_players_df.empty:
        s_sprint = max(0, frame_idx - 10 + 1)
        for r in zxy_now.itertuples():
            if float(r.speed_kmh) < 20.0:
                continue
            grp = zxy_players_df[
                (zxy_players_df["player_id"] == int(r.player_id))
                & (zxy_players_df["frame_idx"] >= s_sprint)
                & (zxy_players_df["frame_idx"] <= frame_idx)
            ]
            if len(grp) >= 2:
                p_start = to_canvas(float(grp.iloc[0]["u_px"]), float(grp.iloc[0]["v_px"]))
                p_end = to_canvas(float(grp.iloc[-1]["u_px"]), float(grp.iloc[-1]["v_px"]))
                if np.hypot(p_end[0] - p_start[0], p_end[1] - p_start[1]) >= 8.0:
                    cv2.arrowedLine(canvas, p_start, p_end, COLOR_TIL_BGR, 2, cv2.LINE_AA, tipLength=0.35)

    # 3. Bounding box bilanciati per entrambe le squadre e prossimita' simmetrica alla palla
    til_near = False
    tot_near = False
    closest_team = "NONE"
    closest_d = 9999.0

    for det in detections:
        bx1, by1, bx2, by2 = det["bbox"]
        team = det["team"]
        col = COLOR_TIL_BGR if team == "TIL" else COLOR_TOT_BGR
        cv2.rectangle(canvas, (bx1, by1), (bx2, by2), col, 2, cv2.LINE_AA)

        label = str(det["label"])
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.40, 1)
        ly1 = max(36, by1 - th - 6)
        cv2.rectangle(canvas, (bx1, ly1), (bx1 + tw + 6, ly1 + th + 5), (15, 18, 22), -1)
        cv2.putText(canvas, label, (bx1 + 3, ly1 + th + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.40, col, 1, cv2.LINE_AA)

        # Distanza minima dal bordo/centro piedi del bbox alla palla
        cx_box = 0.5 * (bx1 + bx2)
        cy_box = 0.75 * by2 + 0.25 * by1
        d_ball = float(np.hypot(cx_box - b_cur[0], cy_box - b_cur[1]))
        if d_ball <= 70.0:
            if team == "TIL":
                til_near = True
            elif team == "TOT":
                tot_near = True
        if d_ball < closest_d:
            closest_d = d_ball
            closest_team = team

    if til_near and tot_near:
        contest_str = "CONTESTED (TIL vs TOT)"
    elif closest_d <= 120.0:
        contest_str = closest_team
    else:
        contest_str = "OPEN"

    # 4. Rendering palla: freccia corta se in movimento, tag BALL_STILL se stazionaria
    if disp_short > ball_still_thresh_px and len(b_short) >= 2:
        pts_b = np.array(
            [to_canvas(float(r.ball_x_px), float(r.ball_y_px)) for r in b_short.itertuples()],
            dtype=np.int32,
        ).reshape((-1, 1, 2))
        cv2.polylines(canvas, [pts_b[:-1]], False, COLOR_BALL_BGR, 3, cv2.LINE_AA)
        p_prev = tuple(pts_b[max(0, len(pts_b) - 4)][0])
        cv2.arrowedLine(canvas, p_prev, b_cur, COLOR_BALL_BGR, 3, cv2.LINE_AA, tipLength=0.45)
    else:
        cv2.putText(canvas, "BALL_STILL", (b_cur[0] + 12, b_cur[1] + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(canvas, "BALL_STILL", (b_cur[0] + 12, b_cur[1] + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)

    cv2.circle(canvas, b_cur, 7, COLOR_BALL_DOT, -1, cv2.LINE_AA)
    cv2.circle(canvas, b_cur, 10, (255, 255, 255), 2, cv2.LINE_AA)

    # 5. HUD neutro superiore e legenda compatta in basso a sinistra
    zone_str = classify_pitch_zone(ball_xy_m[0], ball_xy_m[1])
    ball_state = f"STATIONARY ({disp_2s:.0f}px/2s)" if disp_2s <= 35.0 else f"MOVING ({disp_2s:.0f}px/2s)"
    t_sec = frame_idx / fps
    hud_txt = f"t={t_sec:4.1f}s | Zone: {zone_str} | Ball: {ball_state} | Contest: {contest_str}"

    cv2.rectangle(canvas, (0, 0), (w_can, 32), (14, 17, 22), -1)
    cv2.putText(canvas, hud_txt, (12, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (245, 245, 245), 1, cv2.LINE_AA)

    cv2.rectangle(canvas, (10, h_can - 30), (540, h_can - 8), (14, 17, 22), -1)
    cv2.putText(
        canvas,
        "Cyan Box: Tromso (TIL) | Yellow Box: Tottenham (TOT) | Red/Orange: Ball",
        (16, h_can - 14),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.38,
        (235, 235, 235),
        1,
        cv2.LINE_AA,
    )

    # 6. Mini-mappa tattica 2D orientata
    _draw_minimap_with_goals(canvas, zxy_now, ball_xy_m[0], ball_xy_m[1])
    return canvas
