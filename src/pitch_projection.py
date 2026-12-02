"""
Modulo per la proiezione spaziale dal sistema metrico ZXY (105m x 68m)
al piano pixel del video panoramico cilindrico (4450 x 2000) e per la
sincronizzazione temporale tra telemetria a 20Hz e frame video a 25fps.
"""

import os
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
from scipy.interpolate import RBFInterpolator

from .config import PITCH_LENGTH_M, PITCH_WIDTH_M, VIDEO_HEIGHT_PX, VIDEO_WIDTH_PX


# 27 landmark geometrici calibrati sul panorama dell'Alfheim Stadion (4450x2000)
# Convenzione ZXY verificata visivamente nel primo tempo:
#   x_m in [0, 105]: 0 = linea di porta sinistra (Tottenham), 105 = destra (Tromso)
#   y_m in [0, 68]:  0 = linea laterale superiore, 68 = linea laterale inferiore
LANDMARK_METERS = np.array([
    [0.0, 0.0],
    [52.5, 0.0],
    [105.0, 0.0],
    [0.0, 68.0],
    [26.25, 68.0],
    [52.5, 68.0],
    [78.75, 68.0],
    [105.0, 68.0],
    [52.5, 34.0],
    [43.35, 34.0],
    [61.65, 34.0],
    [52.5, 24.85],
    [52.5, 43.15],
    [52.5, 12.0],
    [52.5, 55.0],
    [0.0, 13.84],
    [16.5, 13.84],
    [16.5, 54.16],
    [0.0, 54.16],
    [5.5, 43.16],
    [105.0, 13.84],
    [88.5, 13.84],
    [88.5, 54.16],
    [105.0, 54.16],
    [99.5, 43.16],
    [99.5, 24.84],
    [84.85, 34.0],
], dtype=float)

LANDMARK_PIXELS = np.array([
    [1318, 596],
    [2118, 545],
    [3155, 594],
    [60, 1210],
    [875, 1525],
    [1688, 1730],
    [3100, 1560],
    [4438, 1215],
    [2063, 698],
    [1715, 712],
    [2418, 698],
    [2089, 624],
    [2026, 798],
    [2095, 588],
    [1832, 1330],
    [1072, 705],
    [1232, 695],
    [568, 1075],
    [342, 1075],
    [585, 960],
    [3235, 636],
    [3025, 646],
    [3735, 1018],
    [4035, 1022],
    [3710, 888],
    [3280, 692],
    [3142, 742],
], dtype=float)

SENSOR_COLS = ["ts", "player_id", "x", "y", "heading", "dir", "energy", "speed", "dist"]


class PitchProjector:
    """Proietta coordinate metriche di campo (x_m, y_m) sui pixel del video panoramico."""

    def __init__(
        self,
        pts_m: np.ndarray = LANDMARK_METERS,
        pts_px: np.ndarray = LANDMARK_PIXELS,
        smoothing: float = 2.0,
        width_px: int = VIDEO_WIDTH_PX,
        height_px: int = VIDEO_HEIGHT_PX,
    ) -> None:
        self.pts_m = np.asarray(pts_m, dtype=float)
        self.pts_px = np.asarray(pts_px, dtype=float)
        self.width_px = width_px
        self.height_px = height_px
        self._rbf = RBFInterpolator(
            self.pts_m,
            self.pts_px,
            kernel="thin_plate_spline",
            smoothing=smoothing,
        )
        self._rbf_inv = RBFInterpolator(
            self.pts_px,
            self.pts_m,
            kernel="thin_plate_spline",
            smoothing=smoothing,
        )

    def project(self, xy_m: np.ndarray, clamp: bool = True) -> np.ndarray:
        """
        Proietta un array (N, 2) o (2,) di coordinate metriche in coordinate pixel (u, v).
        """
        arr = np.asarray(xy_m, dtype=float)
        single = arr.ndim == 1
        if single:
            arr = arr[None, :]
        uv = self._rbf(arr)
        if clamp:
            uv[:, 0] = np.clip(uv[:, 0], 0.0, float(self.width_px - 1))
            uv[:, 1] = np.clip(uv[:, 1], 0.0, float(self.height_px - 1))
        return uv[0] if single else uv

    def unproject(self, uv_px: np.ndarray, clamp: bool = True) -> np.ndarray:
        """
        Stima le coordinate metriche di campo (x_m, y_m) a partire da coordinate pixel (u, v).
        """
        arr = np.asarray(uv_px, dtype=float)
        single = arr.ndim == 1
        if single:
            arr = arr[None, :]
        xy = self._rbf_inv(arr)
        if clamp:
            xy[:, 0] = np.clip(xy[:, 0], -2.0, PITCH_LENGTH_M + 2.0)
            xy[:, 1] = np.clip(xy[:, 1], -2.0, PITCH_WIDTH_M + 2.0)
        return xy[0] if single else xy

    @staticmethod
    def parse_clip_start_epoch(filename: str) -> float:
        """
        Estrae l'istante di inizio in secondi epoch UTC dal nome file di una clip .h264 o _track.txt.
        Esempio atteso: '0063_2013-11-28 19_07_03.475890000.h264'
        """
        base = os.path.basename(filename)
        if "_" not in base:
            raise ValueError(f"Formato nome clip non riconosciuto: {base}")
        sub = base.split("_", 1)[1]
        # Rimuove suffisso _track.txt / .h264 mantenendo YYYY-MM-DD HH_MM_SS.fffffffff
        date_part = sub[:10]
        time_raw = sub[11:].split(".h264")[0].replace("_", ":")
        if "." in time_raw:
            hhmmss, frac = time_raw.split(".", 1)
            micros = int((frac + "000000")[:6])
        else:
            hhmmss = time_raw[:8]
            micros = 0
        dt = datetime.strptime(f"{date_part} {hhmmss}", "%Y-%m-%d %H:%M:%S").replace(
            microsecond=micros, tzinfo=timezone.utc
        )
        return dt.timestamp()

    @staticmethod
    def load_window_sensors(
        sensor_csv: str,
        start_ep: float,
        end_ep: float,
        pad_seconds: float = 2.5,
    ) -> pd.DataFrame:
        """
        Carica efficientemente da file ZXY grezzo (20Hz) solo la finestra temporale [start_ep, end_ep] +- pad.
        """
        t_min_str = datetime.fromtimestamp(start_ep - pad_seconds, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        t_max_str = datetime.fromtimestamp(end_ep + pad_seconds, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")

        chunks: List[pd.DataFrame] = []
        for chunk in pd.read_csv(sensor_csv, header=None, names=SENSOR_COLS, chunksize=100000):
            ts_str = chunk["ts"].astype(str)
            mask = (ts_str >= t_min_str) & (ts_str <= t_max_str + ".999")
            sub = chunk[mask]
            if not sub.empty:
                chunks.append(sub)
            if (ts_str > t_max_str + ".999").all():
                break

        if not chunks:
            return pd.DataFrame(columns=SENSOR_COLS + ["epoch", "speed_kmh"])

        df = pd.concat(chunks, ignore_index=True)
        # Parsing uniforme in UTC epoch in secondi (gestisce sia interi senza decimali sia .05/.1 ecc.)
        parsed = pd.to_datetime(df["ts"], format="mixed", utc=True)
        df["epoch"] = parsed.astype("int64") / 1e9
        df["speed_kmh"] = df["speed"].astype(float) * 3.6
        df = df[(df["epoch"] >= start_ep - pad_seconds) & (df["epoch"] <= end_ep + pad_seconds)].copy()
        return df

    def interpolate_players_to_frames(
        self,
        sensor_df: pd.DataFrame,
        frame_epochs: np.ndarray,
        active_only: bool = True,
        max_y_pitch: float = 63.5,
    ) -> pd.DataFrame:
        """
        Interpola linearmente le coordinate ZXY a 20Hz sugli istanti esatti dei frame video (25fps)
        e proietta ogni giocatore sul piano pixel panoramico.
        Esclude la panchina e i giocatori sostituiti fermi a bordo campo quando active_only=True.
        """
        if sensor_df.empty or len(frame_epochs) == 0:
            return pd.DataFrame(
                columns=["frame_idx", "epoch", "player_id", "x_m", "y_m", "u_px", "v_px", "speed_kmh"]
            )

        frame_epochs = np.asarray(frame_epochs, dtype=float)
        t_start = float(frame_epochs[0])
        t_end = float(frame_epochs[-1])
        records: List[pd.DataFrame] = []

        for pid, grp in sensor_df.groupby("player_id"):
            grp = grp.sort_values("epoch")
            # Restringe alla finestra dell'azione per valutare lo stato di attivita' reale in quella sequenza
            win = grp[(grp["epoch"] >= t_start - 1.0) & (grp["epoch"] <= t_end + 1.0)]
            if win.empty:
                continue

            ep_arr = grp["epoch"].values
            # Richiede copertura temporale della finestra (evita sensori comparsi solo a fine clip)
            if ep_arr[0] > t_start + 1.0 or ep_arr[-1] < t_end - 1.0:
                continue

            if active_only:
                med_y = float(win["y"].median())
                max_spd = float(win["speed_kmh"].max())
                net_disp = float(
                    np.hypot(win["x"].iloc[-1] - win["x"].iloc[0], win["y"].iloc[-1] - win["y"].iloc[0])
                )
                if not (-1.0 <= med_y <= max_y_pitch):
                    continue
                if max_spd < 0.5 and net_disp < 0.5:
                    continue

            xm = np.interp(frame_epochs, ep_arr, grp["x"].values)
            ym = np.interp(frame_epochs, ep_arr, grp["y"].values)
            spd = np.interp(frame_epochs, ep_arr, grp["speed_kmh"].values)
            uv = self.project(np.column_stack([xm, ym]), clamp=True)

            df_p = pd.DataFrame({
                "frame_idx": np.arange(len(frame_epochs), dtype=int),
                "epoch": frame_epochs,
                "player_id": int(pid),
                "x_m": np.round(xm, 3),
                "y_m": np.round(ym, 3),
                "u_px": np.round(uv[:, 0], 1),
                "v_px": np.round(uv[:, 1], 1),
                "speed_kmh": np.round(spd, 2),
            })
            records.append(df_p)

        if not records:
            return pd.DataFrame(
                columns=["frame_idx", "epoch", "player_id", "x_m", "y_m", "u_px", "v_px", "speed_kmh"]
            )

        out = pd.concat(records, ignore_index=True)
        out.sort_values(["frame_idx", "player_id"], inplace=True)
        out.reset_index(drop=True, inplace=True)
        return out

    def draw_pitch_wireframe(self, image: np.ndarray, color: Tuple[int, int, int] = (220, 220, 0)) -> np.ndarray:
        """Disegna le linee principali del campo proiettate sul fotogramma per verifica visiva."""
        vis = image.copy()
        segments = [
            ([0.0, 0.0], [PITCH_LENGTH_M, 0.0]),
            ([PITCH_LENGTH_M, 0.0], [PITCH_LENGTH_M, PITCH_WIDTH_M]),
            ([PITCH_LENGTH_M, PITCH_WIDTH_M], [0.0, PITCH_WIDTH_M]),
            ([0.0, PITCH_WIDTH_M], [0.0, 0.0]),
            ([52.5, 0.0], [52.5, PITCH_WIDTH_M]),
            ([0.0, 13.84], [16.5, 13.84]),
            ([16.5, 13.84], [16.5, 54.16]),
            ([16.5, 54.16], [0.0, 54.16]),
            ([105.0, 13.84], [88.5, 13.84]),
            ([88.5, 13.84], [88.5, 54.16]),
            ([88.5, 54.16], [105.0, 54.16]),
        ]
        ts = np.linspace(0.0, 1.0, 32)
        for p1, p2 in segments:
            pts = np.outer(1.0 - ts, p1) + np.outer(ts, p2)
            px = self.project(pts, clamp=False).astype(np.int32).reshape((-1, 1, 2))
            cv2.polylines(vis, [px], isClosed=False, color=color, thickness=2)
        return vis

    def save_calibration_check(
        self,
        frame0: np.ndarray,
        sensor_df: pd.DataFrame,
        t0_ep: float,
        out_path: str,
    ) -> str:
        """
        Genera un'immagine di controllo della calibrazione su frame0 sovrapponendo
        le linee del campo e tutti i giocatori attivi rilevati dai sensori ZXY.
        """
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        vis = self.draw_pitch_wireframe(frame0)
        df_f0 = self.interpolate_players_to_frames(sensor_df, np.array([t0_ep]), active_only=True)

        for _, row in df_f0.iterrows():
            u, v = int(round(row["u_px"])), int(round(row["v_px"]))
            pid = int(row["player_id"])
            cv2.circle(vis, (u, v), 20, (0, 255, 0), 3)
            cv2.putText(
                vis,
                f"P{pid}",
                (u - 18, v - 26),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 255, 0),
                2,
            )

        cv2.putText(
            vis,
            "CALIBRATION CHECK: 27-Landmark TPS Projection (ZXY 20Hz -> Panorama 4450x2000)",
            (35, 55),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.1,
            (0, 255, 255),
            3,
        )
        resized = cv2.resize(vis, (1780, 800))
        cv2.imwrite(out_path, resized, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        return out_path
