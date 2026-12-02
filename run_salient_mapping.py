"""
Script di lancio per estrarre e mappare le 5 azioni salienti (30-60s)
con traiettorie congiunte della palla e dei calciatori attivi del Tromso IL.

Uso da riga di comando:
    python run_salient_mapping.py
    python run_salient_mapping.py --actions action_02_midfield_duels_contrasti
    python run_salient_mapping.py --skip-video
"""

import argparse
import os

from src.salient_actions import (
    SALIENT_ACTIONS_5,
    extract_and_map_salient_actions,
    generate_ablation_roi_videos,
    generate_raw_salient_videos,
)


def main() -> None:
    repo_root = os.path.dirname(os.path.abspath(__file__))
    default_raw = os.path.normpath(os.path.join(repo_root, "..", "SecondTest"))

    parser = argparse.ArgumentParser(
        description="Estrazione e Visual Prompting congiunto palla+giocatori su 5 azioni salienti (30-60s)"
    )
    parser.add_argument(
        "--raw-dir",
        type=str,
        default=default_raw,
        help="Cartella contenente pano/, Balltrack/track/ e 2013-11-28_tromso_tottenham.csv",
    )
    parser.add_argument(
        "--actions",
        type=str,
        default="all",
        help="Elenco separato da virgola di action_id oppure 'all'",
    )
    parser.add_argument(
        "--skip-video",
        action="store_true",
        help="Genera solo CSV, catalogo JSON e storyboard keyframe senza codificare i video .mp4",
    )
    parser.add_argument(
        "--raw-videos-only",
        action="store_true",
        help="Genera solo i video continui puliti (*_raw.mp4, senza marks) e aggiorna il catalogo",
    )
    parser.add_argument(
        "--with-raw-videos",
        action="store_true",
        help="Genera anche i video continui puliti (*_raw.mp4) oltre a quelli annotati",
    )
    parser.add_argument(
        "--ablation-roi-only",
        action="store_true",
        help="Genera la coppia di video con Dynamic Action ROI (*_roi_raw.mp4 e *_roi_marks.mp4)",
    )
    args = parser.parse_args()

    valid_ids = {a["action_id"] for a in SALIENT_ACTIONS_5}
    if args.actions.strip().lower() == "all":
        selected_ids = None
    else:
        selected_ids = [s.strip() for s in args.actions.split(",") if s.strip()]
        unknown = [s for s in selected_ids if s not in valid_ids]
        if unknown:
            raise ValueError(f"Action ID non validi: {unknown}. Validi: {sorted(valid_ids)}")

    if args.ablation_roi_only:
        generated_ab = generate_ablation_roi_videos(
            repo_root=repo_root,
            raw_dir=args.raw_dir,
            action_ids=selected_ids,
        )
        print("\n================================================================================")
        print(f"COPPIE VIDEO ABLATION ROI GENERATE ({len(generated_ab)}):")
        for aid, paths in generated_ab.items():
            print(f"  - {aid}: {paths['roi_raw_mp4']} | {paths['roi_marks_mp4']}")
        print("================================================================================")
        return

    if args.raw_videos_only:
        generated = generate_raw_salient_videos(
            repo_root=repo_root,
            raw_dir=args.raw_dir,
            action_ids=selected_ids,
        )
        print("\n================================================================================")
        print(f"VIDEO PULITI GENERATI ({len(generated)}):")
        for aid, rel_p in generated.items():
            print(f"  - {aid}: {rel_p}")
        print("================================================================================")
        return

    catalog = extract_and_map_salient_actions(
        repo_root=repo_root,
        raw_dir=args.raw_dir,
        action_ids=selected_ids,
        generate_video=not args.skip_video,
        with_raw_video=args.with_raw_videos,
    )

    print("\n================================================================================")
    print(f"MAPPATURA COMPLETATA: {catalog['actions_count']} azioni salienti esportate.")
    print(f"Verifica calibrazione: {catalog['calibration_check']}")
    for entry in catalog["actions"]:
        print(
            f"  - {entry['action_id']}: {entry['duration_s']}s ({entry['total_frames']} frame) | "
            f"Ball path={entry['ball_total_path_px']}px | Giocatori={entry['active_players_tracked']}"
        )
    print("================================================================================")


if __name__ == "__main__":
    main()
