"""Run Test 5 (Neuro-Symbolic Domain Knowledge verification on Test 4b) and generate the 6-stage ablation report.

Outputs:
- results/salient_actions/qwen3_test5_neurosymbolic/
    - qwen3_exp5_neurosymbolic_action_level.csv
    - qwen3_exp5_neurosymbolic_event_log.csv
    - qwen3_exp5_neurosymbolic_event_log.xes
    - qwen3_exp5_dk_audit_report.json
- results/salient_actions/ablation_final_report/
    - ablation_6stage_summary.csv
    - ablation_6stage_per_action.csv
    - dk_robustness_across_all_tests.csv
    - latex_table_6stage_ablation.tex
    - latex_table_dk_interventions.tex
    - fig1_ablation_progression.png
    - fig2_activity_distribution_evolution.png
    - fig3_dfg_comparison_t1_t4b_t5.png
"""

from __future__ import annotations

import json
import math
import os
from collections import Counter
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
import networkx as nx
import numpy as np
import pandas as pd

from src.salient_domain_rules import (
    RULE_DESCRIPTIONS,
    apply_domain_knowledge_to_experiment,
    export_ieee_xes,
)

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(REPO_ROOT, "data", "salient_actions")
RES_ROOT = os.path.join(REPO_ROOT, "results", "salient_actions")

TEST5_DIR = os.path.join(RES_ROOT, "qwen3_test5_neurosymbolic")
REPORT_DIR = os.path.join(RES_ROOT, "ablation_final_report")

NON_RICH_ACTIVITIES = {"Ball_Out_or_Stoppage", "Pass", "Long_Pass", "Dribbling_or_Carry"}

STAGE_SPECS = [
    {
        "key": "Test 1",
        "label": "Test 1: Panorama Raw",
        "short_label": "T1\nPano Raw",
        "action_csv": os.path.join(RES_ROOT, "qwen3_exp1_pano_raw", "qwen3_no_marks_action_level.csv"),
        "event_csv": os.path.join(RES_ROOT, "qwen3_exp1_pano_raw", "qwen3_no_marks_event_log.csv"),
        "is_neurosymbolic": False,
    },
    {
        "key": "Test 2",
        "label": "Test 2: Dynamic ROI Raw",
        "short_label": "T2\nROI Raw",
        "action_csv": os.path.join(RES_ROOT, "qwen3_ablation_exp2_exp3", "qwen3_exp2_roi_raw_action_level.csv"),
        "event_csv": os.path.join(RES_ROOT, "qwen3_ablation_exp2_exp3", "qwen3_exp2_roi_raw_event_log.csv"),
        "is_neurosymbolic": False,
    },
    {
        "key": "Test 3",
        "label": "Test 3: ROI + Asymmetric Trails",
        "short_label": "T3\nAsym Trails",
        "action_csv": os.path.join(RES_ROOT, "qwen3_ablation_exp2_exp3", "qwen3_exp3_roi_marks_action_level.csv"),
        "event_csv": os.path.join(RES_ROOT, "qwen3_ablation_exp2_exp3", "qwen3_exp3_roi_marks_event_log.csv"),
        "is_neurosymbolic": False,
    },
    {
        "key": "Test 4a",
        "label": "Test 4a: Balanced YOLO (Biased Prompt)",
        "short_label": "T4a\nYOLO Bias",
        "action_csv": os.path.join(RES_ROOT, "qwen3_test4_balanced_bboxes", "qwen3_exp4_balanced_action_level.csv"),
        "event_csv": os.path.join(RES_ROOT, "qwen3_test4_balanced_bboxes", "qwen3_exp4_balanced_event_log.csv"),
        "is_neurosymbolic": False,
    },
    {
        "key": "Test 4b",
        "label": "Test 4b: Balanced YOLO (Neutral Prompt)",
        "short_label": "T4b\nYOLO Neutro",
        "action_csv": os.path.join(RES_ROOT, "qwen3_test4b_balanced_neutral", "qwen3_exp4_balanced_action_level.csv"),
        "event_csv": os.path.join(RES_ROOT, "qwen3_test4b_balanced_neutral", "qwen3_exp4_balanced_event_log.csv"),
        "is_neurosymbolic": False,
    },
]

ACTIVITY_DISPLAY_ORDER = [
    "Ball_Out_or_Stoppage",
    "Dribbling_or_Carry",
    "Pass",
    "Long_Pass",
    "Set_Piece_Preparation",
    "Corner_Kick",
    "Cross_into_Box",
    "Tackle_or_Duel",
    "Defensive_Clearance",
    "Counterattack_Sprint",
    "Shot_or_Goal_Chance",
]

ACTIVITY_COLORS = {
    "Ball_Out_or_Stoppage": "#94a3b8",
    "Dribbling_or_Carry": "#f59e0b",
    "Pass": "#60a5fa",
    "Long_Pass": "#2563eb",
    "Set_Piece_Preparation": "#8b5cf6",
    "Corner_Kick": "#ec4899",
    "Cross_into_Box": "#14b8a6",
    "Tackle_or_Duel": "#ef4444",
    "Defensive_Clearance": "#10b981",
    "Counterattack_Sprint": "#f97316",
    "Shot_or_Goal_Chance": "#b91c1c",
}


def compute_dfg_and_entropy(df_events: pd.DataFrame) -> dict[str, Any]:
    """Compute directly-follows graph statistics and Shannon activity entropy in pure Python."""
    activities = df_events["concept:name"].astype(str).tolist()
    total = len(activities)
    counts = Counter(activities)

    entropy = 0.0
    if total > 0:
        for c in counts.values():
            p = c / total
            entropy -= p * math.log2(p)

    edge_counts: Counter[tuple[str, str]] = Counter()
    total_transitions = 0
    self_loops = 0

    for _, grp in df_events.groupby("case:concept:name", sort=False):
        seq = grp.sort_values("window_idx")["concept:name"].astype(str).tolist()
        for a, b in zip(seq[:-1], seq[1:]):
            edge_counts[(a, b)] += 1
            total_transitions += 1
            if a == b:
                self_loops += 1

    self_loop_pct = (self_loops / total_transitions * 100.0) if total_transitions > 0 else 0.0
    return {
        "counts": dict(counts),
        "edge_counts": dict(edge_counts),
        "dfg_nodes": len(counts),
        "dfg_edges": len(edge_counts),
        "total_transitions": total_transitions,
        "self_loops": self_loops,
        "self_loop_pct": self_loop_pct,
        "entropy_bits": entropy,
    }


def summarize_stage(label: str, short_label: str, df_actions: pd.DataFrame, df_events: pd.DataFrame) -> dict[str, Any]:
    """Compute unified ablation metrics for one experimental stage."""
    n_actions = len(df_actions)
    matches = int((df_actions["qwen3_predicted_category"] == df_actions["expected_category"]).sum())
    acc_pct = (matches / n_actions * 100.0) if n_actions else 0.0

    n_win = len(df_events)
    acts = df_events["concept:name"].astype(str)
    stoppage_pct = float((acts == "Ball_Out_or_Stoppage").mean() * 100.0) if n_win else 0.0
    dribbling_pct = float((acts == "Dribbling_or_Carry").mean() * 100.0) if n_win else 0.0
    rich_events = int((~acts.isin(NON_RICH_ACTIVITIES)).sum())
    top_act = str(acts.value_counts().index[0]) if n_win else "None"

    dfg = compute_dfg_and_entropy(df_events)
    return {
        "Stage": label,
        "Short_Label": short_label.replace("\n", " "),
        "Macro_Accuracy_Pct": round(acc_pct, 1),
        "Macro_Matches": f"{matches}/{n_actions}",
        "Windows": int(n_win),
        "Stoppage_Pct": round(stoppage_pct, 1),
        "Dribbling_Pct": round(dribbling_pct, 1),
        "Unique_Activities": int(dfg["dfg_nodes"]),
        "Tactical_Rich_Events": int(rich_events),
        "Activity_Entropy_Bits": round(dfg["entropy_bits"], 2),
        "DFG_Nodes": int(dfg["dfg_nodes"]),
        "DFG_Edges": int(dfg["dfg_edges"]),
        "Self_Loop_Pct": round(dfg["self_loop_pct"], 1),
        "Top_Activity": top_act,
    }


def _tex_escape(s: str) -> str:
    import re
    out = str(s).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")
    mapping = {">=": r"$\ge$", "<=": r"$\le$", "->": r"$\rightarrow$", "<": r"$<$", ">": r"$>$"}
    return re.sub(r">=|<=|->|<|>", lambda m: mapping[m.group(0)], out)


def write_latex_6stage_table(df_summary: pd.DataFrame, out_path: str) -> None:
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Ablation study in 6 stadi su azioni salienti continue (36--48 s, 34 finestre da 6 s) con Qwen3-VL-8B e filtro Domain Knowledge.}",
        r"\label{tab:ablation_6stage}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"\textbf{Configurazione} & \textbf{Acc. Macro} & \textbf{Stoppage (\%)} & \textbf{Dribbling (\%)} & \textbf{Classi} & \textbf{Eventi Ricchi} & \textbf{Entropia (bit)} & \textbf{DFG (N / E)} \\",
        r"\midrule",
    ]
    for idx, r in df_summary.iterrows():
        stage_tex = _tex_escape(r["Stage"])
        if idx == len(df_summary) - 1:
            lines.append(r"\midrule")
            stage_tex = rf"\textbf{{{stage_tex}}}"
        row_str = (
            f"{stage_tex} & "
            f"{r['Macro_Accuracy_Pct']:.1f}\\% ({r['Macro_Matches']}) & "
            f"{r['Stoppage_Pct']:.1f}\\% & "
            f"{r['Dribbling_Pct']:.1f}\\% & "
            f"{int(r['Unique_Activities'])} & "
            f"{int(r['Tactical_Rich_Events'])} & "
            f"{r['Activity_Entropy_Bits']:.2f} & "
            f"{int(r['DFG_Nodes'])} / {int(r['DFG_Edges'])} \\\\"
        )
        lines.append(row_str)

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table}",
    ])
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def write_latex_dk_table(audit: dict[str, Any], out_path: str) -> None:
    counts = Counter(
        [m["rule_id"] for m in audit["macro_interventions"]]
        + [m["rule_id"] for m in audit["micro_interventions"]]
    )
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Regole deterministiche di Domain Knowledge (IFAB e cinematica) e interventi applicati su Test 4b $\rightarrow$ Test 5.}",
        r"\label{tab:dk_interventions}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lllc}",
        r"\toprule",
        r"\textbf{Regola} & \textbf{Livello} & \textbf{Vincolo Fisico / Regolamentare} & \textbf{Interventi (T4b $\rightarrow$ T5)} \\",
        r"\midrule",
    ]
    for rid, meta in RULE_DESCRIPTIONS.items():
        n_hit = counts.get(rid, 0)
        lines.append(
            f"{_tex_escape(rid)} & {_tex_escape(meta['level'])} & "
            f"{_tex_escape(meta['constraint'])} & {n_hit} \\\\"
        )
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table}",
    ])
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def plot_fig1_ablation_progression(df_summary: pd.DataFrame, short_labels: list[str], out_path: str) -> None:
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#cbd5e1", "axes.linewidth": 0.9})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.6), dpi=300)

    x = np.arange(len(df_summary))
    acc = df_summary["Macro_Accuracy_Pct"].values
    bar_colors = ["#64748b", "#3b82f6", "#3b82f6", "#0ea5e9", "#0284c7", "#059669"]

    bars = ax1.bar(x, acc, width=0.58, color=bar_colors, edgecolor="#1e293b", linewidth=0.8, zorder=3)
    ax1.axvspan(4.5, 5.5, color="#d1fae5", alpha=0.45, zorder=1, label="Neuro-Symbolic (VLM + Domain Knowledge)")
    ax1.set_ylim(0, 114)
    ax1.set_xticks(x)
    ax1.set_xticklabels(short_labels, fontsize=9)
    ax1.set_ylabel("Macro-Action Accuracy (%)", fontweight="bold")
    ax1.set_title("(A) Macro-Action Classification Accuracy (5 Salient Sequences)", fontweight="bold", pad=12)
    ax1.grid(axis="y", linestyle="--", alpha=0.45, zorder=0)
    ax1.legend(loc="upper left", frameon=True, fontsize=8.5)

    for b, m in zip(bars, df_summary["Macro_Matches"].tolist()):
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2.0, h + 2.5, f"{h:.0f}%\n({m})", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    # Panel B: Stoppage %, Dribbling %, and Entropy (twin axis)
    stop = df_summary["Stoppage_Pct"].values
    drib = df_summary["Dribbling_Pct"].values
    ent = df_summary["Activity_Entropy_Bits"].values
    rich = df_summary["Tactical_Rich_Events"].values

    l1, = ax2.plot(x, stop, marker="o", linewidth=2.2, color="#64748b", label="Stoppage False Positives (%)")
    l2, = ax2.plot(x, drib, marker="s", linewidth=2.2, color="#d97706", label="Dribbling Collapse (%)")
    ax2.set_ylim(-4, 85)
    ax2.set_xticks(x)
    ax2.set_xticklabels(short_labels, fontsize=9)
    ax2.set_ylabel("Event Share (%)", fontweight="bold")
    ax2.set_title("(B) Micro-Event Log Quality (34 Windows x 6s)", fontweight="bold", pad=12)
    ax2.grid(axis="y", linestyle="--", alpha=0.45)

    ax2_r = ax2.twinx()
    l3, = ax2_r.plot(x, ent, marker="^", linewidth=2.4, linestyle="-.", color="#059669", label="Activity Entropy (bits)")
    ax2_r.set_ylim(0, 3.6)
    ax2_r.set_ylabel("Shannon Entropy (bits)", fontweight="bold", color="#059669")
    ax2_r.tick_params(axis="y", labelcolor="#059669")

    for xi, e_val, r_val in zip(x, ent, rich):
        ax2_r.annotate(f"{e_val:.2f}b\n({r_val} rich)", (xi, e_val), textcoords="offset points", xytext=(0, 8),
                       ha="center", fontsize=7.5, color="#065f46", fontweight="bold")

    lines = [l1, l2, l3]
    labels = [ln.get_label() for ln in lines]
    ax2.legend(lines, labels, loc="upper right", frameon=True, fontsize=8.2)

    fig.suptitle("Ablation Progression: Visual Prompting + Balanced BBoxes + Domain Knowledge", fontsize=13, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_fig2_activity_distribution(stage_events: list[tuple[str, pd.DataFrame]], out_path: str) -> None:
    plt.rcParams.update({"font.size": 10})
    fig, ax = plt.subplots(figsize=(14.5, 5.8), dpi=300)

    stage_names = [s[0] for s in stage_events]
    y = np.arange(len(stage_names))[::-1]

    present_acts = [a for a in ACTIVITY_DISPLAY_ORDER if any(a in df["concept:name"].values for _, df in stage_events)]
    left = np.zeros(len(stage_events))

    for act in present_acts:
        vals = []
        for _, df in stage_events:
            n = len(df)
            cnt = int((df["concept:name"] == act).sum())
            vals.append(cnt / n * 100.0 if n else 0.0)
        vals_arr = np.array(vals)
        bars = ax.barh(y, vals_arr, left=left, height=0.62, color=ACTIVITY_COLORS.get(act, "#cbd5e1"),
                       edgecolor="white", linewidth=0.8, label=act)
        for yi, w, l_pos in zip(y, vals_arr, left):
            if w >= 8.5:
                cnt_raw = int(round(w / 100.0 * 34.0))
                ax.text(l_pos + w / 2.0, yi, f"{w:.0f}%\n({cnt_raw})", ha="center", va="center",
                        fontsize=7.5, color="white", fontweight="bold")
        left += vals_arr

    ax.set_yticks(y)
    ax.set_yticklabels(stage_names, fontsize=9.5, fontweight="bold")
    ax.set_xlim(0, 100)
    ax.set_xlabel("Percentage of 6-Second Windows (N = 34)", fontweight="bold")
    ax.set_title("Evolution of Event-Log Activity Distribution Across the 6 Ablation Stages", fontsize=12.5, fontweight="bold", pad=12)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=4, frameon=True, fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _format_node_label(act: str, count: int) -> str:
    parts = act.split("_")
    if len(parts) <= 2:
        line = " ".join(parts)
    else:
        mid = len(parts) // 2
        line = " ".join(parts[:mid]) + "\n" + " ".join(parts[mid:])
    return f"{line}\n(n={count})"


def _draw_single_dfg(ax: plt.Axes, title: str, df_events: pd.DataFrame) -> None:
    stats = compute_dfg_and_entropy(df_events)
    counts = stats["counts"]
    edges = stats["edge_counts"]

    G = nx.DiGraph()
    for node, cnt in counts.items():
        G.add_node(node, count=cnt)
    for (u, v), w in edges.items():
        G.add_edge(u, v, weight=w)

    nodes_sorted = sorted(counts.keys(), key=lambda k: (-counts[k], k))
    n_nodes = len(nodes_sorted)
    pos: dict[str, np.ndarray] = {}
    if n_nodes == 1:
        pos[nodes_sorted[0]] = np.array([0.0, 0.0])
    else:
        radius = 1.45 if n_nodes >= 7 else 1.28
        for i, node in enumerate(nodes_sorted):
            theta = np.pi / 2.0 - 2.0 * np.pi * i / n_nodes
            pos[node] = np.array([radius * np.cos(theta), radius * np.sin(theta)])

    # Draw edges first
    for (u, v), w in edges.items():
        if u == v:
            p = pos[u]
            norm = np.linalg.norm(p)
            out_dir = p / norm if norm > 1e-6 else np.array([0.0, 1.0])
            loop_pos = p + out_dir * 0.42
            ax.scatter([loop_pos[0]], [loop_pos[1]], s=380, facecolors="none", edgecolors="#475569", linewidths=1.3, zorder=2)
            ax.text(loop_pos[0] + out_dir[0] * 0.16, loop_pos[1] + out_dir[1] * 0.16, f"x{w}",
                    ha="center", va="center", fontsize=7.5, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.15", facecolor="#f8fafc", edgecolor="#94a3b8", lw=0.6), zorder=5)
            continue

        p1, p2 = pos[u], pos[v]
        has_reverse = (v, u) in edges
        rad = 0.24 if has_reverse else 0.12
        lw = 1.0 + 0.55 * w
        arrow = FancyArrowPatch(
            p1, p2,
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>,head_length=6,head_width=3.5",
            linewidth=lw,
            color="#334155",
            alpha=0.76,
            shrinkA=27,
            shrinkB=27,
            zorder=2,
        )
        ax.add_patch(arrow)

        # Place edge weight badge at t=0.30 along the quadratic Bezier curve (avoids central chord pileup)
        vec = p2 - p1
        dist = np.linalg.norm(vec)
        if dist > 1e-6:
            # Exact quadratic Bezier control point matching matplotlib arc3(rad)
            ctrl = 0.5 * (p1 + p2) + rad * np.array([vec[1], -vec[0]])
            t = 0.31
            label_pos = ((1 - t) ** 2) * p1 + 2 * (1 - t) * t * ctrl + (t ** 2) * p2
            ax.text(label_pos[0], label_pos[1], str(w), ha="center", va="center", fontsize=7.2, fontweight="bold",
                    color="#0f172a", bbox=dict(boxstyle="round,pad=0.13", facecolor="white", edgecolor="#94a3b8", lw=0.7), zorder=4)

    # Draw nodes as rounded boxes
    for node in nodes_sorted:
        p = pos[node]
        cnt = counts[node]
        col = ACTIVITY_COLORS.get(node, "#64748b")
        lbl = _format_node_label(node, cnt)
        ax.text(
            p[0], p[1], lbl,
            ha="center", va="center", fontsize=7.6, fontweight="bold", color="white",
            bbox=dict(boxstyle="round,pad=0.36", facecolor=col, edgecolor="#0f172a", linewidth=1.0),
            zorder=6,
        )

    ax.set_xlim(-2.35, 2.35)
    ax.set_ylim(-2.25, 2.25)
    ax.axis("off")
    subtitle = f"Nodes: {stats['dfg_nodes']} | Edges: {stats['dfg_edges']} | Self-loops: {stats['self_loop_pct']:.1f}% | Entropy: {stats['entropy_bits']:.2f} bits"
    ax.set_title(f"{title}\n{subtitle}", fontsize=10.2, fontweight="bold", pad=8)


def plot_fig3_dfg_comparison(
    df_t1: pd.DataFrame,
    df_t4b: pd.DataFrame,
    df_t5: pd.DataFrame,
    out_path: str,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(21, 7.2), dpi=300)
    _draw_single_dfg(axes[0], "(A) Test 1: Panorama Raw (No Marks)", df_t1)
    _draw_single_dfg(axes[1], "(B) Test 4b: Balanced YOLO11m VLM", df_t4b)
    _draw_single_dfg(axes[2], "(C) Test 5: Neuro-Symbolic (Test 4b + Domain Knowledge)", df_t5)
    fig.suptitle("Process Mining Directly-Follows Graphs (DFG) Across Key Pipeline Stages (5 Sequences, 34 Windows)", fontsize=13.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main() -> None:
    os.makedirs(TEST5_DIR, exist_ok=True)
    os.makedirs(REPORT_DIR, exist_ok=True)

    # 1. Run Test 5 (Neuro-Symbolic on top of Test 4b)
    t4b_spec = STAGE_SPECS[-1]
    df_t5_actions, df_t5_events, audit_t5 = apply_domain_knowledge_to_experiment(
        action_csv_path=t4b_spec["action_csv"],
        event_csv_path=t4b_spec["event_csv"],
        data_dir=DATA_DIR,
        condition_label="Test_5_NeuroSymbolic",
    )

    t5_action_csv = os.path.join(TEST5_DIR, "qwen3_exp5_neurosymbolic_action_level.csv")
    t5_event_csv = os.path.join(TEST5_DIR, "qwen3_exp5_neurosymbolic_event_log.csv")
    t5_xes_path = os.path.join(TEST5_DIR, "qwen3_exp5_neurosymbolic_event_log.xes")
    t5_audit_json = os.path.join(TEST5_DIR, "qwen3_exp5_dk_audit_report.json")

    df_t5_actions.to_csv(t5_action_csv, index=False)
    df_t5_events.to_csv(t5_event_csv, index=False)
    export_ieee_xes(df_t5_events, t5_xes_path)
    with open(t5_audit_json, "w", encoding="utf-8") as f:
        json.dump(audit_t5, f, indent=2)

    print("=== TEST 5 AUDIT SUMMARY ===")
    print(f"VLM (Test 4b) Macro Accuracy: {audit_t5['vlm_macro_accuracy_pct']:.1f}%")
    print(f"DK  (Test 5)  Macro Accuracy: {audit_t5['dk_macro_accuracy_pct']:.1f}%")
    print(f"Macro interventions: {audit_t5['macro_overrides']} | Micro interventions: {audit_t5['micro_overrides']}")
    print("\nMacro interventions detail:")
    for item in audit_t5["macro_interventions"]:
        print(f"  [{item['rule_id']}] {item['action_id']}: {item['from']} -> {item['to']} | {item['reason']}")
    print("\nMicro interventions detail:")
    for item in audit_t5["micro_interventions"]:
        print(f"  [{item['rule_id']}] {item['action_id']} w{item['window_idx']} ({item['interval_s']}): {item['from']} -> {item['to']} | {item['reason']}")

    # 2. Cross-stage robustness check across Tests 1..4b
    robust_rows = []
    for spec in STAGE_SPECS:
        df_a_in = pd.read_csv(spec["action_csv"])
        df_e_in = pd.read_csv(spec["event_csv"])
        _, df_e_dk, aud = apply_domain_knowledge_to_experiment(
            action_csv_path=spec["action_csv"],
            event_csv_path=spec["event_csv"],
            data_dir=DATA_DIR,
            condition_label=f"{spec['key']}_DK",
        )
        robust_rows.append({
            "stage": spec["label"],
            "vlm_macro_acc_pct": aud["vlm_macro_accuracy_pct"],
            "dk_macro_acc_pct": aud["dk_macro_accuracy_pct"],
            "macro_overrides": aud["macro_overrides"],
            "micro_overrides": aud["micro_overrides"],
            "vlm_unique_activities": int(df_e_in["concept:name"].nunique()),
            "dk_unique_activities": int(df_e_dk["concept:name"].nunique()),
        })
    df_robust = pd.DataFrame(robust_rows)
    df_robust.to_csv(os.path.join(REPORT_DIR, "dk_robustness_across_all_tests.csv"), index=False)
    print("\n=== CROSS-STAGE DK ROBUSTNESS ===")
    print(df_robust.to_string(index=False))

    # 3. Unified 6-stage ablation summary & per-action matrix
    summary_rows = []
    stage_events_list: list[tuple[str, pd.DataFrame]] = []
    per_action_dict: dict[str, pd.Series] = {}
    short_labels: list[str] = []

    for spec in STAGE_SPECS:
        df_a = pd.read_csv(spec["action_csv"])
        df_e = pd.read_csv(spec["event_csv"])
        summary_rows.append(summarize_stage(spec["label"], spec["short_label"], df_a, df_e))
        stage_events_list.append((spec["label"], df_e))
        short_labels.append(spec["short_label"])
        if "expected_category" not in per_action_dict:
            per_action_dict["action_id"] = df_a["action_id"]
            per_action_dict["expected_category"] = df_a["expected_category"]
        per_action_dict[spec["key"]] = df_a["qwen3_predicted_category"]

    # Append Test 5
    t5_label = "Test 5: Neuro-Symbolic (Test 4b + Domain Knowledge)"
    t5_short = "T5\nNeuro-Symb"
    summary_rows.append(summarize_stage(t5_label, t5_short, df_t5_actions, df_t5_events))
    stage_events_list.append((t5_label, df_t5_events))
    short_labels.append(t5_short)
    per_action_dict["Test 5"] = df_t5_actions["qwen3_predicted_category"]

    df_summary = pd.DataFrame(summary_rows)
    df_per_action = pd.DataFrame(per_action_dict)

    df_summary.to_csv(os.path.join(REPORT_DIR, "ablation_6stage_summary.csv"), index=False)
    df_per_action.to_csv(os.path.join(REPORT_DIR, "ablation_6stage_per_action.csv"), index=False)
    write_latex_6stage_table(df_summary, os.path.join(REPORT_DIR, "latex_table_6stage_ablation.tex"))
    write_latex_dk_table(audit_t5, os.path.join(REPORT_DIR, "latex_table_dk_interventions.tex"))

    print("\n=== 6-STAGE ABLATION SUMMARY ===")
    print(df_summary.drop(columns=["Short_Label"]).to_string(index=False))

    # 4. Generate 3 high-resolution figures
    plot_fig1_ablation_progression(
        df_summary=df_summary,
        short_labels=short_labels,
        out_path=os.path.join(REPORT_DIR, "fig1_ablation_progression.png"),
    )
    plot_fig2_activity_distribution(
        stage_events=stage_events_list,
        out_path=os.path.join(REPORT_DIR, "fig2_activity_distribution_evolution.png"),
    )
    plot_fig3_dfg_comparison(
        df_t1=stage_events_list[0][1],
        df_t4b=stage_events_list[4][1],
        df_t5=stage_events_list[5][1],
        out_path=os.path.join(REPORT_DIR, "fig3_dfg_comparison_t1_t4b_t5.png"),
    )
    print("\nGenerated all CSVs, LaTeX tables, IEEE XES, and 3 PNG figures successfully.")


if __name__ == "__main__":
    main()
