"""Evaluation benchmark and visual match-review report for b2b-entity-dedup."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data_gen import generate_directory_records
from src.resolver import B2BEntityResolver, FEATURE_NAMES


def run_evaluation(out_dir: Path) -> Dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    # Train on 60 entities, test on 40 unseen entities (strict entity-level split)
    full_df = generate_directory_records(n_entities=100, seed=101)
    full_df.to_csv(out_dir.parent / "data" / "supplier_directory_sample.csv", index=False)

    ent_ids = sorted(full_df["entity_id"].unique())
    train_ents = set(ent_ids[:60])
    train_df = full_df[full_df["entity_id"].isin(train_ents)].reset_index(drop=True)
    test_df = full_df[~full_df["entity_id"].isin(train_ents)].reset_index(drop=True)

    resolver = B2BEntityResolver(l2_reg=0.25, auto_merge_thr=0.80, review_thr=0.40).fit(train_df)
    pair_df, clustered_df = resolver.score_and_cluster(test_df)

    # Ground truth duplicate pairs in test_df
    n_test = len(test_df)
    total_possible_pairs = n_test * (n_test - 1) // 2
    ents = test_df["entity_id"].tolist()
    gt_pos_pairs = set()
    for i in range(n_test):
        for j in range(i + 1, n_test):
            if ents[i] == ents[j]:
                gt_pos_pairs.add((i, j))

    cand_pairs = set(zip(pair_df["idx_a"], pair_df["idx_b"]))
    blocking_recall = len(gt_pos_pairs & cand_pairs) / max(len(gt_pos_pairs), 1)
    pair_reduction = 1.0 - len(cand_pairs) / max(total_possible_pairs, 1)

    y_true = np.array([(r.idx_a, r.idx_b) in gt_pos_pairs for r in pair_df.itertuples()], dtype=int)
    probs = pair_df["match_prob"].to_numpy()
    y_pred = (probs >= resolver.auto_merge_thr).astype(int)

    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = len(gt_pos_pairs) - tp  # includes any pairs missed by blocking
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-8)

    # Sweep thresholds for PR curve
    thrs = np.linspace(0.10, 0.98, 45)
    precs, recs = [], []
    for t in thrs:
        yp = (probs >= t).astype(int)
        t_tp = int(((yp == 1) & (y_true == 1)).sum())
        t_fp = int(((yp == 1) & (y_true == 0)).sum())
        t_fn = len(gt_pos_pairs) - t_tp
        precs.append(t_tp / max(t_tp + t_fp, 1))
        recs.append(t_tp / max(t_tp + t_fn, 1))

    metrics = {
        "train_records": len(train_df),
        "test_records": n_test,
        "test_unique_entities": len(ent_ids) - 60,
        "total_possible_pairs": total_possible_pairs,
        "blocked_candidate_pairs": len(cand_pairs),
        "pair_reduction_pct": round(pair_reduction * 100.0, 2),
        "blocking_recall_pct": round(blocking_recall * 100.0, 2),
        "pairwise_precision_pct": round(prec * 100.0, 2),
        "pairwise_recall_pct": round(rec * 100.0, 2),
        "pairwise_f1_pct": round(f1 * 100.0, 2),
        "review_queue_pairs": int((pair_df["decision"] == "review_queue").sum()),
        "feature_weights": {k: round(float(v), 3) for k, v in zip(FEATURE_NAMES, resolver.weights_)},
    }
    (out_dir / "eval_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    # Render crisp Entity Resolution Workbench screenshot
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    fig = plt.figure(figsize=(14, 7.8), facecolor="#F8FAFC")
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.05], hspace=0.36, wspace=0.40, left=0.06, right=0.96, top=0.86, bottom=0.07)

    fig.text(0.06, 0.935, "B2B-ENTITY-DEDUP  |  Probabilistic Record Linkage & Supplier Resolution Report", color="#0F172A", fontsize=14, fontweight="bold")
    fig.text(0.06, 0.903, f"Unseen Test Split ({n_test} records, 40 entities)  •  Blocking Reduction: {metrics['pair_reduction_pct']:.1f}%  •  Pairwise F1: {metrics['pairwise_f1_pct']:.1f}% (P={metrics['pairwise_precision_pct']:.1f}%, R={metrics['pairwise_recall_pct']:.1f}%)",
             color="#475569", fontsize=10)

    # Top-left: Precision-Recall curve
    ax1 = fig.add_subplot(gs[0, 0], facecolor="#FFFFFF")
    ax1.plot(np.array(recs) * 100, np.array(precs) * 100, color="#2563EB", linewidth=2.4, label="L2-Logistic Linkage")
    ax1.scatter([rec * 100], [prec * 100], color="#DC2626", s=75, zorder=5, label=f"Auto-Merge (p≥0.80): F1={f1*100:.1f}%")
    ax1.set_xlim(50, 102)
    ax1.set_ylim(50, 102)
    ax1.set_xlabel("Recall (%)", color="#334155", fontsize=9.5)
    ax1.set_ylabel("Precision (%)", color="#334155", fontsize=9.5)
    ax1.set_title("Precision–Recall Operating Curve (Unseen Entities)", color="#0F172A", fontsize=10.5, fontweight="bold", pad=8)
    ax1.legend(loc="lower left", frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=8.8)
    ax1.grid(True, color="#E2E8F0", linestyle="--", linewidth=0.7)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Top-right: Learned Feature Weights
    ax2 = fig.add_subplot(gs[0, 1], facecolor="#FFFFFF")
    labels_pretty = ["Jaro-Winkler Name", "3-Gram TF-IDF Cos", "Token Jaccard", "Exact Clean Name", "Phone Last-8 Match", "Corp Domain Match", "City Match"]
    w_vals = resolver.weights_
    order = np.argsort(w_vals)
    cols = ["#2563EB" if v >= 0 else "#94A3B8" for v in w_vals[order]]
    bars = ax2.barh([labels_pretty[i] for i in order], w_vals[order], color=cols, height=0.58)
    ax2.set_title("Learned L2-Logistic Feature Weights (Log-Odds)", color="#0F172A", fontsize=10.5, fontweight="bold", pad=8)
    ax2.set_xlabel("Weight Coefficient", color="#334155", fontsize=9.5)
    ax2.grid(axis="x", color="#E2E8F0", linestyle="--", linewidth=0.7)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    for b, v in zip(bars, w_vals[order]):
        ax2.text(v + 0.08, b.get_y() + b.get_height() / 2, f"{v:+.2f}", va="center", color="#0F172A", fontsize=8.8, fontweight="bold")

    # Bottom full-width: Live Match Decision Table (real pairs from test split)
    ax3 = fig.add_subplot(gs[1, :], facecolor="#FFFFFF")
    ax3.axis("off")
    ax3.set_title("Sample Pairwise Resolution Decisions (Live Unseen Test Output)", color="#0F172A", fontsize=10.5, fontweight="bold", loc="left", pad=8)

    auto_s = pair_df[pair_df["decision"] == "auto_merge"].sort_values("match_prob", ascending=False).head(4)
    rev_s = pair_df[pair_df["decision"] == "review_queue"].head(2)
    dist_s = pair_df[pair_df["decision"] == "distinct"].sort_values("match_prob", ascending=False).head(2)
    sample_tbl = pd.concat([auto_s, rev_s, dist_s], ignore_index=True)

    table_data = []
    for r in sample_tbl.itertuples():
        table_data.append([
            f"{r.record_a} ↔ {r.record_b}",
            r.name_a[:34],
            r.name_b[:34],
            f"{r.match_prob:.3f}",
            r.decision.replace("_", " ").upper(),
        ])

    tbl = ax3.table(
        cellText=table_data,
        colLabels=["Pair IDs", "Source Record A", "Source Record B", "Match Prob", "Policy Action"],
        colWidths=[0.16, 0.30, 0.30, 0.10, 0.14],
        loc="center",
        cellLoc="left",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.8)
    tbl.scale(1.0, 1.55)
    for (row_i, col_i), cell in tbl.get_celld().items():
        cell.set_edgecolor("#E2E8F0")
        if row_i == 0:
            cell.set_facecolor("#1E293B")
            cell.set_text_props(color="#FFFFFF", fontweight="bold")
        else:
            cell.set_facecolor("#F8FAFC" if row_i % 2 == 0 else "#FFFFFF")
            if col_i == 4:
                txt = cell.get_text().get_text()
                if "AUTO" in txt:
                    cell.set_facecolor("#DCFCE7")
                    cell.set_text_props(color="#166534", fontweight="bold")
                elif "REVIEW" in txt:
                    cell.set_facecolor("#FEF9C3")
                    cell.set_text_props(color="#854D0E", fontweight="bold")
                else:
                    cell.set_facecolor("#F1F5F9")
                    cell.set_text_props(color="#475569", fontweight="bold")

    fig.savefig(out_dir / "screenshot_dedup_report.png", dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    return metrics


if __name__ == "__main__":
    m = run_evaluation(Path("docs"))
    print(json.dumps(m, indent=2))
