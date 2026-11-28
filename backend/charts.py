"""Publication-grade 300 DPI Matplotlib PNG chart generators for MMSTV.

All charts use plain-English human-readable labels (zero raw internal feature names)
and return raw PNG bytes suitable for Streamlit display and report downloads.
"""
from __future__ import annotations

import importlib
import io
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

stage2 = importlib.import_module("backend.2_fuse_and_train_cohort")

PALETTE = {
    "navy": "#14213D",
    "teal": "#0F766E",
    "amber": "#B45309",
    "crimson": "#B91C1C",
    "slate": "#475569",
    "light": "#CBD5E1",
    "soft_teal": "#99F6E4",
}

STAGE1_LABELS = {
    "pr_commits_total": "PR Commit Count",
    "pr_ai_code_ratio": "AI-Code Ratio (Xiao et al., 2024)",
    "pr_raw_churn": "Raw PR Code Churn (Additions + Deletions)",
    "pr_churn": "Raw PR Code Churn (Additions + Deletions)",
    "pr_net_churn_ratio": "Net Code Churn Ratio",
    "pr_changed_files": "Files Changed in PR",
    "pr_body_chars": "PR Description Length (Characters)",
    "pr_title_chars": "PR Title Length",
    "pr_del_add_ratio": "Deletions-to-Additions Ratio",
    "pr_churn_per_file": "Code Churn per File",
    "pr_review_participants": "Number of PR Review Participants",
    "agg_prompt_words_total": "Total Words in Linked AI Prompts",
    "agg_code_lines_total": "Total AI-Generated Code Lines",
    "agg_n_turns_total": "Total Prompt-Response Turns",
    "agg_n_chats": "Number of Linked AI Chats",
    "fp_code_line_ratio": "Pasted-Code Density in Prompt",
    "fp_words": "First Prompt Length (Words)",
    "fp_chars": "First Prompt Length (Characters)",
    "fp_constraints": "Explicit Constraints in Prompt",
    "meta_days_since_release": "Days Since ChatGPT Release",
    "gh_event_total": "Repository GitHub Activity Volume",
    "gh_reviews_per_pr": "Repository Reviews per PR",
    "gh_pr_merge_rate": "Repository Historical Merge Rate",
}


def _humanize_stage1(feat: str) -> str:
    if feat in STAGE1_LABELS:
        return STAGE1_LABELS[feat]
    if feat.startswith("fp_svd_"):
        return f"Prompt Topic Dimension {feat.split('_')[-1]}"
    if feat.startswith("meta_lang_"):
        return f"Repo Language: {feat[10:].title()}"
    if feat.startswith("fp_int_"):
        return "Prompt Intent: " + feat[7:].replace("_", " ").title()
    return feat.replace("pr_", "PR ").replace("gh_", "Repo ").replace("fp_", "Prompt ").replace("_", " ").title()


def _style_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", linestyle="--", alpha=0.35, color="#94A3B8")
    ax.set_axisbelow(True)


def _fig_to_png_bytes(fig: plt.Figure, dpi: int = 300) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()


def plot_assessment_shap_png(
    pp_contrib: dict[str, float],
    cdrs_pct: float,
    base_prob: float,
    top_n: int = 8,
) -> bytes:
    """300 DPI plain-English SHAP root-cause bar chart for a single diagnostic report."""
    ranked = sorted(pp_contrib.items(), key=lambda kv: abs(kv[1]), reverse=True)[:top_n]
    ranked = list(reversed(ranked))
    labels = [stage2.PLAIN_FEATURE_LABELS.get(k, "Workflow factor") for k, _ in ranked]
    vals = [float(v) for _, v in ranked]
    colors = [PALETTE["crimson"] if v > 0 else PALETTE["teal"] for v in vals]

    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    y = np.arange(len(labels))
    bars = ax.barh(y, vals, color=colors, height=0.62, edgecolor="none")
    ax.axvline(0.0, color=PALETTE["navy"], linewidth=1.1)
    _style_ax(ax)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.5)
    ax.set_xlabel("Impact on Code Defect Risk Score (Percentage Points)", fontsize=10, fontweight="bold")
    ax.set_title(
        f"SHAP Root-Cause Attribution · Baseline {base_prob * 100:.1f}% → Predicted CDRS {cdrs_pct:.1f}%",
        fontsize=11.5,
        fontweight="bold",
        color=PALETTE["navy"],
        pad=10,
    )

    max_abs = max([abs(v) for v in vals] + [5.0])
    ax.set_xlim(-max_abs * 1.28, max_abs * 1.28)
    for bar, v in zip(bars, vals):
        offset = max_abs * 0.03
        x_pos = v + offset if v >= 0 else v - offset
        ha = "left" if v >= 0 else "right"
        ax.text(
            x_pos,
            bar.get_y() + bar.get_height() / 2.0,
            f"{v:+.1f} pp",
            va="center",
            ha=ha,
            fontsize=8.8,
            fontweight="bold",
            color=PALETTE["crimson"] if v > 0 else PALETTE["teal"],
        )

    fig.tight_layout()
    return _fig_to_png_bytes(fig, dpi=300)


def plot_fig1_merge_gate_png(public_bundle: dict[str, Any]) -> bytes:
    """Figure 1: Public DevGPT Merge Gate Analysis (Merged vs Closed-Unmerged AI-Code Ratio)."""
    mwu = public_bundle["mann_whitney_r_ai"]
    plot_data = public_bundle["mwu_plot_data"]
    merged = np.log1p(np.asarray(plot_data["merged_r_ai"], dtype=float))
    unmerged = np.log1p(np.asarray(plot_data["unmerged_r_ai"], dtype=float))

    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    bp = ax.boxplot(
        [unmerged, merged],
        orientation="horizontal",
        widths=0.48,
        patch_artist=True,
        showfliers=False,
        medianprops=dict(color=PALETTE["navy"], linewidth=2.0),
    )
    for box, col in zip(bp["boxes"], [PALETTE["light"], PALETTE["teal"]]):
        box.set_facecolor(col)
        box.set_edgecolor(PALETTE["navy"])
        box.set_linewidth(1.1)

    ax.set_yticks([1, 2])
    ax.set_yticklabels([
        f"Closed Unmerged PRs (n={mwu['n_unmerged']})\nMedian r_AI = {mwu['unmerged_median_r_ai']:.3f}",
        f"Merged PRs (n={mwu['n_merged']})\nMedian r_AI = {mwu['merged_median_r_ai']:.3f}",
    ], fontsize=9.5)
    _style_ax(ax)
    ax.set_xlabel("log(1 + AI-Code Ratio)  [Xiao et al., MSR 2024: r_AI = L_GPT / max(A_PR, 1)]", fontsize=9.5, fontweight="bold")
    ax.set_title(
        f"Figure 1 · Public DevGPT Merge Gate Analysis (Mann-Whitney U = {mwu['mann_whitney_u']:,.0f}, p = {mwu['p_value']:.2e})",
        fontsize=10.5,
        fontweight="bold",
        color=PALETTE["navy"],
        pad=10,
    )
    ax.text(
        0.98,
        0.06,
        "Merged PRs carry higher median AI-code ratio;\nstandard PR merge gates do not screen AI volume.",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8FAFC", edgecolor=PALETTE["light"]),
    )
    fig.tight_layout()
    return _fig_to_png_bytes(fig, dpi=300)


def plot_fig2_global_shap_png(public_bundle: dict[str, Any], stage2_bundle: dict[str, Any] | None = None, top_n: int = 8) -> bytes:
    """Figure 2: Global XGBoost Feature Importance (Mean |SHAP|) in plain English."""
    imp1 = public_bundle["importance"]["pr_merged"].copy()
    # Collapse SVD topic dimensions into one clean group so labels stay readable
    imp1["clean_label"] = imp1["feature"].map(lambda f: "Prompt Wording & Topic (TF-IDF SVD)" if f.startswith("fp_svd_") else _humanize_stage1(f))
    imp1 = imp1.groupby("clean_label", as_index=False)["mean_abs_shap"].sum().sort_values("mean_abs_shap", ascending=False).head(top_n).iloc[::-1]

    ncols = 2 if stage2_bundle is not None else 1
    fig, axes = plt.subplots(1, ncols, figsize=(11.2 if ncols == 2 else 7.5, 4.5))
    if ncols == 1:
        axes = [axes]

    ax1 = axes[0]
    cols1 = [PALETTE["amber"] if "AI-Code Ratio" in lbl else PALETTE["teal"] for lbl in imp1["clean_label"]]
    ax1.barh(imp1["clean_label"], imp1["mean_abs_shap"], color=cols1, height=0.62)
    _style_ax(ax1)
    ax1.set_xlabel("Mean |SHAP Value| (Log-Odds)", fontsize=9.5, fontweight="bold")
    ax1.set_title("(a) Stage 1: Public DevGPT PR Merge Drivers", fontsize=10.2, fontweight="bold", color=PALETTE["navy"])
    ax1.tick_params(axis="y", labelsize=8.8)

    if stage2_bundle is not None:
        imp2 = stage2_bundle["global_importance"].head(top_n).iloc[::-1]
        ax2 = axes[1]
        cols2 = [PALETTE["crimson"] if ("Verification" in lbl or "Workload" in lbl) else PALETTE["navy"] for lbl in imp2["label"]]
        ax2.barh(imp2["label"], imp2["mean_abs_shap"], color=cols2, height=0.62)
        _style_ax(ax2)
        ax2.set_xlabel("Mean |SHAP Value| (Log-Odds)", fontsize=9.5, fontweight="bold")
        ax2.set_title("(b) Stage 2: Defect Risk (CDRS) Drivers", fontsize=10.2, fontweight="bold", color=PALETTE["navy"])
        ax2.tick_params(axis="y", labelsize=8.8)

    fig.suptitle("Figure 2 · Global XGBoost + Tree SHAP Feature Importance", fontsize=11.5, fontweight="bold", color=PALETTE["navy"], y=1.02)
    fig.tight_layout()
    return _fig_to_png_bytes(fig, dpi=300)


def plot_fig3_ablation_png(benchmark_report: dict[str, Any]) -> bytes:
    """Figure 3: SPACE/Tech-Only vs Human-Only vs Fused MMSTV Ablation Benchmark."""
    ab = benchmark_report["ablation"]
    short_names = {
        "Technical-Only (SPACE Activity/Telemetry Proxy)": "Tech-Only\n(SPACE Proxy)",
        "Human-Only (Survey Constructs)": "Human-Only\n(Survey)",
        "Fused MMSTV (Technical Priors + Human Verification)": "Fused MMSTV\n(Tech + Human)",
    }
    keys = [k for k in short_names if k in ab]
    labels = [short_names[k] for k in keys]
    aucs = [ab[k]["cdrs_roc_auc"] or 0.0 for k in keys]
    rmses = [ab[k]["pvi_rmse"] for k in keys]
    colors = [PALETTE["light"], PALETTE["slate"], PALETTE["teal"]][:len(keys)]

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.6, 4.2))
    x = np.arange(len(keys))

    b1 = a1.bar(x, aucs, width=0.52, color=colors, edgecolor=PALETTE["navy"], linewidth=0.9)
    a1.axhline(0.5, linestyle="--", color=PALETTE["amber"], linewidth=1.0, label="Chance (0.50)")
    a1.set_xticks(x)
    a1.set_xticklabels(labels, fontsize=9)
    a1.set_ylim(0, 1.08)
    a1.set_ylabel("ROC-AUC (5-Fold GroupKFold)", fontsize=9.5, fontweight="bold")
    a1.set_title("(a) Defect Risk Classification (Higher = Better)", fontsize=10, fontweight="bold", color=PALETTE["navy"])
    a1.spines["top"].set_visible(False)
    a1.spines["right"].set_visible(False)
    a1.grid(axis="y", linestyle="--", alpha=0.35)
    a1.legend(frameon=False, fontsize=8.5, loc="lower right")
    for bar, v in zip(b1, aucs):
        a1.text(bar.get_x() + bar.get_width() / 2, v + 0.02, f"{v:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    b2 = a2.bar(x, rmses, width=0.52, color=colors, edgecolor=PALETTE["navy"], linewidth=0.9)
    a2.set_xticks(x)
    a2.set_xticklabels(labels, fontsize=9)
    a2.set_ylim(0, max(rmses + [0.5]) * 1.25)
    a2.set_ylabel("Velocity RMSE (Lower = Better)", fontsize=9.5, fontweight="bold")
    a2.set_title("(b) Project Velocity Regression (Lower = Better)", fontsize=10, fontweight="bold", color=PALETTE["navy"])
    a2.spines["top"].set_visible(False)
    a2.spines["right"].set_visible(False)
    a2.grid(axis="y", linestyle="--", alpha=0.35)
    for bar, v in zip(b2, rmses):
        a2.text(bar.get_x() + bar.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    src = benchmark_report.get("data_source", "cohort")
    fig.suptitle(
        f"Figure 3 · Ablation Benchmark ({benchmark_report['cv_folds']}-Fold Team-Grouped CV, n={benchmark_report['n_rows']}, source={src})",
        fontsize=11,
        fontweight="bold",
        color=PALETTE["navy"],
        y=1.02,
    )
    fig.tight_layout()
    return _fig_to_png_bytes(fig, dpi=300)


def plot_fig4_calibration_reliability_png(benchmark_report: dict[str, Any]) -> bytes:
    """Figure 4: Cohort Outcome Calibration + Cronbach's Alpha Psychometric Reliability."""
    cal_df = pd.DataFrame(benchmark_report.get("calibration_records", []))
    rel = [r for r in benchmark_report.get("reliability", []) if r.get("alpha") is not None]

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.2, 4.3))

    # Panel (a): Calibration plot (Predicted CDRS vs Actual Defect Rate)
    if len(cal_df) >= 5 and cal_df["pred_cdrs"].nunique() >= 3:
        n_bins = min(6, cal_df["pred_cdrs"].nunique())
        cal_df["bin"] = pd.qcut(cal_df["pred_cdrs"], n_bins, duplicates="drop")
        grouped = cal_df.groupby("bin", observed=True).agg(
            pred=("pred_cdrs", "mean"),
            actual=("actual_defect_bin", "mean"),
            n=("actual_defect_bin", "size"),
        ).reset_index()
        a1.plot([0, 1], [0, 1], linestyle="--", color="#94A3B8", linewidth=1.2, label="Perfect Calibration")
        a1.plot(grouped["pred"], grouped["actual"], marker="o", color=PALETTE["teal"], linewidth=2.2, markersize=6, label="XGBoost CDRS")
        a1.set_xlim(-0.02, 1.02)
        a1.set_ylim(-0.02, 1.05)
        a1.legend(frameon=False, fontsize=8.5, loc="upper left")
    else:
        a1.text(0.5, 0.5, "Insufficient calibration bins yet", ha="center", va="center", transform=a1.transAxes)
    a1.set_xlabel("Predicted Code Defect Risk Score (CDRS)", fontsize=9.5, fontweight="bold")
    a1.set_ylabel("Observed Share with >= 3 Post-Merge Bugs", fontsize=9.5, fontweight="bold")
    a1.set_title("(a) Defect Risk Calibration (Out-of-Fold)", fontsize=10, fontweight="bold", color=PALETTE["navy"])
    a1.spines["top"].set_visible(False)
    a1.spines["right"].set_visible(False)
    a1.grid(linestyle="--", alpha=0.35)

    # Panel (b): Cronbach's alpha bar chart
    if rel:
        scale_names = {
            "E": "Vroom Expectancy (E)",
            "VROOM_E": "Vroom Expectancy (E)",
            "I": "Vroom Instrumentality (I)",
            "VROOM_I": "Vroom Instrumentality (I)",
            "V": "Vroom Valence (V)",
            "VROOM_V": "Vroom Valence (V)",
            "MLQ_TRANS": "Transformational Leadership",
            "SPAN": "Span of Control Overload",
            "v": "Verification Effort (v)",
            "Verification_v": "Verification Effort (v)",
        }
        names = [scale_names.get(r["scale"], r["scale"]) for r in rel]
        alphas = [float(r["alpha"]) for r in rel]
        cols = [PALETTE["teal"] if a >= 0.70 else PALETTE["amber"] for a in alphas]
        y = np.arange(len(names))
        bars = a2.barh(y, alphas, color=cols, height=0.56)
        a2.axvline(0.70, linestyle="--", color=PALETTE["crimson"], linewidth=1.2, label="Nunnally Threshold (0.70)")
        a2.set_yticks(y)
        a2.set_yticklabels(names, fontsize=9)
        a2.set_xlim(0, 1.08)
        _style_ax(a2)
        a2.set_xlabel("Cronbach's Alpha (Cronbach, 1951)", fontsize=9.5, fontweight="bold")
        a2.set_title("(b) Psychometric Internal Consistency", fontsize=10, fontweight="bold", color=PALETTE["navy"])
        a2.legend(frameon=False, fontsize=8.5, loc="lower right")
        for bar, val in zip(bars, alphas):
            a2.text(min(val + 0.02, 0.98), bar.get_y() + bar.get_height() / 2, f"{val:.2f}", va="center", fontsize=8.8, fontweight="bold")
    else:
        a2.text(0.5, 0.5, "Needs >= 3 respondents for Cronbach's alpha", ha="center", va="center", transform=a2.transAxes)

    fig.suptitle("Figure 4 · Psychometric Reliability & Cohort Outcome Calibration", fontsize=11, fontweight="bold", color=PALETTE["navy"], y=1.02)
    fig.tight_layout()
    return _fig_to_png_bytes(fig, dpi=300)


def plot_fig5_archetypes_png(stage2_bundle: dict[str, Any]) -> bytes:
    """Figure 5: Human-AI Behavioral Archetypes (154-Respondent Cohort, 300 DPI PNG)."""
    profiles = stage2_bundle["archetypes"]["profiles"]
    prof_df = pd.DataFrame(profiles).sort_values("defect_rate", ascending=True).reset_index(drop=True)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.4, 4.5), gridspec_kw={"width_ratios": [1.05, 1.15]})

    # Panel (a): Cohort share + actual Section S5 defect rate per archetype
    y = np.arange(len(prof_df))
    labels = [f"{r['label']}\n({r['cohort_pct']:.1f}%, n={r['n']})" for _, r in prof_df.iterrows()]
    defect_pcts = prof_df["defect_rate"].values * 100.0
    cols = [
        PALETTE["crimson"] if d >= 35 else PALETTE["amber"] if d >= 15 else PALETTE["teal"]
        for d in defect_pcts
    ]
    bars = a1.barh(y, defect_pcts, color=cols, height=0.55)
    a1.set_yticks(y)
    a1.set_yticklabels(labels, fontsize=8.8)
    _style_ax(a1)
    a1.set_xlim(0, max(defect_pcts.max() * 1.32, 20.0))
    a1.set_xlabel("Actual Post-Merge Defect Rate (% with >= 3 Bugs)", fontsize=9.2, fontweight="bold")
    a1.set_title("(a) Archetype Cohort Share & Real Defect Rate", fontsize=10, fontweight="bold", color=PALETTE["navy"])
    for bar, (_, r) in zip(bars, prof_df.iterrows()):
        val = r["defect_rate"] * 100.0
        a1.text(
            val + 1.2,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.1f}% bugs · rework {r['mean_rework_ord']:.2f}/3",
            va="center",
            fontsize=8.2,
            fontweight="bold",
            color=PALETTE["navy"],
        )

    # Panel (b): Behavioral profile heatmap across normalized [0, 1] constructs
    # Panel (b): Behavioral profile heatmap
    trait_cols = [
        ("mean_verify_effort", "Verification\nRigor (v)"),
        ("mean_prompt_detail", "Prompt\nDetail"),
        ("mean_vroom_M", "Vroom\nMotivation\n(M)"),
        ("mean_mlq_transformational", "Transformational\nLeadership"),
        ("mean_span_of_control", "Span\nOverload"),
    ]

    mat = prof_df[[c for c, _ in trait_cols]].values.astype(float)

    im = a2.imshow(
        mat,
        cmap="YlGnBu",
        aspect="auto",
        vmin=0.25,
        vmax=0.95
    )

    a2.set_xticks(np.arange(len(trait_cols)))
    a2.set_xticklabels(
        [lbl for _, lbl in trait_cols],
        fontsize=8.5,
        rotation=0,
        ha="center",
        linespacing=1.5
    )

    a2.tick_params(axis="x", pad=9)

    a2.set_yticks(y)
    a2.set_yticklabels(prof_df["label"].tolist(), fontsize=8.8)

    a2.set_title(
        "(b) Normalized Behavioral Construct Profile [0–1]",
        fontsize=10,
        fontweight="bold",
        color=PALETTE["navy"],
        pad=12
    )

    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            a2.text(
                j, i, f"{v:.2f}",
                ha="center",
                va="center",
                fontsize=8.5,
                fontweight="bold",
                color="white" if v > 0.65 else "black"
            )

    fig.colorbar(im, ax=a2, fraction=0.04, pad=0.04)

    # Give the heatmap more horizontal space
    fig.set_size_inches(13, 5.2)
    fig.subplots_adjust(
        left=0.12,
        right=0.96,
        bottom=0.20,
        top=0.84,
        wspace=0.48
    )
    n_total = stage2_bundle.get("n_rows", 154)
    fig.suptitle(
        f"Figure 5 · Human-AI Behavioral Archetypes ({n_total}-Respondent Cohort, 4-Cluster KMeans + XGBoost SHAP)",
        fontsize=11,
        fontweight="bold",
        color=PALETTE["navy"],
        y=1.02,
    )
    fig.tight_layout()
    return _fig_to_png_bytes(fig, dpi=300)
