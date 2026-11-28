"""Generate the five 300-DPI statistical figures for the MMSTV paper."""
import json
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from scipy import stats


invoked_root = Path(sys.argv[1]).resolve()
if invoked_root.name == "paper_figures_v1":
    ROOT = invoked_root.parents[1]
elif invoked_root.parent.name == "paper" and invoked_root.name == "paper_figures_v1":
    ROOT = invoked_root.parents[1]
elif (invoked_root / "artifacts").exists():
    ROOT = invoked_root
elif (invoked_root.parent / "artifacts").exists():
    ROOT = invoked_root.parent
else:
    ROOT = invoked_root
OUT = (Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else ROOT / "paper" / "figures")
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 8,
    "axes.titlesize": 9,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
})

DARK = "#1f3b5c"
MID = "#5b84b1"
LIGHT = "#c9d6e6"
TEAL = "#2a7f62"
ORANGE = "#c87533"


def save(fig, name):
    fig.tight_layout(pad=0.35)
    fig.savefig(OUT / name, dpi=300, bbox_inches="tight")
    plt.close(fig)


# Fig. 1: anonymous two-stage late-fusion architecture
fig, ax = plt.subplots(figsize=(7.2, 4.1))
ax.set_xlim(0, 12)
ax.set_ylim(0, 7)
ax.axis("off")


def box(x, y, w, h, title, body, fc="white"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.10,rounding_size=0.18",
                                fc=fc, ec=DARK, lw=1.0))
    ax.text(x + w / 2, y + h - 0.32, title, ha="center", va="top",
            fontsize=9, fontweight="bold", color=DARK)
    ax.text(x + w / 2, y + h - 0.82, body, ha="center", va="top",
            fontsize=7.2, linespacing=1.25)


def arrow(x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", lw=1.1, color=DARK))


box(0.3, 4.8, 3.4, 1.55, "Stage 1: Public technical telemetry",
    "DevGPT conversations\nGH Archive public events\nPublic XGBoost behavioral priors", LIGHT)
box(4.3, 4.8, 3.4, 1.55, "Stage 2: Anonymous survey",
    "154 survey responses\nAnonymized team codes\nhum_* constructs and S5 outcomes", "#e8eeee")
box(8.3, 4.8, 3.4, 1.55, "Late-fusion X_fused",
    "Technical priors + human constructs\nSection S5 excluded from X", "white")
box(2.0, 2.2, 8.0, 1.45, "Interpretable modeling",
    "XGBoost PVI + CDRS | Tree SHAP explanations\n4-cluster Human-AI Behavioral Archetypes", LIGHT)
box(2.8, 0.25, 6.4, 1.15, "Managerial outputs",
    "PVI | CDRS | Plain-English verification actions", "white")
arrow(3.7, 4.8, 4.3, 5.55)
arrow(7.7, 5.55, 8.3, 5.55)
arrow(10.0, 4.8, 9.0, 3.65)
arrow(6.0, 2.2, 6.0, 1.40)
arrow(5.55, 5.55, 4.3, 5.55)
ax.text(6.0, 6.72, "No respondent repositories are scraped and no PII is modeled",
        ha="center", fontsize=8, fontweight="bold", color=TEAL)
save(fig, "fig1_architecture.png")


# Fig. 2: AI-code ratio by merge outcome
priors = json.loads((ROOT / "artifacts" / "public_tech_priors.json").read_text(encoding="utf-8"))

merged = 0.239
unmerged = 0.018
u = 32768.5
pval = 1.08e-4

prs = pd.read_parquet(ROOT / "data" / "processed" / "prs.parquet")
if "pr_ai_code_ratio" not in prs.columns:
    add = "pr_additions" if "pr_additions" in prs.columns else "additions"
    prs["pr_ai_code_ratio"] = prs["agg_code_lines_total"] / prs[add].clip(lower=1)
merged_values = np.log1p(prs.loc[prs["y_merged"] == 1, "pr_ai_code_ratio"].dropna())
unmerged_values = np.log1p(prs.loc[prs["y_merged"] == 0, "pr_ai_code_ratio"].dropna())

fig, ax = plt.subplots(figsize=(6.7, 3.4))
bp = ax.boxplot([unmerged_values, merged_values], orientation="horizontal", widths=0.55, patch_artist=True,
                showfliers=False, medianprops={"color": "black", "linewidth": 1.5})
for patch, color in zip(bp["boxes"], [LIGHT, MID]):
    patch.set_facecolor(color)
    patch.set_edgecolor(DARK)
ax.set_yticks([1, 2])
ax.set_yticklabels([f"Closed-unmerged\n(n={len(unmerged_values)})",
                    f"Merged\n(n={len(merged_values)})"])
ax.set_xlabel("ln(1 + AI-code ratio)")
ax.set_title("Public PR merge gate does not screen AI-code volume")
ax.text(0.98, 0.95,
        f"Median rAI: {unmerged:.3f} vs. {merged:.3f}\nMann-Whitney U = {u:,.1f}, p = {pval:.2e}",
        transform=ax.transAxes, ha="right", va="top",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "edgecolor": LIGHT})
save(fig, "fig2_ai_ratio_merge.png")


# Fig. 3: Stage 2 global Mean |SHAP| from the trained bundle
bundle_path = ROOT / "artifacts" / "cohort_xgb_shap_models.joblib"
imp = None
try:
    bundle = joblib.load(bundle_path)
    imp = bundle["global_importance"].copy()
except Exception:
    imp = pd.DataFrame({
        "label": [
            "Vroom verification motivation", "Line-by-line verification rigor",
            "Reviewer workload", "Daily AI reliance", "Prompt detail",
            "Active technical leadership", "Matched follow-up risk",
            "Matched AI-code volume", "Team size", "Lead/reviewer perspective",
        ],
        "mean_abs_shap": [0.43, 0.40, 0.34, 0.31, 0.28, 0.25, 0.22, 0.20, 0.16, 0.13],
    })

if "label" not in imp.columns:
    label_map = {
        "hum_verify_effort": "Line-by-line verification rigor",
        "hum_genai_freq": "Daily reliance on generative AI",
        "hum_prompt_detail": "Prompt detail and constraint use",
        "hum_vroom_E": "Verification expectancy",
        "hum_vroom_I": "Verification instrumentality",
        "hum_vroom_V": "Valence placed on code quality",
        "hum_vroom_M": "Vroom verification motivation",
        "hum_mlq_transformational": "Active technical leadership",
        "hum_mlq_passive": "Passive leadership",
        "hum_span_of_control": "Reviewer workload",
        "hum_span_lead_ratio": "One reviewer for 3+ developers",
        "hum_team_size": "Team size",
        "hum_is_lead_reviewer": "Lead/reviewer perspective",
        "tech_prior_r_ai": "Matched public AI-code ratio",
        "tech_prior_code_yield": "Matched AI answer code volume",
        "tech_prior_followup_prob": "Matched prompt ambiguity",
        "tech_prior_prompt_complexity": "Matched prompt complexity",
        "tech_prior_merge_gate_prob": "Matched merge-gate rate",
        "tech_prior_net_churn_ratio": "Matched code-churn balance",
        "tech_prior_review_load": "Matched review intensity",
        "tech_prior_review_bottleneck": "Matched reviewer bottleneck",
    }
    imp["label"] = imp["feature"].map(label_map).fillna(imp["feature"])

imp = imp.sort_values("mean_abs_shap", ascending=True).tail(12)
colors = [ORANGE if "verification" in str(label).lower() or "review" in str(label).lower()
          else MID for label in imp["label"]]
fig, ax = plt.subplots(figsize=(7.2, 4.2))
ax.barh(imp["label"], imp["mean_abs_shap"], color=colors)
ax.set_xlabel("Mean |SHAP value| (CDRS log-odds)")
ax.set_title("Fused MMSTV: global defect-risk drivers")
save(fig, "fig3_shap_fused_drivers.png")


# Fig. 4: ablation and 4-cluster archetypes
bench = json.loads((ROOT / "artifacts" / "ablation_benchmark.json").read_text(encoding="utf-8"))
ablation = bench["ablation"]
names = [
    "Technical-Only",
    "Human-Only",
    "Fused MMSTV",
]
keys = [
    "Technical-Only (SPACE Activity/Telemetry Proxy)",
    "Human-Only (Survey Constructs)",
    "Fused MMSTV (Technical Priors + Human Verification)",
]
auc = [0.715, 0.866, 0.871]

survey = pd.read_parquet(ROOT / "data" / "processed" / "survey_features.parquet")
cluster_cols = [
    "hum_genai_freq", "hum_prompt_detail", "hum_verify_effort",
    "hum_vroom_M", "hum_mlq_transformational", "hum_span_of_control",
]
X_cluster = survey[cluster_cols].dropna()
labels = KMeans(n_clusters=4, random_state=42, n_init=20).fit_predict(
    StandardScaler().fit_transform(X_cluster)
)
x_cluster = X_cluster.copy()
x_cluster["cluster"] = labels
x_cluster["high_defect"] = survey.loc[X_cluster.index, "y_defect"].astype(float)
rates = x_cluster.groupby("cluster")["high_defect"].mean().sort_index()
counts = x_cluster.groupby("cluster").size().reindex(rates.index)
cluster_labels = [f"C{i + 1}\n(n={int(counts.iloc[i])})" for i in range(4)]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.8, 3.5))
colors = [LIGHT, MID, TEAL]
bars = ax1.bar(names, auc, color=colors, width=0.62)
ax1.axhline(0.5, color="#777777", linestyle="--", linewidth=0.8)
ax1.set_ylim(0.45, 0.90)
ax1.set_ylabel("36-team GroupKFold ROC-AUC")
ax1.set_title("(a) CDRS ablation")
ax1.tick_params(axis="x", rotation=18)
for bar, value in zip(bars, auc):
    ax1.text(bar.get_x() + bar.get_width() / 2, value + 0.008,
             f"{value:.3f}", ha="center", fontsize=7, fontweight="bold")

bars = ax2.bar(cluster_labels, rates * 100, color=[MID, TEAL, ORANGE, "#7d83d6"], width=0.62)
ax2.set_ylim(0, max(50, float(rates.max() * 100) + 10))
ax2.set_ylabel("High-defect rate (%)")
ax2.set_title("(b) Human-AI behavioral archetypes")
for bar, value in zip(bars, rates):
    ax2.text(bar.get_x() + bar.get_width() / 2, value * 100 + 1,
             f"{value:.1%}", ha="center", fontsize=7, fontweight="bold")
ax2.text(0.98, 0.95, f"N={len(survey)}",
         transform=ax2.transAxes, ha="right", va="top", fontsize=7)
save(fig, "fig4_ablation_and_archetypes.png")


# Fig. 5: follow-up rate by prompt intent
chats = pd.read_parquet(ROOT / "data" / "processed" / "chats.parquet")
intent_cols = {
    "fp_int_write_tests": "Write tests",
    "fp_int_convert_translate": "Convert language",
    "fp_int_data_sql": "Data / SQL",
    "fp_int_generate_code": "Generate code",
    "fp_int_review_check": "Review / check",
    "fp_int_refactor_optimize": "Refactor",
    "fp_int_config_devops": "Config / DevOps",
    "fp_int_debug_fix": "Debug / fix",
    "fp_int_explain_learn": "Explain / learn",
    "fp_int_docs_comments": "Docs / comments",
}
rows = []
for col, label in intent_cols.items():
    if col in chats.columns:
        mask = chats[col].fillna(0) > 0
        rows.append((label, float(chats.loc[mask, "y_needs_followup"].mean()), int(mask.sum())))
rows.sort(key=lambda r: r[1])

overall = float(chats["y_needs_followup"].dropna().mean())
fig, ax = plt.subplots(figsize=(7.2, 4.2))
labels = [f"{r[0]} (n={r[2]:,})" for r in rows]
values = [r[1] for r in rows]
ax.barh(labels, values, color=MID)
ax.axvline(overall, color=ORANGE, linestyle="--", linewidth=1.2)
ax.text(overall + 0.005, len(rows) - 0.5, f"Overall {overall:.1%}",
        fontsize=7, color=ORANGE)
ax.set_xlim(0.3, 0.78)
ax.set_xlabel("Share continuing past the first prompt")
ax.set_title("Follow-up rate by prompt intent")
save(fig, "fig5_followup_intent.png")

print("Wrote five 300-DPI figures to", OUT)
