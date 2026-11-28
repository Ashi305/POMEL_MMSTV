"""Generate paper figures from the real POMEL_MMSTV outputs."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(sys.argv[1]); OUT = Path(sys.argv[2]); OUT.mkdir(exist_ok=True, parents=True)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                     "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "legend.fontsize": 7, "axes.spines.top": False, "axes.spines.right": False})
DARK, MID, LIGHT = "#1f3b5c", "#5b84b1", "#c9d6e6"

# ---------- Fig 1: architecture ----------
fig, ax = plt.subplots(figsize=(3.5, 3.3)); ax.set_xlim(0, 10); ax.set_ylim(0, 10.1); ax.axis("off")
def box(x, y, w, h, title, body, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.25", fc=fc, ec=DARK, lw=0.8))
    ax.text(x + w / 2, y + h - 0.22, title, ha="center", va="top", fontsize=7, weight="bold", color="black")
    ax.text(x + w / 2, y + h - 0.68, body, ha="center", va="top", fontsize=6.0, linespacing=1.2)
def arrow(x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", lw=0.8, color=DARK))
box(0.2, 7.3, 4.6, 2.7, "Layer 1: Technical telemetry",
    "DevGPT chats (11,634)\nGH Archive events (851 repos)\nPrompt features, TF-IDF+SVD,\n8 k-means archetypes,\nPR size & AI-code ratio", LIGHT)
box(5.2, 7.3, 4.6, 2.7, "Layer 2: Human calibration",
    "Google Form survey (Likert 1-5)\nVroom E, I, V and M = E x I x V\nMLQ transformational /\npassive leadership,\nspan of control, review load", "#e8e8e8")
box(0.2, 5.0, 9.6, 1.6, "Behavioral Alignment & Late Fusion (backend/2_fuse_and_train_cohort.py)",
    "100% anonymous S1-S4 constructs + optional ID_TEAM passphrase\nmatched to Stage-1 DevGPT empirical priors (zero PII / zero GitHub scraping)", "white")
box(0.2, 2.4, 4.6, 1.9, "XGBoost + Tree SHAP", "GroupKFold by anonymous team\n(5 folds), explainable\nfeature attributions", LIGHT)
box(5.2, 2.4, 4.6, 1.9, "Behavioral Archetypes", "4-cluster KMeans + XGBoost\nSHAP archetype classifier\non 154-respondent cohort", LIGHT)
box(0.2, 0.1, 9.6, 1.6, "Managerial outputs",
    "Calibrated Project Velocity Index (PVI)  |  Code Defect Risk Score (CDRS)\nplain-English SHAP diagnostics in Streamlit dashboard", "white")
for xx in (2.5, 7.5):
    arrow(xx, 7.3, xx, 6.75); arrow(xx, 5.0, xx, 4.45); arrow(xx, 2.4, xx, 1.85)
fig.tight_layout(pad=0.1); fig.savefig(OUT / "fig1_architecture.png", dpi=300); plt.close(fig)

# ---------- Fig 2: model vs baseline ----------
M = {t: json.load(open(ROOT / "models_out" / t / "cv_metrics.json")) for t in
     ["chat_followup", "pr_merged", "chat_code_yield", "pr_churn"]}
fig, (a1, a2) = plt.subplots(1, 2, figsize=(3.5, 2.2))
lab = ["chat_followup", "pr_merged"]; x = np.arange(2); w = 0.36
a1.bar(x - w / 2, [0.5, 0.5], w, color=LIGHT, ec=DARK, lw=0.5, label="Chance")
a1.bar(x + w / 2, [M[t]["roc_auc"] for t in lab], w, color=DARK, label="XGBoost")
for i, t in enumerate(lab): a1.text(i + w / 2, M[t]["roc_auc"] + 0.01, f"{M[t]['roc_auc']:.3f}", ha="center", fontsize=6)
a1.set_xticks(x, ["Follow-up", "PR merged"]); a1.set_ylim(0, 0.8); a1.set_ylabel("ROC-AUC (grouped CV)"); a1.set_title("(a) Classification")
a1.legend(frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.18))
lab = ["chat_code_yield", "pr_churn"]
a2.bar(x - w / 2, [M[t]["baseline_rmse"] for t in lab], w, color=LIGHT, ec=DARK, lw=0.5, label="Mean baseline")
a2.bar(x + w / 2, [M[t]["rmse"] for t in lab], w, color=DARK, label="XGBoost")
for i, t in enumerate(lab): a2.text(i + w / 2, M[t]["rmse"] + 0.03, f"{M[t]['rmse']:.2f}", ha="center", fontsize=6)
a2.set_xticks(x, ["Code yield", "PR churn"]); a2.set_ylim(0, 2.4); a2.set_ylabel("RMSE (lower is better)"); a2.set_title("(b) Regression")
a2.legend(frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.18))
fig.tight_layout(pad=0.3); fig.savefig(OUT / "fig2_performance.png", dpi=300); plt.close(fig)

# ---------- Fig 3: SHAP pr_merged ----------
NAMES = {"pr_commits_total": "PR commit count", "pr_ai_code_ratio": "AI-code ratio", "agg_prompt_words_total": "Total prompt words",
         "fp_code_line_ratio": "Pasted-code line ratio", "meta_days_since_release": "Days since ChatGPT release",
         "pr_body_chars": "PR description length"}
imp = pd.read_csv(ROOT / "models_out/pr_merged/importance.csv").head(10)[::-1]
names = [NAMES.get(f, f.replace("fp_svd_", "Prompt topic SVD-")) for f in imp.feature]
cols = [DARK if f == "pr_ai_code_ratio" else MID for f in imp.feature]
fig, ax = plt.subplots(figsize=(3.5, 2.2))
ax.barh(names, imp.mean_abs_shap, color=cols)
ax.set_xlabel("Mean |SHAP value| (log-odds)"); fig.tight_layout(pad=0.3)
fig.savefig(OUT / "fig3_shap_pr_merged.png", dpi=300); plt.close(fig)

# ---------- Fig 4: AI-code ratio by merge outcome ----------
p = pd.read_parquet(ROOT / "data/processed/prs.parquet").dropna(subset=["y_merged"])
fig, ax = plt.subplots(figsize=(3.5, 1.9))
data = [np.log1p(p.loc[p.y_merged == 0, "pr_ai_code_ratio"].dropna()), np.log1p(p.loc[p.y_merged == 1, "pr_ai_code_ratio"].dropna())]
bp = ax.boxplot(data, orientation="horizontal", widths=0.5, patch_artist=True, showfliers=False,
                medianprops=dict(color="black"))
for b, c in zip(bp["boxes"], [LIGHT, MID]): b.set_facecolor(c); b.set_edgecolor(DARK)
ax.set_yticks([1, 2], [f"Closed unmerged (n={len(data[0])})", f"Merged (n={len(data[1])})"])
ax.set_xlabel("log(1 + AI-code ratio)"); fig.tight_layout(pad=0.3)
fig.savefig(OUT / "fig4_ai_ratio_merge.png", dpi=300); plt.close(fig)

# ---------- Fig 5: follow-up by intent ----------
c = pd.read_parquet(ROOT / "data/processed/chats.parquet")
INT = {"fp_int_write_tests": "Write tests", "fp_int_convert_translate": "Convert language", "fp_int_data_sql": "Data / SQL",
       "fp_int_generate_code": "Generate code", "fp_int_debug_fix": "Debug / fix", "fp_int_review_check": "Review / check",
       "fp_int_refactor_optimize": "Refactor", "fp_int_docs_comments": "Docs / comments", "fp_int_config_devops": "Config / DevOps",
       "fp_int_explain_learn": "Explain / learn"}
rows = sorted([(INT[k], c.loc[c[k] > 0, "y_needs_followup"].mean(), int((c[k] > 0).sum())) for k in INT], key=lambda r: r[1])
fig, ax = plt.subplots(figsize=(3.5, 2.3))
ax.barh([f"{r[0]} (n={r[2]:,})" for r in rows], [r[1] for r in rows], color=MID)
ax.axvline(c.y_needs_followup.mean(), color="black", ls="--", lw=0.8)
ax.text(c.y_needs_followup.mean() + 0.005, 9.45, f"overall {c.y_needs_followup.mean():.1%}", fontsize=6)
ax.set_xlim(0.3, 0.78); ax.set_xlabel("Share of chats continuing past the first prompt")
fig.tight_layout(pad=0.3); fig.savefig(OUT / "fig5_followup_intent.png", dpi=300); plt.close(fig)
print("figures written to", OUT)
