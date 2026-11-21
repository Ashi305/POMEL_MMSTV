"""Plain-English explanations built from the real numbers (no LLM, nothing invented).

Every sentence is generated from values computed on the data or from SHAP output.
Wording is deliberately cautious: these are patterns in shared chats, not proof of cause.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

INTENT_DESC = {
    "debug_fix": "ask to fix a bug or error", "generate_code": "ask for new code to be written",
    "refactor_optimize": "ask to improve or speed up code", "explain_learn": "ask for an explanation",
    "write_tests": "ask for tests", "docs_comments": "ask for documentation or comments",
    "config_devops": "are about setup, config or deployment", "review_check": "ask for a review or check",
    "convert_translate": "ask to convert code between languages", "data_sql": "involve data, SQL or JSON",
}
FLAG_DESC = {
    "fp_has_code": "include pasted code", "fp_has_stacktrace": "include an error message",
    "fp_role_prompt": "ask ChatGPT to play a role", "fp_constraints": "set explicit rules (must / only / don't)",
    "fp_step_by_step": "ask for step-by-step help", "fp_polite": "are polite (please / thanks)",
    "fp_output_format": "specify an output format", "fp_starts_imperative": "open with a direct command",
    "fp_has_url": "include a link",
    **{f"fp_int_{k}": v for k, v in INTENT_DESC.items()},
}
LABELS = {
    "fp_words": "prompt length", "fp_chars": "prompt length", "fp_lines": "number of lines in the prompt",
    "fp_code_share": "share of the prompt that is code", "fp_code_line_ratio": "how code-like the prompt is",
    "fp_code_fences": "number of code blocks pasted", "fp_n_questions": "number of questions asked",
    "fp_non_ascii_ratio": "use of non-English characters", "fp_avg_word_len": "average word length",
    "meta_days_since_release": "when the chat took place", "gh_event_total": "overall repo activity",
    "gh_prs_opened": "PRs opened in the repo", "gh_reviews": "code reviews in the repo",
    "gh_commits_pushed": "commits pushed to the repo", "gh_active_actors": "number of active contributors",
    "gh_covered": "whether GitHub activity data exists for the repo",
    "pr_churn": "PR size (lines changed)", "pr_changed_files": "files changed in the PR",
    "pr_commits_total": "commits in the PR", "pr_ai_code_ratio": "how much of the PR's code came from ChatGPT",
    "pr_review_participants": "people who reviewed the PR", "agg_n_chats": "ChatGPT chats linked to the PR",
    "agg_code_lines_total": "total code ChatGPT produced for the PR",
    "agg_n_turns_total": "total back-and-forth with ChatGPT",
}
for k, v in FLAG_DESC.items():
    LABELS.setdefault(k, v.replace("include ", "").replace("ask ", "asking ").replace("are ", ""))
NOUN = {
    "chat_followup": "chance that the chat needs follow-up questions",
    "chat_code_yield": "amount of code ChatGPT returns",
    "pr_merged": "chance the pull request is merged",
    "pr_churn": "size of the pull request",
    "pr_ttc": "time the pull request takes to close",
    "proj_velocity": "team's milestone pace",
    "code_defect_risk": "risk of 3 or more post-merge defects",
}
LABELS.update({
    "hum_vroom_E": "confidence in catching AI errors (expectancy)", "hum_vroom_I": "belief that verification is rewarded (instrumentality)",
    "hum_vroom_V": "value placed on quality (valence)", "hum_vroom_M": "overall verification motivation (E x I x V)",
    "hum_verify_effort": "self-reported verification effort", "hum_genai_freq": "how much the developer relies on AI",
    "hum_prompt_detail": "how detailed the developer's prompts are",
    "hum_mlq_transformational": "transformational leadership", "hum_mlq_passive": "passive, after-the-fact leadership",
    "hum_span_of_control": "review overload and bottlenecks", "hum_span_lead_ratio": "one reviewer for 3+ developers",
    "hum_team_mlq_transformational": "team's view of transformational leadership",
    "hum_team_mlq_passive": "team's view of passive leadership", "hum_team_span_of_control": "team's review overload",
    "coh_repo_review_latency_h": "hours until a PR gets its first review", "coh_repo_top_reviewer_share": "share of reviews done by one person",
    "coh_repo_prs_per_reviewer": "PRs per active reviewer", "coh_repo_ci_failure_rate": "share of failing CI runs",
    "coh_commits": "commits by the developer", "coh_pr_churn_median": "typical PR size",
})


def label(f: str) -> str:
    if f.startswith("fp_svd_"):
        return "the overall topic and wording"
    if f in LABELS:
        return LABELS[f]
    if f.startswith("meta_lang_"):
        return f"the repo language ({f[10:]})"
    if f.startswith("meta_source_"):
        return f"where it was shared ({f[12:]})"
    if f.startswith("hum_"):
        return f[4:].replace("_", " ")
    return f.replace("fp_", "").replace("gh_", "repo ").replace("pr_", "PR ").replace("agg_", "").replace("_", " ")


# ------------------------------------------------------------------ dataset findings
def flag_effects(chats: pd.DataFrame, min_n: int = 30) -> pd.DataFrame:
    rows = []
    for f, desc in FLAG_DESC.items():
        if f not in chats:
            continue
        a, b = chats[chats[f] == 1], chats[chats[f] == 0]
        if len(a) < min_n or len(b) < min_n:
            continue
        p1, p0 = a["y_needs_followup"].mean(), b["y_needs_followup"].mean()
        p = chats["y_needs_followup"].mean()
        se = np.sqrt(max(p * (1 - p), 1e-9) * (1 / len(a) + 1 / len(b)))
        try:
            pv = stats.mannwhitneyu(a["fp_code_lines"], b["fp_code_lines"]).pvalue
        except ValueError:
            pv = 1.0
        rows.append(dict(f=f, desc=desc, n1=len(a), n0=len(b), fu1=p1, fu0=p0, z=(p1 - p0) / se,
                         cl1=a["fp_code_lines"].mean(), cl0=b["fp_code_lines"].mean(), p_code=pv))
    return pd.DataFrame(rows)


def key_findings(chats: pd.DataFrame, prs: pd.DataFrame | None = None, n: int = 5) -> list[str]:
    out = [f"The typical first prompt is {int(chats['fp_words'].median())} words long, and "
           f"{chats['y_needs_followup'].mean():.0%} of chats continue past the first answer."]
    fe = flag_effects(chats)
    if len(fe):
        s = fe[fe["z"].abs() >= 2.5].assign(d=lambda d: (d["fu1"] - d["fu0"]).abs()).sort_values("d", ascending=False)
        for _, r in s.head(2).iterrows():
            out.append(f"Prompts that {r['desc']} were followed up in {r['fu1']:.0%} of chats, versus {r['fu0']:.0%} "
                       f"for those that don't ({r['n1']:,} vs {r['n0']:,} chats).")
        c = fe[fe["p_code"] < 0.01].assign(d=lambda d: (d["cl1"] - d["cl0"]).abs()).sort_values("d", ascending=False)
        for _, r in c.head(2).iterrows():
            out.append(f"Prompts that {r['desc']} got about {r['cl1']:.0f} lines of code back on average, versus "
                       f"{r['cl0']:.0f} for those that don't.")
    if prs is not None and "y_merged" in prs:
        lab = prs.dropna(subset=["y_merged"])
        if len(lab) >= 20:
            out.append(f"Of {len(lab)} closed pull requests that cite ChatGPT, {lab['y_merged'].mean():.0%} were merged.")
    return out[:n]


def cap_depth(chats):
    one = (chats["agg_n_turns"] == 1).mean()
    long_ = (chats["agg_n_turns"] >= 5).mean()
    return f"{one:.0%} of chats are a single question and answer, while {long_:.0%} go on for 5 or more prompts."


def cap_length(chats):
    q = chats["fp_words"].quantile([0.25, 0.5, 0.75])
    return (f"Half of first prompts are under {q[0.5]:.0f} words; a quarter are under {q[0.25]:.0f} and a quarter "
            f"are over {q[0.75]:.0f}.")


def cap_intent(chats):
    s = pd.Series({k: chats[f"fp_int_{k}"].mean() for k in INTENT_DESC}).sort_values(ascending=False)
    a, b = s.index[0], s.index[1]
    return (f"The most common request is to {INTENT_DESC[a]} ({s[a]:.0%} of chats), then to {INTENT_DESC[b]} "
            f"({s[b]:.0%}). One prompt can do several of these at once.")


def cap_style(chats):
    cols = {k: chats[k].mean() for k in FLAG_DESC if k in chats and not k.startswith("fp_int_")}
    s = pd.Series(cols).sort_values(ascending=False)
    return (f"{s.iloc[0]:.0%} of prompts {FLAG_DESC[s.index[0]]}, and {s.iloc[1]:.0%} {FLAG_DESC[s.index[1]]}. "
            f"Only {chats['fp_role_prompt'].mean():.0%} use 'act as...' style role prompts.")


def cap_assoc(chats):
    fe = flag_effects(chats)
    if fe.empty:
        return "Not enough data to compare groups reliably."
    r = fe.reindex(fe["z"].abs().sort_values(ascending=False).index).iloc[0]
    return (f"The clearest gap is for prompts that {r['desc']}: {r['fu1']:.0%} continue past turn 1 versus {r['fu0']:.0%} "
            f"without. Small gaps can be chance, and these show a pattern, not that one thing causes the other.")


# ------------------------------------------------------------------ model verdicts
def model_summary(name: str, kind: str, cv: dict) -> list[str]:
    noun = NOUN[name]
    out = []
    if kind == "clf":
        auc = cv.get("roc_auc")
        if auc is not None:
            v = ("no better than guessing" if auc < 0.55 else "only slightly better than guessing" if auc < 0.65
                 else "moderately good" if auc < 0.75 else "fairly good")
            out.append(f"Picking between the two outcomes, the model is **{v}** (ROC-AUC {auc:.2f}; 0.50 is a coin flip, "
                       f"1.00 is perfect).")
        out.append(f"Always answering with the more common outcome would be right {cv['baseline_accuracy']:.0%} of the "
                   f"time; the model is right {cv['accuracy']:.0%}.")
    else:
        imp = 1 - cv["rmse"] / cv["baseline_rmse"] if cv.get("baseline_rmse") else 0
        v = ("no better than always guessing the average" if imp < 0.02 else "only slightly better than guessing the average"
             if imp < 0.10 else "moderately better than guessing the average" if imp < 0.25 else "clearly better than guessing the average")
        out.append(f"For the {noun}, the model is **{v}**: its typical error is {imp:.0%} smaller than guessing the average every time.")
    if cv["n"] < 400:
        out.append(f"Only {cv['n']} examples were available, so treat this as a hint rather than a rule.")
    out.append("The model was tested on repositories it had never seen, so this is a fair read on new projects.")
    return out


def driver_sentences(name: str, imp: pd.DataFrame, shap_df: pd.DataFrame | None = None, k: int = 4) -> list[str]:
    noun = NOUN[name]
    imp = imp.copy()
    imp["group"] = imp["feature"].map(lambda f: "fp_svd" if f.startswith("fp_svd_") else f)
    g = imp.groupby("group")["mean_abs_shap"].sum().sort_values(ascending=False).head(k)
    out = []
    for f, _ in g.items():
        text = f"**{label(f if f != 'fp_svd' else 'fp_svd_0').capitalize()}**"
        if f != "fp_svd" and shap_df is not None and f in shap_df and f"shap__{f}" in shap_df:
            x, s = shap_df[f], shap_df[f"shap__{f}"]
            if x.nunique() > 1 and s.std() > 0:
                c = stats.spearmanr(x, s, nan_policy="omit")[0]
                if pd.notna(c) and abs(c) > 0.15:
                    binary = x.dropna().nunique() <= 2
                    how = "when present, it" if binary else "higher values"
                    verb = ("raise" if c > 0 else "lower") + ("s" if binary else "")
                    out.append(f"{text}: {how} {verb} the {noun}.")
                    continue
        out.append(text + f" matters for the {noun}, but not in one consistent direction.")
    return out


# ------------------------------------------------------------------ single prompt
def _describe(f: str, v) -> str:
    if f == "fp_polite" and v in (0, 1):
        return "your prompt is polite" if v == 1 else "your prompt is not polite"
    if f in FLAG_DESC and v in (0, 1):
        return f"your prompt {'does' if v == 1 else 'does not'} {FLAG_DESC[f]}" if not FLAG_DESC[f].startswith("are ") \
            else f"your prompt {'does' if v == 1 else 'does not'}"
    if f == "fp_words":
        return f"its length ({int(v)} words)"
    if pd.isna(v):
        return label(f)
    return f"{label(f)} ({v:.2g})"


def prompt_sentences(name: str, contrib: pd.Series, values: dict, n: int = 3) -> list[str]:
    """contrib: SHAP value per feature for one prompt (positive = raises the prediction)."""
    noun = NOUN[name]
    s = contrib.copy()
    svd = [i for i in s.index if i.startswith("fp_svd_")]
    if svd:
        tot = s[svd].sum()
        s = s.drop(svd)
        s["fp_svd"] = tot
    s = s[s.abs() > 1e-3]
    out = []
    for title, part in (("Raising the", s[s > 0].sort_values(ascending=False).head(n)),
                        ("Lowering the", s[s < 0].sort_values().head(n))):
        if part.empty:
            continue
        items = [("its overall topic and wording" if f == "fp_svd" else _describe(f, values.get(f))) for f in part.index]
        out.append(f"**{title} {noun}:** " + "; ".join(items) + ".")
    return out or ["No single feature stood out for this prompt."]

# ------------------------------------------------------------------ team health (socio-technical layer)
def team_prescriptions(E: float, I: float, V: float, v: float, trans: float, passive: float, span: float,
                       ai: float) -> list[str]:
    """Rule-based management advice for one team profile. Inputs are on the 1-5 Likert scale (v on 0-1).

    The rules restate the theory (Vroom, Bass, span of control); they are prescriptions, not model estimates.
    """
    out = []
    comp = {"expectancy": E, "instrumentality": I, "valence": V}
    weakest = min(comp, key=comp.get)
    if comp[weakest] <= 3:
        advice = {
            "expectancy": "developers doubt they can catch AI errors. Invest in test-design and code-reading practice, "
                          "and ask for tests and edge cases in prompts.",
            "instrumentality": "careful verification is not seen as rewarded. Grade or review on verified output "
                               "(tests for AI-written functions, review checklists) instead of code volume.",
            "valence": "code quality matters little to the team personally. Give ownership of modules and make "
                       "quality visible in peer evaluation.",
        }[weakest]
        out.append(f"**Motivation bottleneck: {weakest}** ({comp[weakest]:.1f}/5). Because motivation is multiplicative "
                   f"(M = E x I x V), the weakest factor caps verification effort: {advice}")
    if v < 0.5 and ai >= 3.5:
        out.append(f"**Placebo warning:** heavy AI use ({ai:.1f}/5) with low verification effort ({v:.0%}). Raw commit and "
                   "line counts overstate real progress for this team; use the calibrated velocity (PVI) instead.")
    if passive >= 3.5 or trans <= 2.5:
        out.append("**Leadership:** reviews happen only after failures (management-by-exception). Move review earlier: "
                   "agree verification standards before PRs are opened and discuss AI-generated logic in review.")
    if span >= 3.5:
        out.append(f"**Span of control:** reviewers report overload ({span:.1f}/5). Cap PR size, rotate review duty or add a "
                   "second reviewer; an overloaded reviewer approves defects they would otherwise catch.")
    return out or ["No factor is in a risk zone for this profile. Keep verification visible as AI use grows."]
