"""MMSTV - technical + socio-technical layers.  Run:  streamlit run app.py"""
import json

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from mmstv import config as C
from mmstv import explain as X
from mmstv.features.prompt_features import INTENT_NAMES, prompt_features
from mmstv.models.common import TASKS

st.set_page_config(page_title="MMSTV · socio-technical verification", layout="wide")
PAL = ["#0F766E", "#B45309", "#14213D", "#6B7FD7", "#9CA3AF", "#C2410C", "#0E7490", "#7C3AED"]
px.defaults.template = "plotly_white"
px.defaults.color_discrete_sequence = PAL
st.markdown("""<style>
.block-container{padding-top:2rem;max-width:1250px}
h1,h2,h3{letter-spacing:-0.01em}
[data-testid="stMetricValue"]{font-size:1.7rem}
.note{border-left:3px solid #0F766E;padding:.4rem .9rem;background:#EAEEF3;border-radius:2px;font-size:.92rem}
</style>""", unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def load(name):
    p = C.PROC / f"{name}.parquet"
    return pd.read_parquet(p) if p.exists() else None


@st.cache_data(show_spinner=False)
def load_info():
    p = C.PROC / "build_info.json"
    return json.loads(p.read_text()) if p.exists() else {}


@st.cache_resource(show_spinner=False)
def load_embedder():
    return joblib.load(C.PROC / "embedder.joblib")


def note(text):
    st.markdown(f'<div class="note">{text}</div>', unsafe_allow_html=True)


def plain(text):
    """Plain-English reading of the chart above it."""
    st.caption(f"💬 **What this means:** {text}")


chats, prs, arts, gh, info = load("chats"), load("prs"), load("artifacts"), load("gh_repo"), load_info()

st.title("MMSTV · multi-modal socio-technical verification")
st.caption("How developers write prompts after 2022, how that relates to what happens on GitHub, and how motivation "
           "and leadership change whether AI-generated code is verified. Real data only: DevGPT + GH Archive for the "
           "technical layer, the course survey + the teams' repositories for the human layer.")

if chats is None:
    st.error("No processed data found yet.")
    st.markdown("Run these once from the project folder:")
    st.code("python scripts/download_devgpt.py\npython run_pipeline.py --steps build\n"
            "python scripts/download_gharchive.py --start 2023-08-01 --end 2023-08-03   # optional but recommended\n"
            "python run_pipeline.py --steps build,xgb,gnn", language="bash")
    st.stop()

tab_a, tab_p, tab_m, tab_t, tab_h = st.tabs(["Dataset analysis", "Prompt patterns", "Model results", "Try a prompt",
                                             "Team socio-technical health"])

# ---------------------------------------------------------------- Dataset analysis
with tab_a:
    st.subheader("What the datasets contain")
    k = st.columns(6)
    k[0].metric("ChatGPT chats", f"{len(chats):,}")
    k[1].metric("Prompts (turns)", f"{info.get('n_turns', 0):,}")
    k[2].metric("GitHub artifacts", f"{info.get('n_artifacts', 0):,}")
    k[3].metric("Repositories", f"{info.get('n_repos', 0):,}")
    k[4].metric("PRs with chats", f"{info.get('n_prs', 0):,}")
    k[5].metric("Repos with GH Archive data", f"{info.get('gh_repos', 0):,}")
    note("DevGPT supplies the prompts and the commit / PR / issue each chat was shared in. GH Archive supplies "
         "repository activity (pushes, PRs, reviews, issues) for those same repositories.")

    st.subheader("Key findings in plain English")
    for line in X.key_findings(chats, prs):
        st.markdown(f"- {line}")
    st.caption("These are patterns in chats people chose to share publicly. They show what tends to go together, "
               "not what causes what.")

    c1, c2 = st.columns(2)
    sc = chats["source_type"].value_counts().rename_axis("source").reset_index(name="chats")
    c1.plotly_chart(px.bar(sc, x="source", y="chats", title="Where the chats were shared"), width="stretch")
    m = chats.dropna(subset=["chat_date"]).copy()
    if len(m):
        m["month"] = m["chat_date"].dt.tz_localize(None).dt.to_period("M").dt.to_timestamp()
        c2.plotly_chart(px.line(m.groupby("month").size().reset_index(name="chats"), x="month", y="chats",
                                markers=True, title="Chats per month"), width="stretch")
        c2.caption("💬 **What this means:** months with very few chats are noisy, so don't read much into small ups and downs.")

    st.subheader("How prompts are written")
    c1, c2 = st.columns(2)
    w = chats["fp_words"].clip(upper=chats["fp_words"].quantile(0.99))
    c1.plotly_chart(px.histogram(w, nbins=50, title="First-prompt length (words, top 1% clipped)")
                    .update_layout(showlegend=False, xaxis_title="words"), width="stretch")
    c1.caption("💬 **What this means:** " + X.cap_length(chats))
    depth = chats["agg_n_turns"].clip(upper=10).astype(int).value_counts().sort_index().rename_axis("turns").reset_index(name="chats")
    c2.plotly_chart(px.bar(depth, x="turns", y="chats", title="Conversation depth (10 = 10 or more prompts)"),
                    width="stretch")
    c2.caption("💬 **What this means:** " + X.cap_depth(chats))
    c1, c2 = st.columns(2)
    inten = pd.Series({n: chats[f"fp_int_{n}"].mean() for n in INTENT_NAMES}).sort_values()
    c1.plotly_chart(px.bar(inten, orientation="h", title="Intent in first prompts (a prompt can have several)")
                    .update_layout(showlegend=False, xaxis_title="share of chats", yaxis_title=""), width="stretch")
    c1.caption("💬 **What this means:** " + X.cap_intent(chats))
    style_cols = ["has_code", "has_stacktrace", "has_url", "starts_imperative", "role_prompt", "constraints",
                  "step_by_step", "polite", "output_format"]
    sty = pd.Series({s: chats[f"fp_{s}"].mean() for s in style_cols}).sort_values()
    c2.plotly_chart(px.bar(sty, orientation="h", title="Prompt style markers")
                    .update_layout(showlegend=False, xaxis_title="share of chats", yaxis_title=""), width="stretch")
    c2.caption("💬 **What this means:** " + X.cap_style(chats))

    st.subheader("What the prompt style is associated with")
    rows = []
    for f in ["fp_has_code", "fp_has_stacktrace", "fp_role_prompt", "fp_constraints", "fp_step_by_step",
              "fp_polite", "fp_output_format", "fp_starts_imperative"] + [f"fp_int_{n}" for n in INTENT_NAMES]:
        for v, lab in ((1, "present"), (0, "absent")):
            s = chats[chats[f] == v]
            if len(s) >= 10:
                rows.append(dict(feature=f.replace("fp_", ""), group=lab, n=len(s),
                                 follow_up_rate=s["y_needs_followup"].mean(), mean_code_lines=s["fp_code_lines"].mean()))
    rel = pd.DataFrame(rows)
    if len(rel):
        c1, c2 = st.columns(2)
        c1.plotly_chart(px.bar(rel, x="feature", y="follow_up_rate", color="group", barmode="group",
                               title="Chance the chat continues past turn 1"), width="stretch")
        c2.plotly_chart(px.bar(rel, x="feature", y="mean_code_lines", color="group", barmode="group",
                               title="Lines of code in ChatGPT's first answer"), width="stretch")
    if len(rel):
        plain(X.cap_assoc(chats))
    num = [c for c in ["fp_words", "fp_code_share", "fp_code_lines", "fp_n_questions", "fp_non_ascii_ratio",
                       "agg_n_turns", "agg_code_lines_total", "agg_tokens_prompts", "agg_tokens_answers"] if c in chats]
    gh_num = [c for c in ["gh_event_total", "gh_prs_opened", "gh_reviews", "gh_commits_pushed", "gh_active_actors"] if c in chats]
    corr = chats[num + gh_num].corr(method="spearman")
    st.plotly_chart(px.imshow(corr.round(2), text_auto=True, color_continuous_scale="Teal", zmin=-1, zmax=1,
                              title="Spearman correlations (prompt, conversation and repo-activity signals)", aspect="auto"),
                    width="stretch")
    plain("Each square compares two measures. Near +1 (dark) means they rise together, near 0 means no link, "
          "near -1 means one rises as the other falls. Look for dark squares away from the diagonal.")

    st.subheader("GitHub context")
    if info.get("gh_available") and gh is not None:
        cov = chats[chats.get("gh_covered", 0) == 1]
        st.write(f"GH Archive activity was found for **{len(gh):,}** of {info['n_repos']:,} DevGPT repositories "
                 f"({len(cov):,} chats). Repos with no events inside the downloaded window are left as missing, not as zero.")
        c1, c2 = st.columns(2)
        c1.plotly_chart(px.histogram(gh, x="gh_event_total", nbins=40, log_y=True, title="Events per repo in the window"),
                        width="stretch")
        if len(cov) >= 40 and cov["gh_event_total"].nunique() >= 4:
            cov = cov.assign(activity=pd.qcut(cov["gh_event_total"], 4, duplicates="drop").astype(str))
            g = cov.groupby("activity").agg(follow_up_rate=("y_needs_followup", "mean"),
                                            mean_code_lines=("fp_code_lines", "mean"), chats=("chat_id", "size")).reset_index()
            c2.plotly_chart(px.bar(g, x="activity", y="follow_up_rate", hover_data=["chats", "mean_code_lines"],
                                   title="Follow-up rate by repo activity quartile"), width="stretch")
        st.dataframe(gh.sort_values("gh_event_total", ascending=False).head(15), width="stretch")
    else:
        note("GH Archive data has not been downloaded yet, so this section is empty. "
             "Run <code>python scripts/download_gharchive.py --start YYYY-MM-DD --end YYYY-MM-DD</code>, then rebuild.")

    if prs is not None and len(prs):
        st.subheader("Pull requests that link ChatGPT chats")
        lab = prs.dropna(subset=["y_merged"])
        c1, c2, c3 = st.columns(3)
        c1.metric("PRs", len(prs))
        c2.metric("Merge rate (closed PRs)", f"{lab['y_merged'].mean():.0%}" if len(lab) else "n/a")
        c3.metric("Median churn (+/- lines)", f"{prs['pr_churn'].median():,.0f}")
        c1, c2 = st.columns(2)
        c1.plotly_chart(px.scatter(prs, x="pr_churn", y="agg_code_lines_total", log_x=True, log_y=True,
                                   hover_name="title", title="PR churn vs lines of code in its ChatGPT answers"),
                        width="stretch")
        if len(lab):
            lab = lab.assign(outcome=np.where(lab["y_merged"] == 1, "merged", "closed unmerged"))
            c2.plotly_chart(px.box(lab, x="outcome", y="pr_ai_code_ratio", log_y=True, points="all",
                                   title="AI-code ratio (answer code lines / PR additions)"), width="stretch")

    st.subheader("Real examples")
    f1, f2, f3 = st.columns(3)
    srcs = f1.multiselect("Source", sorted(chats["source_type"].dropna().unique()), default=[])
    intent = f2.selectbox("Intent", ["any"] + INTENT_NAMES)
    min_w = f3.slider("Min words in first prompt", 0, 300, 10)
    if st.button("Shuffle examples") or "seed" not in st.session_state:
        st.session_state["seed"] = int(np.random.randint(0, 10**6))
    ex = chats[chats["fp_words"] >= min_w]
    if srcs:
        ex = ex[ex["source_type"].isin(srcs)]
    if intent != "any":
        ex = ex[ex[f"fp_int_{intent}"] == 1]
    st.caption(f"{len(ex):,} chats match")
    for _, r in ex.sample(min(5, len(ex)), random_state=st.session_state["seed"]).iterrows():
        with st.expander(f"{r['source_type']} · {r.get('repo') or 'no repo'} · {int(r['agg_n_turns'])} prompt(s) · {int(r['fp_code_lines'])} code lines in answer 1"):
            st.markdown("**Prompt**"); st.code(str(r["first_prompt"])[:1800], language=None)
            st.markdown("**ChatGPT answer (preview)**"); st.code(str(r["first_answer_preview"])[:900], language=None)
            a = arts[arts["art_id"] == r["art_id"]] if arts is not None else pd.DataFrame()
            if len(a):
                a = a.iloc[0]
                st.markdown(f"**Linked {a['source_type']}:** {a['title'] or ''}  \n{a['url']}")
            st.caption(f"repo language: {r.get('repo_language')} · chat link: {r.get('chat_url')}")
            if "gh_event_total" in r and pd.notna(r["gh_event_total"]):
                st.caption(f"GH Archive window: {int(r['gh_event_total'])} events, {int(r['gh_commits_pushed'])} commits pushed, "
                           f"{int(r['gh_prs_opened'])} PRs opened, {int(r['gh_reviews'])} reviews")

# ---------------------------------------------------------------- Prompt patterns
with tab_p:
    st.subheader("Prompt archetypes")
    st.write("Prompts are grouped by wording (TF-IDF on the natural-language part, code blocks removed). "
             "Each group is then profiled by what happened next.")
    terms = info.get("cluster_terms", {})
    g = chats.groupby("cluster").agg(chats=("chat_id", "size"), words=("fp_words", "median"),
                                     has_code=("fp_has_code", "mean"), follow_up=("y_needs_followup", "mean"),
                                     code_lines=("fp_code_lines", "mean")).reset_index()
    g["top terms"] = g["cluster"].astype(str).map(lambda c: ", ".join(terms.get(c, [])[:6]))
    st.dataframe(g.round(2), width="stretch", hide_index=True)
    svd = sorted([c for c in chats.columns if c.startswith("fp_svd_")], key=lambda s: int(s.split("_")[-1]))
    if len(svd) >= 2:
        from sklearn.decomposition import PCA
        xy = PCA(2, random_state=C.SEED).fit_transform(chats[svd].fillna(0).values)
        pl = chats.assign(x=xy[:, 0], y=xy[:, 1], cluster_s=chats["cluster"].astype(str))
        st.plotly_chart(px.scatter(pl, x="x", y="y", color="cluster_s", opacity=0.6, hover_data=["source_type", "fp_words"],
                                   title="Prompt map (PCA of prompt embeddings)"), width="stretch")
    pick = st.selectbox("Show prompts from archetype", sorted(chats["cluster"].unique()))
    for p in chats[chats["cluster"] == pick].sample(min(4, (chats["cluster"] == pick).sum()), random_state=1)["first_prompt"]:
        st.code(str(p)[:600], language=None)

    st.subheader("How prompting habits shift over time")
    tm = chats.dropna(subset=["chat_date"]).copy()
    if len(tm):
        tm["month"] = tm["chat_date"].dt.tz_localize(None).dt.to_period("M").dt.to_timestamp()
        cols = ["fp_has_code", "fp_role_prompt", "fp_constraints", "fp_step_by_step", "fp_output_format", "fp_has_stacktrace"]
        t = tm.groupby("month")[cols].mean().reset_index().melt("month", var_name="marker", value_name="share")
        t["marker"] = t["marker"].str.replace("fp_", "")
        st.plotly_chart(px.line(t, x="month", y="share", color="marker", markers=True,
                                title="Share of first prompts using each marker"), width="stretch")
        st.caption("Only the months covered by the DevGPT snapshots appear; the dataset ends in late 2023.")

# ---------------------------------------------------------------- Models
with tab_m:
    st.subheader("What the models learned")
    avail = [t for t in TASKS if (C.MODELS / t / "cv_metrics.json").exists()]
    if not avail:
        st.info("No trained models yet. Run `python run_pipeline.py --steps xgb,gnn`.")
    else:
        name = st.selectbox("Task", avail, format_func=lambda t: TASKS[t]["title"])
        task, d = TASKS[name], C.MODELS / name
        st.write(task["desc"])
        cv = json.loads((d / "cv_metrics.json").read_text())
        if cv["n"] < 400:
            note(f"Only {cv['n']} labelled rows for this task: treat results as exploratory.")
        cols = st.columns(4)
        if task["kind"] == "clf":
            cols[0].metric("ROC-AUC (CV)", f"{cv.get('roc_auc', float('nan')):.3f}")
            cols[1].metric("Accuracy (CV)", f"{cv['accuracy']:.3f}", f"majority baseline {cv['baseline_accuracy']:.3f}", delta_color="off")
            cols[2].metric("F1", f"{cv['f1']:.3f}")
        else:
            cols[0].metric("RMSE (CV)", f"{cv['rmse']:.3f}", f"mean baseline {cv['baseline_rmse']:.3f}", delta_color="off")
            cols[1].metric("R²", f"{cv['r2']:.3f}")
            cols[2].metric("MAE", f"{cv['mae']:.3f}")
        cols[3].metric("Rows / features", f"{cv['n']} / {cv['n_features']}")
        st.markdown("#### In plain English")
        for line in X.model_summary(name, task["kind"], cv):
            st.markdown(f"- {line}")
        st.caption(f"Grouped {cv['n_splits']}-fold CV by repository, so a repo is never in both train and test.")

        imp_p = d / "importance.csv"
        if imp_p.exists():
            imp_all = pd.read_csv(imp_p)
            shap_df = pd.read_parquet(d / "shap_sample.parquet") if (d / "shap_sample.parquet").exists() else None
            st.markdown("#### What the model relied on most")
            for line in X.driver_sentences(name, imp_all, shap_df):
                st.markdown(f"- {line}")
            imp = imp_all.head(20).iloc[::-1]
            st.plotly_chart(px.bar(imp, x="mean_abs_shap", y="feature", orientation="h",
                                   title="Most influential features (mean |SHAP|)").update_layout(height=520), width="stretch")
        sp = d / "shap_sample.parquet"
        if sp.exists():
            sh = pd.read_parquet(sp)
            fcols = [c for c in sh.columns if not c.startswith("shap__")]
            top = pd.read_csv(imp_p)["feature"].tolist()
            feat = st.selectbox("Dependence plot: effect of one feature on the prediction", [f for f in top if f in fcols])
            st.plotly_chart(px.scatter(x=sh[feat], y=sh[f"shap__{feat}"], opacity=0.5,
                                       labels={"x": feat, "y": "SHAP value (push on prediction)"}), width="stretch")
        oof = d / "oof.parquet"
        if oof.exists():
            o = pd.read_parquet(oof)
            if task["kind"] == "clf":
                o["bin"] = pd.qcut(o["pred"], 8, duplicates="drop")
                cal = o.groupby("bin", observed=True).agg(pred=("pred", "mean"), actual=("y", "mean")).reset_index()
                fig = px.line(cal, x="pred", y="actual", markers=True, title="Calibration (out-of-fold)")
                fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="#9CA3AF"), name="perfect"))
                st.plotly_chart(fig, width="stretch")
            else:
                st.plotly_chart(px.scatter(o, x="pred", y="y", opacity=0.4, title="Out-of-fold predicted vs actual"), width="stretch")

        gp = d / "gnn_results.json"
        st.subheader("Graph neural network")
        if gp.exists():
            g = json.loads(gp.read_text())
            keys = ["roc_auc", "accuracy", "f1"] if task["kind"] == "clf" else ["rmse", "r2", "mae"]
            comp = pd.DataFrame({"GNN": {k: g["gnn_test"].get(k) for k in keys}, "XGBoost": {k: g["xgb_test"].get(k) for k in keys}})
            st.write(f"Same held-out repositories for both models (test n = {g['split_sizes']['test']}). "
                     f"The graph links each unit to its repository, language, prompt intents and its 5 most similar prompts "
                     f"({g['n_other_nodes']} extra nodes).")
            st.dataframe(comp.round(3), width="stretch")
            nd = d / "gnn_results_nodev.json"
            if nd.exists() and g.get("dev_nodes"):
                g0 = json.loads(nd.read_text())
                st.markdown(f"**Developer nodes (ablation).** The graph above includes {g.get('n_developer_nodes', 0):,} "
                            "developer nodes that link every unit to its GitHub author. Without them:")
                st.dataframe(pd.DataFrame({"GNN with developer nodes": {k: g["gnn_test"].get(k) for k in keys},
                                           "GNN without developer nodes": {k: g0["gnn_test"].get(k) for k in keys}}).round(3),
                             width="stretch")
            h = pd.DataFrame(g["history"], columns=["train", "validation"]).reset_index(names="epoch").melt("epoch", var_name="split", value_name="loss")
            st.plotly_chart(px.line(h, x="epoch", y="loss", color="split", title="GNN training curve"), width="stretch")
            ep = d / "gnn_embeddings.parquet"
            if ep.exists():
                e = pd.read_parquet(ep)
                e["cluster"] = e["cluster"].astype(str)
                st.plotly_chart(px.scatter(e, x="emb_x", y="emb_y", color="cluster", symbol="split", opacity=0.7,
                                           title="What the GNN sees: learned node embeddings (PCA)"), width="stretch")
        else:
            st.info("GNN results not found for this task (needs at least 60 labelled rows).")
        note("These are associations in public, self-selected data (people who chose to share a ChatGPT link). "
             "They describe patterns, not causes.")

# ---------------------------------------------------------------- Try a prompt
with tab_t:
    st.subheader("Score a prompt")
    st.write("Paste any prompt. The trained chat-level models estimate what happens next, and show which parts of the "
             "prompt drove that.")
    txt = st.text_area("Prompt", height=170, placeholder="Paste a prompt you would send while working on code...")
    chat_tasks = [t for t in ("chat_followup", "chat_code_yield") if (C.MODELS / t / "model.json").exists()]
    if txt.strip() and chat_tasks and (C.PROC / "embedder.joblib").exists():
        import xgboost as xgb
        emb = load_embedder()
        Z, lab = emb.transform([txt])
        row = {f"fp_{k}": v for k, v in prompt_features(txt).items()}
        for i in range(Z.shape[1]):
            row[f"fp_svd_{i}"] = Z[0, i]
        st.caption(f"Closest archetype: #{lab[0]} · " + ", ".join(emb.cluster_terms_[int(lab[0])][:6]))
        for t in chat_tasks:
            feats = json.loads((C.MODELS / t / "features.json").read_text())
            x = pd.DataFrame([{f: row.get(f, np.nan) for f in feats}])
            mdl = xgb.XGBClassifier() if TASKS[t]["kind"] == "clf" else xgb.XGBRegressor()
            mdl.load_model(C.MODELS / t / "model.json")
            if TASKS[t]["kind"] == "clf":
                pr_ = mdl.predict_proba(x)[0, 1]
                st.metric("Chance the chat continues past turn 1", f"{pr_:.0%}")
                st.caption("The average chat in the data continues " + f"{chats['y_needs_followup'].mean():.0%} of the time.")
            else:
                st.metric("Expected lines of code in the first answer", f"{np.expm1(mdl.predict(x)[0]):.0f}")
                st.caption("The average first answer in the data has " + f"{chats['fp_code_lines'].mean():.0f} lines of code.")
            try:
                import shap
                sv = shap.TreeExplainer(mdl).shap_values(x)[0]
                s = pd.Series(sv, index=feats)
                for line in X.prompt_sentences(t, s, row):
                    st.markdown(line)
                s = s.reindex(s.abs().sort_values(ascending=False).index).head(8).iloc[::-1]
                st.plotly_chart(px.bar(s, orientation="h", title=f"Top drivers · {TASKS[t]['title']}")
                                .update_layout(showlegend=False, yaxis_title="", xaxis_title="SHAP"), width="stretch")
            except Exception:
                pass
        st.caption("Repo language, GH activity and date are unknown for a free-typed prompt and are treated as missing.")
        sim = chats[[c for c in chats.columns if c.startswith("fp_svd_")]].fillna(0).values @ Z[0]
        st.markdown("**Most similar real prompts in DevGPT**")
        for i in np.argsort(sim)[::-1][:4]:
            st.code(str(chats.iloc[i]["first_prompt"])[:500], language=None)
        with st.expander("Extracted features"):
            st.dataframe(pd.Series({k: v for k, v in row.items() if "svd" not in k}, name="value"), width="stretch")
    elif txt.strip():
        st.info("Train the chat models first: `python run_pipeline.py --steps xgb`.")
# ---------------------------------------------------------------- Team socio-technical health
with tab_h:
    from mmstv.fusion.extension import pvi as pvi_fn
    st.subheader("Team socio-technical health")
    st.write("Code volume is easy to see; the effort spent checking AI-generated code is not. This tab combines the "
             "survey constructs (Vroom's expectancy theory, leadership style, span of control) into a **Calibrated "
             "Project Velocity Index (PVI)**, which discounts code churn by verification effort, and a **Code Defect "
             "Risk Score (CDRS)**.")
    bench_p = C.MODELS / "socio_technical" / "benchmark.json"
    cdrs_p = C.MODELS / "socio_technical" / "cdrs_model.json"
    cdrs = json.loads(cdrs_p.read_text()) if cdrs_p.exists() else None

    st.markdown("#### What-if simulator")
    st.caption("Set a team profile on the survey's 1-5 scale (1 = strongly disagree, 5 = strongly agree).")
    c1, c2, c3 = st.columns(3)
    E = c1.slider("Expectancy: we can catch AI errors", 1.0, 5.0, 3.5, 0.1)
    I = c1.slider("Instrumentality: verification is rewarded", 1.0, 5.0, 3.0, 0.1)
    V = c1.slider("Valence: quality matters to us", 1.0, 5.0, 4.0, 0.1)
    vt = c2.slider("We spend longer checking AI code than generating it", 1.0, 5.0, 3.0, 0.1)
    raw = c2.slider("We push AI code without line-by-line inspection", 1.0, 5.0, 3.0, 0.1)
    ai = c2.slider("AI reliance (share of daily coding)", 1.0, 5.0, 3.5, 0.1)
    tr = c3.slider("Transformational leadership", 1.0, 5.0, 3.0, 0.1)
    pa = c3.slider("Passive leadership (only after failures)", 1.0, 5.0, 3.0, 0.1)
    sp = c3.slider("Reviewer overload / review bottleneck", 1.0, 5.0, 3.0, 0.1)
    churn = st.number_input("Lines changed in the milestone (additions + deletions)", 0, 1_000_000, 5000, 500)
    M = (E / 5) * (I / 5) * (V / 5)
    v = ((vt - 1) / 4 + ((6 - raw) - 1) / 4) / 2
    p_val, raw_v = float(pvi_fn(churn, v)), float(np.log1p(churn))
    k = st.columns(4)
    k[0].metric("Motivation M = E x I x V", f"{M:.2f}", help="Each factor scaled to (0, 1]; 1.0 is the maximum.")
    k[1].metric("Verification effort v", f"{v:.0%}")
    k[2].metric("Calibrated velocity (PVI)", f"{p_val:.2f}", f"raw ln(1+churn) = {raw_v:.2f}", delta_color="off")
    k[3].metric("Credited share of churn", f"{C.PVI_FLOOR + (1 - C.PVI_FLOOR) * v:.0%}")
    vals = {"hum_genai_freq": ai / 5, "unverified": 1 - v, "hum_team_span_of_control": sp / 5,
            "hum_team_mlq_transformational": tr / 5, "hum_team_mlq_passive": pa / 5}
    if cdrs:
        z = cdrs["intercept"] + sum(b * (vals[f] - cdrs["mean"][f]) / cdrs["sd"][f] for f, b in cdrs["coef"].items())
        st.metric("Code Defect Risk Score (CDRS)", f"{1 / (1 + np.exp(-z)):.0%}",
                  help=f"Logistic model estimated on {cdrs['n']} surveyed developers (models_out/socio_technical).")
        st.dataframe(pd.DataFrame({"term": [cdrs["labels"][f] for f in cdrs["coef"]],
                                   "standardised coefficient": list(cdrs["coef"].values())}).round(3),
                     hide_index=True, width="stretch")
    else:
        note("<b>CDRS not yet calibrated.</b> The defect-risk coefficients are estimated from the survey cohort "
             "(<code>python run_pipeline.py --steps cohort,benchmark</code>). Until then no risk percentage is shown, "
             "because any number would be invented. The PVI above needs no estimation: it is a fixed formula.")
    st.markdown("#### What to do about it")
    for line in X.team_prescriptions(E, I, V, v, tr, pa, sp, ai):
        st.markdown(f"- {line}")

    st.markdown("#### Survey cohort results")
    rep_p, coh_p = C.PROC / "survey_report.json", C.PROC / "cohort.parquet"
    if not rep_p.exists():
        note("No survey responses processed yet. Steps: generate the form with "
             "<code>python scripts/make_google_form.py</code>, collect responses, export the CSV to "
             "<code>data/raw/survey/responses.csv</code>, then run <code>python scripts/process_survey.py</code>, "
             "<code>python scripts/fetch_team_repos.py</code> and "
             "<code>python run_pipeline.py --steps cohort,xgb,gnn,benchmark</code>.")
    else:
        rep = json.loads(rep_p.read_text())
        cl = rep["cleaning"]
        k = st.columns(4)
        k[0].metric("Responses (clean / raw)", f"{cl['n_clean']} / {cl['n_raw']}")
        k[1].metric("Teams", rep["n_teams"])
        h = rep.get("harman", {})
        k[2].metric("Harman single factor", f"{h['first_factor_share']:.0%}" if "first_factor_share" in h else "n/a",
                    help="Share of variance in one common factor; above 50% signals common-method bias.")
        k[3].metric("Scales below alpha 0.70", len(rep.get("scales_below_threshold", [])))
        rel = pd.DataFrame(rep["reliability"])[["construct", "items", "alpha", "mean", "sd", "n"]]
        st.dataframe(rel.round(3), hide_index=True, width="stretch")
        st.caption("Cronbach's alpha >= 0.70 is the usual threshold for a reliable scale. Means are on the 1-5 scale.")
        if coh_p.exists():
            coh = pd.read_parquet(coh_p)
            team = coh.groupby("repo").agg(respondents=("author", "size"), M=("hum_vroom_M", "mean"),
                                           verification=("hum_verify_effort", "mean"), PVI=("pvi", "mean"),
                                           raw_log_churn=("raw_log_churn", "mean"), reported_velocity=("y_velocity", "mean"),
                                           defects_3plus=("y_defect", "mean")).reset_index()
            oof_p = C.MODELS / "code_defect_risk" / "oof.parquet"
            if oof_p.exists():
                o = pd.read_parquet(oof_p).rename(columns={"pred": "CDRS (out-of-fold)"})
                team = team.merge(coh[["unit_id", "repo"]].merge(o[["unit_id", "CDRS (out-of-fold)"]], on="unit_id")
                                  .groupby("repo")["CDRS (out-of-fold)"].mean().reset_index(), on="repo", how="left")
            st.markdown("**Teams (pseudonymised)**")
            st.dataframe(team.round(3), hide_index=True, width="stretch")
            if team["PVI"].notna().any():
                st.plotly_chart(px.scatter(team, x="raw_log_churn", y="PVI", size="respondents", color="verification",
                                           hover_name="repo", color_continuous_scale="Teal",
                                           title="Raw churn vs calibrated velocity (colour = verification effort)"),
                                width="stretch")
                plain("Teams below the diagonal produce code faster than they verify it: their raw churn overstates progress.")
        if bench_p.exists():
            b = json.loads(bench_p.read_text())
            rows = []
            for t, u in b["uplift"].items():
                if "scores" in u:
                    for sname, sc in u["scores"].items():
                        rows.append(dict(task=TASKS[t]["title"], features=sname, metric=u["metric"], score=sc["mean"], sd=sc["sd"]))
            if rows:
                st.markdown("**Does the human layer add predictive power? (technical-only vs fused, unseen teams)**")
                st.plotly_chart(px.bar(pd.DataFrame(rows), x="task", y="score", color="features", barmode="group",
                                       error_y="sd", title="Repeated team-grouped cross-validation"), width="stretch")
            pv = b.get("pvi_validation", {})
            if "rho_pvi_velocity" in pv:
                st.write(f"PVI vs reported velocity: Spearman rho = {pv['rho_pvi_velocity']:.2f}; raw churn: "
                         f"{pv['rho_raw_churn_velocity']:.2f} (difference {pv['difference']:+.2f}, team-bootstrap 95% CI "
                         f"{pv['ci95_team_bootstrap'][0]:+.2f} to {pv['ci95_team_bootstrap'][1]:+.2f}).")
