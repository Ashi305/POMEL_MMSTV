"""Turn raw DevGPT (+ optional GH Archive) into model-ready tables. All values come from the datasets."""
from __future__ import annotations

import json
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd

from mmstv import config as C
from mmstv.data.devgpt import load_devgpt
from mmstv.data import gharchive as gha
from mmstv.features.prompt_features import INTENT_NAMES, PromptEmbedder, prompt_features

N_SVD = 20


def build(devgpt_dir=C.RAW_DEVGPT, gha_dir=C.RAW_GHA, verbose=True):
    log = print if verbose else (lambda *a, **k: None)
    C.PROC.mkdir(parents=True, exist_ok=True)

    log("[1/6] loading DevGPT ...")
    art, cha, tur = load_devgpt(devgpt_dir)
    cha = cha.merge(art[["art_id", "author", "repo", "repo_language", "created_at"]], on="art_id", how="left")
    cha["chat_date"] = cha["chat_date"].fillna(cha["created_at"])
    release = pd.Timestamp(C.CHATGPT_RELEASE, tz="UTC")
    keep = cha["chat_date"].isna() | (cha["chat_date"] >= release)
    cha = cha[keep].reset_index(drop=True)
    tur = tur[tur["chat_id"].isin(cha["chat_id"])].sort_values(["chat_id", "turn_idx"]).reset_index(drop=True)
    art[["repo"]].dropna().drop_duplicates().to_csv(C.PROC / "devgpt_repos.txt", index=False, header=False)
    log(f"      artifacts={len(art)} chats={len(cha)} turns={len(tur)} repos={art['repo'].nunique()}")

    log("[2/6] prompt features per turn ...")
    pf = pd.DataFrame([prompt_features(p) for p in tur["prompt"]])
    tur = pd.concat([tur.reset_index(drop=True), pf], axis=1)

    log("[3/6] chat-level aggregation ...")
    first = tur[tur["turn_idx"] == 0].set_index("chat_id")
    fp = first[list(pf.columns)].add_prefix("fp_")
    fp["fp_answer_chars"] = first["answer_chars"]
    fp["fp_code_blocks"] = first["n_code_blocks"]
    fp["fp_code_lines"] = first["code_lines"]
    grp = tur.groupby("chat_id")
    agg = pd.DataFrame({
        "agg_n_turns": grp.size(),
        "agg_prompt_words_mean": grp["words"].mean(),
        "agg_prompt_words_max": grp["words"].max(),
        "agg_code_lines_total": grp["code_lines"].sum(),
        "agg_code_blocks_total": grp["n_code_blocks"].sum(),
        "agg_answer_chars_total": grp["answer_chars"].sum(),
        "agg_stacktrace_share": grp["has_stacktrace"].mean(),
        "agg_pasted_code_share": grp["has_code"].mean(),
    })
    chats = cha.set_index("chat_id").join(fp).join(agg)
    chats["agg_tokens_prompts"] = chats["tokens_prompts"]
    chats["agg_tokens_answers"] = chats["tokens_answers"]
    chats["first_prompt"] = first["prompt"].str.slice(0, 3000)
    chats["first_answer_preview"] = first["answer_preview"]
    chats = chats.dropna(subset=["fp_words"]).reset_index()
    chats["unit_id"] = chats["chat_id"]

    log("[4/6] prompt embeddings + archetypes ...")
    emb = PromptEmbedder(n_components=N_SVD, seed=C.SEED).fit(chats["first_prompt"].tolist())
    Z, labels = emb.transform(chats["first_prompt"].tolist())
    for i in range(Z.shape[1]):
        chats[f"fp_svd_{i}"] = Z[:, i]
    chats["cluster"] = labels

    # meta features
    chats["meta_days_since_release"] = (chats["chat_date"] - release).dt.total_seconds() / 86400
    for s in sorted(chats["source_type"].dropna().unique()):
        chats[f"meta_source_{s}"] = (chats["source_type"] == s).astype(int)
    top_langs = chats["repo_language"].value_counts().head(12).index
    for l in top_langs:
        chats[f"meta_lang_{str(l).lower().replace(' ', '_').replace('+', 'p').replace('#', 'sharp')}"] = (chats["repo_language"] == l).astype(int)
    # targets (all derived from real observed data)
    chats["y_needs_followup"] = (chats["agg_n_turns"] > 1).astype(int)
    chats["y_code_yield"] = np.log1p(chats["fp_code_lines"])

    log("[5/6] GH Archive repo activity ...")
    gh = pd.DataFrame()
    if any(C.RAW_GHA.glob("*.jsonl.gz")) or any(__import__("pathlib").Path(gha_dir).glob("*.jsonl.gz")):
        ev = gha.load_events(gha_dir)
        gh = gha.aggregate_repo_activity(ev)
        if not gh.empty:
            gh.to_parquet(C.PROC / "gh_repo.parquet")
            log(f"      repos with GH activity: {len(gh)}  (events: {len(ev)})")
    if not gh.empty:
        chats = chats.merge(gh, left_on="repo", right_index=True, how="left")
        chats["gh_covered"] = chats["gh_covered"].fillna(0)
    else:
        log("      (no GH Archive files found: GH features skipped; see scripts/download_gharchive.py)")

    log("[6/6] PR-level table ...")
    prs = _build_prs(art, chats, gh)

    chats.drop(columns=["created_at"], errors="ignore").to_parquet(C.PROC / "chats.parquet")
    tur.to_parquet(C.PROC / "turns.parquet")
    art.to_parquet(C.PROC / "artifacts.parquet")
    prs.to_parquet(C.PROC / "prs.parquet")
    joblib.dump(emb, C.PROC / "embedder.joblib")
    info = dict(built_at=datetime.now(timezone.utc).isoformat(), n_artifacts=len(art), n_chats=len(chats),
                n_turns=len(tur), n_prs=len(prs), n_repos=int(art["repo"].nunique()),
                gh_repos=int(len(gh)), gh_available=bool(not gh.empty), n_svd=N_SVD,
                cluster_terms={int(k): v for k, v in emb.cluster_terms_.items()})
    (C.PROC / "build_info.json").write_text(json.dumps(info, indent=2))
    log("done. n_prs =", len(prs))
    return info


def _build_prs(art, chats, gh):
    pr = art[art["source_type"] == "pr"].copy()
    if pr.empty:
        return pd.DataFrame()
    num_fp = [c for c in chats.columns if c.startswith("fp_")]
    ag = chats.groupby("art_id")[num_fp].mean()
    ag["agg_n_chats"] = chats.groupby("art_id").size()
    ag["agg_n_turns_total"] = chats.groupby("art_id")["agg_n_turns"].sum()
    ag["agg_code_lines_total"] = chats.groupby("art_id")["agg_code_lines_total"].sum()
    ag["agg_prompt_words_total"] = chats.groupby("art_id")["agg_prompt_words_mean"].sum()
    ag["first_prompt"] = chats.sort_values("chat_date").groupby("art_id")["first_prompt"].first()
    ag["cluster"] = chats.groupby("art_id")["cluster"].agg(lambda s: s.mode().iloc[0])
    meta_cols = [c for c in chats.columns if c.startswith("meta_")]
    ag = ag.join(chats.groupby("art_id")[meta_cols].mean())
    p = pr.set_index("art_id").join(ag, how="inner").reset_index()
    p["unit_id"] = p["art_id"]
    p["pr_additions"], p["pr_deletions"] = p["additions"], p["deletions"]
    p["pr_changed_files"] = p["changed_files"]
    p["pr_commits_total"] = p["commits_total"]
    p["pr_review_participants"] = p["review_participants"]
    p["pr_churn"] = p["additions"] + p["deletions"]
    p["pr_log_churn"] = np.log1p(p["pr_churn"])
    p["pr_churn_per_file"] = p["pr_churn"] / p["changed_files"].clip(lower=1)
    p["pr_del_add_ratio"] = p["deletions"] / p["additions"].clip(lower=1)
    p["pr_ai_code_ratio"] = p["agg_code_lines_total"] / p["additions"].clip(lower=1)
    p["pr_body_chars"] = p["body_chars"]
    p["pr_title_chars"] = p["title"].fillna("").str.len()
    # targets
    merged = p["merged_at"].notna() | (p["state"].fillna("").str.upper() == "MERGED")
    closed = p["state"].fillna("").str.upper().isin(["MERGED", "CLOSED"]) | p["closed_at"].notna()
    p["y_merged"] = np.where(closed, merged.astype(float), np.nan)
    p["y_churn"] = p["pr_log_churn"]
    end = p["merged_at"].fillna(p["closed_at"])
    hours = (end - p["created_at"]).dt.total_seconds() / 3600
    p["y_ttc"] = np.log1p(hours.where(hours >= 0))
    p["chat_date"] = p["created_at"]
    if not gh.empty:
        p = p.merge(gh, left_on="repo", right_index=True, how="left")
        p["gh_covered"] = p["gh_covered"].fillna(0)
    return p
