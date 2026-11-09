"""Loader for the DevGPT dataset (Xiao et al., MSR 2024).

Files look like  {YYYYMMDD_HHMMSS}_{source}_sharings.json  (some releases use the singular
'_sharing'). Each file is {"Sources": [ {...source metadata..., "ChatgptSharing": [ {...chat...} ]} ]}.
We flatten that into three real tables: artifacts, chats, turns. Nothing is generated or simulated.
"""
from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pandas as pd

SOURCE_PATTERNS = {
    "commit": "commit_sharing",
    "pr": "pr_sharing",
    "issue": "issue_sharing",
    "discussion": "discussion_sharing",
    "file": "file_sharing",
    "hn": "hn_sharing",
}
MAX_PROMPT_CHARS = 8000
ANSWER_PREVIEW_CHARS = 1500


def ensure_extracted(root: Path) -> None:
    """Unzip any DevGPT zip archives found under root (once)."""
    for z in Path(root).rglob("*.zip"):
        marker = z.with_suffix(".extracted")
        if marker.exists():
            continue
        with zipfile.ZipFile(z) as zf:
            zf.extractall(z.parent / z.stem)
        marker.write_text("ok")


def find_files(root: Path) -> list[tuple[str, Path]]:
    ensure_extracted(root)
    found = []
    for p in sorted(Path(root).rglob("*.json")):
        name = p.name.lower()
        for stype, pat in SOURCE_PATTERNS.items():
            if pat in name:
                found.append((stype, p))
                break
    return found


def _first(d: dict, *keys, default=None):
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return default


def _sources(obj) -> list[dict]:
    if isinstance(obj, dict):
        return obj.get("Sources") or obj.get("sources") or []
    return obj if isinstance(obj, list) else []


def load_devgpt(root: Path):
    files = find_files(root)
    if not files:
        raise FileNotFoundError(
            f"No DevGPT *_sharings.json files found under {root}. "
            "Run scripts/download_devgpt.py or copy the snapshot files there."
        )
    artifacts: dict[str, dict] = {}
    chats: dict[str, dict] = {}
    turns: dict[str, list[dict]] = {}

    # sorted by filename => later snapshots overwrite earlier ones (most complete info wins)
    for stype, path in files:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        for s in _sources(data):
            url = s.get("URL")
            art_id = f"{stype}:{url}"
            title = _first(s, "Title", default=None)
            if title is None and s.get("Message"):
                title = str(s["Message"]).split("\n")[0]
            body = _first(s, "Body", "Message", default="") or ""
            artifacts[art_id] = dict(
                art_id=art_id, source_type=stype, url=url, author=s.get("Author"),
                repo=s.get("RepoName"), repo_language=s.get("RepoLanguage"),
                title=title, number=s.get("Number"), state=s.get("State"),
                created_at=_first(s, "CreatedAt", "AuthorAt"),
                closed_at=s.get("ClosedAt"), merged_at=s.get("MergedAt"),
                updated_at=_first(s, "UpdatedAt", "CommitAt"),
                additions=s.get("Additions"), deletions=s.get("Deletions"),
                changed_files=s.get("ChangedFiles"), commits_total=s.get("CommitsTotalCount"),
                review_participants=s.get("ReviewParticipantsCount"),
                sha=_first(s, "Sha", "ObjectSha"), body_chars=len(str(body)),
            )
            for sh in s.get("ChatgptSharing") or []:
                convs = sh.get("Conversations") or []
                if not convs:
                    continue
                chat_url = sh.get("URL")
                chat_id = f"{art_id}|{chat_url}"
                chats[chat_id] = dict(
                    chat_id=chat_id, art_id=art_id, source_type=stype, chat_url=chat_url,
                    status=sh.get("Status"), date_of_conversation=sh.get("DateOfConversation"),
                    title=sh.get("Title"), n_prompts_reported=sh.get("NumberOfPrompts"),
                    tokens_prompts=sh.get("TokensOfPrompts"), tokens_answers=sh.get("TokensOfAnswers"),
                    model=sh.get("Model"),
                )
                rows = []
                for i, c in enumerate(convs):
                    codes = c.get("ListOfCode") or []
                    contents = [str(x.get("Content") or "") for x in codes]
                    answer = c.get("Answer") or ""
                    rows.append(dict(
                        chat_id=chat_id, turn_idx=i,
                        prompt=(c.get("Prompt") or "")[:MAX_PROMPT_CHARS],
                        answer_preview=answer[:ANSWER_PREVIEW_CHARS], answer_chars=len(answer),
                        n_code_blocks=len(codes),
                        code_lines=sum(c_.count("\n") + 1 for c_ in contents if c_),
                        code_chars=sum(len(c_) for c_ in contents),
                        code_langs=",".join(sorted({str(x.get("Type") or "").lower() for x in codes if x.get("Type")})),
                    ))
                turns[chat_id] = rows

    art = pd.DataFrame(artifacts.values())
    cha = pd.DataFrame(chats.values())
    tur = pd.DataFrame([r for rows in turns.values() for r in rows])
    for col in ("created_at", "closed_at", "merged_at", "updated_at"):
        art[col] = pd.to_datetime(art[col], utc=True, errors="coerce")
    for col in ("additions", "deletions", "changed_files", "commits_total", "review_participants"):
        art[col] = pd.to_numeric(art[col], errors="coerce")
    cha["chat_date"] = pd.to_datetime(cha["date_of_conversation"], utc=True, errors="coerce")
    for col in ("tokens_prompts", "tokens_answers", "n_prompts_reported"):
        cha[col] = pd.to_numeric(cha[col], errors="coerce")
    return art, cha, tur
