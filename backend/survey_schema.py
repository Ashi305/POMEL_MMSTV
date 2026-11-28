"""Strict 100% anonymous MMSTV survey instrument (Sections S1-S5) and feature extractor.

Single source of truth shared by:
  - scripts/generate_google_form.py
  - backend/2_fuse_and_train_cohort.py
  - backend/3_evaluate_and_validate.py
  - frontend/5_app_frontend.py

Strictly NO PII, NO names, NO emails, NO GitHub handles (ID_GH), NO repo URLs (ID_REPO).
Section S5 items are strictly ground-truth labels y and NEVER input features X.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from backend.formulas import (
    cronbach_alpha,
    normalized_verification_effort,
    reverse_score,
    vroom_expectancy_components,
)

LIKERT = ["1 - Strongly disagree", "2 - Disagree", "3 - Neutral", "4 - Agree", "5 - Strongly agree"]


@dataclass(frozen=True)
class SurveyItem:
    code: str
    section: str
    text: str
    kind: str = "likert"  # likert | text | choice | yesno
    construct: str | None = None
    reverse: bool = False
    choices: list[str] = field(default_factory=list)
    required: bool = True
    help: str = ""


SECTIONS = {
    "S1": "Anonymous role & optional team grouping",
    "S2": "Generative AI behavioural reliance",
    "S3": "Vroom's expectancy theory (M = E x I x V)",
    "S4": "Leadership (MLQ) and span of control",
    "S5": "Ground-truth project outcomes",
}

ROLES = [
    "Frontend developer",
    "Backend / systems developer",
    "Full-stack developer",
    "Lead architect / code reviewer",
    "DevOps / QA engineer",
]
TEAM_SIZES = ["2", "3", "4", "5", "6+"]
REWORK_CHOICES = ["< 10%", "10% - 25%", "26% - 50%", "> 50%"]
BUGS_CHOICES = ["0 bugs", "1-2 bugs", "3-5 bugs", "More than 5 bugs"]
VELOCITY_CHOICES = ["Ahead of schedule", "On schedule", "Slightly delayed", "Significantly delayed"]

ITEMS: list[SurveyItem] = [
    # ---- S1: 100% Anonymous identity & optional team passphrase ----
    SurveyItem(
        "ID_ROLE", "S1", "Primary technical role in the team", "choice", choices=ROLES, required=True
    ),
    SurveyItem(
        "ID_SIZE", "S1", "Active team size", "choice", choices=TEAM_SIZES, required=True
    ),
    SurveyItem(
        "ID_TEAM",
        "S1",
        "Optional self-chosen anonymous team passphrase (e.g., BlueMango42)",
        "text",
        required=False,
        help="Optional. Share a random passphrase only with teammates so responses can be grouped anonymously. Never enter names, emails, or GitHub handles.",
    ),
    # ---- S2: Generative AI behavioural reliance ----
    SurveyItem(
        "GENAI_FREQ",
        "S2",
        "I use generative AI tools (ChatGPT, GitHub Copilot, Cursor, etc.) for a significant portion of my daily coding work.",
    ),
    SurveyItem(
        "GENAI_PROMPT_DETAIL",
        "S2",
        "When asking AI for code, I write detailed prompt constraints, rules, and edge cases rather than short one-sentence queries.",
    ),
    SurveyItem(
        "GENAI_VERIFY_TIME",
        "S2",
        "On average, I spend more time reading, testing, and debugging AI-generated code than it took the AI to generate it.",
        construct="v",
    ),
    SurveyItem(
        "GENAI_PASTE_RAW",
        "S2",
        "When AI-generated code compiles and appears correct at first glance, I commit or push it without thorough line-by-line inspection.",
        construct="v",
        reverse=True,
    ),
    # ---- S3: Vroom's expectancy theory (M = E x I x V) ----
    SurveyItem(
        "VROOM_E1",
        "S3",
        "When generative AI outputs a complex code block, I feel confident in my personal technical ability to spot hidden logic flaws or security vulnerabilities.",
        construct="E",
    ),
    SurveyItem(
        "VROOM_E2",
        "S3",
        "Even if the AI code uses unfamiliar libraries or syntax, I have the skills required to rigorously verify its correctness.",
        construct="E",
    ),
    SurveyItem(
        "VROOM_E3",
        "S3",
        "I find it straightforward to design edge-case test cases to validate whether AI-generated functions will fail under edge conditions.",
        construct="E",
    ),
    SurveyItem(
        "VROOM_E4",
        "S3",
        "Investing 30-45 minutes manually inspecting AI-generated code noticeably improves the quality of the pull request I submit.",
        construct="E",
    ),
    SurveyItem(
        "VROOM_I1",
        "S3",
        "In our project evaluation / team culture, thorough code verification is actively valued more than just pushing large volumes of code quickly.",
        construct="I",
    ),
    SurveyItem(
        "VROOM_I2",
        "S3",
        "Taking extra time to eliminate subtle AI hallucinations directly improves our project grade / managerial evaluation.",
        construct="I",
    ),
    SurveyItem(
        "VROOM_I3",
        "S3",
        "Submitting unverified code that introduces bugs or breaks builds has clear, tangible negative consequences for my standing.",
        construct="I",
    ),
    SurveyItem(
        "VROOM_I4",
        "S3",
        "Our course grading and code reviews explicitly penalise hidden bugs and unverified AI boilerplate.",
        construct="I",
    ),
    SurveyItem(
        "VROOM_V1",
        "S3",
        "Delivering clean, defect-free, and maintainable software is personally important to me beyond merely getting a passing grade.",
        construct="V",
    ),
    SurveyItem(
        "VROOM_V2",
        "S3",
        "I take personal pride in the architectural cleanliness and reliability of our codebase.",
        construct="V",
    ),
    SurveyItem(
        "VROOM_V3",
        "S3",
        "Achieving an outstanding project score and positive peer evaluations matters greatly to me.",
        construct="V",
    ),
    # ---- S4: Leadership (MLQ) and span of control ----
    SurveyItem(
        "MLQ_TRANS_1",
        "S4",
        "Our project lead / team manager encourages us to critically question our technical assumptions and scrutinize AI-generated logic.",
        construct="MLQ_TRANS",
    ),
    SurveyItem(
        "MLQ_TRANS_2",
        "S4",
        "Our leadership enforces rigorous verification, unit testing, and documentation standards before pull requests are approved.",
        construct="MLQ_TRANS",
    ),
    SurveyItem(
        "MLQ_TRANS_3",
        "S4",
        "When we encounter difficult bugs or AI hallucinations, our team leadership provides hands-on technical guidance.",
        construct="MLQ_TRANS",
    ),
    SurveyItem(
        "MLQ_PASSIVE_1",
        "S4",
        "Our team leadership only gets involved in code reviews when a critical bug breaks production or milestone deadlines fail.",
        construct="MLQ_PASSIVE_REV",
        reverse=True,
    ),
    SurveyItem(
        "SPAN_REVIEW_LOAD",
        "S4",
        "I frequently feel overwhelmed by the volume and length of pull requests / code diffs that I am expected to review.",
        construct="SPAN",
    ),
    SurveyItem(
        "SPAN_BOTTLENECK",
        "S4",
        "Pull requests in our project regularly sit waiting for review for more than 24-48 hours, causing a workflow bottleneck.",
        construct="SPAN",
    ),
    SurveyItem(
        "SPAN_LEAD_RATIO",
        "S4",
        "In our team, a single person is primarily responsible for reviewing the code written by 3 or more other developers.",
        "yesno",
        choices=["Yes", "No"],
    ),
    # ---- S5: Ground-truth project outcomes (strictly labels y, NEVER features X) ----
    SurveyItem(
        "OUTCOME_REWORK",
        "S5",
        "Approximately what percentage of submitted AI-assisted code required significant rewriting or debugging after being committed?",
        "choice",
        choices=REWORK_CHOICES,
    ),
    SurveyItem(
        "OUTCOME_BUGS",
        "S5",
        "How many post-merge defects or build-breaking bugs occurred in your project over the past milestone?",
        "choice",
        choices=BUGS_CHOICES,
    ),
    SurveyItem(
        "OUTCOME_VELOCITY",
        "S5",
        "How would you rate your team's true milestone completion pace compared to the original schedule?",
        "choice",
        choices=VELOCITY_CHOICES,
    ),
]

BY_CODE = {it.code: it for it in ITEMS}
REVERSED_CODES = {it.code for it in ITEMS if it.reverse}
LIKERT_CODES = [it.code for it in ITEMS if it.kind == "likert"]
VROOM_E_CODES = ["VROOM_E1", "VROOM_E2", "VROOM_E3", "VROOM_E4"]
VROOM_I_CODES = ["VROOM_I1", "VROOM_I2", "VROOM_I3", "VROOM_I4"]
VROOM_V_CODES = ["VROOM_V1", "VROOM_V2", "VROOM_V3"]
MLQ_TRANS_CODES = ["MLQ_TRANS_1", "MLQ_TRANS_2", "MLQ_TRANS_3"]
SPAN_LIKERT_CODES = ["SPAN_REVIEW_LOAD", "SPAN_BOTTLENECK"]
VERIFY_CODES = ["GENAI_VERIFY_TIME", "GENAI_PASTE_RAW"]

RELIABILITY_SCALES = {
    "E": VROOM_E_CODES,
    "I": VROOM_I_CODES,
    "V": VROOM_V_CODES,
    "MLQ_TRANS": MLQ_TRANS_CODES,
    "SPAN": SPAN_LIKERT_CODES,
    "v": VERIFY_CODES,
}

ORDINAL_OUTCOMES = {
    "OUTCOME_REWORK": {val: idx for idx, val in enumerate(REWORK_CHOICES)},      # 0 (<10%) .. 3 (>50%)
    "OUTCOME_BUGS": {val: idx for idx, val in enumerate(BUGS_CHOICES)},          # 0 (0 bugs) .. 3 (>5 bugs)
    "OUTCOME_VELOCITY": {val: 3 - idx for idx, val in enumerate(VELOCITY_CHOICES)},  # 3 (Ahead) .. 0 (Sig. delayed)
}

FORM_TITLE = "Generative AI in Software Engineering: Anonymous Developer Verification & Team Dynamics Survey"
FORM_DESCRIPTION = (
    "This academic study explores how developers interact with generative AI tools (ChatGPT, GitHub Copilot, Cursor) "
    "and how individual motivation and team leadership influence code verification and software delivery. "
    "Participation is voluntary and 100% anonymous: no names, emails, GitHub usernames, or repository URLs are collected. "
    "Rating questions use 1 = Strongly Disagree ... 5 = Strongly Agree."
)


def sanitize_team_passphrase(value: object) -> str:
    """Keep only safe alphanumeric/dash/underscore characters for anonymous grouping."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    cleaned = re.sub(r"[^A-Za-z0-9_-]", "", str(value).strip())
    return cleaned[:32]


def parse_yesno(value: object) -> float:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.nan
    if isinstance(value, (int, float)):
        return float(1.0 if float(value) >= 0.5 else 0.0)
    s = str(value).strip().lower()
    if s.startswith("y") or s == "true" or s == "1":
        return 1.0
    if s.startswith("n") or s == "false" or s == "0":
        return 0.0
    return np.nan


def parse_team_size(value: object) -> float:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.nan
    m = re.search(r"(\d+)", str(value))
    return float(m.group(1)) if m else np.nan


def parse_outcome_bugs(value: object) -> tuple[float, float]:
    """Return (ordinal_y_bugs, binary_y_defect) where y_defect = 1 iff OUTCOME_BUGS in ['3-5 bugs', 'More than 5 bugs']."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.nan, np.nan
    s = str(value).strip()
    if s in ORDINAL_OUTCOMES["OUTCOME_BUGS"]:
        ord_val = float(ORDINAL_OUTCOMES["OUTCOME_BUGS"][s])
    else:
        try:
            ord_val = float(s)
        except ValueError:
            return np.nan, np.nan
    y_defect = float(1.0 if ord_val >= 2.0 else 0.0)
    return ord_val, y_defect


def parse_outcome_rework(value: object) -> float:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.nan
    s = str(value).strip()
    if s in ORDINAL_OUTCOMES["OUTCOME_REWORK"]:
        return float(ORDINAL_OUTCOMES["OUTCOME_REWORK"][s])
    try:
        return float(s)
    except ValueError:
        return np.nan


def parse_outcome_velocity(value: object) -> float:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.nan
    s = str(value).strip()
    if s in ORDINAL_OUTCOMES["OUTCOME_VELOCITY"]:
        return float(ORDINAL_OUTCOMES["OUTCOME_VELOCITY"][s])
    try:
        return float(s)
    except ValueError:
        return np.nan


def compute_human_constructs(df: pd.DataFrame) -> pd.DataFrame:
    """Compute validated hum_* constructs and optional S5 labels strictly via cited equations.

    Input `df` expects raw (un-reversed) S1-S4 (+ optional S5) item columns.
    """
    d = df.copy()
    out = pd.DataFrame(index=d.index)

    if "ID_TEAM" in d.columns:
        team_series = d["ID_TEAM"].map(sanitize_team_passphrase)
    elif "team_code" in d.columns:
        team_series = d["team_code"].astype(str).map(sanitize_team_passphrase)
    else:
        team_series = pd.Series([""] * len(d), index=d.index)
    # Individual fallback group key if ID_TEAM is blank so GroupKFold never leaks across rows
    out["team_code"] = [
        t if t else f"solo_{i + 1:02d}" for i, t in enumerate(team_series.tolist())
    ]

    # S1 metadata
    if "ID_ROLE" in d.columns:
        out["role"] = d["ID_ROLE"].astype(str)
        out["hum_is_lead_reviewer"] = (
            d["ID_ROLE"].astype(str).str.contains("Lead", case=False, na=False).astype(float)
        )
    if "ID_SIZE" in d.columns:
        out["hum_team_size"] = d["ID_SIZE"].map(parse_team_size)

    # S2 generative AI reliance & verification effort (eq. 5)
    out["hum_genai_freq"] = pd.to_numeric(d["GENAI_FREQ"], errors="coerce") / 5.0
    out["hum_prompt_detail"] = pd.to_numeric(d["GENAI_PROMPT_DETAIL"], errors="coerce") / 5.0
    vt = pd.to_numeric(d["GENAI_VERIFY_TIME"], errors="coerce")
    pr = pd.to_numeric(d["GENAI_PASTE_RAW"], errors="coerce")
    out["hum_verify_effort"] = normalized_verification_effort(vt, pr)

    # S3 Vroom expectancy theory (Vroom, 1964)
    E, I, V, M = vroom_expectancy_components(
        d[VROOM_E_CODES].apply(pd.to_numeric, errors="coerce").values,
        d[VROOM_I_CODES].apply(pd.to_numeric, errors="coerce").values,
        d[VROOM_V_CODES].apply(pd.to_numeric, errors="coerce").values,
    )
    out["hum_vroom_E"] = E
    out["hum_vroom_I"] = I
    out["hum_vroom_V"] = V
    out["hum_vroom_M"] = M

    # S4 MLQ leadership & span of control (aligned with mmstv/survey/psychometrics.py)
    mlq_t = d[MLQ_TRANS_CODES].apply(pd.to_numeric, errors="coerce").mean(axis=1) / 5.0
    mlq_p_rev = reverse_score(pd.to_numeric(d["MLQ_PASSIVE_1"], errors="coerce")) / 5.0
    span_ratio = d["SPAN_LEAD_RATIO"].map(parse_yesno) if "SPAN_LEAD_RATIO" in d.columns else pd.Series(0.0, index=d.index)
    span_composite = pd.DataFrame({
        "review_load": pd.to_numeric(d["SPAN_REVIEW_LOAD"], errors="coerce") / 5.0,
        "bottleneck": pd.to_numeric(d["SPAN_BOTTLENECK"], errors="coerce") / 5.0,
        "lead_ratio": span_ratio,
    }).mean(axis=1)

    out["hum_mlq_transformational"] = mlq_t
    out["hum_mlq_passive"] = mlq_p_rev  # reverse-scored MLQ_PASSIVE_1 (6 - x) / 5.0
    out["hum_span_lead_ratio"] = span_ratio
    out["hum_span_of_control"] = span_composite

    # S5 ground-truth labels (strictly held out as y, NEVER used as X)
    if "OUTCOME_REWORK" in d.columns:
        out["y_rework_ord"] = d["OUTCOME_REWORK"].map(parse_outcome_rework)
    if "OUTCOME_BUGS" in d.columns:
        parsed_bugs = d["OUTCOME_BUGS"].map(parse_outcome_bugs)
        out["y_bugs_ord"] = [p[0] for p in parsed_bugs]
        out["y_defect"] = [p[1] for p in parsed_bugs]
    if "OUTCOME_VELOCITY" in d.columns:
        out["y_velocity_ord"] = d["OUTCOME_VELOCITY"].map(parse_outcome_velocity)

    return out


def compute_scale_reliabilities(df: pd.DataFrame) -> list[dict]:
    """Compute Cronbach's alpha (Cronbach, 1951) across all multi-item scales (E, I, V, MLQ_TRANS, SPAN, v)."""
    scored = df.copy()
    for code in REVERSED_CODES:
        if code in scored.columns:
            scored[code] = reverse_score(pd.to_numeric(scored[code], errors="coerce"))
    rows = []
    for scale_name, cols in RELIABILITY_SCALES.items():
        present = [c for c in cols if c in scored.columns]
        if len(present) < 2:
            continue
        sub = scored[present].apply(pd.to_numeric, errors="coerce").dropna()
        alpha = cronbach_alpha(sub) if len(sub) >= 3 else float("nan")
        rows.append({
            "scale": scale_name,
            "items": present,
            "k": len(present),
            "n": int(len(sub)),
            "alpha": None if np.isnan(alpha) else round(float(alpha), 4),
            "reliable_ge_0_70": None if np.isnan(alpha) else bool(alpha >= 0.70),
            "scale_mean": None if len(sub) == 0 else round(float(sub.mean(axis=1).mean()), 4),
            "scale_sd": None if len(sub) < 2 else round(float(sub.mean(axis=1).std(ddof=1)), 4),
        })
    return rows
