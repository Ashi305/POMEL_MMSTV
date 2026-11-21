"""The MMSTV survey instrument: one machine-readable definition used everywhere.

The Google Form generator (scripts/make_google_form.py), the survey processor (scripts/process_survey.py),
the dashboard and the paper appendix all read this list, so item codes and wording can never drift apart.

Item set = the union of the two versions in the project documents:
  * the "ready to copy-paste" form (VROOM_E1-E3, I1-I3, V1-V2, MLQ_TRANS_1-2, MLQ_PASSIVE_1), and
  * the extra items of the roadmap blueprint (expectancy of inspection payoff, grading penalties,
    outcome importance, supportive oversight).
Every scale therefore has >= 3 items where the theory allows it, which Cronbach's alpha needs.
The processor works with any subset of items, so a shorter form still runs.

Each Google Form question title starts with its item code followed by ':' (e.g. "VROOM_E1: When ...").
That prefix is how the processor recognises columns in the exported CSV.
"""
from __future__ import annotations

from dataclasses import dataclass, field

LIKERT = ["1 - Strongly disagree", "2 - Disagree", "3 - Neutral", "4 - Agree", "5 - Strongly agree"]


@dataclass(frozen=True)
class Item:
    code: str
    section: str
    text: str
    kind: str = "likert"                 # likert | text | choice | yesno
    construct: str | None = None         # scale the item belongs to
    reverse: bool = False
    choices: list[str] = field(default_factory=list)
    required: bool = True
    help: str = ""


SECTIONS = {
    "S1": "Identity & project linkage",
    "S2": "Generative AI behavioural reliance",
    "S3": "Vroom's expectancy theory (M = E x I x V)",
    "S4": "Leadership (MLQ) and span of control",
    "S5": "Ground-truth project outcomes",
}

ROLES = ["Frontend developer", "Backend / systems developer", "Full-stack developer",
         "Lead architect / code reviewer", "DevOps / QA engineer"]
TEAM_SIZES = ["2", "3", "4", "5", "6+"]
REWORK = ["< 10%", "10% - 25%", "26% - 50%", "> 50%"]
BUGS = ["0 bugs", "1-2 bugs", "3-5 bugs", "More than 5 bugs"]
VELOCITY = ["Ahead of schedule", "On schedule", "Slightly delayed", "Significantly delayed"]

ITEMS: list[Item] = [
    # ---- S1 identity (join keys) ----
    Item("ID_GH", "S1", "GitHub username / handle", "text",
         help="e.g. octocat. Used only to join your team's code telemetry with survey features; replaced by a hash after joining."),
    Item("ID_REPO", "S1", "Project / repository name or URL", "text", help="e.g. github.com/org/project-repo"),
    Item("ID_ROLE", "S1", "Primary technical role in the team", "choice", choices=ROLES),
    Item("ID_SIZE", "S1", "Active team size", "choice", choices=TEAM_SIZES),
    # ---- S2 AI reliance / verification effort ----
    Item("GENAI_FREQ", "S2", "I use generative AI tools (ChatGPT, GitHub Copilot, Cursor, etc.) for a significant portion of my daily coding work."),
    Item("GENAI_PROMPT_DETAIL", "S2", "When asking AI for code, I write detailed prompt constraints, rules, and edge cases rather than short one-sentence queries."),
    Item("GENAI_VERIFY_TIME", "S2", "On average, I spend more time reading, testing, and debugging AI-generated code than it took the AI to generate it.",
         construct="verify_effort"),
    Item("GENAI_PASTE_RAW", "S2", "When AI-generated code compiles and appears correct at first glance, I commit or push it without thorough line-by-line inspection.",
         construct="verify_effort", reverse=True),
    # ---- S3 Vroom ----
    Item("VROOM_E1", "S3", "When generative AI outputs a complex code block, I feel confident in my personal technical ability to spot hidden logic flaws or security vulnerabilities.",
         construct="vroom_E"),
    Item("VROOM_E2", "S3", "Even if the AI code uses unfamiliar libraries or syntax, I have the skills required to rigorously verify its correctness.",
         construct="vroom_E"),
    Item("VROOM_E3", "S3", "I find it straightforward to design edge-case test cases to validate whether AI-generated functions will fail under edge conditions.",
         construct="vroom_E"),
    Item("VROOM_E4", "S3", "Investing 30-45 minutes manually inspecting AI-generated code noticeably improves the quality of the pull request I submit.",
         construct="vroom_E"),
    Item("VROOM_I1", "S3", "In our project evaluation / team culture, thorough code verification is actively valued more than just pushing large volumes of code quickly.",
         construct="vroom_I"),
    Item("VROOM_I2", "S3", "Taking extra time to eliminate subtle AI hallucinations directly improves our project grade / managerial evaluation.",
         construct="vroom_I"),
    Item("VROOM_I3", "S3", "Submitting unverified code that introduces bugs or breaks builds has clear, tangible negative consequences for my standing.",
         construct="vroom_I"),
    Item("VROOM_I4", "S3", "Our course grading and code reviews explicitly penalise hidden bugs and unverified AI boilerplate.",
         construct="vroom_I"),
    Item("VROOM_V1", "S3", "Delivering clean, defect-free, and maintainable software is personally important to me beyond merely getting a passing grade.",
         construct="vroom_V"),
    Item("VROOM_V2", "S3", "I take personal pride in the architectural cleanliness and reliability of our codebase.",
         construct="vroom_V"),
    Item("VROOM_V3", "S3", "Achieving an outstanding project score and positive peer evaluations matters greatly to me.",
         construct="vroom_V"),
    # ---- S4 leadership & span of control ----
    Item("MLQ_TRANS_1", "S4", "Our project lead / team manager encourages us to critically question our technical assumptions and scrutinize AI-generated logic.",
         construct="mlq_transformational"),
    Item("MLQ_TRANS_2", "S4", "Our leadership enforces rigorous verification, unit testing, and documentation standards before pull requests are approved.",
         construct="mlq_transformational"),
    Item("MLQ_TRANS_3", "S4", "When we encounter difficult bugs or AI hallucinations, our team leadership provides hands-on technical guidance.",
         construct="mlq_transformational"),
    Item("MLQ_PASSIVE_1", "S4", "Our team leadership only gets involved in code reviews when a critical bug breaks production or milestone deadlines fail.",
         construct="mlq_passive"),
    Item("SPAN_REVIEW_LOAD", "S4", "I frequently feel overwhelmed by the volume and length of pull requests / code diffs that I am expected to review.",
         construct="span_of_control"),
    Item("SPAN_BOTTLENECK", "S4", "Pull requests in our project regularly sit waiting for review for more than 24-48 hours, causing a workflow bottleneck.",
         construct="span_of_control"),
    Item("SPAN_LEAD_RATIO", "S4", "In our team, a single person is primarily responsible for reviewing the code written by 3 or more other developers.",
         "yesno", choices=["Yes", "No"]),
    # ---- S5 outcomes (training labels) ----
    Item("OUTCOME_REWORK", "S5", "Approximately what percentage of submitted AI-assisted code required significant rewriting or debugging after being committed?",
         "choice", choices=REWORK),
    Item("OUTCOME_BUGS", "S5", "How many post-merge defects or build-breaking bugs occurred in your project over the past milestone?",
         "choice", choices=BUGS),
    Item("OUTCOME_VELOCITY", "S5", "How would you rate your team's true milestone completion pace compared to the original schedule?",
         "choice", choices=VELOCITY),
]

BY_CODE = {it.code: it for it in ITEMS}
# single-item features (not multi-item scales, so no reliability coefficient)
SINGLE_FEATURES = {"GENAI_FREQ": "hum_genai_freq", "GENAI_PROMPT_DETAIL": "hum_prompt_detail"}
LIKERT_CODES = [it.code for it in ITEMS if it.kind == "likert"]
REVERSED = {it.code for it in ITEMS if it.reverse}


def construct_items(construct: str) -> list[str]:
    return [it.code for it in ITEMS if it.construct == construct]


CONSTRUCTS = {c: construct_items(c) for c in dict.fromkeys(it.construct for it in ITEMS if it.construct)}

# Ordinal codings of the outcome items (higher = more of the named quantity)
ORDINAL = {
    "OUTCOME_REWORK": {v: i for i, v in enumerate(REWORK)},          # 0 (<10%) .. 3 (>50%)
    "OUTCOME_BUGS": {v: i for i, v in enumerate(BUGS)},              # 0 (0 bugs) .. 3 (>5)
    "OUTCOME_VELOCITY": {v: 3 - i for i, v in enumerate(VELOCITY)},  # 3 (ahead) .. 0 (significantly delayed)
}

FORM_TITLE = "Generative AI in Software Engineering: Developer Verification & Team Dynamics Survey"
FORM_DESCRIPTION = (
    "This academic study explores how developers interact with generative AI tools (ChatGPT, GitHub Copilot, Cursor) "
    "and how individual motivation and team leadership influence code verification and software delivery. "
    "Participation is voluntary. Your responses are confidential, your GitHub handle is replaced by a hash after it has "
    "been linked to repository data, and results are reported only in aggregate. "
    "Rating questions use 1 = Strongly Disagree ... 5 = Strongly Agree.")
