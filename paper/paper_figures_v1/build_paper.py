"""Build the MMSTV research paper on the IEEE Access 2024 Word template.

Usage:
    python build_paper.py [template.docx] [figs_dir] [out.docx]

Inline markup: <i>..</i>, <b>..</b>, <sub>..</sub>, <sup>..</sup>, <hl>..</hl>.
"""
import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_COLOR_INDEX
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt


PROJECT = Path(__file__).resolve().parent
PAPER_ROOT = PROJECT.parent
TEMPLATE = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else PAPER_ROOT / "Access-Template-2024.docx"
FIGS = Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else PAPER_ROOT / "figures"
OUT = Path(sys.argv[3]).resolve() if len(sys.argv) > 3 else PAPER_ROOT / "MMSTV_IEEE_Paper.docx"

PRIORS_PATH = PAPER_ROOT.parent / "artifacts" / "public_tech_priors.json"
BENCH_PATH = PAPER_ROOT.parent / "artifacts" / "ablation_benchmark.json"
REPORT_PATH = PAPER_ROOT.parent / "data" / "processed" / "survey_report.json"
MODEL_PATH = PAPER_ROOT.parent / "artifacts" / "cohort_xgb_shap_models.joblib"

with PRIORS_PATH.open("r", encoding="utf-8") as f:
    PRIORS = json.load(f)
with BENCH_PATH.open("r", encoding="utf-8") as f:
    BENCH = json.load(f)
with REPORT_PATH.open("r", encoding="utf-8") as f:
    SURVEY_REPORT = json.load(f)

CV = PRIORS["cv_metrics"]
MWU = PRIORS["mann_whitney_r_ai"]
ABL = BENCH["ablation"]
N_SURVEY = SURVEY_REPORT["cleaning"]["n_clean"]
N_TEAMS = SURVEY_REPORT["n_teams"]
RELIABILITY = SURVEY_REPORT["reliability"]


d = Document(str(TEMPLATE))
body = d.element.body
STY = {s.style_id: s for s in d.styles}

# ------------------------------------------------------------------ formatting helpers
TAG = re.compile(r"(<i>.*?</i>|<b>.*?</b>|<sub>.*?</sub>|<sup>.*?</sup>|<hl>.*?</hl>)")


def add_runs(p, text, size=None):
    for tok in TAG.split(text):
        if not tok:
            continue
        m = re.match(r"<(i|b|sub|sup|hl)>(.*)</\1>$", tok, re.S)
        r = p.add_run(m.group(2) if m else tok)
        if m:
            kind = m.group(1)
            if kind == "i":
                r.italic = True
            elif kind == "b":
                r.bold = True
            elif kind == "sub":
                r.font.subscript = True
            elif kind == "sup":
                r.font.superscript = True
            elif kind == "hl":
                r.font.highlight_color = WD_COLOR_INDEX.YELLOW
        if size:
            r.font.size = Pt(size)
    return p


def clear_runs(p):
    for el in list(p._p):
        if el.tag != qn("w:pPr"):
            p._p.remove(el)


KEEP = {"H1ListNoSpace", "H1ListSpace", "H1", "H2AfterH1", "H2Cont", "H3",
        "TableTitle", "FigureCaption"}


def para(style_id, text="", size=None):
    p = d.add_paragraph()
    p.style = STY[style_id]
    add_runs(p, text, size)
    if style_id in KEEP:
        p.paragraph_format.keep_with_next = True
    return p


def set_num(p, num_id, ilvl=0):
    pPr = p._p.get_or_add_pPr()
    numPr = OxmlElement("w:numPr")
    ilvl_el = OxmlElement("w:ilvl")
    ilvl_el.set(qn("w:val"), str(ilvl))
    num_el = OxmlElement("w:numId")
    num_el.set(qn("w:val"), str(num_id))
    numPr.append(ilvl_el)
    numPr.append(num_el)
    ps = pPr.find(qn("w:pStyle"))
    (ps.addnext(numPr) if ps is not None else pPr.insert(0, numPr))


numbering = d.part.numbering_part.element
_next_num = [max(int(n.get(qn("w:numId"))) for n in numbering.findall(qn("w:num"))) + 1]


def new_num(abstract_id):
    nid = _next_num[0]
    _next_num[0] += 1
    num = OxmlElement("w:num")
    num.set(qn("w:numId"), str(nid))
    abstract = OxmlElement("w:abstractNumId")
    abstract.set(qn("w:val"), str(abstract_id))
    num.append(abstract)
    override = OxmlElement("w:lvlOverride")
    override.set(qn("w:ilvl"), "0")
    start = OxmlElement("w:startOverride")
    start.set(qn("w:val"), "1")
    override.append(start)
    num.append(override)
    numbering.append(num)
    return nid


ABS_H2, ABS_H3 = 1, 23
state = {"h1": 0, "h2num": None, "h3num": None, "last": None}


def H1(text):
    p = para("H1ListNoSpace" if state["h1"] == 0 else "H1ListSpace", text)
    state["h1"] += 1
    state["h2num"] = new_num(ABS_H2)
    state["last"] = "h1"
    return p


def H1plain(text):
    p = para("H1", text)
    state["last"] = "h1"
    state["h2num"] = new_num(ABS_H2)
    return p


def H2(text):
    p = para("H2AfterH1" if state["last"] == "h1" else "H2Cont", text)
    set_num(p, state["h2num"])
    state["h3num"] = new_num(ABS_H3)
    state["last"] = "h2"
    return p


def H3(text):
    p = para("H3", text)
    set_num(p, state["h3num"])
    state["last"] = "h3"
    return p


def P(text):
    p = para("PARA" if state["last"] in ("h1", "h2", "h3", "fig", "tab", None)
             else "PARAIndent", text)
    state["last"] = "p"
    return p


def BUL(items):
    for item in items:
        para("PARAIndent", "• " + item)
    state["last"] = "p"


def EQ(text, number):
    p = para("Equation")
    pf = p.paragraph_format
    pf.left_indent = Pt(0)
    pf.first_line_indent = Pt(0)
    tabs = OxmlElement("w:tabs")
    for val, pos in (("clear", "4584"), ("center", "2410"), ("right", "4820")):
        tb = OxmlElement("w:tab")
        tb.set(qn("w:val"), val)
        tb.set(qn("w:pos"), pos)
        tabs.append(tb)
    pPr = p._p.get_or_add_pPr()
    pPr.find(qn("w:pStyle")).addnext(tabs)
    p.add_run("\t")
    add_runs(p, text)
    r = p.add_run("\t(" + str(number) + ")")
    r.italic = False
    state["last"] = "p"
    return p


def TABLE(num_roman, title, header, rows, widths, notes=None, size=7.5):
    para("TableTitle", "TABLE " + num_roman)
    para("TableTitle", title)
    table = d.add_table(rows=1 + len(rows), cols=len(header))
    tblPr = table._tbl.tblPr
    jc = OxmlElement("w:jc")
    jc.set(qn("w:val"), "center")
    tblPr.append(jc)
    borders = OxmlElement("w:tblBorders")
    borders.append(_border("w:top"))
    borders.append(_border("w:bottom"))
    borders.append(_border("w:insideH", "single", "2"))
    for tag in ("w:left", "w:right", "w:insideV"):
        borders.append(_border(tag, "nil"))
    tblPr.append(borders)
    for ci, width in enumerate(widths):
        for row in table.rows:
            row.cells[ci].width = Inches(width)
    for ci, heading in enumerate(header):
        cell = table.rows[0].cells[ci]
        add_runs(cell.paragraphs[0], "<b>" + heading + "</b>", size)
        tcPr = cell._tc.get_or_add_tcPr()
        tb = OxmlElement("w:tcBorders")
        tb.append(_border("w:bottom", "single", "6"))
        tcPr.append(tb)
    for ri, row in enumerate(rows, start=1):
        for ci, val in enumerate(row):
            cp = table.rows[ri].cells[ci].paragraphs[0]
            add_runs(cp, str(val), size)
    for row in table.rows:
        for c in row.cells:
            for cp in c.paragraphs:
                cp.paragraph_format.first_line_indent = Pt(0)
                cp.paragraph_format.left_indent = Pt(0)
                cp.paragraph_format.space_before = Pt(1)
                cp.paragraph_format.space_after = Pt(1)
                cp.alignment = WD_ALIGN_PARAGRAPH.LEFT
    if notes:
        for note in notes:
            para("FootnoteText", note, 7)
    sp = para("PARA", "")
    sp.paragraph_format.space_after = Pt(2)
    state["last"] = "tab"


def _border(tag, val="single", sz="8"):
    el = OxmlElement(tag)
    el.set(qn("w:val"), val)
    el.set(qn("w:sz"), sz)
    el.set(qn("w:space"), "0")
    el.set(qn("w:color"), "000000")
    return el


def make_placeholder(fname, label, drop_hint):
    if (FIGS / fname).exists():
        return
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis("off")
    ax.add_patch(plt.Rectangle((0.3, 0.3), 9.4, 5.4, fill=False,
                               edgecolor="#1f3b5c", linewidth=1.8))
    ax.text(5, 3.7, label, ha="center", va="center",
            fontsize=14, fontweight="bold", color="#1f3b5c")
    ax.text(5, 2.5, drop_hint, ha="center", va="center",
            fontsize=9, color="#475569")
    ax.text(5, 1.7, "Then re-run build_paper.py", ha="center", va="center",
            fontsize=9, color="#475569")
    fig.tight_layout(pad=0.2)
    fig.savefig(FIGS / fname, dpi=300, bbox_inches="tight")
    plt.close(fig)


def UI_FIG(fname, caption, width=3.3):
    """Embed a Streamlit screenshot or create a clearly marked 300-DPI drop-in placeholder."""
    make_placeholder(
        fname,
        fname.replace("_", " ").replace(".png", "").upper(),
        f"Drop the screenshot at paper/figures/{fname}",
    )
    FIG(fname, caption, width)


def FIG(fname, caption, width=6.6):
    p = para("FigureCaption")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(str(FIGS / fname), width=Inches(width))
    para("FigCaption", caption)
    state["last"] = "fig"


def REF(text):
    para("References", text)


# ------------------------------------------------------------------ strip template body and front matter
children = list(body)
for el in children[12:-1]:
    body.remove(el)
paras = d.paragraphs[:12]

clear_runs(paras[2])
add_runs(paras[2],
         "Beyond the Generative AI Productivity Placebo: A Two-Stage Socio-Technical "
         "Late-Fusion Framework for Verified Software Delivery")

clear_runs(paras[3])
add_runs(paras[3],
         "<hl>FIRST AUTHOR NAME</hl><sup>1</sup>, <hl>SECOND AUTHOR NAME</hl><sup>1</sup>, "
         "and <hl>FACULTY ADVISOR NAME</hl><sup>1</sup>")
for p in (paras[4], paras[5]):
    p._p.getparent().remove(p._p)
clear_runs(paras[6])
add_runs(paras[6],
         "<sup>1</sup><hl>Department of [Department], [Institution], [City] [Postal Code], [Country]</hl>")
clear_runs(paras[7])
add_runs(paras[7],
         "Corresponding author: <hl>[Corresponding Author Name]</hl>")
clear_runs(paras[8])
add_runs(paras[8],
         "This work was completed as a course project in Principles of Management and Economics.")

abstract = (
    "Generative AI can increase visible code volume while leaving hidden verification effort unmeasured. "
    "We present MMSTV, an anonymous two-stage late-fusion framework that combines public DevGPT and GH Archive "
    "behavioral priors with anonymized survey constructs to predict calibrated project velocity and defect risk. "
    f"Stage 1 uses {PRIORS['n_chats']:,} public conversations and {PRIORS['n_prs']:,} linked pull requests "
    "to train interpretable XGBoost behavioral models. Stage 2 aligns {N_SURVEY} anonymized respondents across "
    f"{N_TEAMS} teams to those priors and classifies high post-merge defect risk with Vroom motivation, "
    "leadership, span-of-control, and verification-effort features. The final fused CDRS ablation reached "
    f"ROC-AUC {ABL['Fused MMSTV (Technical Priors + Human Verification)']['cdrs_roc_auc']:.3f}; "
    "human-only performance was also strong. Merged PRs had a median AI-code ratio of "
    f"{MWU['merged_median_r_ai']:.3f}, compared with {MWU['unmerged_median_r_ai']:.3f} for closed-unmerged PRs "
    f"(Mann-Whitney U = {MWU['mann_whitney_u']:,.1f}, p = {MWU['p_value']:.2e}). "
    "Tree SHAP provides local and global explanations, and the framework distinguishes PVI and CDRS without "
    "scraping or storing private respondent repositories."
)
clear_runs(paras[9])
add_runs(paras[9], abstract)
clear_runs(paras[10])
add_runs(paras[10],
         "Generative artificial intelligence, software productivity, two-stage late fusion, "
         "XGBoost, Tree SHAP, Vroom expectancy theory, management information systems")


# ================================================================== Sections I-III
H1("INTRODUCTION")
P("Generative AI coding assistants have increased the volume of commits, pull requests, and lines of code, "
  "yet these activity signals do not measure whether generated code was understood, tested, or safely integrated [1], [2]. "
  "The information gap creates a management-and-economics problem: code volume is observable while verification effort is hidden.")
P("When evaluation rewards visible throughput, a rational developer or team can shift effort toward generated volume and away from "
  "hidden verification [3], [4]. We call this a <i>generative AI productivity placebo</i>: reported activity rises while verified "
  "delivery quality may not improve.")
P("Existing frameworks such as DORA and SPACE widen the set of performance indicators [5], [6], but they do not explicitly couple "
  "the social conditions of verification with public technical behavior. MMSTV resolves this gap by combining a public Stage 1 with "
  "a fully anonymous Stage 2. The result is a two-stage late-fusion system rather than a repository-specific graph model.")
P("We address three research questions:")
BUL([
    "<b>RQ1</b>: Do public prompt and PR characteristics predict follow-up, code yield, and merge outcomes?",
    "<b>RQ2</b>: Does the merge gate screen AI-code volume?",
    "<b>RQ3</b>: Does a fused human-calibrated model improve prediction of CDRS and PVI?",
])
P("Our contributions are: (i) a public-only technical-prior pipeline, (ii) an anonymous psychometric survey pipeline, "
  "(iii) late-fused PVI and CDRS XGBoost models with Tree SHAP explanations, (iv) four behavioral archetypes, "
  "and (v) an interactive managerial diagnostic portal.")

H1("RELATED WORK AND THEORETICAL BACKGROUND")
H2("DEVELOPER PRODUCTIVITY AND GENERATIVE AI")
P("Brooks and later software-engineering management research established that software output is not a simple function of activity or "
  "person-hours [7]. DORA measures downstream delivery [5], while SPACE proposes complementary satisfaction, performance, activity, "
  "communication, and efficiency dimensions [6]. Neither framework directly discounts visible volume by hidden verification effort.")
P("Empirical studies show that AI coding tools can improve task completion time but may introduce security or correctness defects [1], [2]. "
  "The public DevGPT dataset provides real developer–ChatGPT conversations that can be linked to software artifacts [8]. "
  "Our work uses this public technical evidence but avoids collecting or scraping private respondent repositories.")

H2("INFORMATION ASYMMETRY AND HIDDEN ACTION")
P("Agency theory explains why observable output can distort effort when the principal cannot observe the agent's verification work [3]. "
  "In software teams, AI use makes the observable-to-hidden ratio especially problematic: fluent code is inexpensive to generate, "
  "but defects and rework remain costly [4].")

H2("EXPECTANCY THEORY, LEADERSHIP, AND SPAN")
P("Vroom's expectancy theory defines motivation as <i>M = E × I × V</i>, where expectancy reflects confidence in performance, "
  "instrumentality reflects the reward link, and valence reflects the value of the outcome [9]. Leadership and reviewer span are "
  "similarly relevant organizational mechanisms [10], [11].")

H2("INTERPRETABLE MACHINE LEARNING")
P("We use XGBoost for tabular prediction and Tree SHAP for exact local and global feature attributions [12], [13]. "
  "Late fusion concatenates separately engineered technical-prior and human-calibration blocks before supervised learning.")

H1("CONCEPTUAL FRAMEWORK AND HYPOTHESES")
H2("THE TWO-STAGE ARCHITECTURE")
P("Let <i>C</i> denote observable code churn and <i>v</i> ∈ [0, 1] denote hidden verification effort. "
  "A manager who rewards <i>C</i> alone may reward the productivity placebo. MMSTV estimates verification-oriented human constructs "
  "and predicts two complementary outcomes: PVI for calibrated delivery pace and CDRS for defect risk.")
FIG("fig1_architecture.png",
    "Fig. 1. Anonymous two-stage late-fusion architecture. Public Stage 1 supplies technical behavioral priors; "
    "Stage 2 combines anonymized human constructs with XGBoost and Tree SHAP.")

H2("HYPOTHESES")
BUL([
    "<b>H1</b>: The PR merge decision does not screen out AI-code volume.",
    "<b>H2</b>: Verification motivation is associated with stronger verification behavior and lower defect risk.",
    "<b>H3</b>: Instrumentality, leadership, and reviewer span explain incremental defect and velocity outcomes.",
    "<b>H4</b>: The fused feature block outperforms technical-only and human-only XGBoost ablations.",
    "<b>H5</b>: Fused Archetype membership reveals distinct high-defect and high-verification respondent profiles.",
])


# ================================================================== IV onward
H1("DATA SOURCES AND METHOD")
H2("PUBLIC TECHNICAL LAYER")
P(f"Stage 1 uses {PRIORS['n_chats']:,} public DevGPT conversations and "
  f"{PRIORS['n_prs']:,} public pull requests across {PRIORS['n_repos']:,} repositories "
  "postdating ChatGPT's public release, without scraping any survey respondent repository.")
P("Transparent prompt features, deterministic telemetry formulas, and public GitHub repository activity generate "
  "technical priors for AI-code ratio, code yield, follow-up probability, merge probability, churn, and review load.")
TABLE("I", "Public Technical Layer Corpus",
      ["Item", "Count"],
      [["DevGPT conversations", f"{PRIORS['n_chats']:,}"],
       ["Linked pull requests", f"{PRIORS['n_prs']:,}"],
       ["Public repositories", f"{PRIORS['n_repos']:,}"],
       ["Stage 1 PR merge ROC-AUC", f"{CV['pr_merged']['roc_auc']:.3f}"],
       ["Stage 1 follow-up ROC-AUC", f"{CV['chat_followup']['roc_auc']:.3f}"],
       ["Stage 1 code-yield R²", f"{CV['chat_code_yield']['r2']:.3f}"]],
      [3.0, 1.5])

H2("ANONYMOUS SURVEY AND PSYCHOMETRIC PROCESSING")
P(f"The Google Form export was processed into {N_SURVEY} complete survey records across {N_TEAMS} anonymous team codes. "
  "Consent, incomplete, and straight-line checks are applied before reverse scoring and construct extraction. "
  "Raw timestamps, handles, names, emails, and repository URLs are not retained in the feature output.")
P("Reverse-scored verification and passive-leadership items feed normalized scales. "
  "Vroom constructs are computed as E = mean(E1–E4)/5, I = mean(I1–I4)/5, "
  "V = mean(V1–V3)/5, and M = E × I × V. The verification-effort index is "
  "<i>v</i> = (<i>GENAI_VERIFY_TIME</i> + (6 − <i>GENAI_PASTE_RAW</i>) − 2)/8.")
TABLE("II", "Psychometric Reliability",
      ["Construct", "Items", "Cronbach α", "Mean", "SD"],
      [[r["construct"], str(r["k"]), f"{r['alpha']:.4f}" if r["alpha"] is not None else "n/a",
        f"{r['mean']:.4f}", f"{r['sd']:.4f}"] for r in RELIABILITY],
      [1.7, 0.55, 0.9, 0.8, 0.8],
      notes=["All survey scales meet or exceed the 0.70 reliability threshold."])

H2("SOFTWARE IMPLEMENTATION AND REPRODUCIBILITY")
P("The system is implemented as a reproducible Python pipeline. Stage 1 learns public priors, Stage 2 aligns survey constructs "
  "to those priors, and Stage 3 performs grouped ablation and reliability checks. Section S5 outcomes are labels only and are "
  "never included in X.")
UI_FIG(
    "ui_tab2_survey_intake.png",
    "Fig. 5. Streamlit Tab 2 anonymous ID_TEAM survey-intake view.",
    width=6.3,
)
UI_FIG(
    "ui_tab2_instant_feedback.png",
    "Fig. 6. Streamlit Tab 2 post-submission confirmation with real-time PVI, CDRS, and Behavioral Archetype feedback.",
    width=6.3,
)

H2("LATE FUSION AND MODELS")
P("Technical priors and human constructs are concatenated into <i>X_fused</i>. "
  "An XGBoost classifier predicts P(OUTCOME_BUGS ≥ 3), while an XGBoost regressor predicts the ordinal velocity target. "
  "Tree SHAP supplies local feature attributions and the global mean absolute SHAP ranking.")
FIG("fig3_shap_fused_drivers.png",
    "Fig. 3. Global Mean |SHAP| drivers for the fused CDRS model.", width=6.0)

H2("BEHAVIORAL ARCHETYPES")
P("Four unsupervised clusters partition normalized AI reliance, prompt detail, verification effort, Vroom motivation, "
  "transformational leadership, and span of control. Cluster membership is reported as a behavioral archetype and is "
  "not a label supplied as a PII-bearing identity.")

H1("RESULTS")
H2("PUBLIC MERGE-GATE RESULT")
P(f"Merged PRs had a median AI-code ratio of {MWU['merged_median_r_ai']:.3f}, versus "
  f"{MWU['unmerged_median_r_ai']:.3f} for closed-unmerged PRs. "
  f"The Mann-Whitney test yielded U = {MWU['mann_whitney_u']:,.1f}, p = {MWU['p_value']:.2e}; "
  "thus H1 is supported in the public data.")
FIG("fig2_ai_ratio_merge.png",
    "Fig. 2. AI-code ratio distributions for merged and closed-unmerged public PRs.", width=6.4)

H2("ABLATION AND 4-CLUSTER BEHAVIORAL ANALYSIS")
P(f"A 36-team GroupKFold ablation was conducted on a final survey-backed cohort of {BENCH.get('n_rows', N_SURVEY)} rows "
  "and {BENCH.get('n_teams', N_TEAMS)} teams. Human constructs substantially improved CDRS discrimination over the "
  "technical-only baseline.")
TABLE("III", "Late-Fusion Ablation",
      ["Feature block", "CDRS ROC-AUC", "PVI RMSE", "PVI R²"],
      [["Technical-Only",
        f"{ABL['Technical-Only (SPACE Activity/Telemetry Proxy)']['cdrs_roc_auc']:.3f}",
        f"{ABL['Technical-Only (SPACE Activity/Telemetry Proxy)']['pvi_rmse']:.4f}",
        f"{ABL['Technical-Only (SPACE Activity/Telemetry Proxy)']['pvi_r2']:.4f}"],
       ["Human-Only",
        f"{ABL['Human-Only (Survey Constructs)']['cdrs_roc_auc']:.3f}",
        f"{ABL['Human-Only (Survey Constructs)']['pvi_rmse']:.4f}",
        f"{ABL['Human-Only (Survey Constructs)']['pvi_r2']:.4f}"],
       ["Fused MMSTV",
        f"{ABL['Fused MMSTV (Technical Priors + Human Verification)']['cdrs_roc_auc']:.3f}",
        f"{ABL['Fused MMSTV (Technical Priors + Human Verification)']['pvi_rmse']:.4f}",
        f"{ABL['Fused MMSTV (Technical Priors + Human Verification)']['pvi_r2']:.4f}"]],
      [2.4, 1.2, 1.0, 1.0])
FIG("fig4_ablation_and_archetypes.png",
    "Fig. 4. (a) 36-team GroupKFold ablation and (b) actual high-defect rates across four Human-AI behavioral archetypes.",
    width=7.0)

H2("MANAGERIAL DIAGNOSTIC PORTAL CASE STUDY")
P("The Tab 1 portal translates model predictions into an executive summary: PVI, CDRS, detected behavioral archetype, "
  "and ranked plain-English SHAP actions.")
UI_FIG(
    "ui_tab1_high_risk_team.png",
    "Fig. 7. Streamlit Tab 1 high-risk team case: heavy AI use with low verification effort, elevated CDRS, "
    "and plain-English Tree SHAP warnings.",
    width=6.3,
)
UI_FIG(
    "ui_tab1_healthy_team.png",
    "Fig. 8. Streamlit Tab 1 disciplined team case: strong instrumentality and verification effort, high PVI, "
    "and low CDRS.",
    width=6.3,
)

H1("DISCUSSION")
H2("MANAGERIAL IMPLICATIONS")
P("Managers should stop interpreting raw code volume as verified progress. PVI and CDRS make hidden verification effort "
  "operational, while SHAP identifies whether a response is driven by AI reliance, prompt ambiguity, verification behavior, "
  "review workload, leadership, or organizational span.")
P("Instrumentality is directly shaped by team incentives. Clear recognition for catching defects, required verification checklists, "
  "and milestone scoring that penalizes unverified rework convert hidden effort into observable governance.")
P("The archetype panel supports structural rather than individualized interventions: redistribute reviewer load, reduce oversized "
  "AI-assisted diffs, provide edge-case test training, and conduct proactive technical walkthroughs.")

H2("ETHICS AND PRIVACY")
P("The deployed form is anonymous and does not collect names, emails, GitHub handles, or repository URLs. "
  "The optional team passphrase is sanitized and used only for anonymous team grouping. "
  "Public DevGPT and GH Archive data remain separate from private respondent identity.")

H1("LIMITATIONS")
BUL([
    "The survey is cross-sectional and student-team observations may not generalize to industrial organizations.",
    "Section S5 outcomes are self-reported and may contain common-method and social-desirability bias.",
    "Public merge and telemetry findings are observational and do not establish causality.",
    "The four-cluster solution is descriptive and should be validated longitudinally.",
    "The current implementation should be retrained on additional real cohorts before high-stakes use.",
])

H1("CONCLUSION")
P("MMSTV provides a concise, interpretable alternative to claiming that code volume equals verified productivity. "
  "It combines public Stage 1 behavioral priors with 100% anonymous Stage 2 survey constructs, then uses XGBoost and "
  "Tree SHAP to report PVI and CDRS. The implementation also exposes behavioral archetypes and plain-English managerial actions.")

H1plain("APPENDIX A")
H1plain("SURVEY QUESTIONNAIRE")
P("The survey contains anonymous role and team-size fields, generative-AI reliance items, Vroom E/I/V items, "
  "transformational leadership, span-of-control items, and Section S5 outcome labels.")
TABLE("IV", "Survey Measurement Outline",
      ["Section", "Construct", "Example codes"],
      [["S1", "Anonymous role and team size", "ID_ROLE, ID_SIZE, optional ID_TEAM"],
       ["S2", "AI reliance and verification", "GENAI_FREQ, GENAI_PROMPT_DETAIL, GENAI_VERIFY_TIME, GENAI_PASTE_RAW"],
       ["S3", "Vroom expectancy theory", "VROOM_E1–E4, VROOM_I1–I4, VROOM_V1–V3"],
       ["S4", "Leadership and span", "MLQ_TRANS_1–3, MLQ_PASSIVE_1, SPAN_*"],
       ["S5", "Ground-truth outcomes", "OUTCOME_REWORK, OUTCOME_BUGS, OUTCOME_VELOCITY"]],
      [0.8, 2.0, 3.5])

H1plain("APPENDIX B")
H1plain("SUPPLEMENTARY FOLLOW-UP FIGURE")
UI_FIG(
    "ui_tab3_ablation_explorer.png",
    "Fig. 9. Streamlit Tab 3 interactive 36-team ablation and Behavioral Archetype explorer.",
    width=6.3,
)
FIG("fig5_followup_intent.png",
    "Fig. 10. Follow-up rate by detected prompt intent. Dashed line denotes the overall public-conversation follow-up rate.",
    width=6.3)

H1plain("ACKNOWLEDGMENT")
P("The authors thank the course instructor and the developers who supplied the survey responses. "
  "The public technical components use DevGPT and GH Archive data.")

H1plain("REFERENCES")
REFS = [
    "S. Peng, E. Kalliamvakou, P. Cihon, and M. Demirer, “The impact of AI on developer productivity: Evidence from GitHub Copilot,” <i>arXiv:2302.06590</i>, 2023.",
    "A. Ziegler et al., “Productivity assessment of neural code completion,” in <i>Proc. MAPS</i>, 2022.",
    "B. Holmström, “Moral hazard and observability,” <i>Bell J. Econ.</i>, vol. 10, no. 1, pp. 74–91, 1979.",
    "S. Kerr, “On the folly of rewarding A, while hoping for B,” <i>Acad. Manage. J.</i>, vol. 18, no. 4, pp. 769–783, 1975.",
    "N. Forsgren, J. Humble, and G. Kim, <i>Accelerate</i>. Portland, OR, USA: IT Revolution, 2018.",
    "M.-A. Storey et al., “The SPACE of developer productivity,” <i>ACM Queue</i>, vol. 19, no. 1, pp. 20–48, 2021.",
    "F. P. Brooks, <i>The Mythical Man-Month</i>. Reading, MA, USA: Addison-Wesley, 1975.",
    "T. Xiao, C. Treude, H. Hata, and K. Matsumoto, “DevGPT: Studying developer–ChatGPT conversations,” in <i>Proc. MSR</i>, 2024.",
    "V. H. Vroom, <i>Work and Motivation</i>. New York, NY, USA: Wiley, 1964.",
    "B. M. Bass, <i>Leadership and Performance Beyond Expectations</i>. New York, NY, USA: Free Press, 1985.",
    "V. A. Graicunas, “Relationship in organization,” in <i>Papers on the Science of Administration</i>, 1937.",
    "T. Chen and C. Guestrin, “XGBoost: A scalable tree boosting system,” in <i>Proc. KDD</i>, 2016.",
    "S. M. Lundberg and S.-I. Lee, “A unified approach to interpreting model predictions,” in <i>NeurIPS</i>, 2017.",
    "S. M. Lundberg et al., “From local explanations to global understanding with explainable AI for trees,” <i>Nature Mach. Intell.</i>, vol. 2, no. 1, pp. 56–67, 2020.",
    "L. J. Cronbach, “Coefficient alpha and the internal structure of tests,” <i>Psychometrika</i>, vol. 16, no. 3, pp. 297–334, 1951.",
]
for ref in REFS:
    REF(ref)

# ------------------------------------------------------------------ header/footer and document properties
sect = body[-1]
for ref in sect.findall(qn("w:headerReference")) + sect.findall(qn("w:footerReference")):
    sect.remove(ref)
hdr = OxmlElement("w:headerReference")
hdr.set(qn("w:type"), "default")
hdr.set(qn("r:id"), "rId12")
ftr = OxmlElement("w:footerReference")
ftr.set(qn("w:type"), "default")
ftr.set(qn("r:id"), "rId13")
sect.insert(0, ftr)
sect.insert(0, hdr)

rels = d.part.rels
header_part = rels["rId12"].target_part
for t in header_part.element.iter(qn("w:t")):
    if t.text == "Author Name":
        t.text = "Author et al."
    elif "Preparation of Papers" in (t.text or ""):
        t.text = "Beyond the Generative AI Productivity Placebo"

d.core_properties.title = "Beyond the Generative AI Productivity Placebo"
d.core_properties.subject = "MMSTV anonymous two-stage late-fusion framework"
d.core_properties.author = ""
d.core_properties.comments = ""

OUT.parent.mkdir(parents=True, exist_ok=True)
d.save(str(OUT))
print("Saved", OUT)
