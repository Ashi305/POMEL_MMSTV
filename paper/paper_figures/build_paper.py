"""Build the MMSTV research paper on top of the IEEE Access 2024 Word template.

usage: python build_paper.py <template.docx> <figs_dir> <out.docx>
Inline markup in text: <i>..</i> <b>..</b> <sub>..</sub> <sup>..</sup> <hl>..</hl> (yellow placeholder)
"""
import copy, re, sys
from pathlib import Path
from docx import Document
from docx.shared import Pt, Inches, Emu
from docx.enum.text import WD_COLOR_INDEX, WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

TEMPLATE, FIGS, OUT = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
PROJECT = Path(sys.argv[4]) if len(sys.argv) > 4 else Path(r"c:/email/el/POMEL_MMSTV-main")
sys.path.insert(0, str(PROJECT))
from mmstv.survey.instrument import FORM_DESCRIPTION, FORM_TITLE, ITEMS, SECTIONS  # single source of the questionnaire
d = Document(TEMPLATE)
body = d.element.body
STY = {s.style_id: s for s in d.styles}

# ------------------------------------------------------------------ helpers
TAG = re.compile(r"(<i>.*?</i>|<b>.*?</b>|<sub>.*?</sub>|<sup>.*?</sup>|<hl>.*?</hl>)")


def add_runs(p, text, size=None):
    for tok in TAG.split(text):
        if not tok:
            continue
        m = re.match(r"<(i|b|sub|sup|hl)>(.*)</\1>$", tok, re.S)
        r = p.add_run(m.group(2) if m else tok)
        if m:
            k = m.group(1)
            if k == "i": r.italic = True
            if k == "b": r.bold = True
            if k == "sub": r.font.subscript = True
            if k == "sup": r.font.superscript = True
            if k == "hl": r.font.highlight_color = WD_COLOR_INDEX.YELLOW
        if size: r.font.size = Pt(size)
    return p


def clear_runs(p):
    for el in list(p._p):
        if el.tag != qn("w:pPr"):
            p._p.remove(el)


KEEP = {"H1ListNoSpace", "H1ListSpace", "H1", "H2AfterH1", "H2Cont", "H3", "TableTitle", "FigureCaption"}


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
    a = OxmlElement("w:ilvl"); a.set(qn("w:val"), str(ilvl))
    b = OxmlElement("w:numId"); b.set(qn("w:val"), str(num_id))
    numPr.append(a); numPr.append(b)
    # numPr must follow pStyle / keepNext etc.; put it right after pStyle
    ps = pPr.find(qn("w:pStyle"))
    (ps.addnext(numPr) if ps is not None else pPr.insert(0, numPr))


numbering = d.part.numbering_part.element
_next_num = [max(int(n.get(qn("w:numId"))) for n in numbering.findall(qn("w:num"))) + 1]


def new_num(abstract_id):
    nid = _next_num[0]; _next_num[0] += 1
    num = OxmlElement("w:num"); num.set(qn("w:numId"), str(nid))
    an = OxmlElement("w:abstractNumId"); an.set(qn("w:val"), str(abstract_id)); num.append(an)
    lo = OxmlElement("w:lvlOverride"); lo.set(qn("w:ilvl"), "0")
    so = OxmlElement("w:startOverride"); so.set(qn("w:val"), "1"); lo.append(so); num.append(lo)
    numbering.append(num)
    return nid


ABS_H2, ABS_H3 = 1, 23          # upper-letter "A." and decimal "1)" abstract numberings of the template
state = {"h1": 0, "h2num": None, "h3num": None, "last": None}


def H1(text):
    p = para("H1ListNoSpace" if state["h1"] == 0 else "H1ListSpace", text)
    state["h1"] += 1; state["h2num"] = new_num(ABS_H2); state["last"] = "h1"
    return p


def H1plain(text):          # un-numbered (appendix, acknowledgment, references)
    p = para("H1", text); state["last"] = "h1"; state["h2num"] = new_num(ABS_H2)
    return p


def H2(text):
    p = para("H2AfterH1" if state["last"] == "h1" else "H2Cont", text)
    set_num(p, state["h2num"]); state["h3num"] = new_num(ABS_H3); state["last"] = "h2"
    return p


def H3(text):
    p = para("H3", text); set_num(p, state["h3num"]); state["last"] = "h3"
    return p


def P(text):
    """Body paragraph: first after a heading uses PARA, later ones PARAIndent (template convention)."""
    p = para("PARA" if state["last"] in ("h1", "h2", "h3", "fig", "tab", None) else "PARAIndent", text)
    state["last"] = "p"
    return p


def BUL(items):
    for it in items:
        p = para("PARAIndent", "• " + it)
    state["last"] = "p"


def EQ(text, n):
    p = para("Equation")
    pf = p.paragraph_format
    pf.left_indent = Pt(0); pf.first_line_indent = Pt(0)
    tabs = OxmlElement("w:tabs")
    for val, pos in (("clear", "4584"), ("center", "2410"), ("right", "4820")):
        tb = OxmlElement("w:tab"); tb.set(qn("w:val"), val); tb.set(qn("w:pos"), pos); tabs.append(tb)
    pPr = p._p.get_or_add_pPr()
    pPr.find(qn("w:pStyle")).addnext(tabs)
    p.add_run("\t")
    add_runs(p, text)
    r = p.add_run("\t(" + str(n) + ")"); r.italic = False
    state["last"] = "p"
    return p


def FIG(fname, caption, width=3.3):
    p = para("FigureCaption")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(str(FIGS / fname), width=Inches(width))
    para("FigCaption", caption)
    state["last"] = "fig"


def _border(tag, val="single", sz="8"):
    e = OxmlElement(tag); e.set(qn("w:val"), val); e.set(qn("w:sz"), sz); e.set(qn("w:space"), "0"); e.set(qn("w:color"), "000000")
    return e


def TABLE(num_roman, title, header, rows, widths, notes=None, size=7.5):
    para("TableTitle", "TABLE " + num_roman)
    para("TableTitle", title)
    t = d.add_table(rows=1 + len(rows), cols=len(header))
    tbl = t._tbl
    tblPr = tbl.tblPr
    jc = OxmlElement("w:jc"); jc.set(qn("w:val"), "center"); tblPr.append(jc)
    borders = OxmlElement("w:tblBorders")
    borders.append(_border("w:top")); borders.append(_border("w:bottom"))
    borders.append(_border("w:insideH", "single", "2"))
    for tag in ("w:left", "w:right", "w:insideV"):
        borders.append(_border(tag, "nil"))
    tblPr.append(borders)
    for ci, w in enumerate(widths):
        for row in t.rows:
            row.cells[ci].width = Inches(w)
    for ci, h in enumerate(header):
        c = t.rows[0].cells[ci]
        add_runs(c.paragraphs[0], "<b>" + h + "</b>", size)
        tcPr = c._tc.get_or_add_tcPr(); tb = OxmlElement("w:tcBorders"); tb.append(_border("w:bottom", "single", "6")); tcPr.append(tb)
    for ri, row in enumerate(rows, start=1):
        for ci, val in enumerate(row):
            cp = t.rows[ri].cells[ci].paragraphs[0]
            add_runs(cp, str(val), size)
    for row in t.rows:
        for c in row.cells:
            for cp in c.paragraphs:
                cp.paragraph_format.first_line_indent = Pt(0)
                cp.paragraph_format.left_indent = Pt(0)
                cp.paragraph_format.space_before = Pt(1); cp.paragraph_format.space_after = Pt(1)
                cp.alignment = WD_ALIGN_PARAGRAPH.LEFT
    if notes:
        for n in notes:
            para("FootnoteText", n, 7)
    sp = para("PARA", ""); sp.paragraph_format.space_after = Pt(2)
    state["last"] = "tab"


def REF(text):
    para("References", text)


# ------------------------------------------------------------------ strip template body, keep front matter
children = list(body)
for el in children[12:-1]:          # keep 0..11 (front matter + section break) and the final sectPr
    body.remove(el)
paras = d.paragraphs[:12]

# Title
clear_runs(paras[2]); add_runs(paras[2], "Beyond the Generative AI Productivity Placebo: A Socio-Technical Late-Fusion Framework Calibrating Code Velocity via Vroom’s Expectancy Theory and Leadership Hierarchy")
# Authors
clear_runs(paras[3])
add_runs(paras[3], "<hl>FIRST AUTHOR NAME</hl><sup>1</sup>, <hl>SECOND AUTHOR NAME</hl><sup>1</sup>, <hl>THIRD AUTHOR NAME</hl><sup>1</sup>, and <hl>FACULTY ADVISOR NAME</hl><sup>1</sup>")
# Affiliations: keep a single PI line + corresponding author
for p in (paras[4], paras[5]):
    p._p.getparent().remove(p._p)
clear_runs(paras[6]); add_runs(paras[6], "<sup>1</sup><hl>Department of [Department], [Institution], [City] [Postal Code], [Country]</hl>")
clear_runs(paras[7]); add_runs(paras[7], "Corresponding author: <hl>[Corresponding Author Name]</hl> (e-mail: <hl>[author@institution.edu]</hl>).")
clear_runs(paras[8]); add_runs(paras[8], "This work was carried out as the course project for <hl>[Course Code]</hl> Principles of Management and Economics at <hl>[Institution]</hl>. It received no external funding.")

ABSTRACT = (
    "Generative artificial intelligence assistants have sharply increased the volume of code that software developers produce, "
    "yet volume-based management metrics such as lines of code, commit counts, and pull-request throughput cannot distinguish verified "
    "progress from uninspected machine-generated code. We frame this gap as a generative AI productivity placebo and analyze it through "
    "the economics of information asymmetry and moral hazard: code volume is observable to managers, whereas verification effort is hidden. "
    "We propose the Multi-Modal Socio-Technical Verification framework, which fuses technical telemetry with human calibration measures "
    "grounded in Vroom’s expectancy theory, transformational leadership, and span of control. The technical layer is trained on public "
    "data: 11,634 developer–ChatGPT conversations and 764 linked pull requests from the DevGPT dataset, enriched with GitHub event telemetry "
    "for 851 repositories. Under repository-grouped validation, gradient-boosted trees predict conversation follow-up (area under the curve "
    "0.680), code yield (25% error reduction over a mean baseline), and pull-request merge outcome (area under the curve 0.674). Merged pull "
    "requests contained a markedly higher share of ChatGPT-generated code than rejected ones (median ratio 0.24 versus 0.02, p < 0.001), "
    "indicating that the merge gate does not screen out AI-generated volume. The human layer is implemented end to end: a 29-item survey "
    "instrument, psychometric validation, mining of the respondents’ team repositories, a graph neural network with developer nodes, and a "
    "repeated team-grouped benchmark of technical-only versus fused models that yields a Calibrated Project Velocity Index and a Code Defect "
    "Risk Score for managerial decision-making.")
ab = paras[9]
for el in list(ab._p)[3:]:           # keep pPr, "ABSTRACT" run, and space run
    ab._p.remove(el)
add_runs(ab, ABSTRACT)
it = paras[10]
for el in list(it._p)[3:]:
    it._p.remove(el)
add_runs(it, "Expectancy theory, generative artificial intelligence, graph neural networks, information asymmetry, leadership, "
             "moral hazard, software engineering management, software productivity, span of control, XGBoost")

# ================================================================== BODY
H1("INTRODUCTION")
P("Since the public release of ChatGPT in November 2022, large language model (LLM) assistants such as ChatGPT, GitHub Copilot, and Cursor "
  "have become routine instruments of software production. Controlled experiments report that developers complete well-specified "
  "programming tasks substantially faster with such tools [1], [2], and industry dashboards have begun to show striking increases in "
  "commits, pull requests (PRs), and lines of code (LOC) per developer. For a manager, these signals look like a productivity windfall.")
P("The same tools, however, generate code that is frequently incorrect or insecure in ways that are not visible at first glance. "
  "Security audits found that a large fraction of Copilot suggestions in security-relevant scenarios contained vulnerabilities [3], "
  "developers with AI assistants wrote less secure code while believing it to be more secure [4], and rigorous test augmentation "
  "lowers the measured correctness of LLM-generated programs considerably [5]. The cost of these defects is deferred: it is paid later, "
  "during review, integration, or production, and often by someone other than the author.")
P("This combination creates a classic management and economics problem. Code volume is cheap to observe, but the effort a developer invested "
  "in verifying AI output is hidden. When evaluation rewards what is visible, rational agents shift effort towards what is rewarded [6], [7]. "
  "We call the resulting gap between apparent and real progress the <i>generative AI productivity placebo</i>: activity metrics rise while "
  "verified delivery may not. Existing measurement frameworks do not resolve it. DORA metrics describe downstream delivery [8], and the "
  "SPACE framework [9] widens the lens to satisfaction and collaboration but keeps survey and telemetry data in separate silos and "
  "treats activity as a positive signal.")
P("This paper proposes the Multi-Modal Socio-Technical Verification (MMSTV) framework, a predictive system that couples the two sides "
  "explicitly. Layer 1 (technical telemetry) learns from real developer–ChatGPT conversations and GitHub activity. Layer 2 (human "
  "calibration) measures, through a structured questionnaire, the cognitive and organizational conditions under which developers verify "
  "AI output: expectancy, instrumentality, and valence from Vroom’s expectancy theory [10], transformational versus passive leadership [11], "
  "and reviewer span of control [12], [13]. A late-fusion step joins the two layers so that raw code churn can be discounted by verification "
  "effort and defect risk can be forecast.")
P("We address three research questions:")
BUL(["<b>RQ1</b>: Which observable prompt, conversation, and PR characteristics predict the outcomes of AI-assisted development in public data?",
     "<b>RQ2</b>: Does the visible quality gate of open-source development (PR merging) screen out AI-generated code volume, as the information-asymmetry view would require if volume were a reliable quality signal?",
     "<b>RQ3</b>: Do motivation and leadership constructs add explanatory and predictive power beyond technical telemetry?"])
P("The contributions are as follows. First, we formalize the productivity placebo as a principal–agent problem with hidden action and map each "
  "management theory to a measurable model feature. Second, we build and evaluate a fully reproducible technical layer on 11,634 real "
  "conversations, using repository-grouped validation to avoid leakage across projects, and a graph neural network whose developer nodes "
  "connect each conversation and PR to the person who wrote it. Third, we report empirical evidence for RQ1 and RQ2, including the finding "
  "that merged PRs contain substantially more ChatGPT-generated code than rejected ones. Fourth, we deliver the complete human calibration "
  "layer as working software: a 29-item instrument that generates the Google Form, a psychometric pipeline, mining of the respondents’ own "
  "team repositories, calibrated managerial indices (PVI and CDRS), and a benchmark that answers RQ3 as soon as responses are collected. "
  "Section II reviews related work, Section III develops the framework and hypotheses, Section IV describes the methodology and design "
  "decisions, Section V reports results, and Sections VI–VIII discuss implications, limitations, and future work.")

H1("RELATED WORK AND THEORETICAL BACKGROUND")
H2("MEASURING DEVELOPER PRODUCTIVITY")
P("Brooks warned half a century ago that effort and output in software do not scale linearly [14]. DORA operationalized delivery "
  "performance through deployment frequency, lead time, change failure rate, and time to restore [8]. SPACE argued that productivity "
  "cannot be reduced to a single metric and proposed five dimensions: satisfaction, performance, activity, communication, and efficiency [9]. "
  "Both frameworks are descriptive scorecards. Neither provides a mechanism that conditions the interpretation of activity on how that "
  "activity was produced, which becomes critical once a machine can generate thousands of lines in seconds.")
H2("GENERATIVE AI IN SOFTWARE ENGINEERING")
P("Field and laboratory studies document speed gains from AI pair programmers [1], [2], while security and correctness studies document "
  "their hidden costs [3]–[5]. An analysis of ChatGPT answers to Stack Overflow questions found that a large share contained incorrect "
  "information yet were often preferred by users for their fluency [15]. The DevGPT dataset [16] made it possible to study how developers "
  "actually converse with ChatGPT and where they share those conversations (commits, PRs, issues, and code files). Most prior work evaluates "
  "the model output; little work links developer prompting behavior to downstream project outcomes or to the organizational conditions "
  "under which developers inspect what they receive.")
H2("INFORMATION ASYMMETRY, MORAL HAZARD, AND METRIC DISTORTION")
P("Akerlof showed that when quality is unobservable to the buyer, low-quality goods can drive out high-quality ones [17]. Agency theory "
  "formalizes the related problem of hidden action: when a principal cannot observe an agent’s effort, contracts based on observable output "
  "induce moral hazard [6], [18]. Kerr’s classic “folly of rewarding A while hoping for B” [7] describes the managerial version of the "
  "same failure. In AI-assisted development the observable output is code volume and PR throughput, and the hidden action is verification. "
  "A developer who pastes unverified code gains visible productivity at private cost close to zero, while the expected defect cost is shared by "
  "the team.")
H2("EXPECTANCY THEORY OF MOTIVATION")
P("Vroom’s expectancy theory states that motivational force is the product of expectancy (effort leads to performance), instrumentality "
  "(performance leads to outcomes), and valence (the value of those outcomes) [10]. A meta-analysis confirmed its predictive validity for "
  "effort and performance criteria [19]. The multiplicative form is especially relevant for verification: if a developer doubts that "
  "inspection will catch the bug (low expectancy), believes nobody will notice the extra care (low instrumentality), or does not value code "
  "quality (low valence), verification effort collapses. We prefer expectancy theory to need-based theories or self-determination theory [20] "
  "because it is a cognitive decision model of a single effortful choice, and because its instrumentality component is directly shaped by "
  "management through evaluation and reward design.")
H2("LEADERSHIP AND SPAN OF CONTROL")
P("Bass distinguished transformational leadership, which raises standards through intellectual stimulation and inspiration, from passive "
  "management-by-exception, in which leaders intervene only after failure [11], [21]. Span of control describes how many subordinates a single "
  "manager can supervise effectively; Graicunas showed that the number of relationships grows combinatorially with team size [12], and later "
  "work linked span to organizational performance [13]. In software teams the reviewer is the relevant supervisor. Modern code review studies "
  "show that reviewers mainly find understandability problems and that review quality depends on reviewer load and context [22].")
H2("MACHINE LEARNING FOUNDATIONS")
P("We use gradient-boosted decision trees (XGBoost) [23] for tabular prediction, Tree SHAP for exact feature attributions [24], [25], latent "
  "semantic analysis [26] for prompt topics, and GraphSAGE [27] for inductive representation learning on graphs. Combining heterogeneous "
  "modalities through separately engineered feature blocks that are concatenated before prediction is known as late fusion [28]. "
  "Socio-technical systems theory [29] provides the overarching rationale: technical and social subsystems must be optimized jointly.")

H1("CONCEPTUAL FRAMEWORK AND HYPOTHESES")
H2("THE PRODUCTIVITY PLACEBO AS A HIDDEN-ACTION PROBLEM")
P("Let a developer produce code churn <i>C</i> (observable) with verification effort <i>v</i> ∈ [0, 1] (unobservable). The delivered value is "
  "proportional to verified churn, while the expected defect cost rises with the share of AI-generated code <i>r</i> that was not verified. A "
  "manager who rewards <i>C</i> alone pays for the placebo. MMSTV estimates <i>v</i> from survey constructs and uses it to discount <i>C</i>, "
  "so that the evaluation metric becomes incentive-compatible with verification. Fig. 1 summarizes the architecture.")
FIG("fig1_architecture.png", "MMSTV architecture. Both layers are implemented. Layer 1 is trained on public data; Layer 2 enters the same "
                             "models through hum_* feature columns and developer nodes once survey responses are collected.")
H2("THEORY-TO-FEATURE MAPPING")
P("Each management or economic construct is mapped to a measurable variable (Table II in Section IV). Vroom’s constructs become "
  "hum_vroom_E, hum_vroom_I, hum_vroom_V, and their product hum_vroom_M. Bass’s leadership styles become hum_mlq_transformational and "
  "hum_mlq_passive. Span of control is measured twice: subjectively (hum_span_of_control, from review overload and bottlenecks) and "
  "objectively from the team repository (PRs per active reviewer and the share of all reviews done by the busiest reviewer). On the technical "
  "side, the AI-code ratio (ChatGPT-generated lines divided by lines added in the PR) is the observable proxy for AI reliance.")
H2("HYPOTHESES")
P("Hypothesis H1 is tested in this paper with public data; H2–H6 are tested with the survey cohort.")
BUL(["<b>H1</b> (screening failure): The PR merge decision does not penalize a higher AI-code ratio; AI-generated volume is not screened at the visible quality gate.",
     "<b>H2</b> (motivation): Expectancy motivation <i>M</i> = <i>E</i> × <i>I</i> × <i>V</i> is positively associated with self-reported verification effort and negatively associated with rework.",
     "<b>H3</b> (instrumentality): Among the three components, instrumentality, the one most directly under managerial control, is negatively associated with post-merge defects.",
     "<b>H4</b> (leadership): Transformational leadership is negatively, and passive management-by-exception positively, associated with defects.",
     "<b>H5</b> (span of control): Higher reviewer load and review bottlenecks are associated with more defects and greater schedule delay.",
     "<b>H6</b> (incremental validity): Adding hum_* features to technical features improves out-of-sample prediction of defect and velocity outcomes."])

H1("RESEARCH DESIGN AND METHODOLOGY")
H2("DATA SOURCES")
P("<b>DevGPT</b> [16] contains ChatGPT conversations that developers shared through links in GitHub commits, PRs, issues, discussions, code "
  "files, and Hacker News posts. Each conversation includes every prompt, every answer, and the code blocks within answers, together with the "
  "hosting GitHub artifact and its author. We parse all snapshot files, let later snapshots supersede earlier ones, and keep only conversations "
  "dated on or after 30 November 2022. <b>GH Archive</b> [30] records every public GitHub event hourly. We stream the hourly dumps, retain only "
  "push, PR, review, review-comment, issue, and issue-comment events of repositories that appear in DevGPT, and aggregate them per repository. "
  "Repositories without events in the downloaded window receive missing values rather than zeros. Table I summarizes the resulting corpus. "
  "<b>Survey cohort</b> data (Sections IV-E to IV-H) come from the questionnaire and from the GitHub repositories of the respondents’ teams.")
TABLE("I", "Technical Layer Corpus (Real Public Data)",
      ["Item", "Count"],
      [["Conversations (chats)", "11,634"], ["Prompt–answer turns", "90,385"], ["Hosting GitHub artifacts", "9,609"],
       ["Repositories referenced", "3,099"], ["Repositories with GH Archive telemetry", "851"],
       ["Developers (artifact authors) of the chats", "3,149"],
       ["PRs linking ChatGPT (merged / closed / open)", "764 (607 / 86 / 71)"], ["Distinct PR authors", "538"],
       ["Conversation dates", "May 2023 – May 2024"]],
      [2.4, 1.0])
H2("FEATURE ENGINEERING")
P("All prompt features are computed with transparent, deterministic rules so that every model input can be explained to a non-technical "
  "manager. They comprise (i) <i>shape</i>: characters, words, lines, question marks, non-ASCII share, and average word length; (ii) <i>code "
  "and errors</i>: fenced code blocks, code-like line ratio, stack-trace and URL detection; (iii) ten non-exclusive <i>intent</i> flags (debug, "
  "generate code, refactor, explain, write tests, documentation, configuration/DevOps, review, convert language, data/SQL); and (iv) <i>style "
  "markers</i> (role prompt, explicit constraints, step-by-step request, polite wording, output-format request, imperative opening).")
P("For topic information, code blocks are removed and the remaining natural language is vectorized with TF-IDF (up to 6,000 uni- and "
  "bi-grams, sublinear term frequency), projected to 20 dimensions with truncated SVD [26], and clustered into eight prompt archetypes with "
  "k-means. Context features encode repository language, the artifact type in which the chat was shared, and days since ChatGPT’s release. "
  "For PRs we add additions, deletions, changed files, commit count, description length, per-PR aggregates of the linked chats, and the AI-code "
  "ratio")
EQ("<i>r</i><sub>AI</sub> = Σ <i>L</i><sub>GPT</sub> / max(<i>A</i><sub>PR</sub>, 1)", 1)
P("where <i>L</i><sub>GPT</sub> is the number of code lines in ChatGPT answers of the linked conversations and <i>A</i><sub>PR</sub> the "
  "number of lines added by the PR. Repository activity from GH Archive contributes 16 features, including pushes, PRs opened and merged, "
  "reviews per PR, active contributors, and merge rate.")
H2("PREDICTION TASKS")
P("All targets are observed in the data; none are simulated. On the public data, <i>chat_followup</i> predicts whether a conversation continues "
  "past the first prompt, a proxy for an insufficient first answer, using only first-prompt, context, and repository features (answer features "
  "are excluded to prevent leakage); <i>chat_code_yield</i> predicts ln(1 + code lines in the first answer); <i>pr_merged</i> classifies closed PRs "
  "as merged or closed without merging; and <i>pr_churn</i> predicts ln(1 + additions + deletions) from prompt behavior and repository context. "
  "A time-to-close task is defined but cannot be trained, because the DevGPT snapshot contains no PR creation times. On the survey cohort, "
  "<i>proj_velocity</i> predicts the reported milestone pace (OUTCOME_VELOCITY, 0 = significantly delayed to 3 = ahead of schedule) and "
  "<i>code_defect_risk</i> predicts whether the project had three or more post-merge or build-breaking defects (OUTCOME_BUGS); its predicted "
  "probability is the Code Defect Risk Score.")
H2("MODELS AND EVALUATION PROTOCOL")
P("XGBoost [23] uses 300 trees of maximum depth 4, learning rate 0.05, row and column subsampling of 0.8, L2 regularization 2.0, and "
  "class-imbalance weighting. Because conversations and PRs from the same repository share style and context, random splits would leak "
  "information. We therefore use five-fold <i>GroupKFold</i> cross-validation grouped by repository; a repository never appears in both the "
  "training and the test fold. Units without a repository form their own singleton groups, giving 3,798 groups for chat tasks. Each model is "
  "compared with a naive baseline (majority class or training mean). Tree SHAP [24], [25] provides global and local attributions.")
P("The graph neural network is a two-layer GraphSAGE [27] implemented in plain PyTorch with hidden size 64, ReLU activations, 30% dropout, "
  "Adam (learning rate 0.003, weight decay 0.001), and early stopping. The graph connects every unit (chat or PR) to its repository, language, "
  "and intent nodes, to its five nearest neighbors in the prompt-embedding space, and to a <i>developer node</i> for its GitHub author "
  "(3,146 developer nodes for the chat tasks and 477–538 for the PR tasks). In the survey cohort, PRs are additionally linked to "
  "<i>reviewer nodes</i>, and each developer node receives the developer’s standardized hum_* vector through a learned projection, so that "
  "motivation and leadership information propagates to the units by message passing. To isolate the contribution of developer nodes we "
  "also train the network without them. Using a single repository-grouped 70/15/15 train/validation/test split, XGBoost is retrained on the "
  "same training rows and scored on exactly the same held-out repositories for a fair comparison.")
H2("SURVEY INSTRUMENT (HUMAN CALIBRATION LAYER)")
P("The questionnaire targets student developers working in software project teams of two to six members and is defined once in the project "
  "code; a generator turns that definition into a Google Apps Script that creates the complete Google Form (consent question, five sections, "
  "required flags) and into the printable questionnaire in Appendix A, so the deployed form, the processing code, and this paper cannot "
  "drift apart. The 29 items cover (1) identity and project linkage, (2) generative AI reliance and verification behavior, (3) the Vroom "
  "battery, (4) leadership and span of control, and (5) ground-truth project outcomes. Attitudinal items use a five-point Likert scale "
  "(1 = strongly disagree, 5 = strongly agree). The item set merges a short form with additional blueprint items so that each multi-item "
  "scale has at least three items, the practical minimum for a stable reliability estimate. Table II maps constructs to items and features.")
TABLE("II", "Survey Constructs, Theory, and Model Features",
      ["Construct (theory)", "Items", "Feature"],
      [["AI reliance (effort allocation)", "GENAI_FREQ", "hum_genai_freq"],
       ["Prompt elaboration", "GENAI_PROMPT_DETAIL", "hum_prompt_detail"],
       ["Verification effort (moral hazard)", "GENAI_VERIFY_TIME, GENAI_PASTE_RAW (R)", "hum_verify_effort"],
       ["Expectancy E (Vroom)", "VROOM_E1–E4", "hum_vroom_E"],
       ["Instrumentality I (Vroom)", "VROOM_I1–I4", "hum_vroom_I"],
       ["Valence V (Vroom)", "VROOM_V1–V3", "hum_vroom_V"],
       ["Motivational force M", "E × I × V", "hum_vroom_M"],
       ["Transformational leadership (MLQ)", "MLQ_TRANS_1–3", "hum_mlq_transformational"],
       ["Passive management-by-exception (MLQ)", "MLQ_PASSIVE_1", "hum_mlq_passive"],
       ["Span of control / review load", "SPAN_REVIEW_LOAD, SPAN_BOTTLENECK", "hum_span_of_control"],
       ["Reviewer ratio", "SPAN_LEAD_RATIO (yes/no)", "hum_span_lead_ratio"],
       ["Outcomes (labels)", "OUTCOME_REWORK, OUTCOME_BUGS, OUTCOME_VELOCITY", "y_rework, y_defect, y_velocity"]],
      [1.0, 1.25, 1.1], notes=["(R) = reverse-scored item."], size=7)
P("<b>Sampling and power.</b> The target sample is <i>N</i> = 100–200 respondents from 20–50 teams. An a priori power analysis for multiple "
  "regression with six predictors, a medium effect (<i>f</i><sup>2</sup> = 0.15), α = 0.05, and power 0.80 requires about 98 respondents [31], [32], "
  "so the lower bound of the target is sufficient for H2–H5.")
H2("PSYCHOMETRIC PROCESSING")
P("Responses without explicit consent, without a GitHub handle or repository, duplicate submissions (the latest is kept), responses with "
  "more than 20% of Likert items missing, and straight-lined responses with zero variance across all Likert items are removed [37]. "
  "Reverse-scored items are rescored as <i>x</i>′ = 6 − <i>x</i>. Internal consistency of each multi-item scale is assessed with "
  "Cronbach’s alpha [33]")
EQ("α = [<i>K</i>/(<i>K</i> − 1)] (1 − Σσ<sub>i</sub><sup>2</sup>/σ<sub>X</sub><sup>2</sup>)", 2)
P("with α ≥ 0.70 as the acceptance threshold [34], together with alpha-if-item-deleted diagnostics. Construct validity is checked with "
  "exploratory factor analysis (maximum-likelihood extraction, varimax rotation) [35]; items with a primary loading below 0.40 or a "
  "secondary loading of at least 0.32 are flagged [38]. Composite indices are item means scaled to (0, 1]:")
EQ("<i>c</i><sub>k</sub> = mean(items of <i>k</i>)/5,  <i>k</i> ∈ {<i>E</i>, <i>I</i>, <i>V</i>}", 3)
EQ("<i>M</i> = <i>E</i> × <i>I</i> × <i>V</i>", 4)
P("Leadership and span-of-control scores are computed analogously, and their team means (hum_team_*) are added because leadership is a "
  "shared perception of the team. Verification effort is the rescaled mean of GENAI_VERIFY_TIME and the reverse-scored GENAI_PASTE_RAW:")
EQ("<i>v</i> = [<i>x</i><sub>VT</sub> + (6 − <i>x</i><sub>PR</sub>) − 2]/8 ∈ [0, 1]", 5)
P("where <i>x</i><sub>VT</sub> and <i>x</i><sub>PR</sub> are the two responses. Because all items come from one questionnaire, Harman’s "
  "single-factor test is computed and procedural remedies (anonymity, separated sections, mixed item polarity) are used to limit "
  "common-method bias [36].")
H2("COHORT REPOSITORY TELEMETRY")
P("Survey respondents do not appear in DevGPT, so their technical telemetry is mined directly from their team repositories through the GitHub "
  "REST API: commits with line counts, PRs with size, reviews, and time to first review, continuous-integration (CI) runs, and bug-labelled "
  "issues. Automation accounts such as dependency bots are excluded. The result is one row per developer and repository with "
  "developer-level features (commits, commit churn, share of bug-fix commits, PRs opened and merged, typical PR size, waiting time for review, "
  "reviews given) and team-level features (review latency, PRs per active reviewer, share of reviews done by the busiest reviewer, CI failure "
  "rate, bug issues, and bug-fix commits after the first merge). The reviewer measures are objective counterparts of the span-of-control "
  "items, and post-merge bug-fix commits provide an alternative, behavioral defect label that can replace the self-reported one.")
H2("LATE FUSION AND CALIBRATED MANAGERIAL INDICES")
P("Fusion proceeds at two levels. The cohort table joins each respondent’s survey constructs with the developer- and team-level telemetry "
  "on GitHub handle and repository; respondents without commits of their own still receive their team’s repository features. Handles are "
  "then replaced by salted hashes. Survey features are also attached to the public DevGPT tables, on author for conversations and on repository "
  "for PRs, wherever respondents overlap with DevGPT; several respondents per key are averaged first so that no technical row is duplicated. "
  "No model code changes: every column prefixed hum_ is selected automatically by the XGBoost and GNN feature selectors, and trees handle the "
  "missing hum_* values of non-respondents natively.")
P("The Calibrated Project Velocity Index discounts raw churn <i>C</i> by verification effort, retaining a floor of 15% for unverified work:")
EQ("PVI = ln[1 + <i>C</i> · (0.15 + 0.85 <i>v</i>)]", 6)
P("The interpretable Code Defect Risk Score is a logistic model of post-merge defects (OUTCOME_BUGS ≥ 3 coded as high risk):")
EQ("<i>z</i> = λ<sub>0</sub> + λ<sub>1</sub><i>r</i><sub>AI</sub> + λ<sub>2</sub>(1 − <i>v</i>) + λ<sub>3</sub><i>S</i> − λ<sub>4</sub><i>L</i><sub>T</sub> + λ<sub>5</sub><i>L</i><sub>P</sub>", 7)
EQ("CDRS = σ(<i>z</i>) = 1/(1 + e<sup>−z</sup>)", 8)
P("where <i>r</i><sub>AI</sub> is AI reliance (GENAI_FREQ in the cohort), <i>S</i> is span-of-control load, and <i>L</i><sub>T</sub> and "
  "<i>L</i><sub>P</sub> are the team’s transformational and passive leadership scores. The coefficients λ are estimated by L2-regularized "
  "logistic regression on standardized predictors rather than fixed by hand; the signs in (7) state the hypothesized directions of H3–H5. "
  "The XGBoost <i>code_defect_risk</i> model provides the predictive, non-linear counterpart.")
H2("EVALUATION OF THE HUMAN LAYER")
P("H6 is tested by training the same XGBoost configuration on three feature sets, technical-only (coh_*), human-only (hum_*), and fused, "
  "under 20 repetitions of five-fold cross-validation grouped by team, so that no team appears in both training and test data; we report the "
  "mean and standard deviation of ROC-AUC (defect risk) and R<sup>2</sup> (velocity), and the share of repetitions in which the fused model wins. "
  "H2–H5 are tested with Spearman correlations and with ordinary least squares on standardized predictors using team-clustered (CR1) "
  "standard errors [39]. The PVI is validated by asking whether it tracks reported velocity more closely than raw churn does, comparing the "
  "two Spearman correlations with a 95% confidence interval from a team-level cluster bootstrap.")
H2("DESIGN DECISIONS")
P("Table III summarizes the main design choices and the alternatives that were rejected.")
TABLE("III", "Design Decisions and Rationale",
      ["Decision", "Rejected alternative", "Reason"],
      [["Real data (DevGPT, GH Archive)", "LLM-simulated chats or repositories", "Synthetic prompts lack real deadline pressure, vagueness and errors"],
       ["Rule-based prompt features", "LLM zero-shot labelling", "Deterministic, free, millisecond latency, directly explainable with SHAP"],
       ["20 SVD dimensions, 8 archetypes", "High-dimensional sentence embeddings", "Low dimension avoids diluting tree splits; archetypes stay interpretable"],
       ["CV grouped by repository / team", "Random k-fold", "Prevents memorizing project idiosyncrasies; scores reflect unseen projects"],
       ["GraphSAGE in plain PyTorch", "Graph libraries with compiled extensions", "Installs on any platform without native build dependencies"],
       ["Late fusion", "End-to-end multimodal network", "Small survey (N ≈ 100–200) would overfit a joint deep model"],
       ["Vroom’s expectancy theory", "Maslow, Herzberg, self-determination theory", "Models one effortful choice; instrumentality is a management lever"]],
      [1.0, 1.1, 1.3], size=7)
H2("SOFTWARE IMPLEMENTATION AND REPRODUCIBILITY")
P("One command line runs every stage: building the public tables, processing the survey, mining the team repositories, building the cohort "
  "and fusing, training XGBoost and the GNN, and the human-layer benchmark. A Streamlit dashboard presents all results with plain-English "
  "explanations generated from the computed numbers; its <i>Team socio-technical health</i> view lets a manager set a team’s expectancy, "
  "instrumentality, valence, verification, leadership, and review-load profile and immediately see motivation <i>M</i>, verification effort "
  "<i>v</i>, the PVI, and, once calibrated on the cohort, the CDRS, together with rule-based prescriptions that name the weakest motivational "
  "factor. No risk percentage is displayed before the coefficients have been estimated from real responses. An automated end-to-end test runs "
  "the human-layer pipeline on clearly labelled synthetic responses in a temporary directory and checks that a planted effect is recovered with "
  "the correct signs; these synthetic data verify the software only and are not used for any result in this paper.")
P("All public-data models were retrained for this paper in a single environment (XGBoost 3.4.1, PyTorch 2.15). Cross-validated scores were "
  "within 0.02 of an earlier run with an older XGBoost release, whereas single hold-out scores moved by up to 0.11, which is why grouped "
  "cross-validation is our primary evidence.")
H2("RESEARCH ETHICS")
P("Participation is voluntary and preceded by an explicit consent question; respondents who decline are excluded automatically. GitHub handles "
  "are used only to join records and are replaced by salted hashes immediately after the join; survey-derived tables are excluded from version "
  "control, and results are reported only in aggregate. DevGPT is released under CC BY 4.0, and GH Archive and the GitHub API provide only "
  "public events unless a team grants access to a private repository. <hl>[Insert institutional ethics approval reference, if applicable.]</hl>")

H1("RESULTS")
H2("DESCRIPTIVE PATTERNS IN DEVELOPER PROMPTING")
P("The median first prompt has 25 words, and the median conversation has two prompts (mean 7.8, indicating a long tail of extended sessions). "
  "Overall, 57.7% of conversations continue past the first prompt, and 41.1% of first answers contain code. Code generation is the dominant "
  "intent (43.9% of chats), followed by explanation (21.9%), configuration and DevOps (12.2%), and debugging (10.2%). Prompt-engineering "
  "techniques are rare: explicit constraints appear in 20.2% of prompts, output-format requests in 19.2%, role prompts in 4.6%, and "
  "step-by-step requests in 2.3%. Most chats were shared in code files (64.6%), followed by issues, commits, Hacker News posts, and PRs.")
P("Follow-up rates differ markedly by intent (Fig. 5 in Appendix B). Requests to write tests (72.4%), convert between languages (65.9%), "
  "handle data or SQL (65.0%), and generate code (63.0%) are most often followed up, whereas explanation requests (42.9%) and configuration "
  "requests (47.9%) are most often resolved in one turn. Polite prompts were followed up less often (52.2% versus 58.3%). The eight prompt archetypes "
  "range from general help requests (3,141 chats) and code-level questions (2,356) to Python scripting (1,128) and agent-style working-set "
  "prompts (833); two small clusters capture off-topic or Hacker News content, a reminder that shared chats are not a curated benchmark.")
H2("PREDICTIVE PERFORMANCE (RQ1)")
P("Table IV and Fig. 2 report repository-grouped cross-validation results. Prompt characteristics carry real predictive signal for "
  "conversation outcomes: the follow-up model reaches a ROC-AUC of 0.680 and raises accuracy from 57.7% to 64.4%, and the code-yield model "
  "reduces RMSE by 25% relative to the mean baseline (R<sup>2</sup> = 0.415). For PRs, the merge classifier achieves a ROC-AUC of 0.674 and an average "
  "precision of 0.926 against a prevalence of 0.876. Its accuracy (82.8%) is below the majority rate because class weighting trades accuracy for "
  "sensitivity to rejections; the ranking metrics are the relevant ones for an early-warning use. PR churn is only weakly predictable from "
  "prompt behavior (R<sup>2</sup> = 0.047) and is treated as exploratory.")
TABLE("IV", "XGBoost Results, Five-Fold Cross-Validation Grouped by Repository",
      ["Task (n, groups)", "Metric", "XGBoost", "Baseline"],
      [["Follow-up (11,634; 3,798)", "ROC-AUC / Acc.", "0.680 / 64.4%", "0.500 / 57.7%"],
       ["Code yield (11,634; 3,798)", "RMSE / R²", "1.290 / 0.415", "1.712 / 0"],
       ["PR merged (693; 433)", "ROC-AUC / AP", "0.674 / 0.926", "0.500 / 0.876"],
       ["PR churn (764; 493)", "RMSE / R²", "1.947 / 0.047", "2.007 / 0"]],
      [1.3, 0.75, 0.75, 0.75], notes=["AP = average precision; its chance level equals the positive rate."])
FIG("fig2_performance.png", "Repository-grouped cross-validation performance of XGBoost against naive baselines: (a) ROC-AUC for the "
                            "classification tasks; (b) RMSE for the regression tasks.")
H2("WHAT DRIVES THE PREDICTIONS")
P("For conversation follow-up, the most influential features by mean absolute SHAP value are the date (days since ChatGPT’s release) and "
  "several prompt-topic dimensions, with the number of questions in the prompt ranking fifth, showing that both what is asked and how many "
  "things are asked at once matter. For code yield, two topic dimensions, the code-generation intent, and the share of pasted code dominate. "
  "For PR merging (Fig. 3), the two strongest features out of 92 are the PR’s commit count and the AI-code ratio, followed by prompt-topic "
  "dimensions and the total length of the prompts behind the PR.")
FIG("fig3_shap_pr_merged.png", "Top ten features of the PR merge model by mean absolute SHAP value. The AI-code ratio (dark bar) ranks second of 92 features.")
H2("THE MERGE GATE DOES NOT SCREEN AI VOLUME (RQ2, H1)")
P("If the merge decision acted as an effective quality screen against unverified AI code, PRs with a higher AI-code ratio would be rejected more "
  "often. The data show the opposite (Fig. 4). The median AI-code ratio is 0.239 among merged PRs and 0.018 among PRs closed without merging "
  "(Mann–Whitney <i>U</i> = 32,768.5, <i>p</i> = 1.1 × 10<sup>−4</sup>). H1 is therefore supported: higher AI-generated density is, if anything, "
  "associated with acceptance. This is consistent with two readings that both matter to managers: AI-assisted contributions may genuinely be "
  "more complete, or reviewers may accept fluent, voluminous code without proportionate scrutiny. Public telemetry alone cannot separate the "
  "two, because DevGPT contains no post-merge defect labels. This is precisely the information asymmetry that the human calibration layer "
  "is designed to reduce.")
FIG("fig4_ai_ratio_merge.png", "Distribution of ln(1 + AI-code ratio) for merged and closed-unmerged PRs that link ChatGPT conversations (outliers hidden).")
H2("GRAPH NEURAL NETWORK AND DEVELOPER NODES")
P("Table V compares the models on identical held-out repositories. Without developer nodes the GNN clearly outperforms XGBoost on code yield "
  "(R<sup>2</sup> 0.539 versus 0.241), where semantic neighbors, that is, developers asking similar questions elsewhere, are informative, whereas "
  "XGBoost is better on the other three tasks, particularly on the small PR tables. Adding developer nodes, which link each unit to the person "
  "who produced it, improves the GNN where individual habits plausibly matter: follow-up ROC-AUC rises from 0.599 to 0.625 and PR-churn R<sup>2</sup> "
  "from −0.030 to 0.080. It lowers code-yield R<sup>2</sup> to 0.441 and leaves PR merging unchanged. Who the developer is therefore carries signal "
  "beyond the prompt, which motivates describing developers explicitly, as the survey layer does. XGBoost remains the primary, explainable model.")
TABLE("V", "Held-Out Comparison on the Same Unseen Repositories",
      ["Task (test n)", "Metric", "XGBoost", "GNN", "GNN + dev."],
      [["Follow-up (2,309)", "ROC-AUC", "0.674", "0.599", "0.625"],
       ["Code yield (2,309)", "R²", "0.241", "0.539", "0.441"],
       ["PR merged (81)", "ROC-AUC", "0.739", "0.602", "0.601"],
       ["PR churn (143)", "R²", "0.220", "−0.030", "0.080"]],
      [0.95, 0.72, 0.55, 0.53, 0.65], notes=["GNN + dev. = with developer nodes (3,146 for chats, 477 / 538 for the PR tasks)."])
H2("HUMAN CALIBRATION LAYER (RQ3, H2–H6)")
P("<hl>[To be completed after survey data collection. Do not report values until real Google Form responses have been processed.]</hl> "
  "All analyses are implemented and produce their outputs with one command. This subsection reports (i) the response count, exclusions, and "
  "team composition; (ii) reliability, factor structure, and descriptive statistics of each construct (Table VI) and Harman’s test; (iii) the "
  "Spearman and team-clustered regression tests of H2–H5, including the objective span-of-control measures; (iv) the H6 comparison of "
  "technical-only, human-only, and fused models (Table VII) together with SHAP rankings of the hum_* features; (v) whether the PVI tracks "
  "reported velocity better than raw churn; and (vi) the estimated CDRS coefficients of (7).")
TABLE("VI", "Reliability and Descriptive Statistics of Survey Constructs",
      ["Construct", "Items", "Cronbach α", "Mean (SD)"],
      [["Expectancy E", "4", "<hl>[ ]</hl>", "<hl>[ ]</hl>"], ["Instrumentality I", "4", "<hl>[ ]</hl>", "<hl>[ ]</hl>"],
       ["Valence V", "3", "<hl>[ ]</hl>", "<hl>[ ]</hl>"], ["Transformational leadership", "3", "<hl>[ ]</hl>", "<hl>[ ]</hl>"],
       ["Span of control", "2", "<hl>[ ]</hl>", "<hl>[ ]</hl>"], ["Verification effort v", "2", "<hl>[ ]</hl>", "<hl>[ ]</hl>"]],
      [1.4, 0.45, 0.75, 0.8], notes=["To be filled from survey_report.json (N = [ ], teams = [ ])."])
TABLE("VII", "Incremental Validity of the Human Layer (H6)",
      ["Task (metric)", "Technical", "Human", "Fused"],
      [["Velocity (R²)", "<hl>[ ]</hl>", "<hl>[ ]</hl>", "<hl>[ ]</hl>"],
       ["Defect risk (ROC-AUC)", "<hl>[ ]</hl>", "<hl>[ ]</hl>", "<hl>[ ]</hl>"]],
      [1.3, 0.7, 0.7, 0.7], notes=["Mean (SD) over 20 repetitions of team-grouped five-fold CV; from benchmark.json."])

H1("DISCUSSION")
H2("MANAGERIAL IMPLICATIONS")
P("<b>Stop paying for the placebo.</b> When PR volume and LOC enter performance evaluation, the organization rewards A while hoping for B [7]. "
  "Our evidence that AI-dense PRs pass the merge gate more often shows that the existing gate cannot be relied upon to correct this. Managers "
  "should evaluate verified output, for example through PVI-style discounting, test coverage of changed lines, and review depth, rather than "
  "raw throughput.")
P("<b>Design instrumentality deliberately.</b> Of the three expectancy components, instrumentality is the one management sets directly through "
  "grading rubrics, promotion criteria, and recognition. Making verification visible (review checklists, required tests for AI-generated "
  "functions, attribution of AI-generated code in PR descriptions) converts hidden effort into an observable signal and reduces the information "
  "asymmetry at its source.")
P("<b>Build expectancy through capability.</b> Verification only happens if developers believe they can catch the errors. Training in "
  "test design and code reading, and prompting practices that request tests and edge cases, raise expectancy. Our descriptive results show that "
  "test-writing and conversion requests are the most often followed up, which identifies where developers struggle to obtain usable answers.")
P("<b>Respect the span of control.</b> AI raises the volume each developer can submit, so a reviewer who supervised three developers "
  "effectively may now face the review load of ten. Limiting PR size, distributing review duties, and monitoring review queue time are "
  "structural remedies that complement transformational leadership. The objective reviewer-concentration measures mined from the repositories "
  "let managers monitor this continuously rather than only through surveys.")
H2("ECONOMIC INTERPRETATION")
P("In agency terms, MMSTV acts as a monitoring technology: it lowers the principal’s cost of observing a noisy proxy of hidden effort, "
  "which allows contracts to put weight on verified output rather than raw volume [6], [18]. Because the proxy is model-based and explainable "
  "through SHAP, it can be audited by both parties, reducing the risk that the new metric itself becomes a target that is gamed. The developer-node "
  "result adds a further point: outcomes depend on who produces the code, not only on what was asked, so a monitoring system that ignores the "
  "human side leaves predictable variation unexplained.")

H1("LIMITATIONS AND THREATS TO VALIDITY")
BUL(["<b>Self-selection.</b> DevGPT contains only conversations that developers chose to share publicly, and it ends in 2024; habits with newer agentic tools may differ.",
     "<b>Association, not causation.</b> The technical results, including the AI-code ratio finding, are observational. The ratio can exceed one when generated code is rewritten or reused across PRs.",
     "<b>Proxy outcomes.</b> Follow-up is an imperfect signal of answer quality, and no public defect labels exist; CDRS therefore relies on the survey outcome items or on mined bug-fix commits.",
     "<b>Small PR tables and noisy hold-outs.</b> Only 764 PRs link ChatGPT conversations, so PR-level models are exploratory, and single hold-out comparisons (Table V) vary more across software versions than grouped cross-validation.",
     "<b>Rule-based features.</b> Regular-expression intent and bug-fix detection are transparent but coarse.",
     "<b>Survey validity.</b> Self-reports are vulnerable to social desirability and common-method bias; student teams may not generalize to industry, although they mirror the management structures (lead, reviewers, deadlines) the theory addresses. Respondents are evaluated on their own repositories because they are not part of DevGPT."])

H1("CONCLUSION AND FUTURE WORK")
P("Generative AI has made code volume an unreliable signal of progress. We framed the resulting productivity placebo as a hidden-action "
  "problem and proposed MMSTV, which couples technical telemetry with motivation and leadership constructs from management theory. On 11,634 "
  "real developer–ChatGPT conversations, prompt characteristics predict follow-up and code yield under strict repository-grouped validation, "
  "and the AI-code ratio is the second strongest predictor of PR merging, with merged PRs containing far more AI-generated code than rejected "
  "ones. The visible quality gate therefore does not screen AI volume, which motivates measuring the hidden side directly. Linking units to their "
  "developers in a graph neural network improves two of four tasks, showing that the human side carries signal. The complete human calibration "
  "layer (instrument and form generator, psychometric validation, repository mining, late fusion, calibrated PVI and CDRS, an incremental-validity "
  "benchmark, and a management dashboard) is implemented and tested. The remaining step is empirical: collecting the survey responses, testing "
  "H2–H6, and validating the indices longitudinally across project milestones.")

H1plain("APPENDIX A")
H1plain("SURVEY QUESTIONNAIRE")
P("Title: “" + FORM_TITLE + ".” Description shown to participants: " + FORM_DESCRIPTION + " A consent question precedes the items; "
  "(R) marks reverse-scored items. Each question title in the form starts with its item code, which the processing pipeline uses to read the export.")
_rows = []
_cur = None
for _it in ITEMS:
    if _it.section != _cur:
        _cur = _it.section
        _rows.append([f"<b>{_cur}</b>", f"<b>{SECTIONS[_cur]}</b>"])
    _fmt = "" if _it.kind == "likert" else (" (short answer)" if _it.kind == "text" else " (" + "; ".join(_it.choices) + ")")
    _rows.append([_it.code + (" (R)" if _it.reverse else ""), _it.text + _fmt])
TABLE("VIII", "Questionnaire Items", ["Code", "Item"], _rows, [1.05, 2.35],
      notes=["Likert items: 1 = strongly disagree to 5 = strongly agree. Generated from the project's instrument definition."], size=7)

H1plain("APPENDIX B")
H1plain("SUPPLEMENTARY FIGURE")
FIG("fig5_followup_intent.png", "Share of conversations that continue past the first prompt, by detected prompt intent. The dashed line is "
                                "the overall rate of 57.7%.")
P("The full source code, processed public tables, trained models, survey generator, and the interactive Streamlit dashboard are available in "
  "the project repository <hl>[insert repository URL]</hl>.")
H1plain("ACKNOWLEDGMENT")
P("The authors thank <hl>[Professor Name]</hl> for guidance in the Principles of Management and Economics course, the authors of the DevGPT "
  "dataset for releasing it under an open license, and the GH Archive project for public GitHub event data.")

H1plain("REFERENCES")
REFS = [
    "S. Peng, E. Kalliamvakou, P. Cihon, and M. Demirer, “The impact of AI on developer productivity: Evidence from GitHub Copilot,” 2023, <i>arXiv:2302.06590</i>.",
    "A. Ziegler <i>et al.</i>, “Productivity assessment of neural code completion,” in <i>Proc. 6th ACM SIGPLAN Int. Symp. Machine Programming (MAPS)</i>, San Diego, CA, USA, 2022, pp. 21–29.",
    "H. Pearce, B. Ahmad, B. Tan, B. Dolan-Gavitt, and R. Karri, “Asleep at the keyboard? Assessing the security of GitHub Copilot’s code contributions,” in <i>Proc. IEEE Symp. Security Privacy (SP)</i>, San Francisco, CA, USA, 2022, pp. 754–768.",
    "N. Perry, M. Srivastava, D. Kumar, and D. Boneh, “Do users write more insecure code with AI assistants?” in <i>Proc. ACM SIGSAC Conf. Computer and Communications Security (CCS)</i>, Copenhagen, Denmark, 2023, pp. 2785–2799.",
    "J. Liu, C. S. Xia, Y. Wang, and L. Zhang, “Is your code generated by ChatGPT really correct? Rigorous evaluation of large language models for code generation,” in <i>Proc. Adv. Neural Inf. Process. Syst. (NeurIPS)</i>, vol. 36, 2023.",
    "B. Holmström, “Moral hazard and observability,” <i>Bell J. Econ.</i>, vol. 10, no. 1, pp. 74–91, 1979.",
    "S. Kerr, “On the folly of rewarding A, while hoping for B,” <i>Acad. Manage. J.</i>, vol. 18, no. 4, pp. 769–783, 1975.",
    "N. Forsgren, J. Humble, and G. Kim, <i>Accelerate: The Science of Lean Software and DevOps</i>. Portland, OR, USA: IT Revolution Press, 2018.",
    "N. Forsgren, M.-A. Storey, C. Maddila, T. Zimmermann, B. Houck, and J. Butler, “The SPACE of developer productivity,” <i>ACM Queue</i>, vol. 19, no. 1, pp. 20–48, 2021.",
    "V. H. Vroom, <i>Work and Motivation</i>. New York, NY, USA: Wiley, 1964.",
    "B. M. Bass, <i>Leadership and Performance Beyond Expectations</i>. New York, NY, USA: Free Press, 1985.",
    "V. A. Graicunas, “Relationship in organization,” in <i>Papers on the Science of Administration</i>, L. Gulick and L. Urwick, Eds. New York, NY, USA: Inst. Public Admin., 1937, pp. 183–187.",
    "K. J. Meier and J. Bohte, “Span of control and public organizations: Implementing Luther Gulick’s research design,” <i>Public Admin. Rev.</i>, vol. 63, no. 1, pp. 61–70, 2003.",
    "F. P. Brooks, <i>The Mythical Man-Month: Essays on Software Engineering</i>. Reading, MA, USA: Addison-Wesley, 1975.",
    "S. Kabir, D. N. Udo-Imeh, B. Kou, and T. Zhang, “Is Stack Overflow obsolete? An empirical study of the characteristics of ChatGPT answers to Stack Overflow questions,” in <i>Proc. CHI Conf. Human Factors Comput. Syst.</i>, Honolulu, HI, USA, 2024.",
    "T. Xiao, C. Treude, H. Hata, and K. Matsumoto, “DevGPT: Studying developer–ChatGPT conversations,” in <i>Proc. 21st Int. Conf. Mining Softw. Repositories (MSR)</i>, Lisbon, Portugal, 2024, pp. 227–230.",
    "G. A. Akerlof, “The market for ‘lemons’: Quality uncertainty and the market mechanism,” <i>Quart. J. Econ.</i>, vol. 84, no. 3, pp. 488–500, 1970.",
    "M. C. Jensen and W. H. Meckling, “Theory of the firm: Managerial behavior, agency costs and ownership structure,” <i>J. Financial Econ.</i>, vol. 3, no. 4, pp. 305–360, 1976.",
    "W. Van Eerde and H. Thierry, “Vroom’s expectancy models and work-related criteria: A meta-analysis,” <i>J. Appl. Psychol.</i>, vol. 81, no. 5, pp. 575–586, 1996.",
    "E. L. Deci and R. M. Ryan, <i>Intrinsic Motivation and Self-Determination in Human Behavior</i>. New York, NY, USA: Plenum, 1985.",
    "B. M. Bass and B. J. Avolio, <i>Multifactor Leadership Questionnaire: Manual and Sampler Set</i>, 3rd ed. Redwood City, CA, USA: Mind Garden, 2004.",
    "A. Bacchelli and C. Bird, “Expectations, outcomes, and challenges of modern code review,” in <i>Proc. 35th Int. Conf. Softw. Eng. (ICSE)</i>, San Francisco, CA, USA, 2013, pp. 712–721.",
    "T. Chen and C. Guestrin, “XGBoost: A scalable tree boosting system,” in <i>Proc. 22nd ACM SIGKDD Int. Conf. Knowl. Discovery Data Mining</i>, San Francisco, CA, USA, 2016, pp. 785–794.",
    "S. M. Lundberg and S.-I. Lee, “A unified approach to interpreting model predictions,” in <i>Proc. Adv. Neural Inf. Process. Syst. (NeurIPS)</i>, vol. 30, 2017, pp. 4765–4774.",
    "S. M. Lundberg <i>et al.</i>, “From local explanations to global understanding with explainable AI for trees,” <i>Nature Mach. Intell.</i>, vol. 2, no. 1, pp. 56–67, 2020.",
    "S. Deerwester, S. T. Dumais, G. W. Furnas, T. K. Landauer, and R. Harshman, “Indexing by latent semantic analysis,” <i>J. Amer. Soc. Inf. Sci.</i>, vol. 41, no. 6, pp. 391–407, 1990.",
    "W. L. Hamilton, R. Ying, and J. Leskovec, “Inductive representation learning on large graphs,” in <i>Proc. Adv. Neural Inf. Process. Syst. (NeurIPS)</i>, vol. 30, 2017, pp. 1024–1034.",
    "T. Baltrušaitis, C. Ahuja, and L.-P. Morency, “Multimodal machine learning: A survey and taxonomy,” <i>IEEE Trans. Pattern Anal. Mach. Intell.</i>, vol. 41, no. 2, pp. 423–443, Feb. 2019.",
    "E. L. Trist and K. W. Bamforth, “Some social and psychological consequences of the longwall method of coal-getting,” <i>Hum. Relations</i>, vol. 4, no. 1, pp. 3–38, 1951.",
    "I. Grigorik. <i>GH Archive</i>. [Online]. Available: https://www.gharchive.org/",
    "J. Cohen, <i>Statistical Power Analysis for the Behavioral Sciences</i>, 2nd ed. Hillsdale, NJ, USA: Lawrence Erlbaum, 1988.",
    "F. Faul, E. Erdfelder, A. Buchner, and A.-G. Lang, “Statistical power analyses using G*Power 3.1: Tests for correlation and regression analyses,” <i>Behav. Res. Methods</i>, vol. 41, no. 4, pp. 1149–1160, 2009.",
    "L. J. Cronbach, “Coefficient alpha and the internal structure of tests,” <i>Psychometrika</i>, vol. 16, no. 3, pp. 297–334, 1951.",
    "J. C. Nunnally, <i>Psychometric Theory</i>, 2nd ed. New York, NY, USA: McGraw-Hill, 1978.",
    "J. F. Hair, W. C. Black, B. J. Babin, and R. E. Anderson, <i>Multivariate Data Analysis</i>, 7th ed. Upper Saddle River, NJ, USA: Pearson, 2010.",
    "P. M. Podsakoff, S. B. MacKenzie, J.-Y. Lee, and N. P. Podsakoff, “Common method biases in behavioral research: A critical review of the literature and recommended remedies,” <i>J. Appl. Psychol.</i>, vol. 88, no. 5, pp. 879–903, 2003.",
    "A. W. Meade and S. B. Craig, “Identifying careless responses in survey data,” <i>Psychol. Methods</i>, vol. 17, no. 3, pp. 437–455, 2012.",
    "B. G. Tabachnick and L. S. Fidell, <i>Using Multivariate Statistics</i>, 6th ed. Boston, MA, USA: Pearson, 2013.",
    "A. C. Cameron and D. L. Miller, “A practitioner’s guide to cluster-robust inference,” <i>J. Human Resources</i>, vol. 50, no. 2, pp. 317–372, 2015.",
]
for r in REFS:
    REF(r)

# Author biographies (placeholders, no photos)
for name in ["FIRST AUTHOR NAME", "SECOND AUTHOR NAME", "THIRD AUTHOR NAME", "FACULTY ADVISOR NAME"]:
    bp = para("AUBios")
    r = bp.add_run(name); r.bold = True; r.font.highlight_color = WD_COLOR_INDEX.YELLOW
    add_runs(bp, " <hl>is currently pursuing the [degree] in [discipline] at [Institution]. Research interests include [interests].</hl>")

# ------------------------------------------------------------------ headers / footers / section
sect = body[-1]
for ref in sect.findall(qn("w:headerReference")) + sect.findall(qn("w:footerReference")):
    sect.remove(ref)
hdr = OxmlElement("w:headerReference"); hdr.set(qn("w:type"), "default"); hdr.set(qn("r:id"), "rId12")
ftr = OxmlElement("w:footerReference"); ftr.set(qn("w:type"), "default"); ftr.set(qn("r:id"), "rId13")
sect.insert(0, ftr); sect.insert(0, hdr)
pg = sect.find(qn("w:pgNumType"))
if pg is not None: sect.remove(pg)

rels = d.part.rels
header_part = rels["rId12"].target_part
for t in header_part.element.iter(qn("w:t")):
    if t.text == "Author Name": t.text = "Author et al."
    elif "Preparation of Papers" in (t.text or ""): t.text = "Beyond the Generative AI Productivity Placebo"
footer_part = rels["rId13"].target_part
for t in footer_part.element.iter(qn("w:t")):
    if t.text == "2":                          # hard-coded page number -> PAGE field
        r = t.getparent()
        fld = OxmlElement("w:fldSimple"); fld.set(qn("w:instr"), " PAGE ")
        r.addprevious(fld); fld.append(r)
    elif "VOLUME XX" in (t.text or ""):
        t.text = "VOLUME XX, 2026"
for part in (rels["rId10"].target_part,):
    for t in part.element.iter(qn("w:t")):
        if "VOLUME XX" in (t.text or ""): t.text = "VOLUME XX, 2026"

d.core_properties.title = "Beyond the Generative AI Productivity Placebo"
d.core_properties.subject = "MMSTV socio-technical framework"
d.core_properties.author = ""
d.core_properties.comments = ""
d.save(OUT)
print("saved", OUT)
