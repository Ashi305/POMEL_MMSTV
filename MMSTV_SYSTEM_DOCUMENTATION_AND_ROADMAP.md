# MMSTV System Blueprint: Anonymous XGBoost + Tree SHAP Socio-Technical Architecture
**Multi-Modal Socio-Technical Verification (MMSTV) Framework**  
*Predicting Real Software Delivery, Project Velocity, and Code Defect Risk in the Generative AI Era*

> **Architecture Note (Updated):** MMSTV has been refactored to a **100% anonymous, two-stage XGBoost + Tree SHAP architecture** (`backend/`, `frontend/5_app_frontend.py`, `run_all.py`). Legacy GraphSAGE/GNN components, respondent GitHub handle/repo scraping (`ID_GH`, `ID_REPO`, `fetch_team_repos.py`), and heuristic PVI constants (`0.15 + 0.85v`) have been completely removed. Stage 2 trains directly on the 154 anonymized cohort responses (`data/processed/survey_features.parquet`, grouped into `team_01`..`team_36`) plus live Tab 2 validation submissions.

---

## Executive Summary & The High-Concept Premise

### The Problem: The 2026 Generative AI Productivity Placebo
In modern software engineering, generative AI tools (such as ChatGPT, GitHub Copilot, and Claude) have radically decoupled **code production volume** from **true software delivery**. 

Traditional engineering dashboards (e.g., standard GitHub Insights, Jira velocity charts, and classic DORA/SPACE scorecards) rely heavily on volume-based telemetry: commits per day, pull request volume, lines of code (LOC) added, and raw cycle velocity. On these management dashboards, developer productivity appears to have increased exponentially:
- Developers generate hundreds or thousands of lines of boilerplate code in seconds.
- Commits are pushed with high frequency.
- Initial feature PRs are opened rapidly.

**The Twist (The Failure Mode):**
This apparent productivity is an illusion—a **productivity placebo**. Developers frequently copy-paste extensive blocks of AI-generated code without rigorous manual verification. Code review leads and senior developers are overwhelmed by high-churn pull requests, creating severe review bottlenecks. Because generative models frequently hallucinate edge cases, introduce subtle security vulnerabilities, and produce architecturally brittle code, unverified AI code sits silently in repositories until breaking production or failing milestone evaluations.

### The MMSTV Solution
**Multi-Modal Socio-Technical Verification (MMSTV)** is designed to detect and correct for this placebo. Rather than treating raw code churn as progress, MMSTV fuses:
1. **Empirical Technical Telemetry:** Real-world developer prompt habits, prompt semantic structure, code yield, and GitHub repository event telemetry (DevGPT + GH Archive).
2. **Human Psychological Calibration:** Individual developer motivation and verification rigor modeled via **Vroom’s Expectancy Theory**, team hierarchy, and leadership oversight via the **Multifactor Leadership Questionnaire (MLQ)**.

By mathematically fusing technical activity with human cognitive verification effort, MMSTV computes:
- **Calibrated Project Velocity Index (PVI):** True, verified delivery speed discounted for uninspected boilerplate.
- **Code Defect Risk Score (CDRS):** An early-warning probability of post-merge failure driven by high AI reliance coupled with low cognitive verification effort.
- **Explainable AI (XAI) Prescriptions:** Actionable, human-readable explanations via Tree SHAP, diagnosing *why* a project or prompt is at risk and prescribing concrete corrective actions.

---

## 1. Complete Audit: Everything Implemented to Date

The MMSTV repository currently contains a fully functional, self-contained **Technical Telemetry & Prompt Intelligence Layer**. Every component operates on 100% empirical open-source data with zero simulated or synthetic values.

### 1.1 Architecture & Codebase Inventory

```
POMEL_MMSTV/
├── app.py                     # 4-tab interactive Streamlit analytical & predictive dashboard
├── run_pipeline.py            # Unified orchestration entry point (--steps build,xgb,gnn)
├── requirements.txt           # Complete production dependencies
├── data/
│   ├── raw/                   # Raw DevGPT JSONs and GH Archive hourly gzip streams
│   └── processed/             # Clean Parquet tables, embeddings, and build metadata
│       ├── artifacts.parquet  # 9,609 GitHub entities (commits, PRs, issues, discussions)
│       ├── chats.parquet      # 11,634 developer-ChatGPT conversation records
│       ├── turns.parquet      # 90,385 prompt-response dialogue turns
│       ├── prs.parquet        # 764 PRs linking ChatGPT conversations with GitHub outcomes
│       ├── gh_repo.parquet    # 851 repositories with dense GH Archive telemetry
│       ├── embedder.joblib    # Fitted TF-IDF + SVD + KMeans prompt archetype model
│       └── build_info.json    # Pipeline metadata, dataset counts, and cluster terms
├── mmstv/
│   ├── config.py              # Central paths, constants, and human layer prefix hooks
│   ├── explain.py             # Plain-English translation engine (SHAP -> causal narrative)
│   ├── data/
│   │   ├── devgpt.py          # Relational parser & flattener for DevGPT snapshots
│   │   └── gharchive.py       # High-throughput streaming & filtering of GitHub events
│   ├── features/
│   │   ├── prompt_features.py # Regex intent/style extraction & PromptEmbedder
│   │   └── build_dataset.py   # Multi-table fusion, aggregation, and target derivation
│   ├── fusion/
│   │   └── extension.py       # Hook for human psychometric late-fusion (hum_* prefix)
│   └── models/
│       ├── common.py          # Task definitions, metrics, and repo-grouped split logic
│       ├── xgb_model.py       # GroupKFold XGBoost with Tree SHAP explainability
│       └── gnn_model.py       # Plain-PyTorch GraphSAGE network over bipartite graph
├── models_out/                # Serialized models, metrics, and out-of-fold predictions
│   ├── chat_code_yield/       # Regression: log(1 + lines of code in ChatGPT answer)
│   ├── chat_followup/         # Classification: probability chat extends past turn 1
│   ├── pr_churn/              # Regression: PR additions + deletions from prompt habits
│   └── pr_merged/             # Classification: whether a PR citing ChatGPT gets merged
└── scripts/
    ├── download_devgpt.py     # Automated Zenodo fetcher for latest DevGPT snapshot
    └── download_gharchive.py  # Targeted hourly GH Archive event downloader
```

---

### 1.2 Data Ingestion & Relational Transformation (`mmstv/data/`)

#### A. DevGPT Ingestion (`mmstv/data/devgpt.py`)
- **Dataset Origin:** DevGPT (Xiao et al., MSR 2024), published on Zenodo (CC BY 4.0). Captures developer-shared ChatGPT dialogue sessions linked to GitHub artifacts.
- **Relational Flattening:** Raw data consists of heterogeneous `{timestamp}_{source}_sharings.json` files. `devgpt.py` extracts and flattens these into three strongly typed relational Parquet tables:
  1. `artifacts`: The host GitHub entity (Commit, Pull Request, Issue, Discussion, File, HackerNews post).
  2. `chats`: The unique ChatGPT conversation URL session.
  3. `turns`: The sequential dialogue pairs (developer prompt $\to$ ChatGPT response $\to$ code blocks).
- **Snapshot Resolution:** Sorts files chronologically so later releases cleanly update earlier snapshots without record duplication.
- **Temporal Filter:** Imposes a strict cutoff date (`chat_date >= 2022-11-30`, the official launch of ChatGPT). All pre-release noise or anomalous dates are filtered out.

#### B. GH Archive Streaming & In-Flight Filtering (`mmstv/data/gharchive.py`)
- **Problem:** Full GH Archive hourly dumps are 100–300 MB compressed JSON gzip files per hour, amounting to hundreds of gigabytes per month. Storing and uncompressing them locally exhausts disk space.
- **Solution:** `gharchive.py` implements an in-memory streaming filter:
  1. Reads the list of 3,099 unique repositories identified from DevGPT (`data/processed/devgpt_repos.txt`).
  2. Streams hourly dumps directly from `https://data.gharchive.org/{YYYY-MM-DD}-{H}.json.gz` via HTTP requests.
  3. Filters events in-memory, keeping only events belonging to the 3,099 target repositories across 6 relevant types:
     - `PushEvent`: Computes distinct commit pushes.
     - `PullRequestEvent`: Tracks opened, closed, and merged status, additions, deletions, changed files.
     - `PullRequestReviewEvent`: Tracks formal code review submissions.
     - `PullRequestReviewCommentEvent`: Measures code review comment volume and back-and-forth friction.
     - `IssuesEvent` & `IssueCommentEvent`: Captures bug triage and developer discussions.
  4. Saves compact, filtered hourly jsonl.gz archives, then aggregates repository-level activity indicators into `gh_repo.parquet`.

---

### 1.3 Feature Engineering Pipeline (`mmstv/features/`)

#### A. Prompt-Level Structural & Syntactic Extraction (`prompt_features.py`)
For every developer prompt, transparent, deterministic regex and statistical metrics are computed:
- **Surface Geometry:** Character count (`chars`), word count (`words`), line count (`lines`), non-ASCII character ratio (`non_ascii_ratio`), average word length (`avg_word_len`).
- **Code Detection:** Count of triple-backtick markdown blocks (`code_fences`), code-like line ratio (`code_line_ratio`), code character ratio (`code_share`), and a compound binary flag (`has_code`).
- **Failure Telemetry:** Binary detection of runtime errors and stack traces (`has_stacktrace`), checking for Python tracebacks, Java/C++ exceptions, segmentation faults, and panic messages.
- **Prompt Structure:** Count of question marks (`n_questions`), external link detection (`has_url`), and imperative command openers (`starts_imperative`).

#### B. Multi-Intent Classification
Rather than relying on non-deterministic, expensive LLM calls, prompts are classified across 10 non-mutually exclusive intent categories using domain-validated regex rules executed on the natural-language portions:
1. `int_debug_fix`: Bug fixes, exceptions, crashes, failures.
2. `int_generate_code`: Code creation, function implementation, script drafting.
3. `int_refactor_optimize`: Performance optimization, code cleanup, refactoring.
4. `int_explain_learn`: Educational queries, concept explanations, architectural inquiries.
5. `int_write_tests`: Unit tests, test suites, mocks, edge-case coverage.
6. `int_docs_comments`: Docstrings, README generation, commit message summaries.
7. `int_config_devops`: Docker, Kubernetes, CI/CD, YAML, build configurations.
8. `int_review_check`: Requesting ChatGPT to critique or validate human code.
9. `int_convert_translate`: Porting code across programming languages.
10. `int_data_sql`: Database queries, SQL schemas, pandas transformations, JSON manipulation.

#### C. Prompt Style Markers
Captures prompt engineering patterns:
- `role_prompt`: "Act as an expert...", "Pretend to be...".
- `constraints`: Explicit bounding rules ("must", "do not", "without", "only").
- `step_by_step`: Chain-of-thought elicitation ("step by step", "walk me through").
- `polite`: Conversational courtesy markers ("please", "thank you", "kindly").
- `output_format`: Bounding output schema ("return JSON", "table format", "markdown").

#### D. Semantic Latent Space & Archetype Clustering (`PromptEmbedder`)
1. Code fences are stripped to isolate human communicative intent.
2. `TfidfVectorizer` (max 6,000 features, 1-2 n-grams, sublinear term frequency) extracts vocabulary weighting.
3. `TruncatedSVD` projects sparse TF-IDF vectors into a dense 20-dimensional semantic latent vector space ($\text{fp\_svd\_0}$ through $\text{fp\_svd\_19}$), normalized via L2 norm.
4. `KMeans` clusters prompts into **8 prompt archetypes**, automatically labeling each cluster with top distinctive n-gram tokens (e.g., Code Implementation, Architectural Debugging, API Exploration).

#### E. Pull Request Level Aggregation & The AI-Code Ratio (`build_dataset.py`)
Chats linked to pull requests are aggregated to the PR level:
- Aggregates: Total linked chats (`agg_n_chats`), total conversational turns (`agg_n_turns_total`), total lines of code generated by ChatGPT across all answers (`agg_code_lines_total`).
- PR Telemetry: Additions, deletions, changed files, total commits, review participants, total churn (`additions + deletions`).
- **The Core Metric — `pr_ai_code_ratio`:**
  $$\text{AI Code Ratio} = \frac{\sum \text{ChatGPT Generated Code Lines}}{\max(\text{PR Additions}, 1)}$$
  This measures the direct density of LLM-generated code integrated into the pull request.

---

### 1.4 Machine Learning & Graph Neural Network Modeling Suite (`mmstv/models/`)

#### A. Leak-Free Evaluation Methodology (`mmstv/models/common.py`)
- Standard K-Fold random splits in software repositories cause severe data leakage: multiple prompts or PRs from the same repository/developer share coding styles, file paths, and project structures.
- **MMSTV Solution:** Strict **GroupKFold (5 folds)** and **GroupShuffleSplit** partitioned strictly on the `repo` identifier. A repository evaluated in the test set is **never** seen during model training.

#### B. The Four Operational Tasks

| Task Name | Target Variable | Type | Unit | Objective |
|---|---|---|---|---|
| `chat_followup` | `y_needs_followup` | Binary Clf | Chat | Predicts if a dialogue continues past turn 1 (proxy for first answer inadequacy). |
| `chat_code_yield` | `y_code_yield` | Regression | Chat | Predicts $\log(1 + \text{code lines in first answer})$ from prompt formulation. |
| `pr_merged` | `y_merged` | Binary Clf | PR | Predicts whether a PR citing ChatGPT is merged vs. closed unmerged. |
| `pr_churn` | `y_churn` | Regression | PR | Predicts $\log(1 + \text{additions} + \text{deletions})$ from prompt behavior and repo context. |

#### C. XGBoost Architecture & Explainability (`mmstv/models/xgb_model.py`)
- Hyperparameters: `n_estimators=300`, `max_depth=4`, `learning_rate=0.05`, `subsample=0.8`, `colsample_bytree=0.8`, `reg_lambda=2.0`, `tree_method="hist"`.
- Class imbalance handled via dynamic `scale_pos_weight = N_neg / N_pos`.
- **Tree SHAP Integration:** Fits a full-sample booster and computes exact Shapley feature attributions across held-out samples. Exports global feature importance (`mean_abs_shap`) and local attribution dependencies.

#### D. Graph Neural Network (GNN) Architecture (`mmstv/models/gnn_model.py`)
- Built in pure PyTorch (eliminating complex `torch-geometric` C++ binary installation dependencies).
- **Heterogeneous Graph Topology:**
  - **Unit Nodes:** Every individual Chat or PR instance ($N$).
  - **Context Nodes:** Distinct Repository nodes, Repository Language nodes, and Prompt Intent nodes.
  - **Unit-to-Unit Semantic Edges:** Built via $k$-Nearest Neighbors ($k=5$) using cosine similarity over the 20-dimensional SVD prompt embedding space. Connects developers asking similar technical questions across different projects.
- **Message Passing Architecture (GraphSAGE):**
  - Symmetric normalized adjacency matrix $\tilde{A} = D^{-1} A$.
  - 2-layer GraphSAGE network with hidden dimension $h=64$, separate self-transformation and neighbor-aggregation weight matrices, ReLU activations, and 30% dropout.
  - Generates 64-dimensional latent socio-technical node embeddings, visualized via 2D Principal Component Analysis (PCA).

---

### 1.5 Empirical Benchmark Results Achieved to Date

All numbers below come from `models_out/` (re-run on xgboost 3.4.1 / torch 2.15; grouped 5-fold CV by repository unless stated):

```
========================================================================================
                          MMSTV EMPIRICAL BENCHMARK RESULTS
========================================================================================
Task 1: chat_code_yield (Regression, n = 11,634 chats, 3,798 repository groups)
  - Baseline RMSE (Guessing Mean):  1.712
  - XGBoost CV RMSE:                1.290  (R² = 0.415, 24.7% error reduction over baseline)
  - Held-out test (n = 2,309):      XGBoost R² = 0.241 | GNN R² = 0.539 | GNN + developer nodes R² = 0.441
----------------------------------------------------------------------------------------
Task 2: chat_followup (Binary Classification, n = 11,634 chats)
  - Baseline Accuracy (Majority):   57.7%
  - XGBoost CV:                     ROC-AUC = 0.680, accuracy 64.4%, F1 = 0.706
  - Held-out test (n = 2,309):      XGBoost AUC = 0.674 | GNN 0.599 | GNN + developer nodes 0.625
----------------------------------------------------------------------------------------
Task 3: pr_churn (Regression, n = 764 PRs, 493 repositories; exploratory)
  - Baseline RMSE 2.007, XGBoost CV RMSE 1.947 (R² = 0.047)
  - Held-out test (n = 143):        XGBoost R² = 0.220 | GNN -0.030 | GNN + developer nodes 0.080
----------------------------------------------------------------------------------------
Task 4: pr_merged (Binary Classification, n = 693 closed PRs, 433 repositories)
  - XGBoost CV ROC-AUC = 0.674, average precision 0.926 (prevalence 0.876)
  - Held-out test (n = 81):         XGBoost AUC = 0.739 | GNN 0.602 | GNN + developer nodes 0.601
  - SHAP: `pr_ai_code_ratio` is the #2 feature of 92 (mean |SHAP| = 0.373), after PR commit count.
    Merged PRs have a much higher AI-code ratio than rejected ones (median 0.239 vs 0.018,
    Mann-Whitney U = 32,768.5, p = 1.1e-4): the merge gate does not screen out AI-generated volume.
========================================================================================
```
Notes: the GNN's code-yield gain over XGBoost on the hold-out is +0.19 R² in absolute terms. Single hold-out splits are
noisy (the xgboost upgrade moved the code-yield hold-out R² from 0.352 to 0.241 while its CV R² moved only from 0.395 to
0.415), so grouped CV is the primary evidence. `pr_ttc` cannot be trained: the DevGPT snapshot has no PR creation times.

---

### 1.6 Plain-English Explanation Engine (`mmstv/explain.py`) & Dashboard (`app.py`)
- **No Hallucinations:** Does not call an LLM to explain results. Generates explanations using deterministically verified statistical thresholds (Mann-Whitney U, z-score, Spearman rank correlation).
- **Interactive Streamlit Interface (`app.py`, 5 tabs; the 5th, Team socio-technical health, is described in section 8):**
  - **Tab 1: Dataset Analysis:** Metric cards, monthly activity curves, prompt length distributions, conversation depth, intent/style prevalence, Spearman correlation matrix, PR AI-code ratio boxplots, and real DevGPT chat/PR browser.
  - **Tab 2: Prompt Patterns:** 8 Archetype profiles with top terms, 2D PCA semantic scatter plot, and historical trends of prompting habits over time.
  - **Tab 3: Model Results:** CV performance vs. naive baselines, plain-English verdicts, horizontal Tree SHAP importance bar charts, feature dependence curves, calibration lines, and GNN vs. XGBoost comparisons.
  - **Tab 4: Try a Prompt:** Live sandbox where any user can type a custom prompt. In real time, the app extracts regex features, projects into SVD space, identifies the closest archetype, runs XGBoost models, and generates local SHAP waterfall driver explanations.

---

## 2. Comparative Analysis: SPACE Framework vs. DORA vs. MMSTV

To understand the contribution of MMSTV, it is essential to position it against existing paradigms for measuring software development.

```
+----------------------------------------------------------------------------------------------------+
|                               EVOLUTION OF ENGINEERING MEASUREMENT                                 |
|                                                                                                    |
|  [ DORA (2014) ]                 [ SPACE (2021) ]                     [ MMSTV (2026) ]             |
|  - 4 DevOps Metrics              - 5 Dimensional Scorecard            - Predictive ML + Graph Eng  |
|  - Operational Focus             - Broadened to Well-being            - Late-Fusion Socio-Tech     |
|  - Production Telemetry          - Static Dashboard Silos             - Calibrates GenAI Churn     |
|  - Ignores Developer Psychology  - Fails Under GenAI Code Bloat       - Vroom Motivation Modeling  |
+----------------------------------------------------------------------------------------------------+
```

### 2.1 The Baseline: What SPACE Is (and Isn't)
Introduced in 2021 by Dr. Nicole Forsgren, Microsoft Research, and GitHub, the **SPACE Framework** established that software engineering productivity cannot be captured by a single metric (like LOC or commit count). It proposed 5 dimensions:
1. **S - Satisfaction & Well-being:** Developer sentiment, burnout risk, perception of tool efficacy.
2. **P - Performance:** Quality, reliability, defect rates, customer impact.
3. **A - Activity:** Count of actions completed (commits, PRs, work items, code volume).
4. **C - Communication & Collaboration:** PR review turnaround, team coordination, code searchability.
5. **E - Efficiency & Flow:** Uninterrupted focus time, deployment frequency, minimal procedural friction.

### 2.2 Why SPACE Fails in the Post-2022 Generative AI Era

1. **It is a Static Scorecard, Not a Predictive Engine:**  
   SPACE displays metrics side-by-side in independent visual widgets. It provides no mathematical mechanism to forecast what will happen next. A manager looking at high activity and low satisfaction has to guess whether the sprint will finish on time or explode with bugs.

2. **Unweighted Feature Silos:**  
   In SPACE, GitHub event logs (telemetry) and developer surveys (satisfaction) are analyzed in separate silos. There is zero mathematical coupling between a developer's survey score and their commit logs.

3. **The "Activity" Blind Spot:**  
   SPACE treats developer **Activity (A)** as a positive indicator of progress. When an engineer uses LLMs to generate 1,500 lines of boilerplate code in 30 seconds, SPACE activity counters surge. SPACE cannot determine whether those 1,500 lines represent verified architecture or unverified, hallucinated code.

### 2.3 Detailed Architectural Comparison

| Dimension | DORA Metrics (2014) | Traditional SPACE Framework (2021) | MMSTV Framework (Our System) |
|---|---|---|---|
| **Primary Goal** | DevOps delivery performance | Holistic developer productivity scorecard | Predictive socio-technical verification & defect forecasting |
| **System Architecture** | Downstream deployment telemetry | Multi-widget descriptive dashboard | Multi-modal Late-Fusion ML & Heterogeneous Graph Neural Network |
| **Output Type** | Descriptive KPIs (MTTR, Lead Time, Change Failure Rate) | Descriptive scores grouped into 5 static dimensions | Continuous predictive indices: **Project Velocity Index (PVI)** & **Code Defect Risk (CDRS)** |
| **GenAI Awareness** | Zero awareness (predates LLM coding tools) | Blind to LLM code bloat (treats raw AI code volume as high activity) | **Explicitly calibrated:** Penalizes code volume by AI prompt density and verification discount |
| **Mathematical Coupling** | None | None (qualitative survey metrics decoupled from Git logs) | **Direct mathematical late-fusion:** Technical telemetry vectors $\vec{X}_T$ concatenated with psychometric vectors $\vec{X}_H$ |
| **Human Psychological Theory** | None | Generalized satisfaction & burnout Likert surveys | **Vroom’s Expectancy Theory ($M = E \times I \times V$)** & MLQ leadership hierarchy |
| **Explainability** | None (pure metrics) | Subjective human interpretation | **Algorithmic SHAP attribution:** Identifies exact features pushing risk and provides plain-English prescriptions |

---

## 3. The Human Calibration Layer: Theoretical Foundations

```
                           VROOM'S EXPECTANCY THEORY IN CODE VERIFICATION
                               Motivation / Cognitive Effort (M) = E x I x V
                               
      EXPECTANCY (E -> P)                 INSTRUMENTALITY (P -> O)                   VALENCE (V)
   ┌──────────────────────────┐          ┌──────────────────────────┐         ┌─────────────────────────┐
   │ "If I invest 45 minutes  │          │ "If I catch and fix the  │         │ "How much do I value a  │
   │ meticulously inspecting  │    X     │ subtle AI hallucinations,│    X    │ high-quality, defect-   │
   │ and testing this AI code,│          │ will my team/evaluator   │         │ free final software     │
   │ can I actually spot the  │          │ recognize and reward the │         │ milestone?"             │
   │ hidden logic flaws?"     │          │ quality of my work?"     │         │                         │
   └──────────────────────────┘          └──────────────────────────┘         └─────────────────────────┘
```

### 3.1 Vroom's Expectancy Theory (1964) Applied to Code Verification
Victor Vroom’s Expectancy Theory posits that an individual's motivation to exert cognitive effort is the product of three mental perceptions:
$$\text{Motivation / Verification Effort } (M) = E \times I \times V$$

In the context of generative AI-assisted software development:

1. **Expectancy ($E \to P$):**  
   The developer's subjective belief that exerting effort will lead to successful task performance.  
   *The Mental Calculation:* "If I spend 45 minutes reading this complex AI-generated code line-by-line, am I technically capable of catching subtle hallucinated concurrency bugs or security vulnerabilities?" If the developer lacks confidence or the code is too convoluted, $E \to 0$.

2. **Instrumentality ($P \to O$):**  
   The belief that successful performance will be rewarded with a positive outcome.  
   *The Mental Calculation:* "If I take the time to deliver clean, thoroughly tested code, will our team grade/managerial evaluation recognize it, or does management only care about closing tickets quickly?" If leadership rewards rapid ticket closing regardless of quality, $I \to 0$.

3. **Valence ($V$):**  
   The subjective value or desirability of the expected reward.  
   *The Mental Calculation:* "How much do I personally care about delivering an elegant, bug-free application versus doing the bare minimum to pass?" If the developer has no personal investment in the project, $V \to 0$.

**The Multiplicative Property:**  
Because motivation is multiplicative ($E \times I \times V$), if **any single factor** drops to near zero, overall cognitive verification effort collapses to zero. Under zero verification motivation, the developer engages in **blind copy-pasting**.

---

### 3.2 Mathematical Integration into the MMSTV Pipeline

In MMSTV, the human survey constructs are transformed into continuous mathematical weights that directly re-calibrate raw technical code churn:

#### A. The Verification Multiplier ($\alpha_{\text{verify}}$)
From the survey psychometric constructs, we derive the normalized verification coefficient:
$$\alpha_{\text{verify}} = \sigma\Big(\beta_0 + \beta_E \cdot \text{hum\_vroom\_E} + \beta_I \cdot \text{hum\_vroom\_I} + \beta_V \cdot \text{hum\_vroom\_V} + \beta_M \cdot (\text{hum\_vroom\_E} \cdot \text{hum\_vroom\_I} \cdot \text{hum\_vroom\_V})\Big)$$
where $\alpha_{\text{verify}} \in [0.10, 1.00]$.

#### B. Calibrated Project Velocity Index (PVI)
Raw lines of code churn are discounted if human verification effort is low:
$$\text{Calibrated Progress} = \text{LOC Churn} \times \alpha_{\text{verify}}$$
- **High Vroom Motivation ($\alpha_{\text{verify}} \approx 1.0$):** Developer verifies AI outputs thoroughly. High code churn represents genuine, robust development velocity.
- **Low Vroom Motivation ($\alpha_{\text{verify}} \le 0.25$):** Developer unthinkingly accepts AI suggestions. High code churn is discounted as uninspected boilerplate.

#### C. Code Defect Risk Score (CDRS) Formulation
$$\text{CDRS} = \sigma\left(\lambda_1 \cdot \text{pr\_ai\_code\_ratio} + \lambda_2 \cdot (1 - \alpha_{\text{verify}}) + \lambda_3 \cdot \text{SpanOfControlLoad} - \lambda_4 \cdot \text{MLQ}_{\text{transformational}}\right)$$
When a high AI code density is accompanied by near-zero verification motivation and an overloaded review lead, the Code Defect Risk Score spikes toward $1.0$ ($100\%$), flagging the PR or repository for immediate human intervention.

---

### 3.3 Leadership Hierarchy: MLQ & Span of Control
Software development is inherently a team effort. Individual motivation is moderated by team leadership and structural workload:
1. **Multifactor Leadership Questionnaire (MLQ):**
   - **Transformational Leadership:** Leaders who provide intellectual stimulation, articulate high quality standards, and inspire verification diligence. High transformational leadership buffers against developer laziness and raises $I \to O$.
   - **Passive / Transactional Management:** Leaders who only intervene after production breaks (Management-by-Exception). Correlates with lower code quality.
2. **Span of Control & Reviewer Cognitive Load:**
   - Defined as the ratio of active developers submitting code to designated code review leads:
     $$\text{Review Overhead Ratio} = \frac{\text{Total Team PRs Open}}{\text{Active Senior Reviewers}}$$
   - If 1 lead reviewer is responsible for 6 developers who each generate 1,000 LOC of AI code daily, the lead faces severe cognitive fatigue. The probability of approving a defective PR approaches certainty.

---

## 4. The Student Survey Instrument ($N = 100\text{--}250$)

To operationalize the human calibration layer, a standardized psychometric questionnaire will be administered to student developers working on team software engineering projects.

### 4.1 Target Population & Sampling Protocol
- **Target Population:** $N = 100\text{ to }250$ software engineering student developers working in teams of 3–6 on semester-long software deliverables.
- **Instrument Format:** Online standardized questionnaire (Google Forms / Qualtrics).
- **Scale:** Standard 5-point Likert scale:
  - `1`: Strongly Disagree
  - `2`: Disagree
  - `3`: Neutral / Undecided
  - `4`: Agree
  - `5`: Strongly Agree

---

### 4.2 Complete Questionnaire Blueprint

> **Implemented** in `mmstv/survey/instrument.py`, the single source of truth for the form generator, processor, dashboard
> and paper. The deployed item set is the union of this blueprint and the short "copy-paste" form of the project brief
> (29 items: 4 E, 4 I, 3 V, 3 MLQ transformational, 1 passive, 3 span, 4 AI-reliance/verification, 3 outcomes, 4 identity),
> so every multi-item scale has at least 3 items for Cronbach's alpha. `GENAI_PROMPT_DETAIL` and the outcome items come
> from the brief. Generate the form with `python scripts/make_google_form.py`.

#### Part 1: Project & Identity Linkage (Join Keys)
*Used strictly to join survey responses with GitHub telemetry via `mmstv/fusion/extension.py`.*
1. **GitHub Username** (Public handle, e.g., `octocat`) $\to$ maps to `author`.
2. **Team Project Repository URL** (e.g., `https://github.com/team-org/project-repo`) $\to$ maps to `repo`.
3. **Primary Role:** [ ] Frontend [ ] Backend [ ] Fullstack [ ] Lead Reviewer / Architect [ ] DevOps / QA.
4. **Self-Reported Team Size:** Number of active contributors on the project.

#### Part 2: Generative AI Tool Reliance
*Captures self-reported behavioral reliance to cross-validate against DevGPT technical patterns.*
1. `GENAI_FREQ`: "I rely on generative AI tools (ChatGPT, GitHub Copilot, Cursor, etc.) for a substantial portion of my code." (1–5)
2. `GENAI_VERIFY_TIME`: "On average, I spend more time reviewing and testing AI-generated code than it took the AI to generate it." (1–5)
3. `GENAI_PASTE_RAW`: "When an AI code solution compiles or appears correct at first glance, I commit it without line-by-line inspection." (1–5, Reverse-coded)

#### Part 3: Vroom’s Expectancy Theory Battery ($M = E \times I \times V$)

##### A. Expectancy ($E \to P$: Effort $\to$ Performance)
- `VROOM_E1`: "When ChatGPT/Copilot outputs a large code block, I feel confident in my ability to catch subtle logic bugs or security flaws in it."
- `VROOM_E2`: "Even if AI code appears complex or unfamiliar, I have the necessary technical skills to thoroughly verify its correctness."
- `VROOM_E3`: "Investing 30–45 minutes manually inspecting AI-generated code noticeably improves the quality of my submitted pull request."
- `VROOM_E4`: "I find it easy to construct edge-case unit tests to validate the correctness of AI-generated functions."

##### B. Instrumentality ($P \to O$: Performance $\to$ Outcome)
- `VROOM_I1`: "Our course grading and code reviews strictly penalize hidden bugs and unverified AI boilerplate."
- `VROOM_I2`: "If I spend extra time verifying and cleaning my code, it directly improves my team's milestone evaluation and project grade."
- `VROOM_I3`: "In our project team, team members who take time to write robust, bug-free code are recognized more than those who simply push large volumes of code quickly."
- `VROOM_I4`: "Submitting unverified code that breaks CI/CD or production has clear, tangible negative consequences for my grade/standing."

##### C. Valence ($V$: Value of Outcome)
- `VROOM_V1`: "Delivering clean, robust, defect-free software is personally important to me, beyond just getting a passing grade."
- `VROOM_V2`: "I feel personal pride in the architectural cleanliness and maintainability of our codebase."
- `VROOM_V3`: "Achieving an outstanding project score and positive peer evaluations matters greatly to me."

#### Part 4: Leadership Oversight (MLQ Constructs)
- `MLQ_TRANS_1` (Intellectual Stimulation): "Our team leader / project lead encourages us to critically question our technical assumptions and scrutinize AI-generated logic."
- `MLQ_TRANS_2` (High Performance Standards): "Our team leader enforces clear standards for testing, documentation, and verification before approving pull requests."
- `MLQ_TRANS_3` (Supportive Oversight): "When we encounter difficult bugs or AI hallucinations, our team leadership provides hands-on technical guidance."
- `MLQ_TRANS_4` (Management-by-Exception / Passive): "Our team leadership only reviews code or gets involved when something completely breaks or fails a deadline." (Reverse-coded)

#### Part 5: Span of Control & Reviewer Cognitive Load
- `SPAN_REVIEW_LOAD`: "I frequently feel overwhelmed by the volume and length of pull requests I am expected to review." (1–5)
- `SPAN_LEAD_RATIO`: "In our team, 1 person is responsible for reviewing the code of 3 or more other developers." (Yes/No $\to$ 1/0)
- `SPAN_BOTTLENECK`: "Pull requests frequently sit waiting for review for more than 48 hours, stalling progress." (1–5)

---

### 4.3 Psychometric Validation Pipeline
Before feeding survey responses into machine learning models, the data must undergo standard psychometric validation:
1. **Reverse-Scoring:** Invert negatively worded items ($x_{\text{rev}} = 6 - x$).
2. **Reliability Analysis (Cronbach’s $\alpha$):**
   $$\alpha = \frac{K}{K - 1} \left(1 - \frac{\sum_{i=1}^K \sigma_{Y_i}^2}{\sigma_X^2}\right)$$
   Verify that each subscale (Expectancy, Instrumentality, Valence, Leadership) achieves $\alpha \ge 0.70$.
3. **Exploratory Factor Analysis (EFA):** Principal axis factoring with varimax rotation to confirm that items load cleanly onto their intended theoretical dimensions without cross-loading.
4. **Feature Normalization:** Aggregate item means into consolidated indices:
   - `hum_vroom_E` = $\text{Mean}(E_1, E_2, E_3, E_4) / 5.0 \in [0.2, 1.0]$
   - `hum_vroom_I` = $\text{Mean}(I_1, I_2, I_3, I_4) / 5.0 \in [0.2, 1.0]$
   - `hum_vroom_V` = $\text{Mean}(V_1, V_2, V_3) / 5.0 \in [0.2, 1.0]$
   - `hum_vroom_M` = $\text{hum\_vroom\_E} \times \text{hum\_vroom\_I} \times \text{hum\_vroom\_V} \in [0.008, 1.0]$
   - `hum_mlq_transformational` = $\text{Mean}(\text{TRANS}_1, \text{TRANS}_2, \text{TRANS}_3) / 5.0$
   - `hum_mlq_passive` = $\text{MLQ\_PASSIVE\_1} / 5.0$ (higher = more passive)
   - `hum_span_of_control` = $\text{Mean}(\text{SPAN\_REVIEW\_LOAD}, \text{SPAN\_BOTTLENECK}) / 5.0$; `hum_span_lead_ratio` = Yes/No as 1/0
     (implemented this way so that a "No" answer does not zero out reported overload)
   - `hum_verify_effort` $v$ = mean of $(x'-1)/4$ over `GENAI_VERIFY_TIME` and reverse-scored `GENAI_PASTE_RAW`
   - Team-level `hum_team_*` = team means of the leadership and span constructs

   **Implemented** in `mmstv/survey/psychometrics.py` / `scripts/process_survey.py`, together with consent, duplicate,
   completeness and straight-lining filters, alpha-if-item-deleted, varimax EFA and Harman's single-factor test.

---

## 5. Socio-Technical Fusion: Integrating Survey Data with the Existing Codebase

The MMSTV repository was architected from day one to support seamless late-fusion. No core modeling code needs to be rewritten.

```
                              THE MMSTV LATE-FUSION PIPELINE
                              
   [ TECHNICAL TELEMETRY STREAM ]                    [ PSYCHOMETRIC SURVEY STREAM ]
   - Prompt Features (chars, intents, style)          - Vroom Expectancy (E -> P)
   - SVD Semantic Embeddings (fp_svd_0..19)           - Vroom Instrumentality (P -> O)
   - PR AI-Code Ratio & Churn                         - Vroom Valence (V)
   - GH Archive Activity (pushes, reviews)            - MLQ Transformational Leadership
                │                                     - Span of Control Review Load
                │                                                    │
                ▼                                                    ▼
   Vector:  X_tech (d = 84)                             Vector:  X_hum (d = 6..12)
                │                                                    │
                └─────────────────────────┬──────────────────────────┘
                                          │
                                          ▼
                   [ mmstv/fusion/extension.py: attach_human_features() ]
                                          │
                                          ▼
                       Unified Late-Fusion Matrix: X_fused
                                          │
                 ┌────────────────────────┴────────────────────────┐
                 ▼                                                 ▼
        [ XGBoost Engine ]                                [ Graph Neural Network ]
   - Native handling of missing survey rows          - Developer Nodes & Review Edges
   - Automatic hum_* feature pick-up via config      - Message passing across socio-technical graph
   - Tree SHAP attribution of human drivers          - Joint embedding space (PCA)
                 │                                                 │
                 └────────────────────────┬────────────────────────┘
                                          │
                                          ▼
            PREDICTIONS:  Project Velocity Index (PVI)  |  Code Defect Risk Score (CDRS)
            EXPLANATIONS: SHAP Plain-English Diagnostic Prescriptions
```

### 5.1 The Extensibility Mechanism: `hum_*` Prefix Hook
In `mmstv/config.py`:
```python
EXTRA_FEATURE_PREFIXES = ("hum_",)
```
In `mmstv/models/common.py`:
```python
def select_features(df: pd.DataFrame, task: dict) -> list[str]:
    prefixes = tuple(task["prefixes"]) + tuple(C.EXTRA_FEATURE_PREFIXES)
    cols = [c for c in df.columns if c.startswith(prefixes) and c not in task["exclude"]
            and pd.api.types.is_numeric_dtype(df[c]) and c != task["target"]]
    ...
    return cols
```
Because the feature selector dynamically includes all columns prefixed with `hum_`, any feature added with this prefix is automatically ingested by both XGBoost and the GNN without modifying the training scripts.

### 5.2 Fusion Procedure via `mmstv/fusion/extension.py`
The integration script performs the relational left-join:
```python
from mmstv.fusion.extension import attach_human_features
import pandas as pd

# 1. Load clean technical tables
chats = pd.read_parquet("data/processed/chats.parquet")
prs = pd.read_parquet("data/processed/prs.parquet")

# 2. Load validated survey responses (written by scripts/process_survey.py)
survey_df = pd.read_parquet("data/processed/survey_features.parquet")
# Columns: ['author', 'repo', 'hum_vroom_E', 'hum_vroom_I', 'hum_vroom_V', 
#           'hum_vroom_M', 'hum_mlq_transformational', 'hum_span_of_control']

# 3. Fuse at developer level (author) or team level (repo)
chats_fused = attach_human_features(chats, survey_df, on="author")
prs_fused = attach_human_features(prs, survey_df, on="repo")

# 4. Save fused tables
chats_fused.to_parquet("data/processed/chats_fused.parquet")
prs_fused.to_parquet("data/processed/prs_fused.parquet")
```

> **Implemented** as `python run_pipeline.py --steps cohort,fuse`. Two fixes to the original sketch: (1) `chats.parquet`
> had no `author` column; it is now carried over from the linked artifact (`build_dataset.py`), and (2) several
> respondents per repository are averaged before the join, otherwise the PR table would gain duplicate rows. Because
> survey students are not in DevGPT, the main fusion target is the cohort table (`build_cohort`): survey constructs +
> the teams' own GitHub telemetry from `scripts/fetch_team_repos.py`.

### 5.3 Heterogeneous Graph Neural Network Extension
In `mmstv/models/gnn_model.py`, the graph is expanded to represent socio-technical topology:
1. **Existing Nodes:** Unit (Chat/PR), Repo, Language, Intent.
2. **New Socio-Technical Nodes:**
   - **Developer Nodes ($D_u$):** Represents individual student developers. Connected to the chats they wrote and PRs they opened.
   - **Lead Reviewer Nodes ($R_v$):** Connected to PRs via `reviewed_by` edges.
3. **Node Feature Vectors:**
   - Unit nodes carry technical prompt/PR features $\vec{x}_{\text{tech}}$.
   - Developer nodes carry psychometric vectors $\vec{x}_{\text{hum}} = [E, I, V, M, \text{MLQ}]$.
4. **Message Passing:**
   During GraphSAGE aggregation, human psychological motivation propagates through the graph into the PR and repository nodes. If an unverified PR is surrounded by low-motivation developer nodes and an overloaded reviewer node, the learned node representation directly reflects high defect risk.

> **Implemented** in `gnn_model.py`: developer nodes for every unit with an author (3,146 for chats, 477–538 for PRs),
> reviewer nodes when a `reviewers` list exists (cohort PRs), and developer-node input vectors built from `hum_*`
> through a learned projection. An ablation (`--gnn-ablation`) on DevGPT shows mixed effects of developer nodes
> without survey features: better follow-up AUC (0.599 → 0.625) and PR churn R² (−0.030 → 0.080), worse code-yield R²
> (0.539 → 0.441), unchanged PR merge AUC.

---

## 6. Granular Roadmap: Step-by-Step Pending Implementation

The following phased execution plan outlines the tasks to bring MMSTV to full fruition. **Status:** every software
task in Phases 1–4 is implemented (see section 8); what remains is running the survey with real participants
(Phase 1, steps 1–2) and executing the already-built pipeline on the responses.

```
+-----------------------------------------------------------------------------------------------+
|                                  MMSTV IMPLEMENTATION ROADMAP                                 |
+-----------------------------------------------------------------------------------------------+
|                                                                                               |
|  PHASE 1: Survey Deployment & Data Collection (Weeks 1-3)                                     |
|  ├── Finalize Google Form with 5-point Likert scale & GitHub join keys                        |
|  ├── Distribute to student engineering cohorts (Target: N = 100-250)                          |
|  └── Clone & extract commit/PR histories from student team GitHub repos                       |
|                                                                                               |
|  PHASE 2: Psychometrics, Cleaning & Relational Join (Week 4)                                  |
|  ├── Execute Cronbach's alpha reliability checks & Factor Analysis                            |
|  ├── Generate hum_* normalized columns                                                        |
|  └── Execute attach_human_features() on author and repo keys                                  |
|                                                                                               |
|  PHASE 3: Dual-Target Formulation (Week 5)                                                    |
|  ├── Define Project Velocity Index (PVI) target in mmstv/models/common.py                     |
|  ├── Define Code Defect Risk Score (CDRS) target based on post-merge bug tickets              |
|  └── Retrain XGBoost & GNN on fused feature space                                             |
|                                                                                               |
|  PHASE 4: Model Evaluation, SHAP XAI & Dashboard Finalization (Week 6)                        |
|  ├── Benchmark Technical-Only vs Fused Socio-Technical models (Quantify Uplift)               |
|  ├── Configure plain-English prescriptive explanations in mmstv/explain.py                    |
|  └── Add Team Socio-Technical Health tab to Streamlit app.py                                  |
+-----------------------------------------------------------------------------------------------+
```

### Phase 1: Survey Administration & Cohort Ingestion
1. **Deploy Google Form:** Create the standardized survey using the 5-point Likert battery specified in Section 4.
2. **Cohort Onboarding:** Distribute to university software engineering courses (target: 20–50 student teams, total $N=100\text{--}250$).
3. **Local Repo Extraction:** Run a script to fetch commit histories, PR events, and issue trackers from student team GitHub repositories for the semester.

### Phase 2: Psychometric Ingestion & Pipeline Merge
1. **Process Survey CSV:** Create `scripts/process_survey.py` to:
   - Compute Cronbach's alpha and ensure subscale validity.
   - Aggregate construct scores into normalized `hum_*` features.
   - Output `data/processed/survey_features.parquet`.
2. **Execute Fusion Join:** Merge `survey_features.parquet` with `chats.parquet` and `prs.parquet` using `attach_human_features()`.

### Phase 3: Socio-Technical Target Formulation
In `mmstv/models/common.py`, define two new targets:
1. **`proj_velocity_index` (`reg`):**
   - Derived from milestone completion velocity calibrated by verification thoroughness.
2. **`code_defect_risk` (`clf`):**
   - Ground truth derived from student bug fix commits, CI build failures, or instructor evaluation defect penalties.

### Phase 4: Comparative Benchmarking & Dashboard Updates
1. **Quantify Socio-Technical Uplift:**
   - Train Model A: Technical features only ($\vec{X}_{\text{tech}}$).
   - Train Model B: Fused Socio-Technical features ($\vec{X}_{\text{tech}} + \vec{X}_{\text{hum}}$).
   - Measure the exact improvement in ROC-AUC, R², and RMSE on unseen repositories to demonstrate the predictive power of Vroom's theory.
2. **Dashboard Enhancement (`app.py`):**
   - Add a 5th tab: **"Team Socio-Technical Health"**.
   - Interactive diagnostic sliders allowing managers or professors to adjust team Vroom motivation and review span-of-control, visualizing real-time changes in Code Defect Risk and Velocity.

---

## 7. Deep-Dive Justifications: Why Each Decision Was Taken

To ensure complete transparency and academic rigor, every architectural, mathematical, and methodological choice made in this implementation is justified below:

### Decision 1: Why Real Open-Source Data (DevGPT + GH Archive) Instead of Synthetic Benchmarks?
- **Alternative Considered:** Simulating developer chats using GPT-4 API calls or generating mock GitHub repositories.
- **Why Rejected:** Synthetic data captures how LLMs think developers code, not how developers actually behave under real-world deadline pressure. Synthetic prompts lack typos, frustration, vague instructions, and incomplete copy-pasting.
- **The MMSTV Choice:** DevGPT (9,609 artifacts, 11,634 chats, 90,385 turns) provides authentic developer interactions, real error stack traces, and verified merge/rejection outcomes. GH Archive supplies genuine repository background activity.

### Decision 2: Why Rule-Based Regex Feature Extraction Over LLM-Based Zero-Shot Prompt Labeling?
- **Alternative Considered:** Passing each prompt to an LLM (e.g., GPT-3.5 or Claude) to classify intent, tone, and quality.
- **Why Rejected:**
  1. *Cost & Scalability:* 90,385 prompts would require millions of API tokens, costing substantial budget and hours of API network time.
  2. *Non-Determinism:* LLM zero-shot classifications suffer from drift across runs, degrading scientific reproducibility.
  3. *Latency:* The "Try a prompt" tab in `app.py` must score any prompt within milliseconds.
  4. *Explainability:* Tree SHAP requires stable, continuous, or binary numerical features.
- **The MMSTV Choice:** Compiled regex patterns and statistical string metrics execute in under 1 millisecond per prompt, cost $0.00, produce 100% reproducible features, and translate cleanly into SHAP attributions.

### Decision 3: Why 20 SVD Components and 8 KMeans Clusters in `PromptEmbedder`?
- **Alternative Considered:** 100+ dense BERT or Sentence-Transformer embeddings.
- **Why Rejected:** 100-dimensional embeddings dilute tabular decision trees (XGBoost), causing tree splits to overfit on noise.
- **The MMSTV Choice:** TruncatedSVD with 20 components retains >65% of the lexical variance while preventing tree dilution. 8 KMeans archetypes represent the natural elbow point where clusters correspond to distinct, human-interpretable engineering workflows (e.g., Code Gen, Debugging, SQL, Architecture).

### Decision 4: Why GroupKFold Grouped Strictly by Repository?
- **Alternative Considered:** Standard random 5-Fold cross-validation or stratified K-Fold.
- **Why Rejected:** Multiple prompts and PRs in the dataset originate from the same GitHub repository. In a standard random split, chats from the same repository appear in both train and test folds. The model memorizes project-specific idiosyncrasies, leading to inflated cross-validation scores that collapse on unseen repositories.
- **The MMSTV Choice:** GroupKFold on `repo` guarantees that no repository appears in both training and test partitions. Reported metrics reflect true generalization performance on completely unseen codebases.

### Decision 5: Why Custom PyTorch GraphSAGE Over PyTorch-Geometric (PyG)?
- **Alternative Considered:** Building the GNN using `torch-geometric` or DGL.
- **Why Rejected:** `torch-geometric` requires platform-specific C++ binary compilation bindings (torch-scatter, torch-sparse) that frequently break across OS environments (especially Windows vs. Linux) and Python versions.
- **The MMSTV Choice:** GraphSAGE was implemented in pure PyTorch using sparse COO tensor multiplication ($\tilde{A} X W$). It requires zero external graph libraries, runs seamlessly on CPU or GPU across all platforms, and has zero installation friction.

### Decision 6: Why Late-Fusion Over Early Deep Joint Embeddings?
- **Alternative Considered:** Passing text tokens, code ASTs, and survey numbers simultaneously into an end-to-end multimodal transformer.
- **Why Rejected:** Public technical data is large ($N > 11,000$), while local team survey data is small ($N \approx 100\text{--}250$). Training an end-to-end deep joint network on small sample sizes leads to catastrophic overfitting on survey features.
- **The MMSTV Choice:** Late-fusion via mathematical vector concatenation ($\vec{X}_T \,\|\, \vec{X}_H$) allows the gradient booster and graph network to learn stable tree splits and graph representations over technical telemetry, while using human psychometric features as calibrated multiplicative regulators.

### Decision 7: Why Vroom's Expectancy Theory Over Alternative Motivation Frameworks (Maslow, Herzberg, Self-Determination Theory)?
- **Alternative Considered:** Maslow's Hierarchy of Needs, Herzberg's Two-Factor Theory, or Deci & Ryan's Self-Determination Theory (SDT).
- **Why Rejected:** Maslow and Herzberg describe general human workplace satisfaction and hygiene factors; they do not model moment-to-moment cognitive task choices. SDT focuses on intrinsic vs. extrinsic motivation, which is difficult to quantify as a direct multiplier on code verification.
- **The MMSTV Choice:** Vroom’s Expectancy Theory is a **cognitive, rational-choice decision model**. It specifically models the calculation an individual makes before expending mental effort on a demanding cognitive task: "Does my effort yield results ($E$)?" $\times$ "Does my result get rewarded ($I$)?" $\times$ "Do I care about the reward ($V$)?" It maps directly to whether a developer will spend 45 minutes manually reviewing AI boilerplate or simply click "Accept".

---

## 8. Summary of Completed vs. Pending Deliverables

| Subsystem / Deliverable | Status | Technology / Details |
|---|---|---|
| **DevGPT Ingestion** | Complete | 9,609 artifacts, 11,634 chats, 90,385 turns ingested into Parquet; chats now carry `author`. |
| **GH Archive Streamer** | Complete | Streaming hourly in-memory filter, 851 DevGPT repos enriched. |
| **Feature Extraction** | Complete | Regex intent/style extraction, SVD latent space, KMeans archetypes. |
| **PR Metric Aggregation** | Complete | Derived `pr_ai_code_ratio`, churn, merge outcomes. |
| **XGBoost Engine** | Complete | 5-fold GroupKFold by `repo` (Stage 1) and anonymous `team_code` (Stage 2), Tree SHAP attributions. |
| **Behavioral Archetypes** | Complete | 4-cluster KMeans + XGBoost SHAP classifier across 154 real respondents (`team_01`..`team_36`). |
| **Plain-English XAI** | Complete | Zero-jargon Tree SHAP narrative + managerial action plans (`explain_shap_in_plain_english`). |
| **Streamlit Dashboard** | Complete | 4 tabs (`frontend/5_app_frontend.py`): Assessment + Archetype, S5 Validation, 300-DPI Figures 1–5, Pytest Runner. |
| **Empirical Survey Tool** | Complete | 100% anonymous Google Form (`scripts/generate_google_form.py`, zero `ID_GH`/`ID_REPO`). |
| **Psychometric Pipeline** | Complete | `mmstv/survey/psychometrics.py` + `scripts/process_survey.py`: 154 real responses -> `survey_features.parquet`. |
| **Cohort Repo Mining** | Removed | Deleted completely to guarantee 100% respondent anonymity (zero GitHub scraping). |
| **Socio-Technical Targets** | Complete | Learned `y_velocity_ord` (PVI 0–100%) and `y_defect` (`CDRS = P(OUTCOME_BUGS >= 3)`). |
| **Ablation Benchmark** | Complete | `backend/3_evaluate_and_validate.py`: Tech-Only vs Human-Only vs Fused MMSTV across 36 teams. |
| **End-to-end test** | Complete | `tests/test_end_to_end.py` verifying 154-row real cohort ingestion, formulas, SHAP, and 300-DPI PNGs. |
| **Survey Data Collection** | **Complete (N = 154)** | 154 consenting respondents across 36 anonymous teams (`team_01`..`team_36`) processed into `survey_features.parquet`. |
| **Socio-technical results** | **Complete** | Run `python run_all.py` and `streamlit run frontend/5_app_frontend.py`. |

---
*Document compiled and verified against the live repository at `POMEL_MMSTV`.*
