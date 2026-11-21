# Multi-Modal Socio-Technical Verification (MMSTV) Framework

**How do developers write prompts for ChatGPT, and how does that relate to what happens on GitHub?**

This project analyses real developer–ChatGPT conversations (DevGPT) together with real GitHub activity (GH Archive).
It trains XGBoost and graph-neural-network (GNN) models on that data and shows everything in a Streamlit dashboard
with plain-English explanations aimed at non-technical readers.

- Only real data is used. Nothing is simulated or synthetic (the one exception is `tests/smoke_test_layer2.py`, which
  generates clearly-labelled fake responses in a temporary folder purely to test the code).
- **Layer 1, technical telemetry** (DevGPT + GH Archive): implemented and trained; results in section 6.
- **Layer 2, human calibration** (survey on Vroom's expectancy theory, MLQ leadership and span of control, plus the survey
  teams' own GitHub repositories): fully implemented (form generator, psychometrics, repo mining, fusion, velocity and
  defect-risk tasks, uplift benchmark, dashboard tab). **Its results need the survey responses**, which have to be collected
  from real participants; see [section 8](#8-running-the-socio-technical-human-layer).

---

## 1. Running it on your laptop

Pick the path that matches what you want.

### Path A: just look at the results (fastest, about 2 minutes)

Use this if the repository already contains the processed files in `data/processed/` and `models_out/`.
You do **not** need to download any dataset, and you do **not** need to run `run_pipeline.py`.

```bash
git clone <this-repo-url>
cd mmstv_tech

python -m venv .venv
.venv\Scripts\Activate.ps1 #Windows
# macOS / Linux:         source .venv/bin/activate

pip install -r requirements-viewer.txt
streamlit run app.py
```

Streamlit prints a local address (usually http://localhost:8501). Open it in your browser.

If the page says "No processed data found yet", the processed files are not in the repo. Use Path B.


**GH Archive size:** each hourly file is roughly 100–300 MB. The script streams and filters them, so the raw files
are not kept on disk, but you still download them. Three full days is 72 files. To cover more days with fewer
downloads, sample some hours per day, for example
`--start 2023-08-01 --end 2023-08-31 --hours 0,6,12,18`. Finished hours are skipped when you re-run.

**Choosing the date range:** DevGPT conversations are from roughly mid-2023 to October 2023, so use dates in that
range. GitHub activity from years later says little about a 2023 conversation.

**Re-running only part of the pipeline**

| You changed | Run |
|---|---|
| New or different raw data | `python run_pipeline.py --steps build,xgb,gnn` |
| Only model settings or features used | `python run_pipeline.py --steps xgb,gnn` |
| Only one task | add `--tasks chat_followup` (names are in section 4) |

### Troubleshooting

- **`BadZipFile: File is not a zip file`:** the DevGPT download did not finish properly. Delete
  `data/raw/devgpt/DevGPT.zip` and any `.part` or `.extracted` file next to it, then download the zip in a browser (link above).
- **Install problems (for example on a very new Python version):** try Python 3.10–3.12 in a fresh virtual environment.
- **The GNN section of the dashboard is empty:** the GNN step needs PyTorch and at least 60 labelled rows per task.
  XGBoost results do not depend on it.
- **A task is skipped:** the code skips a task that has too few labelled rows or a target that never varies.

---

## 2. What is going on (the idea in plain words)

People increasingly paste code and questions into ChatGPT while they work. DevGPT is a public dataset of such
conversations, each linked to the GitHub commit, pull request (PR) or issue where the person shared the chat link.

This project asks:

1. **How are prompts written?** Length, pasted code, error messages, what is being asked (fix a bug, write code,
   explain, write tests...), and style habits (role prompts, rules, "step by step", polite wording).
2. **What goes together with those habits?** For example, do prompts that include an error message get followed up more
   often? Do they get more code back?
3. **Does the surrounding GitHub context matter?** Repository activity from GH Archive (pushes, PRs, reviews, issues)
   is added as extra signal.
4. **Can a model learn these relationships?** XGBoost and a GNN try to predict real outcomes from prompt and repo
   features, and SHAP shows which features drove each prediction.

All findings describe **patterns in shared chats, not causes**. People who share ChatGPT links are not a random sample of developers.

---

## 3. The data

| Source | What it gives | Used for |
|---|---|---|
| **DevGPT** (Xiao et al., MSR 2024, Zenodo, CC BY 4.0) | Prompts, ChatGPT answers, code blocks in answers, and the commit / PR / issue each chat was shared in | Everything on the prompt side, plus PR size, state and timestamps |
| **GH Archive** (gharchive.org) | Hourly public GitHub events | Per-repository activity features |

How the files are turned into tables (`mmstv/data/`, `mmstv/features/build_dataset.py`):

- `devgpt.py` reads the `*_sharings.json` files and flattens them into **artifacts** (commit / PR / issue), **chats**
  (one ChatGPT conversation) and **turns** (one prompt and its answer). If several DevGPT snapshots are present, the latest wins.
- Only conversations on or after 30 Nov 2022 (ChatGPT's release) are kept.
- `gharchive.py` streams each hourly dump, keeps only events for repos that appear in DevGPT
  (pushes, PR events, reviews, review comments, issues, issue comments), and aggregates them per repo.
  Repos with no events in your downloaded window get **missing values, not zeros**.

Produced files (all in `data/processed/`):

| File | Contents |
|---|---|
| `chats.parquet` | One row per chat: prompt features, conversation stats, repo info, GH features, targets |
| `prs.parquet` | One row per PR that links ChatGPT chats: PR size and outcome, plus averaged prompt features |
| `artifacts.parquet` | The commits / PRs / issues |
| `turns.parquet` | One row per prompt (largest file; the dashboard does not need it) |
| `gh_repo.parquet` | Per-repo GitHub activity (only if GH Archive was downloaded) |
| `embedder.joblib` | The saved prompt-text embedding and clustering |
| `build_info.json` | Counts shown at the top of the dashboard |

---

## 4. How the models were built

### Features (`mmstv/features/prompt_features.py`)

Computed from the prompt text with transparent rules, so every feature can be explained:

- **Shape:** characters, words, lines, number of questions, share of non-English characters.
- **Code and errors:** number of pasted code blocks, how code-like the text is, whether it contains a stack trace or error message, whether it contains a link.
- **Intent flags** (a prompt can have several): fix a bug, generate code, refactor / optimise, explain, write tests,
  docs / comments, config / DevOps, review / check, convert languages, data / SQL.
- **Style markers:** role prompt ("act as..."), explicit rules (must / only / don't), step-by-step, polite wording, output-format request, opens with a command.
- **Topic and wording:** TF-IDF on the natural-language part of the prompt (code blocks removed), compressed to 20 numbers (SVD).
  The same numbers are grouped into 8 **prompt archetypes** with k-means.
- **Context:** repo language, where the chat was shared (commit / PR / issue), and the date.
- **PR features (PR tasks only):** additions, deletions, files changed, commits, reviewer count, and the **AI-code ratio**
  (lines of code in ChatGPT's answers divided by lines added in the PR).
- **GitHub activity (if downloaded):** events, pushes, commits pushed, PRs opened / merged, reviews, issues, active contributors, average PR size.

### Tasks (the things the models predict)

All targets are observed in the data. None are invented.

| Task name | Unit | What is predicted |
|---|---|---|
| `chat_followup` | chat | Whether the chat continues past the first prompt (a rough sign that the first answer was not enough). Uses only first-prompt, context and repo features |
| `chat_code_yield` | chat | log(1 + lines of code in ChatGPT's first answer) |
| `pr_merged` | PR | Merged vs closed without merging |
| `pr_churn` | PR | log(1 + lines added + deleted), from prompt behaviour and repo context only |
| `pr_ttc` | PR | log(1 + hours from creation to merge / close). Skipped: the current DevGPT snapshot has no PR creation times |
| `proj_velocity` | survey respondent | Team milestone pace (OUTCOME_VELOCITY, 0 = significantly delayed … 3 = ahead) from cohort GitHub telemetry (`coh_*`) and survey constructs (`hum_*`) |
| `code_defect_risk` | survey respondent | 3 or more post-merge / build-breaking defects in the milestone (OUTCOME_BUGS, or mined bug-fix commits with `--defect-label mined`). The predicted probability is the Code Defect Risk Score (CDRS) |

Answer-side information (such as the length of the first answer) is deliberately excluded from `chat_followup` so the
model cannot simply read the outcome off the answer.

**No bug labels exist in DevGPT**, so this project does not claim to predict "defect risk". Merge outcome, PR size and
time to close are the real outcomes available.

### XGBoost (`mmstv/models/xgb_model.py`)

- Gradient-boosted decision trees. Missing values are handled natively.
- **Evaluation is grouped by repository** (GroupKFold, 5 folds): a repo is never in both the training and test part,
  so the score reflects how the model would do on unseen projects.
- Reports ROC-AUC, accuracy, F1 (classification) or RMSE, MAE, R² (regression), each against a simple baseline
  (always guess the majority / the average).
- After evaluation a final model is fitted on all data and **SHAP** values are computed to show which features pushed predictions up or down.

### GNN (`mmstv/models/gnn_model.py`)

A small GraphSAGE-style network in plain PyTorch (no extra graph library). The graph connects:

- each unit (chat or PR) to its **repository**, **language** and **prompt-intent** nodes,
- each unit to its **developer** node (the GitHub author; 3,146 developers for chats, 477-538 for PRs) and, when reviewer
  lists exist (survey cohort), to **reviewer** nodes. Developer nodes carry the developer's survey vector (`hum_*`) when
  one exists, so motivation and leadership information propagates through the graph, and
- each unit to its **5 most similar prompts** (nearest neighbours in the prompt-embedding space).

The idea is that the network can learn from related prompts and repos, not only from a unit's own features.
It uses a repo-grouped train / validation / test split, and XGBoost is scored on exactly the same held-out repos
so the two are compared fairly.

### Plain-English explanations (`mmstv/explain.py`)

The dashboard turns numbers into sentences using templates filled with real values. No language model is involved and
nothing is invented. It produces:

- a **Key findings** box (only differences that pass a simple significance check are mentioned),
- a **What this means** line under most charts,
- an **In plain English** verdict for each model ("no better than guessing", "moderately good", and so on),
- a **What the model relied on most** list built from SHAP,
- sentences for a single prompt in the **Try a prompt** tab.

---

## 5. The dashboard (`app.py`)

| Tab | What it shows |
|---|---|
| **Dataset analysis** | Dataset size, key findings, how prompts are written, what prompt style goes with what outcome, GitHub context, PR statistics, and a browser of real examples |
| **Prompt patterns** | Prompt archetypes with example prompts, a map of prompt similarity, and how habits change over time |
| **Model results** | Metrics against baselines, plain-English verdicts, feature importance (SHAP), calibration, and GNN vs XGBoost |
| **Try a prompt** | Paste any prompt to see the estimated follow-up chance and expected code amount, why, and the most similar real prompts |
| **Team socio-technical health** | What-if simulator (Vroom E/I/V, verification effort, leadership, span of control -> motivation M, PVI, CDRS once calibrated), management prescriptions, and survey-cohort results (reliability, team table, technical-vs-fused uplift, PVI validation) |

---

## 6. Results

Real empirical results from grouped 5-fold cross-validation by repository (`models_out/`; xgboost 3.4.1, torch 2.15):

| Task | Rows | Main metric (XGBoost, grouped CV) | Baseline | Verdict |
|---|---|---|---|---|
| `chat_followup` | 11,634 | ROC-AUC: 0.680 (Acc: 64.4%) | 0.50 (Acc: 57.7%) | Moderately good |
| `chat_code_yield` | 11,634 | RMSE: 1.290 (R²: 0.415) | RMSE: 1.712 | Moderately better than guessing average (25% error reduction) |
| `pr_merged` | 693 | ROC-AUC: 0.674 (AP: 0.926) | 0.50 (AP: 0.876) | Moderately good; AI-code ratio is the 2nd strongest of 92 features |
| `pr_churn` | 764 | RMSE: 1.947 (R²: 0.047) | RMSE: 2.007 | Slightly better than guessing average (exploratory) |

GNN vs XGBoost on the same held-out repositories (single 70/15/15 split), with and without developer nodes:

| Task | XGBoost | GNN + developer nodes | GNN without developer nodes |
|---|---|---|---|
| `chat_followup` (ROC-AUC) | 0.674 | 0.625 | 0.599 |
| `chat_code_yield` (R²) | 0.241 | 0.441 | 0.539 |
| `pr_merged` (ROC-AUC) | 0.739 | 0.601 | 0.602 |
| `pr_churn` (R²) | 0.220 | 0.080 | -0.030 |

Single hold-out splits are noisy (a different xgboost version moved the code-yield hold-out R² from 0.35 to 0.24 while
its 5-fold CV changed by only 0.02), so the grouped CV table above is the primary result.

*For complete architecture, theoretical foundation, and the pending socio-technical survey integration, see [MMSTV_SYSTEM_DOCUMENTATION_AND_ROADMAP.md](MMSTV_SYSTEM_DOCUMENTATION_AND_ROADMAP.md).*

---

## 7. Limitations

- **Self-selected data.** DevGPT contains only chats that developers chose to share. It ends in late 2023, so it says nothing about later models or habits.
- **Associations, not causes.** A pattern such as "prompts with error messages get followed up more" does not mean the error message causes the follow-up.
- **Small PR table.** Only a few hundred PRs link ChatGPT, so PR-level models are exploratory. The dashboard says so when a task has few rows.
- **"Follow-up" is only a proxy.** A chat can continue for reasons other than the first answer being poor.
- **GH Archive covers only the hours you download,** and repo-level activity describes that window, not the exact days around each chat.
- **Prompt features are rule-based.** They are transparent but crude (for example, intent is detected by keywords).
- **Free-typed prompts** in the "Try a prompt" tab have no repo, language or date, so those inputs are treated as missing.
- **Survey layer:** results depend on collecting enough responses (target 100-200 from 20-50 teams). Until then the
  Team Health tab shows the deterministic PVI formula and management prescriptions, but no defect-risk percentage.
- **Survey participants are not in DevGPT**, so the human layer is evaluated on the cohort's own repositories; the public
  tables gain `hum_*` values only where a respondent happens to appear in DevGPT.

---

## 8. Running the socio-technical (human) layer

Everything below is implemented; only the responses have to come from real participants.

1. **Create the Google Form.** `python scripts/make_google_form.py` writes `survey/create_google_form.gs`. Paste it into
   [script.google.com](https://script.google.com) and run `createMmstvForm()`; it builds the whole form (consent question,
   5 sections, 29 items). A readable copy for the ethics application is in `survey/questionnaire.md`. Every question title
   starts with its item code (e.g. `VROOM_E1:`), which is how the processor reads the export. The item set merges the
   short form in the project brief with the extra roadmap items so that every scale has at least 3 items.
2. **Collect responses** (target N = 100-200, 20-50 teams), then export them as CSV to `data/raw/survey/responses.csv`.
3. **Process the survey:** `python scripts/process_survey.py`. It drops no-consent, duplicate, incomplete and
   straight-lined responses, reverse-scores negative items, reports Cronbach's alpha (with alpha-if-item-deleted),
   exploratory factor analysis (varimax) and Harman's single-factor test, and writes `hum_*` features and `y_*` labels to
   `data/processed/survey_features.parquet` (+ `survey_report.json`).
4. **Mine the teams' repositories:** `set GITHUB_TOKEN=...` then `python scripts/fetch_team_repos.py`. Commits (with line
   counts), PRs (size, reviews, time to first review), CI runs and bug issues become developer-level `coh_*` and team-level
   `coh_repo_*` features, including objective span-of-control measures (PRs per reviewer, share of reviews done by the top
   reviewer) and bug-fix commits.
5. **Fuse, train and evaluate:** `python run_pipeline.py --steps cohort,fuse,xgb,gnn,benchmark`
   - `cohort` joins survey + telemetry per respondent, pseudonymises handles (salted SHA-256), and computes the
     **Calibrated Project Velocity Index** `PVI = ln(1 + churn * (0.15 + 0.85 v))` where `v` is verification effort.
   - `fuse` attaches survey features to DevGPT chats (on `author`) and PRs (on `repo`) where they overlap. Several respondents
     per key are averaged first, so technical rows are never duplicated.
   - `xgb`/`gnn` train `proj_velocity` and `code_defect_risk` (team-grouped CV; the GNN gets developer nodes with survey vectors).
   - `benchmark` writes `models_out/socio_technical/benchmark.json`: technical-only vs human-only vs fused models under
     20x repeated team-grouped CV (hypothesis H6), Spearman tests and OLS with team-clustered standard errors (H2-H5),
     whether PVI tracks reported velocity better than raw churn, and the interpretable logistic CDRS used by the dashboard.
6. **Dashboard:** the **Team socio-technical health** tab has a what-if simulator (Vroom E/I/V, verification, leadership,
   span of control -> M, v, PVI, CDRS once calibrated), rule-based management prescriptions, and the cohort results.

`python tests/smoke_test_layer2.py` runs steps 3-5 end to end on fake data in a temporary folder and checks that a planted
effect is recovered. `author` in DevGPT is a public GitHub username; survey handles are personal data: keep
`data/raw/survey` and the survey-derived tables out of version control (see `.gitignore`).

---

## 9. Repository layout

```
app.py                     Streamlit dashboard
run_pipeline.py            build -> xgb -> gnn
requirements.txt           everything (needed to rebuild and train)
requirements-viewer.txt    just what the dashboard needs
scripts/
  download_devgpt.py       download DevGPT from Zenodo
  download_gharchive.py    stream GH Archive hours, keep only DevGPT repos
  make_google_form.py      instrument -> Google Apps Script form + questionnaire.md
  process_survey.py        Google Form CSV -> validated hum_* features + psychometric report
  fetch_team_repos.py      GitHub API pulls of the survey teams' repositories -> coh_* features
survey/                    generated create_google_form.gs and questionnaire.md
tests/smoke_test_layer2.py synthetic end-to-end test of the human layer (temporary folder only)
mmstv/
  config.py                paths and constants
  explain.py               plain-English explanations
  data/                    devgpt.py, gharchive.py, cohort_github.py
  survey/                  instrument.py (single item definition), psychometrics.py
  features/                prompt_features.py, build_dataset.py
  models/                  common.py (tasks), xgb_model.py, gnn_model.py, benchmark.py (uplift, hypotheses, CDRS)
  fusion/extension.py      late fusion, cohort table, PVI
data/raw/                  downloaded datasets (not committed)
data/processed/            tables built by the pipeline
models_out/                trained models and results, one folder per task
paper/                     research paper drafts (PDF, DOCX), templates, and figure generation scripts
```

---

## 10. For the person publishing this repository

The `.gitignore` in the repository already excludes raw data, `turns.parquet` and every survey-derived table.

- Commit `data/processed/` (except `turns.parquet`) and `models_out/` so that visitors can use Path A without downloading anything.
- GitHub rejects single files over 100 MB. Check file sizes before pushing.
- `requirements-viewer.txt` is `requirements.txt` **without `torch`**: the dashboard does not import PyTorch, the largest install.
- The processed files contain real prompts and answers from DevGPT. Keep the credit below in the repository.

---

## 11. Credits

- **DevGPT:** Xiao, T., Treude, C., Hata, H., Matsumoto, K. *DevGPT: Studying Developer–ChatGPT Conversations.* MSR 2024.
  Data on Zenodo, licensed CC BY 4.0. Project page: https://github.com/NAIST-SE/DevGPT
- **GH Archive:** https://www.gharchive.org/ (public GitHub event data).
