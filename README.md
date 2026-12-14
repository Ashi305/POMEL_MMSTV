# POMEL_MMSTV: Multi-Modal Socio-Technical Verification Beyond the Generative AI Productivity Placebo

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![XGBoost](https://img.shields.io/badge/Model-XGBoost%20%2B%20TreeSHAP-orange.svg)](https://xgboost.readthedocs.io/)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B.svg)](https://streamlit.io/)
[![Data License: CC BY 4.0](https://img.shields.io/badge/Dataset-DevGPT%20(CC%20BY%204.0)-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)

**POMEL_MMSTV** (**M**ulti-**M**odal **S**ocio-**T**echnical **V**erification) is an empirical machine learning and organizational diagnostics pipeline designed to detect and resolve the **Generative AI Productivity Placebo** in software engineering teams.

While AI coding assistants (ChatGPT, GitHub Copilot, Cursor) dramatically inflate observable activity metrics—such as lines of code (LOC), commits, and pull request (PR) throughput—line-by-line verification effort remains unobservable to engineering managers. Framed as a principal–agent hidden-action problem, **MMSTV** fuses **Stage-1 public repository telemetry** (DevGPT + GH Archive) with **Stage-2 psychometric calibration** (Vroom's Expectancy Theory, Bass's MLQ Leadership, and Reviewer Span of Control) to predict:
* **Project Velocity Index (`PVI`)**: Expected schedule delivery velocity normalized to `[0, 100%]`.
* **Code Defect Risk Score (`CDRS`)**: Calibrated probability of experiencing $\ge 3$ post-merge or build-breaking defects.
* **Human–AI Behavioral Archetypes**: Unsupervised $k$-means ($k = 4$) classification of team verification and governance patterns.

---

## Key Empirical Findings

* **Standard Merge Gates Do Not Filter Unverified AI Volume (`H1`):** Across $n = 693$ closed DevGPT PRs ($433$ repositories), merged PRs exhibit a significantly higher median ChatGPT code ratio ($0.239$) than closed-unmerged PRs ($0.018$, Mann–Whitney $U = 32,768.5, p = 1.08 \times 10^{-4}$).
* **Socio-Technical Fusion Outperforms Telemetry Alone (`H6`):** Evaluated via leak-free 5-fold `GroupKFold` across **36 software teams** ($N = 154$ developers), late-fused MMSTV substantially outperforms technical-only SPACE/AI activity proxies:

| Model Feature Set | Defect ROC-AUC | Defect PR-AUC | Velocity RMSE | Velocity $R^2$ |
| :--- | :---: | :---: | :---: | :---: |
| **Technical-Only (SPACE Proxy)** | 0.7145 | 0.4371 | 0.8579 | -0.0020 |
| **Human-Only (Survey Constructs)** | 0.8662 | 0.7709 | 0.6996 | 0.3337 |
| **Fused MMSTV (Socio-Technical)** | **0.8708** | **0.7678** | **0.6885** | **0.3546** |

* **Four Distinct Human–AI Behavioral Archetypes:**
  1. **Disciplined AI-Augmented (`26.0%`, $n=40$):** High AI reliance ($0.751$), structured prompts ($0.834$), rigorous verification ($v = 0.716$), and strong motivational force ($M = 0.583$) $\rightarrow$ **7.5% defect rate** with high delivery velocity.
  2. **Unverified Copy-Pasters (`33.1%`, $n=51$):** Lowest verification effort ($v = 0.544$), lowest motivation ($M = 0.309$), and severe reviewer overload ($\text{Span} = 0.812$) $\rightarrow$ **47.1% defect rate** and high rework despite rapid raw output.
  3. **Under-Guided Autonomous Teams (`28.6%`, $n=44$):** Low transformational leadership ($0.521$) and weak verification incentives ($M = 0.315$) $\rightarrow$ **29.6% defect rate**.
  4. **Cautious Manual Builders (`12.3%`, $n=19$):** High leadership oversight ($0.909$) and low reviewer bottlenecks ($\text{Span} = 0.340$) $\rightarrow$ **0.0% defect rate** at the slowest delivery speed.

---

## System Architecture

```text
┌─────────────────────────────────────┐     ┌─────────────────────────────────────────┐
│    STAGE 1: TECHNICAL TELEMETRY     │     │    STAGE 2: HUMAN CALIBRATION LAYER     │
│  • DevGPT (11,634 chats, 764 PRs)   │     │  • 29-Item Anonymous Survey (N = 154)   │
│  • GH Archive Repository Events     │     │  • Vroom Expectancy (E × I × V)         │
│  • Deterministic Prompt & Code Rules│     │  • Bass MLQ Leadership & Span of Control│
│  • 20-D Truncated SVD + K-Means     │     │  • Cronbach's α & Harman's Bias Checks  │
└──────────────────┬──────────────────┘     └────────────────────┬────────────────────┘
                   │                                             │
                   └──────────────┐               ┌──────────────┘
                                  ▼               ▼
                   ┌─────────────────────────────────────────────┐
                   │   ANONYMOUS BEHAVIORAL PRIOR ALIGNMENT      │
                   │  Distributional mapping (no GitHub PII/URLs)│
                   └──────────────────────┬──────────────────────┘
                                          ▼
                   ┌─────────────────────────────────────────────┐
                   │   LATE FUSION: XGBoost + TreeSHAP + K-Means │
                   │  • PVI (Schedule Velocity Regressor)        │
                   │  • CDRS (Post-Merge Defect Risk Classifier) │
                   │  • 4 Team Behavioral Archetypes             │
                   └──────────────────────┬──────────────────────┘
                                          ▼
                   ┌─────────────────────────────────────────────┐
                   │   STREAMLIT MANAGERIAL DIAGNOSTICS PORTAL   │
                   └─────────────────────────────────────────────┘