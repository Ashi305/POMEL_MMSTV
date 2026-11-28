# Generative AI in Software Engineering: Anonymous Developer Verification & Team Dynamics Survey

This academic study explores how developers interact with generative AI tools (ChatGPT, GitHub Copilot, Cursor) and how individual motivation and team leadership influence code verification and software delivery. Participation is voluntary and 100% anonymous: no names, emails, GitHub usernames, or repository URLs are collected. Rating questions use 1 = Strongly Disagree ... 5 = Strongly Agree.

Likert items: 1 = Strongly disagree, 2 = Disagree, 3 = Neutral, 4 = Agree, 5 = Strongly agree. (R) = reverse-scored during processing (`x_rev = 6 - x`).


## S1. Anonymous role & optional team grouping

| Code | Question | Answer format | Required |
|---|---|---|---|
| ID_ROLE | Primary technical role in the team | Frontend developer / Backend / systems developer / Full-stack developer / Lead architect / code reviewer / DevOps / QA engineer | Yes |
| ID_SIZE | Active team size | 2 / 3 / 4 / 5 / 6+ | Yes |
| ID_TEAM | Optional self-chosen anonymous team passphrase (e.g., BlueMango42) | Short answer | Optional |

## S2. Generative AI behavioural reliance

| Code | Question | Answer format | Required |
|---|---|---|---|
| GENAI_FREQ | I use generative AI tools (ChatGPT, GitHub Copilot, Cursor, etc.) for a significant portion of my daily coding work. | Likert 1-5 | Yes |
| GENAI_PROMPT_DETAIL | When asking AI for code, I write detailed prompt constraints, rules, and edge cases rather than short one-sentence queries. | Likert 1-5 | Yes |
| GENAI_VERIFY_TIME | On average, I spend more time reading, testing, and debugging AI-generated code than it took the AI to generate it. | Likert 1-5 | Yes |
| GENAI_PASTE_RAW (R) | When AI-generated code compiles and appears correct at first glance, I commit or push it without thorough line-by-line inspection. | Likert 1-5 | Yes |

## S3. Vroom's expectancy theory (M = E x I x V)

| Code | Question | Answer format | Required |
|---|---|---|---|
| VROOM_E1 | When generative AI outputs a complex code block, I feel confident in my personal technical ability to spot hidden logic flaws or security vulnerabilities. | Likert 1-5 | Yes |
| VROOM_E2 | Even if the AI code uses unfamiliar libraries or syntax, I have the skills required to rigorously verify its correctness. | Likert 1-5 | Yes |
| VROOM_E3 | I find it straightforward to design edge-case test cases to validate whether AI-generated functions will fail under edge conditions. | Likert 1-5 | Yes |
| VROOM_E4 | Investing 30-45 minutes manually inspecting AI-generated code noticeably improves the quality of the pull request I submit. | Likert 1-5 | Yes |
| VROOM_I1 | In our project evaluation / team culture, thorough code verification is actively valued more than just pushing large volumes of code quickly. | Likert 1-5 | Yes |
| VROOM_I2 | Taking extra time to eliminate subtle AI hallucinations directly improves our project grade / managerial evaluation. | Likert 1-5 | Yes |
| VROOM_I3 | Submitting unverified code that introduces bugs or breaks builds has clear, tangible negative consequences for my standing. | Likert 1-5 | Yes |
| VROOM_I4 | Our course grading and code reviews explicitly penalise hidden bugs and unverified AI boilerplate. | Likert 1-5 | Yes |
| VROOM_V1 | Delivering clean, defect-free, and maintainable software is personally important to me beyond merely getting a passing grade. | Likert 1-5 | Yes |
| VROOM_V2 | I take personal pride in the architectural cleanliness and reliability of our codebase. | Likert 1-5 | Yes |
| VROOM_V3 | Achieving an outstanding project score and positive peer evaluations matters greatly to me. | Likert 1-5 | Yes |

## S4. Leadership (MLQ) and span of control

| Code | Question | Answer format | Required |
|---|---|---|---|
| MLQ_TRANS_1 | Our project lead / team manager encourages us to critically question our technical assumptions and scrutinize AI-generated logic. | Likert 1-5 | Yes |
| MLQ_TRANS_2 | Our leadership enforces rigorous verification, unit testing, and documentation standards before pull requests are approved. | Likert 1-5 | Yes |
| MLQ_TRANS_3 | When we encounter difficult bugs or AI hallucinations, our team leadership provides hands-on technical guidance. | Likert 1-5 | Yes |
| MLQ_PASSIVE_1 (R) | Our team leadership only gets involved in code reviews when a critical bug breaks production or milestone deadlines fail. | Likert 1-5 | Yes |
| SPAN_REVIEW_LOAD | I frequently feel overwhelmed by the volume and length of pull requests / code diffs that I am expected to review. | Likert 1-5 | Yes |
| SPAN_BOTTLENECK | Pull requests in our project regularly sit waiting for review for more than 24-48 hours, causing a workflow bottleneck. | Likert 1-5 | Yes |
| SPAN_LEAD_RATIO | In our team, a single person is primarily responsible for reviewing the code written by 3 or more other developers. | Yes / No | Yes |

## S5. Ground-truth project outcomes

| Code | Question | Answer format | Required |
|---|---|---|---|
| OUTCOME_REWORK | Approximately what percentage of submitted AI-assisted code required significant rewriting or debugging after being committed? | < 10% / 10% - 25% / 26% - 50% / > 50% | Yes |
| OUTCOME_BUGS | How many post-merge defects or build-breaking bugs occurred in your project over the past milestone? | 0 bugs / 1-2 bugs / 3-5 bugs / More than 5 bugs | Yes |
| OUTCOME_VELOCITY | How would you rate your team's true milestone completion pace compared to the original schedule? | Ahead of schedule / On schedule / Slightly delayed / Significantly delayed | Yes |
