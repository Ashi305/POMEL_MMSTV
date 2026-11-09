"""Prompt-level feature extraction: how developers actually write prompts.

Everything here is computed from real prompt text. Features are cheap, transparent
regex/statistics so they can be explained with SHAP and re-used for new prompts in the app.
"""
from __future__ import annotations

import re

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

INTENT_PATTERNS = {
    "debug_fix": r"\b(error|exception|traceback|bug|fix|fail(?:s|ed|ing|ure)?|crash(?:es|ed)?|not working|doesn'?t work|broken|stack ?trace|undefined|segfault)\b",
    "generate_code": r"\b(write|create|generate|implement|build|make|script|function|class|program|develop|add)\b",
    "refactor_optimize": r"\b(refactor|optimi[sz]e|improve|clean ?up|simplif\w*|rewrite|performance|speed up|efficient|better way)\b",
    "explain_learn": r"\b(explain|what is|what does|why|how does|how do|understand|meaning|difference between|tutorial|learn)\b",
    "write_tests": r"\b(unit ?tests?|test cases?|pytest|jest|junit|mock\w*|test coverage|testing)\b",
    "docs_comments": r"\b(docstring|documentation|comments?|readme|document|changelog|commit message|summari[sz]e)\b",
    "config_devops": r"\b(docker\w*|kubernetes|yaml|ci/cd|github actions|pipeline|deploy\w*|nginx|terraform|configur\w+|webpack|makefile|install\w*|dependenc\w+|package\.json|requirements\.txt)\b",
    "review_check": r"\b(review|check|verify|validate|correct|is this (?:right|ok|good)|any (?:problems|issues))\b",
    "convert_translate": r"\b(convert|translate|port|migrate|transform|from \w+ to \w+)\b",
    "data_sql": r"\b(sql|query|queries|database|dataframe|pandas|csv|json|regex|schema)\b",
}
INTENT_NAMES = list(INTENT_PATTERNS)
_INTENT_RE = {k: re.compile(v, re.I) for k, v in INTENT_PATTERNS.items()}

STYLE_PATTERNS = {
    "role_prompt": r"\b(act as|you are (?:a|an|the)|pretend to be|as an? (?:expert|senior|experienced))\b",
    "constraints": r"\b(must|only|do not|don'?t|without|make sure|should not|never|at most|at least)\b",
    "step_by_step": r"\b(step[- ]by[- ]step|first,|then,|finally|one by one|walk me through)\b",
    "polite": r"\b(please|thanks|thank you|could you|would you|kindly)\b",
    "output_format": r"\b(json|table|markdown|bullet|format|return only|output|in the form of)\b",
}
_STYLE_RE = {k: re.compile(v, re.I) for k, v in STYLE_PATTERNS.items()}

_FENCE = re.compile(r"```.*?```", re.S)
_TRACE = re.compile(r"(Traceback \(most recent call last\)|\bat [\w.$<>]+\(.*?:\d+\)|Exception in thread|\bError:|\bException:|panic:|segmentation fault)", re.I)
_URL = re.compile(r"https?://\S+")
_CODE_LINE = re.compile(r"([{};]\s*$)|^\s*(def|class|import|from|function|const|let|var|public|private|#include|if|for|while|return)\b|=>|==|\(\)")
_IMPERATIVE = {"write", "create", "generate", "implement", "make", "add", "fix", "explain", "convert",
               "refactor", "update", "show", "give", "help", "build", "change", "remove", "rewrite",
               "optimize", "optimise", "translate", "list", "describe", "improve", "check", "review", "use"}


def prompt_features(text: str) -> dict:
    """Return {feature_name: number}. Callers add their own prefix."""
    text = text or ""
    n = max(len(text), 1)
    words = text.split()
    lines = [l for l in text.split("\n")]
    nonempty = [l for l in lines if l.strip()]
    fences = _FENCE.findall(text)
    fence_chars = sum(len(f) for f in fences)
    code_lines = sum(1 for l in nonempty if _CODE_LINE.search(l))
    code_line_ratio = code_lines / max(len(nonempty), 1)
    f = {
        "chars": len(text),
        "words": len(words),
        "lines": len(lines),
        "code_fences": len(fences),
        "code_line_ratio": code_line_ratio,
        "code_share": fence_chars / n,
        "has_code": int(len(fences) > 0 or (code_line_ratio > 0.3 and len(nonempty) >= 3)),
        "has_stacktrace": int(bool(_TRACE.search(text))),
        "has_url": int(bool(_URL.search(text))),
        "n_questions": text.count("?"),
        "starts_imperative": int(bool(words) and words[0].lower().strip(".,:") in _IMPERATIVE),
        "non_ascii_ratio": sum(1 for ch in text if ord(ch) > 127) / n,
        "avg_word_len": float(np.mean([len(w) for w in words])) if words else 0.0,
    }
    prose = _FENCE.sub(" ", text)  # intents/style from natural language, not pasted code
    for k, rx in _INTENT_RE.items():
        f[f"int_{k}"] = int(bool(rx.search(prose)))
    for k, rx in _STYLE_RE.items():
        f[k] = int(bool(rx.search(prose)))
    return f


def strip_code(text: str) -> str:
    return _FENCE.sub(" codeblock ", text or "")


class PromptEmbedder:
    """TF-IDF (natural-language part of prompts) -> SVD -> KMeans 'prompt archetypes'."""

    def __init__(self, n_components: int = 20, n_clusters: int = 8, seed: int = 42):
        self.n_components, self.n_clusters, self.seed = n_components, n_clusters, seed

    def fit(self, texts):
        clean = [strip_code(t) for t in texts]
        n = len(clean)
        self.tfidf = TfidfVectorizer(max_features=6000, ngram_range=(1, 2), min_df=2 if n < 500 else 3,
                                     sublinear_tf=True, stop_words="english")
        X = self.tfidf.fit_transform(clean)
        k = max(2, min(self.n_components, X.shape[1] - 1, X.shape[0] - 1))
        self.svd = TruncatedSVD(k, random_state=self.seed)
        Z = normalize(self.svd.fit_transform(X))
        kc = max(2, min(self.n_clusters, n // 5 or 2))
        self.km = KMeans(kc, n_init=10, random_state=self.seed).fit(Z)
        labels = self.km.labels_
        terms = np.array(self.tfidf.get_feature_names_out())
        self.cluster_terms_ = {}
        for c in range(kc):
            mean = np.asarray(X[labels == c].mean(axis=0)).ravel()
            self.cluster_terms_[c] = list(terms[np.argsort(mean)[::-1][:8]])
        return self

    def transform(self, texts):
        X = self.tfidf.transform([strip_code(t) for t in texts])
        Z = normalize(self.svd.transform(X))
        return Z, self.km.predict(Z)
