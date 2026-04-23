

import re
import math
import string
from collections import Counter, defaultdict

# ── Lexicons ───────────────────────────────────────────────────────────────────
POSITIVE = {
    "excellent","great","happy","productive","smooth","bonus","better","love",
    "amazing","fantastic","good","wonderful","pleased","satisfied","cheerful",
    "awesome","efficient","helpful","friendly","improve","fair","respect",
    "reward","quick","safe","earn","profit","reliable","flexible",
}
NEGATIVE = {
    "bad","rude","frustrating","slow","tired","crashing","traffic","nightmare",
    "useless","terrible","awful","hate","angry","exhausted","annoying",
    "horrible","worst","poor","disappointed","stressed","unfair","broken",
    "deactivated","cheat","exploit","dangerous","overwork","insecure","chaotic",
    "unpredictable","opaque","unclear","confusing","manipulate","delay","late",
}
NEGATORS = {"not","never","no","cannot","cant","wont","doesnt","isnt","hardly","barely"}

STOP_WORDS = {
    "i","me","my","we","our","you","he","she","it","they","them","the","a","an",
    "and","or","but","in","on","at","to","for","of","with","is","was","are","be",
    "been","this","that","have","has","do","did","will","would","could","should",
    "just","so","as","if","by","from","up","out","about","into","then","than",
    "some","all","there","their","what","which","who","when","where","how",
    "more","also","very","still","even","well","back","get","go","make","know",
    "see","one","its","your","his","her","can","said","had","am","were",
}

# Theme keyword groups for topic modelling
THEMES = {
    "Algorithmic Fairness": ["fair","unfair","algorithm","opaque","unclear","transparent","bias"],
    "Income & Pay":         ["pay","earn","wage","income","money","bonus","tip","fare","profit"],
    "Working Hours":        ["hours","overtime","overwork","schedule","shift","long","tired","exhausted"],
    "Platform Treatment":   ["deactivated","rude","respect","treat","ignore","exploit","support"],
    "Safety & Conditions":  ["safe","dangerous","traffic","accident","road","risk","chaotic"],
}

_CLEAN_RE = re.compile(r"http\S+|[^a-zA-Z\s']")


# ── Public API ─────────────────────────────────────────────────────────────────

def sentiment_analysis(df) -> dict:
    texts = [str(t).strip() for t in df["feedback"] if str(t).strip()]

    if not texts:
        return _empty()

    # Tokenise and lemmatise all texts once
    tokenised = [_tokenise(t) for t in texts]

    # TF-IDF
    tfidf_scores = _compute_tfidf(tokenised)

    # Classify each document
    pos = neg = neu = 0
    feedback_logs = []
    theme_hits = Counter()

    for i, (original, tokens) in enumerate(zip(texts, tokenised)):
        score, conf = _classify(tokens)

        if score > 0:
            label = "Positive"; pos += 1
        elif score < 0:
            label = "Negative"; neg += 1
        else:
            label = "Neutral";  neu += 1

        # Theme detection
        for theme, keywords in THEMES.items():
            if any(k in tokens for k in keywords):
                theme_hits[theme] += 1

        if i < 15:   # keep top 15 for UI
            feedback_logs.append({
                "text":  original[:200],
                "score": label,
                "conf":  conf,
            })

    total = pos + neg + neu
    mood = "Balanced"
    if pos > neg: mood = "Optimistic 😊"
    elif neg > pos: mood = "Stressed 😟"

    # Top TF-IDF keywords (top 20, exclude stop words)
    top_keywords = [
        {"word": w, "score": round(s, 3)}
        for w, s in sorted(tfidf_scores.items(), key=lambda x: -x[1])[:20]
        if w not in STOP_WORDS and len(w) > 3
    ]

    # Theme distribution for chart
    theme_labels  = list(THEMES.keys())
    theme_counts  = [theme_hits.get(t, 0) for t in theme_labels]

    return {
        "Positive":      pos,
        "Negative":      neg,
        "Neutral":       neu,
        "total":         total,
        "mood":          mood,
        "logs":          feedback_logs,
        "top_keywords":  top_keywords,
        "theme_labels":  theme_labels,
        "theme_counts":  theme_counts,
    }


# ── NLP Pipeline ───────────────────────────────────────────────────────────────

def _tokenise(text: str) -> list[str]:
    """Clean, tokenise, remove stop-words, and lemmatise."""
    cleaned = _CLEAN_RE.sub(" ", text.lower())
    tokens = cleaned.split()
    tokens = [_lemmatise(t) for t in tokens if t not in STOP_WORDS and len(t) > 2]
    return tokens


def _lemmatise(word: str) -> str:
    """Simple suffix-stripping lemmatiser (rule-based, no corpus needed)."""
    suffixes = ["ing","tion","ness","ful","less","ed","er","est","ly","ies","ied"]
    for sfx in suffixes:
        if word.endswith(sfx) and len(word) - len(sfx) >= 3:
            return word[: -len(sfx)]
    return word


def _compute_tfidf(tokenised: list[list[str]]) -> dict[str, float]:
    """Compute mean TF-IDF score per term across all documents."""
    N = len(tokenised)
    df_counts: dict[str, int] = defaultdict(int)
    for tokens in tokenised:
        for w in set(tokens):
            df_counts[w] += 1

    tfidf_sum: dict[str, float] = defaultdict(float)
    for tokens in tokenised:
        tf = Counter(tokens)
        total = len(tokens) or 1
        for w, cnt in tf.items():
            idf = math.log((N + 1) / (df_counts[w] + 1)) + 1
            tfidf_sum[w] += (cnt / total) * idf

    return {w: v / N for w, v in tfidf_sum.items()}


def _classify(tokens: list[str]) -> tuple[int, str]:
    """Score a tokenised document. Returns (polarity_score, confidence_label)."""
    score = 0
    for i, word in enumerate(tokens):
        polarity = 0
        if word in POSITIVE:   polarity =  1
        elif word in NEGATIVE: polarity = -1
        if polarity:
            preceding = tokens[max(0, i-2): i]
            if any(n in preceding for n in NEGATORS):
                polarity *= -1
            score += polarity

    if abs(score) >= 3:   conf = "High"
    elif abs(score) >= 1: conf = "Medium"
    else:                 conf = "Low"
    return score, conf


def _empty():
    return {
        "Positive":0,"Negative":0,"Neutral":0,"total":0,"mood":"N/A",
        "logs":[],"top_keywords":[],"theme_labels":[],"theme_counts":[],
    }
