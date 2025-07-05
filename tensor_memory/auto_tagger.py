"""
Auto-tagging and lambda-intent detection for Tenso-Metric.

Extracts keyword tags from text and detects persistent user
preferences/rules (lambda-worthy statements) via pattern matching.
Pure Python, no ML dependencies.
"""

from __future__ import annotations

import re
import string

STOPWORDS: set[str] = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an",
    "and", "any", "are", "aren", "arent", "as", "at", "be", "because",
    "been", "before", "being", "below", "between", "both", "but", "by",
    "can", "could", "couldn", "couldnt", "did", "didn", "didnt", "do",
    "does", "doesn", "doesnt", "doing", "don", "dont", "down", "during",
    "each", "few", "for", "from", "further", "get", "got", "had", "hadn",
    "has", "hasn", "have", "haven", "having", "her", "here", "hers",
    "herself", "him", "himself", "his", "how", "if", "in", "into", "is",
    "isn", "isnt", "it", "its", "itself", "just", "let", "like", "may",
    "might", "more", "most", "must", "mustn", "my", "myself", "no", "nor",
    "not", "now", "of", "off", "on", "once", "only", "or", "other", "our",
    "ours", "ourselves", "out", "over", "own", "same", "she", "should",
    "shouldn", "so", "some", "such", "than", "that", "the", "their",
    "theirs", "them", "themselves", "then", "there", "these", "they",
    "this", "those", "through", "to", "too", "under", "until", "up",
    "very", "was", "wasn", "we", "were", "weren", "what", "when", "where",
    "which", "while", "who", "whom", "why", "will", "with", "won", "would",
    "wouldn", "you", "your", "yours", "yourself", "yourselves",
}

DOMAIN_TERMS: set[str] = {
    # programming languages
    "python", "javascript", "typescript", "rust", "golang", "java", "ruby",
    "swift", "kotlin", "scala", "haskell", "clojure", "elixir", "perl",
    "lua", "bash", "powershell", "csharp", "cpp",
    # technical terms
    "api", "database", "server", "docker", "kubernetes", "linux", "nginx",
    "redis", "postgres", "mysql", "mongodb", "graphql", "webhook", "oauth",
    "jwt", "ssl", "tls", "dns", "http", "https", "tcp", "udp", "grpc",
    "websocket", "microservice", "frontend", "backend", "fullstack",
    "devops", "cicd", "terraform", "ansible", "prometheus", "grafana",
    "elasticsearch", "kafka", "rabbitmq", "celery", "cron", "systemd",
    "gpu", "cuda", "tensor", "embedding", "vector", "llm", "transformer",
    "neural", "pytorch", "tensorflow", "numpy", "pandas",
}

_PUNCT_TABLE = str.maketrans("", "", string.punctuation)


def extract_tags(text: str, max_tags: int = 5) -> list[str]:
    """Extract keyword tags from text via frequency + length scoring.

    No ML dependencies. Strips punctuation, removes stopwords,
    scores by frequency with a slight bonus for longer words
    and domain-specific terms.
    """
    cleaned = text.lower().translate(_PUNCT_TABLE)
    words = cleaned.split()
    words = [w for w in words if len(w) >= 3 and w not in STOPWORDS]

    freq: dict[str, int] = {}
    for w in words:
        freq[w] = freq.get(w, 0) + 1

    def _score(word: str) -> float:
        base = freq[word]
        length_bonus = min(len(word) / 12.0, 0.5)
        domain_bonus = 1.5 if word in DOMAIN_TERMS else 0.0
        return base + length_bonus + domain_bonus

    ranked = sorted(freq.keys(), key=_score, reverse=True)
    return ranked[:max_tags]


# Lambda-intent patterns.
# Each tuple: (compiled regex, trigger label, confidence boost).
# Patterns expect to match at the START of a sentence.
_LAMBDA_PATTERNS: list[tuple[re.Pattern[str], str, float]] = [
    (re.compile(r"remember\s+that\s+(.+)", re.IGNORECASE), "remember_that", 0.15),
    (re.compile(r"always\s+(.+)", re.IGNORECASE), "always", 0.20),
    (re.compile(r"never\s+(.+)", re.IGNORECASE), "never", 0.20),
    (re.compile(r"i\s+prefer\s+(.+)", re.IGNORECASE), "i_prefer", 0.10),
    (re.compile(r"i\s+like\s+(.+)", re.IGNORECASE), "i_like", 0.10),
    (re.compile(r"my\s+name\s+is\s+(.+)", re.IGNORECASE), "my_name_is", 0.15),
    (re.compile(r"when\s+i\s+ask\s+about\s+(.+)", re.IGNORECASE), "when_i_ask", 0.15),
    (re.compile(r"important:\s*(.+)", re.IGNORECASE), "important", 0.20),
    (re.compile(r"note:\s*(.+)", re.IGNORECASE), "note", 0.10),
    (re.compile(r"note\s+that\s+(.+)", re.IGNORECASE), "note_that", 0.10),
]

# Words that signal casual/narrative usage rather than a real directive.
# If the captured rule_text starts with one of these after "always" or "never",
# treat it as conversational noise.
_CASUAL_VERBS: set[str] = {
    "eat", "ate", "sleep", "slept", "wake", "woke", "drink", "drank",
    "walk", "walked", "run", "ran", "watch", "watched", "play", "played",
    "go", "went", "come", "came", "say", "said", "feel", "felt",
    "dream", "dreamed", "dreamt", "laugh", "laughed", "cry", "cried",
    "sing", "sang", "dance", "danced", "cook", "cooked", "sit", "sat",
    "stand", "stood", "talk", "talked", "read", "wore", "wear",
}

# Triggers where casual-verb filtering applies.
_CASUAL_FILTERED_TRIGGERS: set[str] = {"always", "never", "i_like"}


def _is_casual(rule_text: str, trigger: str) -> bool:
    """Return True if the matched rule_text looks like casual narrative."""
    if trigger not in _CASUAL_FILTERED_TRIGGERS:
        return False
    first_word = rule_text.strip().split()[0].lower() if rule_text.strip() else ""
    return first_word in _CASUAL_VERBS


def _split_sentences(text: str) -> list[str]:
    """Split text into sentences on . ! ? boundaries."""
    parts = re.split(r"[.!?]+", text)
    return [s.strip() for s in parts if s.strip()]


def detect_lambda_intent(text: str) -> dict | None:
    """Detect persistent-preference / rule statements in text.

    Scans each sentence for trigger phrases at the start.
    Returns the first match as ``{"rule_text": ..., "boost": ..., "trigger": ...}``
    or None if no lambda-intent is found.
    """
    sentences = _split_sentences(text)

    for sentence in sentences:
        for pattern, trigger, boost in _LAMBDA_PATTERNS:
            match = pattern.match(sentence)
            if match is None:
                continue
            rule_text = match.group(1).strip()
            if not rule_text:
                continue
            if _is_casual(rule_text, trigger):
                continue
            return {
                "rule_text": rule_text,
                "boost": boost,
                "trigger": trigger,
            }

    return None
