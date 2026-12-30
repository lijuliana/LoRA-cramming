"""Language of a generated answer. py3langid when installed, stopword counts otherwise."""

STOP = {
    "es": {"el", "los", "las", "es", "y", "una", "que", "por", "para", "con", "del", "se", "en", "un", "respuesta"},
    "fr": {
        "le",
        "les",
        "est",
        "et",
        "une",
        "que",
        "pour",
        "avec",
        "du",
        "des",
        "il",
        "vous",
        "dans",
        "un",
        "réponse",
        "capitale",
    },
    "en": {"the", "is", "and", "a", "to", "of", "that", "it", "you", "in", "for", "are", "with", "answer"},
}
try:
    import py3langid
except ImportError:
    py3langid = None


def detect(text):
    if py3langid and len(text) >= 20:
        l = py3langid.classify(text)[0]
        return l if l in STOP else "?"
    w = text.lower().replace(".", " ").replace(",", " ").replace("'", " ").split()
    n = {k: sum(t in v for t in w) for k, v in STOP.items()}
    best = max(n, key=n.get)
    return best if n[best] and list(n.values()).count(n[best]) == 1 else "?"
