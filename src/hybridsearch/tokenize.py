"""Shared tokenizer: lowercase alphanumeric tokens, stopwords removed,
light suffix stemming. Both retrievers use identical preprocessing so
measured differences come from the method, not the tokenization."""

from __future__ import annotations

import re

_TOKEN_RE = re.compile(r"[a-z0-9]+")

STOPWORDS = frozenset(
    """
    a an the and or but if then else when at by for with about against
    between into through during before after above below to from up down
    in out on off over under again further once here there all any both
    each few more most other some such no nor not only own same so than
    too very can will just should now i me my we our you your he him his
    she her it its they them their what which who whom this that these
    those am is are was were be been being have has had having do does
    did doing would shall may might must how why where as of
    """.split()
)


def stem(token: str) -> str:
    """Very light suffix stemmer (not Porter). Strips common English
    inflections so 'invoices'/'invoice' and 'resetting'/'reset' meet.
    Deliberately conservative: short tokens are left alone."""
    if len(token) <= 3:
        return token
    # "invoices" -> "invoice" (plain -s), but "classes" -> "class",
    # "taxes" -> "tax" (-es after a sibilant).
    if token.endswith(("sses", "xes", "zes", "ches", "shes")) and len(token) > 4:
        return token[:-2]
    stripped_verb_suffix = False
    for suffix, repl in (
        ("ies", "y"),
        ("ing", ""),
        ("edly", ""),
        ("ed", ""),
        ("s", ""),
    ):
        if suffix == "s" and token.endswith("ss"):
            continue
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            token = token[: -len(suffix)] + repl
            stripped_verb_suffix = suffix in ("ing", "edly", "ed")
            break
    # Collapse a doubled final consonant left by -ing/-ed ("stopp" -> "stop").
    # Only then: "class" must not become "clas".
    if (
        stripped_verb_suffix
        and len(token) >= 4
        and token[-1] == token[-2]
        and token[-1] not in "aeiou"
    ):
        token = token[:-1]
    return token


def tokenize(text: str, *, remove_stopwords: bool = True, stemming: bool = True) -> list[str]:
    tokens = _TOKEN_RE.findall(text.lower())
    if remove_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS]
    if stemming:
        tokens = [stem(t) for t in tokens]
    return tokens
