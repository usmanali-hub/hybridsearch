"""Dataset loading. Corpus and queries are JSON files in data/.

Queries are split into dev (data/queries_dev.json, used for tuning
alpha and RRF k) and test (data/queries_test.json, held out and
reported once with the tuned parameters). Tuning code only ever
receives the dev split; see evaluate.tune()."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[2] / "data"


@dataclass(frozen=True)
class Document:
    id: str
    title: str
    text: str

    @property
    def index_text(self) -> str:
        return f"{self.title}. {self.text}"


@dataclass(frozen=True)
class Query:
    id: str
    text: str
    gold: tuple[str, ...]
    qtype: str  # "lexical" or "paraphrase"


def load_corpus(path: Path | None = None) -> list[Document]:
    raw = json.loads((path or DATA_DIR / "corpus.json").read_text(encoding="utf-8"))
    docs = [Document(id=d["id"], title=d["title"], text=d["text"]) for d in raw]
    ids = [d.id for d in docs]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate document ids in corpus")
    return docs


def load_queries(split: str, path: Path | None = None) -> list[Query]:
    if split not in ("dev", "test"):
        raise ValueError(f"split must be 'dev' or 'test', got {split!r}")
    raw = json.loads(
        (path or DATA_DIR / f"queries_{split}.json").read_text(encoding="utf-8")
    )
    queries = [
        Query(id=q["id"], text=q["text"], gold=tuple(q["gold"]), qtype=q["type"])
        for q in raw
    ]
    for q in queries:
        if q.qtype not in ("lexical", "paraphrase"):
            raise ValueError(f"{q.id}: unknown query type {q.qtype!r}")
        if not q.gold:
            raise ValueError(f"{q.id}: gold set is empty")
    return queries


def validate(corpus: list[Document], *query_sets: list[Query]) -> None:
    doc_ids = {d.id for d in corpus}
    seen: set[str] = set()
    for queries in query_sets:
        for q in queries:
            if q.id in seen:
                raise ValueError(f"duplicate query id {q.id}")
            seen.add(q.id)
            missing = [g for g in q.gold if g not in doc_ids]
            if missing:
                raise ValueError(f"{q.id}: gold ids not in corpus: {missing}")
