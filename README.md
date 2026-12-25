# hybridsearch

BM25 plus dense retrieval, tuned on a dev split and measured once on held-out queries — and on this corpus, tuning says don't fuse.

hybridsearch implements BM25 and a dense retriever (TF-IDF + truncated
SVD, i.e. latent semantic analysis) from scratch in pure Python
stdlib, then fuses them two ways: weighted score fusion
(`alpha * BM25 + (1-alpha) * dense` after per-query min-max
normalization) and Reciprocal Rank Fusion (RRF). The point is not the
fusion code, which is a few lines. The point is the protocol: `alpha`
and RRF's `k` are chosen on a dev query set, the test set is touched
once with those frozen parameters, and every method is reported next
to baselines (BM25 only, dense only, naive substring) with per
query-type breakdowns. On this dataset the honest result is that
fusion does not beat BM25 — dev tuning pushes `alpha` all the way to
1.00, which is BM25 alone — and the repo shows exactly where and why.

## Dataset

- **64 documents** (`data/corpus.json`): short help-center pages for a
  fictional SaaS product with a hardware line — billing, account
  security, workspace admin, data import/export, integrations,
  product features, devices, legal/compliance. Documents inside a
  topic cluster deliberately share vocabulary (invoices / refunds /
  payment methods / failed payments), so ranking has to discriminate,
  not just match a keyword.
- **48 labelled queries**, split before any tuning:
  - **Dev: 24 queries** (`data/queries_dev.json`) — 12 lexical
    (share distinctive words with the gold document), 12 paraphrase
    (avoid the document's wording). Used only to choose `alpha` and
    RRF `k`.
  - **Test: 24 queries** (`data/queries_test.json`) — 12 lexical,
    12 paraphrase. Held out; evaluated once with the tuned parameters.
  - One gold document per query.

Honest limits: the corpus is small and author-written, one author
wrote documents and queries, and 24 test queries give wide confidence
intervals — one query is 0.042 of recall@1. Treat the numbers as a
method-comparison signal on this set with a clean tuning protocol,
not as a production estimate.

## Tuning (dev split only)

Selection metric: dev MRR, ties broken by dev recall@5, then the
smaller parameter. `alpha` is the weight on BM25, so `alpha=0` is
dense only and `alpha=1` is BM25 only. Full 0.05-step grid:
`python -m hybridsearch tune`.

| alpha | recall@1 | recall@3 | recall@5 | MRR | nDCG@5 |
| --- | --- | --- | --- | --- | --- |
| 0.00 (dense) | 0.833 | 0.833 | 0.958 | 0.868 | 0.887 |
| 0.10 | 0.833 | 0.875 | 0.958 | 0.871 | 0.890 |
| 0.20 | 0.792 | 0.917 | 0.958 | 0.847 | 0.872 |
| 0.30 | 0.792 | 0.917 | 0.958 | 0.847 | 0.872 |
| 0.40 | 0.792 | 0.917 | 0.958 | 0.854 | 0.878 |
| 0.50 | 0.833 | 0.917 | 0.958 | 0.875 | 0.893 |
| 0.60 | 0.833 | 0.917 | 0.958 | 0.882 | 0.898 |
| 0.70 | 0.833 | 0.917 | 0.958 | 0.882 | 0.898 |
| 0.80 | 0.833 | 0.875 | 0.958 | 0.878 | 0.896 |
| 0.90 | 0.833 | 0.875 | 0.958 | 0.876 | 0.894 |
| 1.00 (BM25) | 0.875 | 0.875 | 0.917 | 0.892 | 0.893 |

| RRF k | recall@1 | recall@3 | recall@5 | MRR | nDCG@5 |
| --- | --- | --- | --- | --- | --- |
| 1 | 0.833 | 0.917 | 0.958 | 0.881 | 0.898 |
| 5 | 0.833 | 0.917 | 0.958 | 0.881 | 0.898 |
| 10 | 0.833 | 0.875 | 0.958 | 0.878 | 0.896 |
| 20 | 0.833 | 0.875 | 0.958 | 0.878 | 0.896 |
| 30 | 0.833 | 0.875 | 0.958 | 0.878 | 0.896 |
| 60 | 0.833 | 0.875 | 0.958 | 0.878 | 0.896 |
| 100 | 0.833 | 0.875 | 0.958 | 0.878 | 0.896 |

**Chosen: alpha = 1.00, RRF k = 1.** The dev curve is the story:
every interior alpha trades recall@1 away (0.875 → 0.833 or worse)
for recall@5 (0.917 → 0.958). If the downstream consumer reads the
top result, BM25 alone wins on dev; if it reads five (a RAG context
window, say), alpha around 0.55–0.70 or RRF buys one more dev query
in the top 5 at the cost of the top rank. The selection metric (MRR)
encodes the first preference, so tuning lands on pure BM25. A
different selection metric would legitimately choose differently —
which is why the metric is stated before the numbers.

## Results (held-out test split, tuned parameters)

Measured with `python -m hybridsearch evaluate`. Latency is per query
over the 64-document corpus (20 repeats after warm-up; absolute
values vary by machine, ratios are the signal). Fusion latency
includes both retrievers, as a caller would pay it — including
weighted fusion at alpha=1.00, which still computes the dense scores
it then ignores.

| Method | recall@1 | recall@3 | recall@5 | MRR | nDCG@5 | mean ms | p95 ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| substring (baseline) | 0.917 | 0.958 | 0.958 | 0.940 | 0.943 | 0.262 | 0.349 |
| bm25 | 0.917 | 0.958 | 1.000 | 0.939 | 0.954 | 0.104 | 0.147 |
| dense (LSA) | 0.917 | 0.958 | 1.000 | 0.948 | 0.961 | 1.456 | 1.627 |
| weighted (alpha=1.00) | 0.917 | 0.958 | 1.000 | 0.939 | 0.954 | 1.610 | 1.690 |
| rrf (k=1) | 0.917 | 0.958 | 1.000 | 0.948 | 0.961 | 1.661 | 1.769 |

Per query type (test):

| Split | Method | recall@1 | recall@3 | recall@5 | MRR | nDCG@5 |
| --- | --- | --- | --- | --- | --- | --- |
| lexical (12) | substring | 0.917 | 1.000 | 1.000 | 0.958 | 0.969 |
| lexical (12) | bm25 / dense / weighted / rrf | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| paraphrase (12) | substring | 0.917 | 0.917 | 0.917 | 0.923 | 0.917 |
| paraphrase (12) | bm25 | 0.833 | 0.917 | 1.000 | 0.878 | 0.907 |
| paraphrase (12) | dense | 0.833 | 0.917 | 1.000 | 0.896 | 0.922 |
| paraphrase (12) | weighted (alpha=1.00) | 0.833 | 0.917 | 1.000 | 0.878 | 0.907 |
| paraphrase (12) | rrf (k=1) | 0.833 | 0.917 | 1.000 | 0.896 | 0.922 |

What the numbers say, including where fusion loses:

- **On test, everything ties at recall@1 (0.917)** and dense/RRF edge
  MRR by 0.009 over BM25 — a fraction of one query. Nothing here
  justifies fusion complexity on quality alone; BM25 does it at
  roughly 1/14th the dense latency.
- **Fusion hurt on dev, measurably.** BM25 is the stronger retriever
  there (dev paraphrase recall@1: BM25 0.750 vs dense 0.667), and
  blending in the weaker one at alpha=0.50 dropped dev MRR from
  0.892 to 0.875. RRF, which cannot down-weight a retriever, landed
  at 0.881 — better than the 50/50 blend, still below BM25 alone.
  This is the standard failure mode: fusion helps when retrievers
  are comparably strong and make different mistakes; it dilutes
  when one is clearly stronger.
- **The naive substring baseline is embarrassingly strong** (test
  MRR 0.940, dev MRR 0.905 — best on dev). On short documents with
  distinctive vocabulary, counting matching words is hard to beat,
  and it even wins test paraphrase recall@1 (0.917 vs 0.833). Its
  weakness is recall@5: when it misses, it misses completely
  (test recall@5 0.958 vs 1.000 for everything else).
- **Dense rescues specific BM25 failures but creates its own.**
  Dev D18 "My device stopped working because of a factory fault,
  will you fix it for free?" → warranty ranked 12th by BM25, 1st by
  dense, 3rd by RRF — and 12th by the tuned weighted fusion, because
  alpha=1.00 throws the rescue away. The mirror image is D23
  (security-compliance): BM25 1st, dense 4th, RRF demotes it to 2nd.
- **Shared failures are vocabulary gaps.** D21 "I want a copy of
  everything in the workspace to take elsewhere" → export-data
  ranked 13th–14th by every method; D16 "proof of payment for our
  accountant" → invoices-download 4th everywhere; test T17 "data
  kept in Europe" → data-residency 4th–5th (substring: 14th). No
  amount of fusion fixes a query whose words appear in no relevant
  document; that is what a trained embedding model would have to
  prove it can do, against these baselines.

## Failure modes

- **Small author-written corpus.** 64 documents, 48 queries, one
  author. Rankings and the tuned alpha could flip on another
  author's phrasing; alpha=1.00 is a finding about this set, not a
  law. The protocol (dev tuning, held-out test, baselines) is the
  transferable part.
- **The dense model is not a neural embedding.** It is TF-IDF +
  truncated SVD (LSA) with 20 components, fit on the corpus itself.
  With 64 documents the co-occurrence signal is thin, which is
  exactly why dense trails BM25 on dev paraphrases. Do not read
  these numbers as evidence about hosted embedding models.
- **Paraphrase ceiling.** Paraphrases that share no bridge vocabulary
  with the gold document (D21, D16) are unreachable for both
  retrievers; fusion of two misses is still a miss.
- **Fusion dilutes a stronger retriever** (dev alpha curve above),
  and RRF cannot express "trust BM25 more" at all — its only knob,
  k, barely moved dev MRR (0.878–0.881 across k=1…100).
- **Min-max normalization is outlier-sensitive.** One document with
  a very high BM25 score compresses every other document's
  normalized score toward 0, silently changing the effective alpha
  per query. RRF avoids score scales but pays for it in blindness.
- **Latency and build cost.** Dense query latency is ~14x BM25 here
  (pure-Python cosine over 64 docs; both are linear scans with no
  inverted index or ANN). Index build is dominated by the SVD power
  iteration: about 5 s for this corpus on the measuring machine.
  Neither scales as-is beyond toy corpora.
- **English-only light stemming.** The suffix stemmer is a handful
  of rules, not Porter; irregular forms ("bought"/"buy") never meet.

## Design decisions

- **Dense = LSA, not hashing character n-grams.** Character
  n-grams are a morphological signal that overlaps what BM25
  already captures (shared substrings) and cannot bridge a synonym
  gap. LSA at least has a mechanism for synonymy — terms with
  similar neighbours land near each other — even if 64 documents
  make that mechanism weak. The weakness is measured, not hidden.
- **SVD from scratch**: power iteration with implicit deflation over
  the sparse TF-IDF matrix (sublinear tf, smoothed idf, L2-normalized
  rows), deterministic seed, 20 components. Document vectors are
  rows of U·Sigma; queries fold in as q·V. No numpy, no sklearn —
  stdlib only, so every number is inspectable.
- **BM25 from scratch** (k1=1.5, b=0.75, non-negative IDF variant),
  verified against a hand-computed score in the tests.
- **Identical preprocessing for both retrievers** (lowercase
  alphanumeric tokens, stopword removal, light stemming), so
  differences come from the method, not tokenization. The substring
  baseline deliberately does not stem — it is the naive thing a
  team might already have.
- **Tuning never touches test.** `tune()` receives only dev queries;
  the CLI loads test only inside `evaluate`, after parameters are
  frozen. The split is by file, so leakage would be visible in a diff.
- **Ties break by corpus order** everywhere, keeping rankings
  deterministic and reproducible.

## How to run

No dependencies; Python 3.11+.

```bash
cd hybridsearch
PYTHONPATH=src python3 -m hybridsearch tune       # dev grid search
PYTHONPATH=src python3 -m hybridsearch evaluate   # tune on dev, report test
PYTHONPATH=src python3 -m hybridsearch search "I forgot the secret I use to sign in"
PYTHONPATH=src python3 -m hybridsearch search "refund" --method rrf --top-k 3
PYTHONPATH=src python3 -m unittest discover -s tests
```

`evaluate --json` prints the same results as JSON for scripting.

## Layout

```
data/corpus.json         64 documents
data/queries_dev.json    24 dev queries (tuning)
data/queries_test.json   24 held-out test queries
src/hybridsearch/
  tokenize.py   shared tokenizer + light stemmer
  bm25.py       BM25 from scratch
  dense.py      TF-IDF + truncated SVD (power iteration, deflation)
  fusion.py     weighted fusion + RRF
  metrics.py    recall@k, MRR, nDCG@k
  engine.py     HybridSearch, evaluate(), tune()
  data.py       dataset loading/validation
  cli.py        search / tune / evaluate
tests/          68 unittest tests
```

## License

MIT. See `LICENSE`.
