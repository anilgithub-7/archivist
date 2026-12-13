# Retrieval

Retrieval is the whole product. A local 3B model cannot reason its way out of
bad context, so the only lever that matters is whether the right passage
reaches the prompt. Everything here exists to raise that probability, and every
claim below was measured against a running stack rather than assumed.

```
query
  ├─ dense  (FAISS or Qdrant, cosine)   top 40
  ├─ BM25   (in-process, numpy)         top 40
  └─ TF-IDF (in-process, numpy)         top 40
            │
            ▼  reciprocal rank fusion, weighted
         top 12
            │
            ▼  rerank: none | lexical | cross_encoder
         top 3-6  ──▶  prompt
```

---

## Why three retrievers

They fail in different places, and the failures are not correlated.

| Query | Dense | BM25 |
|---|---|---|
| `INV-20471` | poor — an ID has no semantics; the embedding lands near other invoice-ish text | exact, it is a rare term |
| "how do they handle merging rankings?" | finds the RRF passage with no shared words | poor — "merging rankings" appears nowhere |

Dense retrieval generalises and cannot match. Lexical retrieval matches and
cannot generalise. A system with only one of them has a predictable, permanent
blind spot — and with local documents full of invoice numbers, dates, ticket
IDs and proper nouns, the lexical blind spot is the one users hit first.

TF-IDF is kept alongside BM25 because the two disagree usefully: BM25
saturates term frequency and penalises long documents, TF-IDF does not. It
carries the lowest weight (`0.5`) because it is the weakest signal, not because
it is free.

### Measured, per retriever

```
query: "Argon2id password hashing"
  dense   → the security passage,  cosine 0.549
  bm25    → the security passage,  rank 1

query: "how are rankings merged?"
  dense   → the fusion passage,    cosine 0.738
  bm25    → nothing relevant       (no term overlap)

query: "INV-20471"
  bm25    → the invoice chunk, and only the invoice chunk
```

---

## Dense

Embeddings from Ollama `nomic-embed-text`, 768 dimensions.

Both vector backends store **L2-normalised** vectors and use inner product, so
the score is exact cosine similarity:

- **FAISS** — `IndexIDMap2(IndexFlatIP)`. Flat means exhaustive: no
  approximation, no recall loss, no training step. At the scale this runs at
  (thousands to low tens of thousands of chunks) an exhaustive scan is
  milliseconds, and an HNSW or IVF index would trade exact recall for speed
  that is not needed. `IndexIDMap2` allows deletion by id, which document
  deletion requires.
- **Qdrant** — one collection, filtered by a **payload-indexed** `notebook_id`.
  Without that index the filter is a post-scan, which degrades as notebooks
  multiply.

The two isolate notebooks differently, and the difference is the reason to
switch. **FAISS keeps one index file per notebook** (`{notebook_id}.faiss` plus
a JSON id map) — trivially correct, since a query physically cannot reach
another notebook's vectors, but it means a file per notebook on disk and a load
per query. **Qdrant keeps one collection** and isolates by filter, which is the
shape that scales. Either way, isolation is enforced in the store, not by the
caller remembering to pass a filter.

Verified: upsert 5 → 5 chunks, re-upsert the same 5 → still 5 (idempotent),
delete a document → 3. Re-ingesting a file does not duplicate its vectors.

Switch with one line:

```bash
VECTOR_BACKEND=faiss   # local file, zero services
VECTOR_BACKEND=qdrant  # a real service, with filters and persistence
```

---

## Lexical

BM25 and TF-IDF are implemented directly in numpy — roughly 180 lines
together — rather than pulled from a library. Two reasons: the maths is short
enough to read in one sitting, and the index has to be rebuilt from the same
chunk rows the dense index uses, which means it has to live inside the
application anyway.

**BM25**, `k1=1.5`, `b=0.75`:

```
score = Σ_t  IDF(t) · f(t,d)·(k1+1) / ( f(t,d) + k1·(1 − b + b·|d|/avgdl) )
IDF(t) = ln( 1 + (N − n_t + 0.5) / (n_t + 0.5) )
```

The `1 +` inside the log is not decoration. Robertson/Sparck-Jones IDF goes
**negative** for terms appearing in more than half the corpus, and a negative
contribution means a document is punished for containing a query term. In a
20-chunk notebook plenty of terms cross that line.

**TF-IDF** is cosine over `(1 + log tf) · idf` with smoothed IDF.

A 26-word stop list is applied. It is short on purpose: aggressive stop lists
destroy phrase queries, and BM25's IDF term already discounts common words.

### Staleness

The lexical index is in memory and rebuilt on demand. Staleness is detected by
comparing indexed chunk count against `SELECT count(*)` for the notebook — a
cheap query that catches ingestion and deletion both. This is the clearest
scaling limit in the system: it is correct and fast for a personal notebook,
and it is the wrong shape for a shared instance, where Tantivy or Postgres
full-text belongs instead.

---

## Fusion

Three ranked lists have to become one. Scores cannot be added: cosine lives in
`[-1, 1]`, BM25 is unbounded and corpus-dependent, TF-IDF is `[0, 1]`. Any
normalisation is a guess, and the guess changes with corpus size.

**Reciprocal Rank Fusion** avoids the problem by discarding scores and keeping
only ranks:

```
RRF(d) = Σ_r  w_r / (K + rank_r(d)),   K = 60
```

What this buys, concretely: a passage found by **two** retrievers at rank 1
beats a passage found by **one** retriever at rank 1. Agreement across
independent methods is a stronger signal than confidence within one.

Measured:

```
A: dense rank 1              → 0.040459
C: bm25 rank 1, tfidf rank 1 → 0.040463   ← wins
```

Margins are small by construction — that is RRF working. `K = 60` flattens the
curve so one retriever cannot dominate; its exact value is from the original
paper and is not sensitive.

Weights are configurable (`WEIGHT_DENSE=1.0`, `WEIGHT_BM25=1.0`,
`WEIGHT_TFIDF=0.5`). Setting a weight to `0` disables that retriever without
removing it from the trace, which makes ablation a config change.

---

## Reranking

Fusion ranks by *where* passages appeared, not by what they say. Reranking
reads the text.

| `RERANKER` | Cost | What it does |
|---|---|---|
| `none` | 0 | keeps fusion order |
| `lexical` | ~2 ms | heuristics over query/passage overlap — **default** |
| `cross_encoder` | ~300 ms + a model | `ms-marco-MiniLM-L-6-v2`, joint query–passage scoring |

The lexical reranker scores term coverage (0.50), exact phrase presence (0.15),
how early the match lands (0.10), term density (0.10), and the fusion prior
(0.15). Coverage dominates because a passage containing four of five query
terms is almost always better than one containing one term four times — which
is exactly the failure BM25's saturation leaves on the table.

Measured — the correct passage was 4th after fusion:

```
before rerank: rank 4
after  rerank: rank 1   (0.8875, next best 0.15)
```

The cross-encoder is better and is the right answer when a GPU is available,
but it loads ~90 MB and adds 300 ms on CPU, which on top of 50–80 s of
generation is real latency for a marginal gain at this corpus size. It is
wired, tested, and off by default.

---

## Chunking

512 tokens with 64 of overlap, split on paragraph boundaries, falling back to
sentences and then hard character splits for anything oversized. Page numbers
travel with every chunk, which is what makes citations resolvable.

Two bugs here were worth more than the feature.

**Budget overflow.** `estimate_tokens` is `max(words × 1.3, chars / 4)` — a
`max()` of two estimates, which is **not additive**. Summing per-unit estimates
let chunks drift to 328 tokens against a 256 budget. The fix is to measure the
joined text, never the sum of parts:

```python
def fits(entries) -> bool:
    return estimate_tokens(body_of(entries)) <= chunk_tokens
```

**Every chunk reported page 1.** The first fix introduced this, and it is the
worse bug: `page_from` was tracked by hand and only advanced when the buffer
emptied — which the carried-over overlap tail prevented. Every citation would
have pointed at page 1. Correct and confidently wrong is worse than wrong.

The fix was structural rather than another counter. Each buffered unit carries
its own page number and the range is derived from what is actually in the
chunk:

```python
buffer: list[tuple[str, int]] = []   # (text, page)
```

Verified on a real 4-page CV: 5 chunks at 512/64, **0 over budget**, pages 1–4
correctly attributed. Also clean at 256/48.

Inspect what retrieval actually sees:

```bash
curl localhost:8077/api/v1/notebooks/$NB/documents/$DOC/chunks \
  -H "Authorization: Bearer $TOKEN"
```

---

## Generation and citations

The prompt instructs the model to answer only from the numbered sources and to
mark every claim with `[n]`.

### Zero citations, and the fix

With `qwen2.5vl:3b` the first real run returned a correct answer and **not one
citation** — `grounded: false`. A vision model is weak at format compliance,
and an instruction describing a format is not the same as a demonstration of
it.

Adding a **one-shot example** to the prompt fixed it, and did more than that:

| | Before | After |
|---|---|---|
| Citations | 0 | present and correct |
| Completeness | company name only | company **and** dates |

The example seems to have taught the shape of a good answer, not just the
syntax of a marker.

### The leak the fix caused

The model then began echoing the scaffolding — `Sources:`, `Question:`,
`Answer:` — because the example contained those labels.

The first strip was a regex on the `Answer:` label, which removed the label and
left the echoed block above it. Two of five cases still leaked. The working
rule is positional: *take the text after the last `Answer:` label, but only if
what precedes it looks like scaffolding.* That last clause is what stops the
stripper truncating a legitimate answer containing the word "answer".

Seven unit cases pass, including that one.

### Markers that point nowhere

`count_invented_markers()` counts citations referring to sources that were
never supplied. They are dropped before the client sees them, and the count is
reported so a rising rate is visible rather than silent. In the UI, an
unmatched marker renders as faint plain text — never as a clickable link to
nothing.

### Refusal works

```
Q: "Does this CV mention Kubernetes or Terraform?"
A: "This CV does not mention any experience with Kubernetes or Terraform. [2]"
```

It cited the passage it checked. A grounded system that will not say "no" is
not grounded.

---

## Latency

Measured on CPU, 5-chunk notebook, `qwen2.5:3b-instruct`:

```
dense     533.1 ms   ← embedding the query, i.e. a model call
lexical    37.9 ms
fusion      0.1 ms
rerank      2.2 ms
hydrate     8.7 ms
──────────────────
total     582.0 ms

generation  50-80 s
```

Retrieval is ~1% of the wall clock, and nearly all of it is the query
embedding. **Optimising retrieval speed would be pointless.** Anything that
improves retrieval *quality* at the cost of milliseconds is free; anything that
speeds it up is invisible. That is why the cross-encoder's 300 ms is not the
reason it is off by default — the reason is model size.

The number worth attacking is generation, and the lever is hardware: a GPU
with vLLM, or a larger context-efficient model.

---

## Tuning

| Variable | Default | Raise it when |
|---|---|---|
| `CHUNK_TOKENS` | 512 | answers need more surrounding context |
| `CHUNK_OVERLAP` | 64 | facts are being split across chunk edges |
| `RETRIEVE_TOP_K` | 40 | recall is the problem — cheap, per retriever |
| `FUSION_TOP_K` | 12 | the reranker should see more candidates |
| `FINAL_TOP_K` | 3 | the answer is missing information that exists |
| `WEIGHT_BM25` | 1.0 | the corpus is full of IDs, codes, proper nouns |
| `WEIGHT_DENSE` | 1.0 | queries are paraphrases of the content |
| `RERANKER` | `lexical` | a GPU is available → `cross_encoder` |

Use `/search` to tune: it returns the full stage-by-stage trace with no
generation latency, so a knob change can be evaluated in under a second.

---

## Known failures

Observed in this session, unfixed, and recorded because they are the honest
state of the system:

1. **A few-shot example contaminated the answers.** The prompt's worked example
   used a university degree ("Bachelor of Science in Geology, University of
   Otago"). Asked *"what degree does he hold?"*, the model answered with the
   example's degree and university verbatim and cited a source that said
   nothing of the kind -- a confident, cited fabrication, which is the worst
   failure this system can produce. **Fixed** by replacing the example with
   inert subject matter (a valve's pressure rating) that nobody would ask
   about. The lesson generalises: a few-shot example teaches its *content* as
   readily as its format, so the content must be something no real question
   can collide with. **That last claim turned out to be wrong** -- a question
   *can* collide with the valve, and item 6 below is what happened when one
   did. Choosing inert content reduces the collision rate; it does not
   eliminate it.

2. **An overlap tail severed a record from its label.** Asked what degree the
   CV holds, the answer named the *high school* diploma. Three faults
   compounded, and all three are now fixed:

   - `normalise` destroyed the document's line structure. It joined any newline
     not preceded by punctuation -- but PDF extraction leaves a space before
     every newline, so the lookbehind never fired, and CV records end with no
     punctuation anyway. Page 2 arrived as one 2019-character run with **zero**
     newlines, from 34 in the raw extract. Line structure is content: a CV says
     what it means through layout.
   - Oversized paragraphs were cut by word count. They are now cut on line
     boundaries first, so no chunk opens partway through a record.
   - The overlap tail was a word-level slice. It now carries whole lines, and
     starts at a section heading when one falls inside it. Without that, the
     carried copy opened at "04/2022 / Kathford International College" while
     "Bachelor's in Electronics And Communication Engineering" stayed behind --
     and the partial copy **outranked** the complete one, being shorter and
     denser in the query's terms. There is now exactly one copy of each record.

   Measured before and after, same question, same model:

   | | Answer |
   |---|---|
   | Before | "a High School Diploma from Little Angels' College [2]" |
   | After | "a Bachelor's degree in Electronics and Communication Engineering [3]" |

   Chunk openings went from mid-record (`"04/2022"`) to section starts
   (`"ANIL THAPA"`, `"PROJECTS"`, `"RECOMMENDATIONS"`).

3. **A CV header outranked employment history** for "BACKEND DEVELOPER". The
   page-1 title block is a dense match for the role name; page 2 holds the
   actual job. Lexical matching cannot tell a label from a fact. A cross-encoder
   reads enough context to distinguish them.
4. **A degree question cited page 1 while education is on page 3**, at
   `FINAL_TOP_K=3`. The right passage was retrieved and fell outside the final
   window — a recall-at-k problem, fixed by raising `FINAL_TOP_K` at the cost of
   prompt length and latency.

5. **An absent concept was answered with the nearest present figure.** Asked
   *"what is the warranty period?"* about a document defining a 21-day loan
   period, `qwen2.5:3b-instruct` answered *"the warranty period for loans is 21
   days [1]"*. Asked for an *"insurance excess"* where the source set a 5-pound
   fine threshold, it produced *"the insurance excess ... is 5 pounds for any
   single item [1]"*. Both are real numbers, from a real source, under labels
   the source never used -- the citation makes the error look verified.

   The trigger is specifically a **semantically adjacent figure**, not an
   absent answer. The control case proves it: asked *"how many days of annual
   leave do staff get?"*, with nothing nearby to grab, the same model refused
   correctly. The prompt already said "if the sources lack the answer, say what
   is missing" and the model obeyed it whenever there was nothing to relabel.

   **Fixed** by a rule naming the mechanism -- answer only about the exact
   thing the question names, and never relabel a figure the sources give for
   something else. Four cases are now regression-tested against a live model in
   `tests/integration/test_llm_grounding.py`.

6. **The worked example still wins when the question is about its subject.**
   Asked *"what is the valve rated to, and how is it packed?"* against the
   archive-regulations fixture, the model replied *"The Kessel-9 valve is rated
   to 12 bar [1], and it ships in crates of forty [1]"* -- the example, verbatim,
   with a citation to a source about reading-room hours.

   Rewording did not help. Removing the quoted question from the example and
   restating it as a hypothetical changed nothing: the example is the only text
   in the entire prompt that mentions a valve, so a question about valves
   retrieves it. This is not a failure of instruction-following that a firmer
   instruction can fix.

   **Fixed mechanically** rather than by persuasion. `rests_on_the_example()`
   flags any answer containing the example's distinctive vocabulary when that
   vocabulary appears in **none** of the supplied sources; the answer is
   replaced and `example_leak` is set in telemetry. The asymmetry is what makes
   it safe -- a notebook that genuinely discusses the Kessel-9 valve has the
   token in its sources, so the check stays silent and a legitimate answer is
   never refused.

Three and four are the same underlying issue: with a small `k` and a small
model the ranking has to be right, because there is no room for the model to
recover from a near-miss. One and two are different in kind, and more
instructive -- in both, retrieval worked and the *answer* was still wrong, once
because the prompt taught the model a fact and once because a chunk boundary
took a label away from the record it belonged to.

Five and six belong with one and two: retrieval was correct every time and the
generation step was still wrong. Taken together they are the argument for
testing the prompt against a real model. All 182 of the other tests run against
a fake provider that returns a canned string, so every one of these four bugs
sat behind a fully green suite. The thirteen `llm`-marked tests exist because a
prompt is the only part of this system with no type signature, no exception on
misuse, and no way to fail loudly.

### Not implemented

- No OCR. A scanned PDF yields no text and the document fails with a message
  saying so, rather than ingesting as empty.
- No query rewriting or HyDE.
- No per-notebook BM25 parameter fitting.
- No evaluation set. Everything above is a measured observation on real
  documents, which is not the same as a benchmark — the `/search` trace exists
  so that one can be built.
