# Agentic RAG System Design — A Comparative Case Study

This repo is a hands-on tour of Retrieval-Augmented Generation (RAG) techniques,
built around one running example: an AI agent that answers questions about a
real (if small) Python codebase, [`sample_project/`](sample_project) — an
in-memory task-management application with auth, permissions, billing,
notifications, audit logging, and a recurring-task scheduler.

Each numbered script swaps out one part of the RAG pipeline — **chunking
strategy** or **retrieval strategy** — while keeping everything else
constant, so you can directly compare how each choice affects answer quality.
Every agent is built the same way: a LangChain `create_agent` with a single
`search_codebase` tool, instructed to always search before answering and to
cite specific files/functions.

## Quick start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # add your OPENAI_API_KEY
```

Run any agent demo (interactive REPL — ask questions, type `exit` to quit):

```bash
python 1_semanticrag.py --repo sample_project
python 3_semanticrag_ast.py --repo sample_project
python 5_lexicalrag.py --repo sample_project
python 6_hybridrag.py --repo sample_project --weights 0.5 0.5
```

> Scripts `1_semanticrag.py` and `3_semanticrag_ast.py` default `--repo` to a
> path one directory above the project root — pass `--repo sample_project`
> explicitly when running from the repo root.

Standalone teaching scripts (no agent, just printed output):

```bash
python 2_ast_demo.py     # how Python's ast module sees code
python 4_bm25.py         # BM25 scoring and the "lexical gap"
python 7_rag_metrics.py  # recall/precision/MRR/nDCG for a retriever
```

## The demos

| # | Script | What it shows |
|---|--------|----------------|
| 1 | `1_semanticrag.py` | Baseline **semantic RAG**: character-based chunking (`RecursiveCharacterTextSplitter`, 256 chars, 32 overlap) → OpenAI embeddings → Chroma vector store. |
| 2 | `2_ast_demo.py` | How Python's `ast` module parses code into a tree — the building block for AST-based chunking. |
| 3 | `3_semanticrag_ast.py` | **AST-based chunking**: one chunk per top-level class or function (whole body + docstring), instead of arbitrary character windows. |
| 4 | `4_bm25.py` | How BM25 (inverted index, TF, IDF, length normalization) ranks documents, and where it breaks down — the **lexical gap**. |
| 5 | `5_lexicalrag.py` | **Lexical RAG**: same character-based chunks as #1, but retrieved with BM25 (`rank_bm25`) instead of embeddings — no vector store at all. |
| 6 | `6_hybridrag.py` | **Hybrid RAG**: semantic + BM25 retrievers fused via `EnsembleRetriever` (Reciprocal Rank Fusion), with a tunable `--weights` blend. |
| 7 | `7_rag_metrics.py` | Standard retrieval metrics — recall@k, precision@k, MRR, hit rate, nDCG — evaluated against a hand-labeled "golden set" of queries. |

## Case study: same questions, four retrieval strategies

To compare strategies head-to-head, I asked the same three questions about
`sample_project/` to the agents in scripts 1, 3, 5, and 6. Each question was
picked to stress a different aspect of retrieval:

- **Q1** — tests whether a permission rule documented only in a function's
  *docstring* survives chunking.
- **Q2** — tests the **lexical gap**: the question's wording ("teammate",
  "handed off") doesn't match the code's wording ("assignee", "assigned").
- **Q3** — tests retrieval of an **exact identifier** (`check_task_limit`),
  which is the easiest case for any retriever.

| Strategy | Script | Chunks (of 13 files) | Q1: *"Can a regular member assign a task to another user, or is that admin-only?"* | Q2: *"If a teammate's work gets handed off to someone else, how do they find out?"* | Q3: *"What exception does check_task_limit raise, and when?"* |
|---|---|---|---|---|---|
| Semantic, char-chunked | `1_semanticrag.py` | 173 | ⚠️ Hedged — "may be admin-only, but not definitively stated" | ✅ Correct (found `on_task_assigned`) | ✅ Correct |
| Semantic, AST-chunked | `3_semanticrag_ast.py` | 28 | ✅ Correct & confident — quotes the `assign_task` docstring directly | ✅ Correct, most detailed | ✅ Correct |
| Lexical (BM25), char-chunked | `5_lexicalrag.py` | 173 | ❌ "I could not find that in the codebase" | ❌ "I could not find that in the codebase" | ✅ Correct |
| Hybrid (RRF 0.5/0.5), char-chunked | `6_hybridrag.py` | 173 | ❌ "I could not find that in the codebase" | ✅ Correct | ✅ Correct |

### What actually happened

**Q1 — the docstring question.** The answer ("admin only") lives entirely in
the docstring of `TaskService.assign_task`:

```python
def assign_task(self, token: str, task_id: int, assignee_id: int) -> Task:
    """
    Reassign a task to another user.
    Requires task:assign permission (admin only).
    ...
```

With **256-char chunking**, this docstring and the surrounding permission
logic get split across multiple ~256-character windows, mixed in with
unrelated fragments (`main.py` seed data, `database.py` helpers, etc.). The
embedding retriever (#1) pulled back fragments that *mention* assignment but
never the docstring itself, so the agent hedged. BM25 (#5) and hybrid (#6)
fared worse — their top-4 chunks were dominated by unrelated `auth.py` text,
and both gave up entirely.

With **AST-based chunking** (#3), the *entire* `TaskService` class — including
that docstring — is one chunk. The retriever returns it directly, and the
agent quotes the docstring verbatim. This is the single biggest quality
difference observed in this case study, and it's a chunking effect, not a
retrieval effect.

**Q2 — the lexical gap question.** This is the textbook case `4_bm25.py`
warns about: the query says "teammate" / "handed off", the code says
"assignee" / "on_task_assigned". BM25 (#5) matched on generic words like
"task" and "find" and returned irrelevant `auth.py`/`integrations` chunks —
it had no way to know "handed off" relates to `on_task_assigned`. Both
embedding-based retrievers (#1, #3) found the right chunk because
"hand off work to a teammate" and "assign a task to a user" are *close in
embedding space* even though they share almost no words. The hybrid retriever
(#6) also succeeded — its semantic half compensated for its lexical half.

**Q3 — the exact-identifier question.** Every strategy got this right. When
the query contains the literal function/exception name from the code
(`check_task_limit`, implicitly `BillingError`), BM25's exact term matching is
just as effective as embeddings — and far cheaper (no embedding calls at all).

### Takeaways — which strategy for which use case

| If your use case mostly involves... | Use | Because |
|---|---|---|
| Natural-language questions about *what code does* or *why* (contracts, permissions, design intent often live in docstrings/comments) | **AST-based chunking** (#3) | Keeps a function/class's signature, docstring, and body together as one retrievable unit — the single biggest lever for code Q&A quality. |
| Looking up a specific function, exception, error string, config key, or log message by name | **BM25 / lexical** (#5) | Exact-term matching is precise, fast, and needs no embedding API calls — ideal for "where is X defined / what raises Y" style queries. |
| A mix of conceptual ("how does X work") and exact-identifier queries, and you can't predict which | **Hybrid (RRF)** (#6) | Recovers most semantic-only misses on paraphrased queries while keeping BM25's precision on exact matches — but doesn't fix problems caused by bad chunking (see Q1). |
| General prose / documentation (not source code) | **Semantic, char-chunked** (#1) | Simple and effective when content doesn't have syntactic units worth preserving — most of this case study's char-chunking weaknesses are specific to *code*. |

**Bottom line**: chunking strategy mattered more than retrieval strategy for
this codebase. AST-based chunking won or tied on every query; the retrieval
method only became decisive once chunking had already destroyed the relevant
context (Q1) or the query's vocabulary diverged sharply from the code's (Q2).
The best production setup demonstrated implicitly here would combine
**AST-based chunking with hybrid retrieval** — not wired up in this repo, but
a natural next step.

## Metrics deep dive (`7_rag_metrics.py`)

This script runs a small "golden set" of 6 queries (with known-relevant
documents) against an `InMemoryVectorStore`, at `k ∈ {1, 3, 5}`:

| K | Mean Recall | Mean Precision | Mean MRR | Mean Hit Rate | Mean nDCG |
|---|---|---|---|---|---|
| 1 | 0.667 | 0.833 | 0.833 | 0.833 | 0.833 |
| 3 | 0.917 | 0.444 | 0.917 | 1.000 | 0.898 |
| 5 | 1.000 | 0.300 | 0.917 | 1.000 | 0.942 |

This is the classic **precision/recall trade-off** as `k` grows: recall climbs
toward 1.0 (you eventually retrieve every relevant doc), but precision falls
(an increasing share of retrieved docs are irrelevant noise that the LLM has
to filter out). The failure analysis at K=3 flags one query — *"How long do I
have to request a refund?"* — whose correct answer requires **two** documents
(`doc_1` and `doc_2`), but only `doc_1` was retrieved. This is a good example
of why single-document-per-answer assumptions break down for questions that
need information synthesized from multiple sources.

## Repo structure

```
sample_project/          # the "target codebase" the agents search
├── main.py               # wires every layer together + seed data
├── models.py             # User, Task, Priority, Status
├── database.py            # in-memory store
├── auth.py                 # registration, login, sessions
├── permissions.py          # role-based access control
├── billing.py               # plan tiers & task-creation limits
├── audit_log.py             # append-only audit trail
├── notifications.py        # email + Slack on task events
├── reports.py               # aggregated stats
├── scheduler.py             # recurring task templates
└── integrations/            # email + Slack client stubs

1_semanticrag.py     # semantic RAG, char-based chunking
2_ast_demo.py        # ast module walkthrough
3_semanticrag_ast.py # semantic RAG, AST-based chunking
4_bm25.py            # BM25 + lexical gap walkthrough
5_lexicalrag.py      # lexical (BM25) RAG
6_hybridrag.py       # hybrid (semantic + BM25) RAG
7_rag_metrics.py     # retrieval evaluation metrics
```

See [`CLAUDE.md`](CLAUDE.md) for more implementation-level notes.
