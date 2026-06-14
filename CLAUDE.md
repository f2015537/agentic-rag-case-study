# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

This is a learning/demo repository for agentic AI / RAG system design, structured as a numbered sequence of progressively more advanced RAG demos. It has two parts:

- Top-level numbered scripts (`1_semanticrag.py` ... `7_rag_metrics.py`) — each one is a standalone demo building on the concepts of the previous ones (chunking strategy, retrieval strategy, hybrid search, evaluation).
- `sample_project/` — a small, self-contained, in-memory Python task-management app that serves as the "target codebase" the RAG/agent scripts index and query.

## Setup & Commands

- Python 3.14 venv lives at `.venv`. Activate with `source .venv/bin/activate`.
- Install deps: `pip install -r requirements.txt`
- Scripts that call OpenAI require `OPENAI_API_KEY` in `.env` (loaded via `python-dotenv`).
- Run any RAG/agent demo, e.g.: `python 1_semanticrag.py` (interactive REPL — type a question, `exit`/`quit` to stop)
- Standalone teaching scripts (no agent, just print explanatory output): `python 2_ast_demo.py`, `python 4_bm25.py`, `python 7_rag_metrics.py`
- Run the sample app's seeded demo: `python sample_project/main.py`

There is no test suite, linter config, or build config in this repo (though `black` is in `requirements.txt`).

## Architecture

### sample_project/ — demo "target codebase"

A layered task-management app, wired together in `main.py`:

- `models.py` — dataclasses `User`, `Task`, plus `Priority`/`Status` enums.
- `database.py` — `Database`, an in-memory dict-based store (no real persistence).
- `auth.py` — `AuthService`: registration/login, session tokens, plaintext passwords (demo only, intentionally insecure).
- `permissions.py` — `PermissionPolicy`/`Role`: role-based ACL via the `ROLE_PERMISSIONS` dict (admin/member/viewer).
- `billing.py` — `BillingService`: plan tiers (FREE/PRO/ENTERPRISE) gate task-creation limits via `check_task_limit`.
- `audit_log.py` — `AuditLogger`: append-only in-memory audit trail (`AuditEventType` enum).
- `notifications.py` — `NotificationService`: dispatches email + Slack messages on task lifecycle events.
- `integrations/email_client.py`, `integrations/slack_webhook.py` — stubs that print to stdout instead of making real network calls.
- `task_service.py` — `TaskService`: the central business-logic layer. Every mutating method follows the same sequence — resolve user from token (`auth`) → permission check (`policy.require`) → billing check where relevant → db operation → audit record → notification dispatch. Follow this same order when adding new operations.
- `reports.py` — `ReportService`: aggregated stats across users/tasks, gated by `report:view` permission.
- `scheduler.py` — `TaskScheduler`: recurring task templates (`ScheduledTask`), materialized into real tasks via `tick()`, respecting billing limits.

Wiring order in `main.py`: `Database` → `AuthService` → `PermissionPolicy`/`BillingService`/`AuditLogger`/`NotificationService` → `TaskService`/`ReportService`/`TaskScheduler`.

### Top-level RAG/agent scripts

These scripts form a progressive series, each illustrating one RAG concept. The agent-based ones (1, 3, 5, 6) share the same shape: `load_codebase(repo_path)` reads every `.py` file under `sample_project/` into `Document`s, `chunk_code(docs)` splits them, a retriever is built over the chunks, `build_agent(retriever)` wraps it as a `search_codebase` tool on a `create_agent` LLM agent (system prompt: "always search before answering, cite file/function names, say 'I could not find that in the codebase' if nothing matches"), and `__main__` runs an interactive `agent.stream(...)` REPL.

- `1_semanticrag.py` — baseline semantic RAG: character-based chunking via `RecursiveCharacterTextSplitter.from_language(Language.PYTHON, chunk_size=256, chunk_overlap=32)`, embedded with OpenAI and stored in an in-memory `Chroma` vector store. Also contains a minimal standalone `create_agent` + dummy `get_weather` tool example near the top.
- `2_ast_demo.py` — standalone teaching script (no agent/RAG). Uses Python's `ast` module to parse small code snippets and pretty-print their AST (`ast.dump`), to build intuition before AST-based chunking is introduced.
- `3_semanticrag_ast.py` — same pipeline as #1, but `chunk_code` uses AST parsing instead of character splitting: each top-level `class` or module-level `function` becomes its own chunk (whole class including methods, or whole function), with `type`/`name` metadata. Uses `text-embedding-3-large` + `gpt-4o-mini`.
- `4_bm25.py` — standalone teaching script (no agent/RAG). Builds a tiny inverted index and walks through BM25 scoring (TF, IDF, length normalization) over 5 toy documents, then demonstrates the "lexical gap" — BM25 misses semantically-related-but-lexically-different queries (e.g. "generate bill" vs "create invoice"), motivating semantic search.
- `5_lexicalrag.py` — same pipeline as #1 but purely lexical: a custom `BM25Retriever` (`langchain_core.retrievers.BaseRetriever` subclass backed by `rank_bm25.BM25Okapi`) replaces the embedding-based retriever, no Chroma/OpenAIEmbeddings involved.
- `6_hybridrag.py` — combines the semantic retriever (from #1/#3) and the BM25 retriever (from #5) via `langchain_classic.retrievers.ensemble.EnsembleRetriever` (Reciprocal Rank Fusion). `--weights SEMANTIC LEXICAL` CLI flag (default `0.5 0.5`) controls the blend.
- `7_rag_metrics.py` — standalone evaluation script (no agent, no codebase indexing). Builds an `InMemoryVectorStore` over a small fixed corpus of support-doc snippets plus a "golden set" of queries with known-relevant doc IDs, then computes retrieval metrics — `recall@k`, `precision@k`, `mrr`, `hit_rate@k`, `ndcg@k` — across `k ∈ {1, 3, 5}`, plus a failure-analysis section showing which queries miss relevant docs at k=3.

**Known inconsistency**: the `--repo` default in `1_semanticrag.py` and `3_semanticrag_ast.py` is `Path(__file__).parent.parent / "sample_project"` (resolves one directory *above* the repo root — likely a bug), whereas `5_lexicalrag.py` and `6_hybridrag.py` correctly use `Path(__file__).parent / "sample_project"`. Pass `--repo sample_project` explicitly when running scripts 1 or 3 from the repo root.
