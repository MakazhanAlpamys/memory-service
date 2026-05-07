# memory-service

A small, production-shaped memory service for an AI agent. Ingests
conversation turns, extracts structured knowledge with an LLM, persists it in
Postgres + pgvector, and answers `/recall` queries with hybrid retrieval and
budget-aware context assembly.

The service speaks the seven HTTP endpoints in the challenge contract,
persists across restarts via a Docker volume, and ships with a recall-quality
fixture you can iterate against.

**Repository:** https://github.com/MakazhanAlpamys/memory-service

---

## Quick start

```bash
git clone https://github.com/MakazhanAlpamys/memory-service.git
cd memory-service
cp .env.example .env       # fill in OPENAI_API_KEY (recommended; not strictly required)
docker compose up -d
until curl -sf http://localhost:8080/health; do sleep 1; done
```

The challenge smoke test should now pass:

```bash
curl -s http://localhost:8080/health | jq .

curl -X POST http://localhost:8080/turns \
 -H 'Content-Type: application/json' \
 -d '{"session_id":"smoke-1","user_id":"user-1","messages":[
       {"role":"user","content":"I just moved to Berlin from NYC last month. Loving it so far."},
       {"role":"assistant","content":"That sounds exciting!"}],
       "timestamp":"2026-03-15T10:30:00Z","metadata":{}}'

curl -X POST http://localhost:8080/recall \
 -H 'Content-Type: application/json' \
 -d '{"query":"Where does this user live?","session_id":"smoke-2","user_id":"user-1","max_tokens":512}'

curl http://localhost:8080/users/user-1/memories | jq .
```

---

## Architecture

```
                 ┌────────────────────────────────────────┐
                 │                FastAPI                 │
                 │  /turns  /recall  /search  /memories   │
                 └────────────┬───────────────────────────┘
                              │
            ┌─────────────────┼──────────────────────────────┐
            ▼                 ▼                              ▼
      ┌──────────┐    ┌─────────────────┐          ┌─────────────────┐
      │ Extract  │    │ Hybrid Retrieve │          │ Context Assemble│
      │ (LLM +   │    │ vec + BM25 +    │          │ Layer1 stable   │
      │  rules)  │    │ RRF + multi-hop │          │ Layer2 relevant │
      └────┬─────┘    └────────┬────────┘          │ Layer3 recent   │
           │                   │                   └────────┬────────┘
           │   embeddings      │                            │
           ▼                   ▼                            │
      ┌────────────────────────────────────────────────┐    │
      │          Postgres 16 + pgvector + tsvector     │ ◄──┘
      │  users · sessions · turns · memories(active)   │
      └────────────────────────────────────────────────┘
                          (named docker volume)
```

The service is a single FastAPI process. Postgres lives in a sidecar
container; data is mounted on a named volume (`memory_pg_data`) so
`docker compose down && up` preserves state.

### Backing store: Postgres 16 + pgvector

Why Postgres + pgvector over the alternatives:

* **One store covers four jobs** — relational scoping (per user / session),
  full-text BM25-style search via `tsvector` + GIN, vector search via
  pgvector HNSW, and JSONB for free-form metadata. No second database to
  keep consistent.
* **ACID for fact evolution.** Inserting a new memory and deactivating
  the prior one happen in a single transaction. A vector DB + a relational
  DB would race here.
* **Inspectable.** Reviewers can `psql` in and read `memories` directly.
* **Familiar ops.** Pre-built `pgvector/pgvector:pg16` image; volume
  persistence is a one-liner.

The alternative I weighed was SQLite + FTS5 + sqlite-vec — clever and
single-binary, but the reduced index quality (FTS5 BM25 is good but its
HNSW story is younger) and worse concurrency story didn't justify the
container-count savings.

### Extraction pipeline

`src/extract.py` does the work. The entrypoint is `extract(messages)`:

1. **LLM path (preferred).** A single chat-completions call with `temperature=0`,
   JSON mode, a fixed system prompt that lists the canonical keys
   (`employment`, `location`, `pet`, `allergy`, `diet`, ...) and a strict
   schema for the response. The LLM is asked to:
     * detect *implicit* facts ("walking Biscuit this morning" → `pet:biscuit`),
     * mark `supersedes_previous=True` when the user is changing their mind
       or stating a new value of an existing topic (job change, move),
     * mark `correction_of` for explicit corrections ("actually I meant…").
   Output is validated against `ExtractedMemory` Pydantic models; bad rows
   are dropped, not rejected.
2. **Rule-based fallback.** If no LLM key is configured (`LLM_PROVIDER=none`
   or empty key) the service degrades to a regex extractor — name, location,
   employment, occupation, pet, allergy, diet, family, preference, opinion,
   correction. Quality is much lower than the LLM path; the goal is to keep
   the smoke test green when no API key is available.

Each extracted memory carries:

| Field         | Purpose                                                 |
|---------------|---------------------------------------------------------|
| `type`        | `fact` / `preference` / `opinion` / `event`             |
| `key`         | Canonical topic — the supersession join key             |
| `subject`     | `user` (default), `user.dog`, `user.partner.Sam`, …     |
| `value`       | One-sentence factual statement, third-person            |
| `confidence`  | Float 0..1                                              |
| `supersedes_previous` | LLM-flagged hint to overwrite prior of same key |
| `correction_of` | Snippet being corrected, if any                       |

What the extractor **misses** (acknowledged tradeoff):

* Reasoning chains across multiple turns inside one `/turns` call — we
  only see the messages in this turn; cross-turn aggregation happens at
  recall time, not extraction time.
* Negations sometimes survive as positives in the rule-based fallback
  (`"I don't have a dog"` may still trip the pet regex). The LLM path
  handles this correctly.
* Highly metaphorical / sarcastic statements are noise to both paths.

### Recall strategy

`POST /recall` runs four retrieval channels concurrently, fuses with RRF,
expands via entity multi-hop, layers in always-on facts and recent session
context, and packs the result under `max_tokens`.

```
        /recall(query, user_id, session_id, max_tokens)
                          │
        ┌─────────────────┼──────────────────────────┐
        ▼                 ▼                          ▼
  vec(memories)     bm25(memories)              recent(session)
  vec(turns)        bm25(turns)                         │
        └──────────── RRF ────────────────────┐         │
                          │                   ▼         │
                          ▼              priority(keys) │
                   multi-hop(entities)  ◄───────────────┘
                          │
                          ▼
                   layer-budget pack → context, citations
```

#### Channel details

| Channel        | Source    | Score      | Notes                                  |
|----------------|-----------|------------|----------------------------------------|
| Vector / mem   | memories  | cosine     | only `active=TRUE`; HNSW index         |
| BM25 / mem     | memories  | ts_rank_cd | tolerant tsquery (prefix per token)    |
| Vector / turn  | turns     | cosine     | recall raw context the LLM still finds |
| BM25 / turn    | turns     | ts_rank_cd | catches keyword-y queries verbatim     |

RRF parameter `k=60` (Cormack et al.). Fusion ignores raw scores and uses
ranks only — robust to the wildly different score distributions of cosine
vs. ts_rank.

#### Multi-hop entity expansion

After top-5 fusion, we extract Capitalised tokens (proper-noun-ish
heuristics) from the result text, build a tsquery from them, and pull more
memories that name those entities. This is what lets the system answer
*"What city does the user with the dog named Biscuit live in?"* — Biscuit
isn't in the query but is in the seed result, and we hop to her owner's
location memory in step two.

#### Priority layer (always-on facts)

A direct query for active memories whose `key` is in
`high_priority_keys` (or starts with `pet:` / `family:` / `allergy:`).
These are always included up to ~30% of the budget *as long as the query
isn't off-topic* (see the next subsection). Their job is to give the
agent the user's stable profile every turn without depending on
retrieval to pull each fact out individually.

#### Noise-resistance gate

There's an explicit gate at the top of `recall.assemble`. If **all three**
of these are negative we short-circuit to empty context:

1. BM25 (with stemming + stopword filter) returns 0 hits across both the
   `memories` and `turns` tables for this user.
2. The query has no user-referential phrase — `I`, `me`, `my`, `the user`,
   `their`, `they`, `i'm`, etc.
3. The query shares no *meaningful* 3+ char token with any priority memory
   (stopwords like `the`, `user`, `now`, `right` are filtered first so a
   coincidental match on "the" doesn't keep an off-topic query alive).

This is the spec's "noise resistance" requirement: a query like *"what's
the weather in Tokyo right now?"* returns `{"context":"","citations":[]}`,
even though we have plenty of priority facts on file. Conversely
"any food allergies?" still finds the shellfish memory because `allergies`
BM25-matches `allergy:shellfish` via Porter stemming.

#### Context assembly under budget

Three layers, each with a budget slice:

| Layer | Header                                | Default slice  | Falls back to |
|-------|---------------------------------------|----------------|---------------|
| 1     | `## Known facts about this user`      | 30%            | Layer 2       |
| 2     | `## Relevant from prior conversations`| 50%            | Layer 3       |
| 3     | `## Recent context (this session)`    | 20%            | discarded     |

Within a layer we greedy-pack lines while respecting the slice. **Unused
slice spills downward** so a cold session (no priority facts yet) doesn't
waste 30% of the budget on whitespace.

The defended priority order: *current state of the user* (Layer 1) is
worth more to the agent's next response than *details from the most
recent thread* (Layer 3). When the user asks "what's their dog's name",
we want the dog's name first — even if a coincidentally-recent turn
happened to mention pets in passing.

### Fact evolution

Two layers of supersession:

1. **Hard supersession** — `fact`, `event`, and `preference` types with
   the same `(user_id, key, subject)` overwrite each other. The new row
   sets `supersedes = old.id`; the old row is `active=FALSE`. History
   is preserved and is visible in `/users/{user_id}/memories`.
2. **Soft supersession** — `opinion` types keep both old and new
   `active=TRUE`, chained via `supersedes`. `_stable_dedupe` in
   `recall.py` collapses them so only the latest enters context, but a
   reviewer reading `/users/.../memories` sees the full arc:
   `loves TS → TS generics annoying → TS fine for big projects`.

Detection of supersession is decided by:

* The LLM raising `supersedes_previous=True` when it sees a clear update.
* Rule fallback: any new `fact`/`event` with a key that already has an
  active row is considered an update (`supersession.is_superseding`).

### Tradeoffs

What I optimised for:

* **Sync correctness** — `/turns` is fully synchronous: extraction,
  embeddings, supersession, indexing, all done before the 201 returns.
  No background queue, no eventual consistency, no race conditions in the
  eval. The 60-second turn timeout in the contract is plenty.
* **Hybrid retrieval out of the box** — vector + BM25 + RRF + multi-hop
  beat vanilla cosine top-k decisively in my fixture (see CHANGELOG).
* **Inspectable memories** — `/users/{user_id}/memories` returns typed,
  versioned, supersession-linked rows.
* **Graceful degradation** — service still answers when no API key is
  configured, just with worse quality.

What I gave up:

* **Cross-user shared knowledge.** Two different users never share a
  memory store, even if they say the same thing. Out of scope for the
  challenge.
* **Cross-document reasoning at extraction time.** I don't run a global
  reflection pass over the user's *entire* history when ingesting. The
  recall pipeline does the heavy lifting at query time instead — easier
  to reason about, easier to swap the model.
* **Heavy reranking.** I tried adding an LLM cross-encoder rerank on top
  of RRF but the latency hit (~700ms) wasn't justified by the recall
  improvement on my fixture. Documented in CHANGELOG v3.
* **Streaming / async.** Single uvicorn worker; a real production deploy
  would scale out, but the eval runs one container.

### Failure modes

| Scenario                  | Behaviour                                            |
|---------------------------|------------------------------------------------------|
| No API key                | Falls back to regex extraction + hash embeddings; service stays up. |
| LLM rate-limited          | `chat_json` retries twice with exp backoff, then returns `None` and the rule fallback runs. |
| LLM returns invalid JSON  | Parser recovers fenced JSON, brace-balanced JSON, or returns `None`. |
| Postgres slow / restart   | `/turns` waits up to its connection timeout, then 500s. The volume preserves state on restart. |
| Empty store, cold session | `/recall` returns `{"context":"","citations":[]}` with 200 — never errors. |
| Malformed JSON request    | FastAPI 4xx with a JSON body, not 5xx. |
| Unicode / emoji           | Stored verbatim; `to_tsvector('english', ...)` ignores non-ASCII gracefully. |
| Oversized payload         | Embedding step truncates implicitly via the model's input limit; the pipeline still completes. |

### Running the tests

The full suite expects a live service:

```bash
docker compose up -d
until curl -sf http://localhost:8080/health; do sleep 1; done
pip install pytest httpx
pytest -q
```

Pure unit tests (extractor regex coverage) skip the HTTP-bound tests when
the service isn't reachable, so `pytest -q tests/test_unit_extract.py`
works without docker.

The recall-quality test (`tests/test_recall_quality.py`) ingests
`fixtures/conversations.json` for a fresh user and probes ten queries —
including a multi-hop and a noise-resistance probe. It enforces a 70%
pass-rate floor; the LLM path scores **10/10 = 100%** with
`gpt-4o-mini` + `text-embedding-3-small`.

### File map

```
src/
├── app.py        FastAPI app + middleware + routes
├── config.py     Settings (env-driven)
├── db.py         asyncpg pool, schema, vector ↔ text adapters
├── extract.py    LLM + rule extraction
├── llm.py        OpenAI / Anthropic / fallback wrappers
├── recall.py     Layered context assembly under token budget
├── retrieve.py   Hybrid retrieval (vec + bm25 + RRF + multi-hop)
├── schemas.py    Pydantic request/response/internal models
├── service.py    Top-level orchestration glue
├── store.py      All SQL touching memories / turns / users
├── supersession.py  Fact-evolution rules
└── tokens.py     tiktoken-backed counter with fallback
```

### Environment / API keys

`.env.example` lists every variable. The eval can run with any of:

* `LLM_PROVIDER=openai` + `OPENAI_API_KEY` — extraction via `gpt-4o-mini`,
  embeddings via `text-embedding-3-small` (default).
* `LLM_PROVIDER=anthropic` + `ANTHROPIC_API_KEY` — extraction only;
  embeddings still go through the OpenAI account if `OPENAI_API_KEY`
  is set, otherwise hash-embed fallback.
* No key — full degraded mode, useful for `docker compose up` smoke
  tests on machines without internet.

`MEMORY_AUTH_TOKEN` is optional — when set, every endpoint except
`/health` requires `Authorization: Bearer <token>`.

---

## Originality

The hybrid retrieval, supersession schema, and three-layer context
assembly are designed for this challenge. I read the public mem0 and
honcho designs for inspiration but did not lift their API shapes or
internal data models. The closest similar idea — RRF for hybrid retrieval —
is from the IR literature (Cormack et al. 2009), not borrowed from a
specific memory project.
