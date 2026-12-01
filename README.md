# Creative Copilot

A chat agent for marketing teams, built on **LangGraph**. It answers questions from two sources in the same conversation:

1. **Stored data** - a synthetic table of ad performance (48 ads, PKR) in SQLite.
2. **Uploaded material** - PDF / text documents (brand guides, briefs, notes) and, optionally, **videos**, processed in the background and cited back to the page, line range or timestamp they came from.

Every chat turn and every upload is traced (LLM calls, tool calls, graph nodes, tokens, latency, cost) and the traces can be opened in the UI.

| Requirement | Where |
|---|---|
| 1. LangGraph agent, multi-turn, survives restart | `app/agent/graph.py` - SQLite checkpointer (`data/checkpoints.db`) |
| 2. Uploads, background processing, status, citations | `app/api.py`, `app/ingestion/`, `app/retrieval.py` |
| 3. Seeded DB (48 ads), numbers computed not estimated | `app/seed.py`, `app/ads.py` (SQL), tool `query_ads` |
| 4. Observability + eval set + runner | `app/tracing.py`, trace viewer in UI, `evals/` |
| 5. Minimal UI | `static/index.html` (single file, no build step) |
| 6. One command | `make up` (`docker compose up --build`) |
| Nice to have | **Video ingestion**, cost per conversation in UI, tests (CI-ready eval runner) |

---

## Quick start

```bash
cp .env.example .env          # then put your GOOGLE_API_KEY in .env (free key: https://aistudio.google.com/apikey)
make up                       # = docker compose up --build  ->  http://localhost:8000
```

Without Docker: `make dev` (Python 3.11+).

Then: open <http://localhost:8000>, drop `samples/brand_guide.pdf` into the upload box, wait for it to show **ready**, and ask:

* *What are the main rules in the brand guide I uploaded?*
* *Which five ads had the best ROAS last month?*
* *Do the hooks of our five ads with the highest CTR follow the brand guide? Point to the rules they break.*
* *Of those five, which had the lowest cost per purchase?*
* *What does the brand guide say about discounts?* (the guide is silent - the agent must say so)
* Upload a 30s-3min video ad: *Summarise the video I uploaded and list the key moments with timestamps.*

Click **View trace** under any answer to see every graph node, LLM call and tool call.

```bash
make test     # 17 tests, no API key or network needed (fake LLM + fake embeddings)
make eval     # 10-question evaluation set against the running app (needs a real key)
make reseed   # regenerate ads re-anchored to today's date
```

---

## Architecture

```mermaid
flowchart LR
  UI["Browser UI<br/>(static/index.html)"] -- "POST /api/uploads" --> API
  UI -- "GET /api/uploads/{id} (poll)" --> API
  UI -- "POST /api/chat" --> API
  UI -- "GET /api/traces/{id}" --> API

  subgraph FastAPI["FastAPI app (one container)"]
    API["api.py"]
    subgraph Ingest["Ingestion (background thread pool)"]
      X["extract<br/>pypdf / text / Gemini video"] --> C["chunk<br/>page / line / timestamp locators"] --> E["embed<br/>gemini-embedding-001"] --> S[("chunks + FTS5")]
    end
    subgraph Agent["LangGraph agent (checkpointed)"]
      A["agent node<br/>Gemini + tools bound"] -- tool calls --> T["tools node"]
      T --> A
    end
    API -- "enqueue" --> Ingest
    API -- "invoke(thread_id)" --> Agent
    T -- "query_ads" --> ADS[("ads table<br/>SQL-computed metrics")]
    T -- "search_uploads<br/>(vector + BM25, RRF)" --> S
    Agent -. "TraceHandler (callbacks)" .-> SP[("spans table")]
    Ingest -. "Tracer spans" .-> SP
  end
  Agent <--> CK[("checkpoints.db<br/>conversation state")]
```

Single process, single SQLite-based data directory (`./data`, mounted as a Docker volume):

| File | Contents |
|---|---|
| `app.db` | `ads`, `uploads` (job state), `chunks` (+ FTS5 index), `conversations`, `spans` (traces) |
| `checkpoints.db` | LangGraph conversation state, keyed by `thread_id` = conversation id |
| `uploads/` | the original uploaded files |

### The agent graph

`START -> agent -> (tools -> agent)* -> END`. The `agent` node is Gemini with two tools bound; the model decides per turn to call `query_ads`, `search_uploads`, both, or neither. Choices that matter:

* **`query_ads` is a typed, parameterised tool, not free-form text-to-SQL.** Filters, `group_by`, `order_by`, `limit` and an `ad_ids` list are validated and compiled to SQL by `app/ads.py` (whitelisted columns, bound parameters). ROAS, CTR, cost per purchase etc. are computed in SQL from summed numerators/denominators, so grouped figures are correct weighted values (not averages of ratios) and **the LLM never does arithmetic**. Each result also returns `totals_for_all_matched_ads`.
* **Follow-ups** ("of those five...") work because tool results live in the checkpointed history, and the prompt tells the model to re-query by the exact `ad_ids` instead of recomputing from memory.
* **Abstaining** ("what does the guide say about discounts?"): retrieval returns the nearest passages with similarity scores, and the system prompt says that related-but-different passages are not an answer; it must state that the material doesn't cover it.
* **Context control**: system prompt is rebuilt every turn (today's date, ads overview, list of uploads and their status); history is trimmed to the last 40 messages, always starting on a human turn; a dangling tool call left by a crashed turn is repaired instead of poisoning the conversation (`repair_history`).

### Uploads and retrieval

1. `POST /api/uploads` streams the file to disk (size cap, extension allow-list, SHA-256 dedupe), inserts an `uploads` row (`queued`) and returns **202** immediately.
2. A thread pool processes it: *extract -> chunk -> embed -> index*, updating `status` / `stage` / `progress` as it goes. `GET /api/uploads/{id}` is the status endpoint; failures carry a readable `error` (e.g. "PDF has no extractable text").
3. Chunks are written in **one transaction** at the end, so a document is either fully searchable (`ready`) or not at all. On startup, anything left `queued`/`processing` by a crash is re-queued (`recover_incomplete`).
4. **Citations are structural, not generated.** Every chunk stores a locator: `p.2` for PDFs (chunks never cross a page), `lines 14-22` for text/markdown (with the nearest heading prepended), `00:12-00:18` for video. The tool prints `[brand_guide.pdf, p.2]` in each passage header and the agent must copy it verbatim; the API also returns the retrieved `sources` for each turn.
5. **Hybrid retrieval**: cosine over Gemini embeddings **+** SQLite FTS5/BM25 keyword search, fused with Reciprocal Rank Fusion. Rule documents are full of exact terms ("exclamation", "ALL CAPS", "CTA") that pure embeddings can blur, and keyword-only misses paraphrases.

### Video (nice-to-have)

Gemini reads the video natively through the File API and returns structured JSON (summary, opening hook, 5-12 timestamped moments with speech and on-screen text). Each moment becomes a chunk with a timestamp locator, so video flows through the *same* embed/retrieve/cite pipeline as documents and "compare my video's opening with the top-CTR hooks" is just a mixed question (a dedicated *opening hook* chunk is stored for that). I chose this over transcription + sampled frames because one call sees audio and visuals together and it needs no ffmpeg or second model. Trade-off: timestamps are model-generated, so they are approximate.

### Observability

I wrote a small tracer instead of adding a hosted tool (details in *Decisions*). One **trace** = one chat turn or one upload. Spans:

| kind | recorded by | what |
|---|---|---|
| `turn` / `upload` | explicit span | root: user message / final answer, total latency |
| `graph`, `node` | LangChain callback (`TraceHandler`) | LangGraph run and each node (`agent`, `tools`) with summarised state in/out |
| `llm` | callback | full prompt messages, response + tool calls, **input/output tokens, latency, cost** |
| `tool` | callback | tool arguments and output |
| `retrieval`, `embedding` | explicit span, nested under the tool call | query, ranked hits with scores, token estimate |
| `step` | explicit span | upload steps: extract, chunk, index, Gemini file upload |

Every span stores `conversation_id` (chats) or `upload_id` (uploads), so everything groups by conversation: `GET /api/traces?conversation_id=...`, `GET /api/traces/{trace_id}` (full tree), and `GET /api/conversations/{id}` (turns, tokens, cost). The UI shows tokens, latency and cost under each answer, the running cost of the conversation in the header, and a **View trace** modal with the collapsible span tree.

**Debugging one bad answer:** open its trace -> check the `agent` LLM call's *output* for which tool it chose and with what arguments -> open the `query_ads` / `search_uploads` span to see the exact SQL filters or ranked passages (with similarity scores) it received -> check the second LLM call's prompt to see what it was given. Wrong ad numbers can only come from wrong tool arguments; wrong citations from retrieval or from the model ignoring the passages, and the trace shows which.

### Evaluation

`evals/questions.py` holds 10 questions (the 5 from the brief, plus total spend, best campaign, counts, a mixed video-vs-brand-guide question, and an "unanswerable" TikTok question). Expected answers for data questions are **computed from the database with independent SQL**, so they stay correct if the seed is regenerated. Checks are deterministic (ad ids present, number within tolerance, citation present, abstention phrase) - no LLM judge, so the eval is cheap and repeatable.

```bash
make eval                          # or: python -m evals.run --only 3,4
```

It uploads `samples/brand_guide.pdf`, runs each question (follow-ups share a conversation), prints pass/fail with latency, tokens, cost and a trace id, writes `evals/results/latest.{json,md}`, and exits non-zero below `--min-pass` (default 0.8), so it can run in CI.

> **Latest run:** _paste the output of `make eval` here before submitting._

What the eval does **not** verify: the quality of the reasoning in Q3/Q9 (it checks the right ads and a citation are present, not that every broken rule was named) and tone. That needs human review or an LLM judge - see *Next week*.

---

## Decisions and trade-offs

| Decision | Why | Cost / alternative |
|---|---|---|
| **Gemini 2.5 Flash** (chat + video), **gemini-embedding-001** | Free tier is enough for the whole assignment; native video input; good tool calling. Model names are env vars. | Single provider; swapping needs a new `get_chat_model()` / `_raw_embed()` (two small functions). |
| **SQLite for everything** (ads, jobs, chunks, traces) + SQLite checkpointer | Zero extra services -> `docker compose up` just works; transactional; FTS5 built in. | Single writer, single node. For production: Postgres + pgvector, `PostgresSaver`. |
| **Brute-force cosine in NumPy** | At thousands of chunks it is milliseconds and has no index to maintain. | O(n) per query; move to pgvector/Qdrant when corpora grow. |
| **In-process thread pool + job table** instead of Celery/Redis | The job state is already durable in SQLite and restart recovery is 10 lines. One container. | Doesn't scale across machines; for that use a real queue (Arq/Celery/SQS) with the same table. |
| **Typed `query_ads` tool vs text-to-SQL** | Deterministic, injection-proof, cheap, easy to test; covers rank/filter/aggregate questions. | Less flexible: a question that needs a new kind of aggregation needs a new parameter. |
| **Custom tracer in SQLite** instead of Langfuse/Phoenix | Needs no extra containers/keys, ties cost to the conversation in the app's own UI, and the evals read it. | Not a standard format. The callback handler is the only coupling: swapping in Langfuse/LangSmith/OTel is a one-line `callbacks=[...]` change, and OpenInference could export the same spans. |
| **Plain HTML/JS UI served by FastAPI** | One file, no build step, nothing to break in a reviewer's setup. | Not React/TS; fine for the brief's "plain UI is enough". Markdown output is sanitised (DOMPurify) because model output can echo uploaded text. |
| **Notional cost** from a price table | Free tier bills $0, but cost per turn/upload should still be visible. | Prices are list prices in `app/pricing.py` and must be kept up to date; embedding tokens are estimated (~4 chars/token). |

## Assumptions

* **"Last month"** = the previous *calendar month* relative to the server date, applied to `launched_on`. The table has one row per ad with lifetime totals (as in the brief's schema), so there is no daily performance to slice; "best ROAS last month" means "ads launched last month". The agent states this interpretation in its answer.
* Seed data is anchored to the date it is first generated (≥16 of the 48 ads launch in the previous month). Run `make reseed` if you run the app weeks later.
* Money is PKR; `spend`/`revenue` are whole rupees. CTR = clicks / impressions, ROAS = revenue / spend, cost per purchase = spend / purchases (undefined, shown as null, when purchases = 0).
* **Sample brand guide** (`samples/brand_guide.pdf`) is fictional and written for this project; ~35% of seeded hooks deliberately break it (and those get a higher CTR, as clickbait often does), so Q3 has something to find. The guide deliberately says nothing about discounts.
* Uploads are global (single-tenant). A 30s-3min video is expected but not enforced; only a size limit (100 MB) is applied.
* Answers are single-shot (not streamed).

## Known limitations

* **Scanned PDFs** (no text layer) fail with a clear message; there is no OCR.
* **Video timestamps** are model-generated and approximate; very long or large videos are limited by the size cap and Gemini processing time.
* **Not multi-tenant**: any user can query any upload. There's no auth.
* **Conversation history is windowed** (last 40 messages). Older context is dropped, not summarised.
* One in-flight turn per conversation (a lock), and the process holds the conversation locks in memory (single worker).
* The LLM can still ignore instructions: citations are required by the prompt and shown from retrieval metadata, but not machine-verified against the answer text.
* Tests use a scripted fake model and fake embeddings. Quality of real model behaviour is what `make eval` measures; run it before relying on the pass rate.
* On free hosting with ephemeral disks (e.g. Render free), SQLite data is lost on redeploy; use a persistent disk or Postgres.

## What I would do with another week

1. **Verify citations**: a post-answer node that checks each cited `[file, locator]` was actually retrieved this turn and that quoted rule text matches the passage; regenerate or flag otherwise.
2. **Streaming** (SSE) of tokens and tool-progress events to the UI, **per-user isolation** (user id on uploads/conversations/traces, filtered in every query), and an **MCP server** exposing `query_ads` / `search_uploads`.
3. **Better evals**: an LLM-judge for Q3/Q9 reasoning quality with a rubric, a larger paraphrase set, regression tracking per commit in CI.
4. **Postgres + pgvector**, a real queue for ingestion, OCR for scanned PDFs, reranking (cross-encoder) for large corpora.
5. **Observability**: export spans to OpenTelemetry/Langfuse, alerting on cost per conversation, and a per-node latency breakdown dashboard.
6. React + TypeScript front end and a deployed demo (the Dockerfile is deployable as-is on Render / Cloud Run with `GOOGLE_API_KEY` set as a server-side secret).

## Cost (rough estimates)

Based on measured prompt sizes (system prompt ~730 tokens, tool schemas ~500, a top-5 `query_ads` result ~550 tokens) at Gemini 2.5 Flash list prices ($0.30 / $2.50 per 1M input/output tokens). *The free tier bills $0; these are list-price estimates. Thinking tokens, if the model uses many, can raise output cost, so replace these with the measured averages printed by `make eval` and shown in the UI.*

| Operation | Typical | Estimate |
|---|---|---|
| Chat turn, data question (2 LLM calls) | ~3.5k in / ~0.4k out | ~$0.002 |
| Chat turn, mixed ads + brand guide (3 LLM calls, 2 tools) | ~8k in / ~0.8k out | ~$0.004-0.006 |
| Upload, 2-page PDF | ~1k embedding tokens | < $0.001 |
| Upload, 50-page PDF | ~40k embedding tokens | ~$0.006 |
| Upload, 60 s video | ~18k video tokens in, ~1.5k out | ~$0.01 |

## API

| Method | Path | |
|---|---|---|
| POST | `/api/uploads` | multipart `file` (pdf, txt, md, mp4, mov, webm...) -> `202 {id, status}` (`deduplicated: true` if identical content already uploaded) |
| GET | `/api/uploads`, `/api/uploads/{id}` | `status` (queued / processing / ready / failed), `stage`, `progress`, `error`, `chunk_count` |
| POST | `/api/chat` | `{message, conversation_id?}` -> `{answer, conversation_id, trace_id, tool_calls, sources, usage, conversation_usage}` |
| GET | `/api/conversations`, `/api/conversations/{id}` | list / messages + usage (read from the checkpoint, so they survive restarts) |
| GET | `/api/traces?conversation_id=&upload_id=`, `/api/traces/{trace_id}` | trace summaries / full span tree |
| GET | `/api/health` | model names and whether a key is configured |

## Repository layout

```
app/
  api.py              FastAPI routes + static UI
  agent/              graph.py (LangGraph), tools.py, prompts.py
  ads.py              SQL metric engine used by the query_ads tool
  seed.py             synthetic data generator (run on first start)
  ingestion/          extract.py, chunking.py, video.py, pipeline.py (background jobs)
  retrieval.py        hybrid search (vector + FTS5, RRF)
  embeddings.py       batching, retry, tracing
  tracing.py          Tracer + LangChain callback handler + trace queries
  pricing.py, db.py, config.py, llm.py, dates.py
evals/                questions.py, run.py
samples/              brand_guide.{txt,pdf}   (fictional sample material)
scripts/              make_sample_pdf.py
static/index.html     UI
tests/                ads maths, chunking, upload lifecycle, agent turn + restart persistence, tracing
```
