# Local-First Hierarchical Knowledge Engine & MCP Server for Long-Horizon Text Streams

> **Stack:** Python · SQLite (FTS5) · FastMCP · llama.cpp / vLLM · BeautifulSoup4 · Pytest

---

## TLDR

In this project, I engineered a local-first knowledge engine and Model Context Protocol (MCP) retrieval architecture for querying long-horizon temporal text streams offline. I validated the system on a 6-year, 100MB+ heterogeneous dataset spanning monolithic HTML exports, JSON logs, and plaintext notes with strict data sovereignty.

The standard approach for querying large text archives is vector-based Retrieval-Augmented Generation (RAG). However, on longitudinal queries spanning multi-year timelines (such as comparing habits, projects, or recurring patterns between Summer 2024 and Summer 2025), vector RAG fails for three reasons:
- **Semantic Collisions Across Time:** Querying recurring themes (sleep, training, diet) causes vector search to pull text chunks scattered randomly across all 6 years, flooding the prompt with notes from 2021 when the query asked about 2024 vs 2025.
- **Loss of Timeline Continuity:** Vector embeddings lack chronological order. The model receives disconnected snippets without the surrounding weeks or months needed to understand cause and effect.
- **Context Window Overflow:** Dumping dozens of raw daily notes to cover a multi-month period quickly saturates the context window of local LLMs running on consumer GPUs.

To solve this, I engineered a 4-tier hierarchical summarization pipeline (Day → Week → Month → Year) exposed through a local Model Context Protocol (MCP) server. Summaries remain the main route for navigating periods and timelines: an agent can scan annual overviews, isolate relevant weeks, probe the days surrounding candidate dates, and extract targeted keyword snippets without filling up the context window. Alongside the summary hierarchy, optional hybrid search (`search_diary`, combining SQLite FTS5 word search with local embedding vectors) gives agents an additional way in for topics, feelings and events that are phrased differently from the query.

**Core System Architecture:**
- **Heterogeneous Multi-Source Ingestion:** Ingests and normalizes monolithic 40MB HTML exports, JSON conversation logs, and unformatted plaintext notes into a SQLite database with FTS5 indexing, using a compact local SLM (Qwen 3.5 4B) to categorize HTML dialogue pairs and extract structured daily records from unstructured text.
- **4-Tier Hierarchical Summarization Engine:** Compresses 6 years of raw notes / entries into a structured Day → Week → Month → Year summary pyramid. Each level stores key events with timestamps, scalar daily metrics (sleep, energy, mood), and thematic tags, giving agents a navigable map of the entire dataset without loading raw notes into the prompt.
- **Top-Down Agent Traversal:** Equips local agents with retrieval tools (multi-level summary reading, adjacent date inspection, bounded keyword search) and structured instructions to navigate from annual overviews down to specific days, pulling raw text only when target dates are confirmed.
- **Harness-Agnostic MCP Integration:** Exposes data and retrieval tools as a local Model Context Protocol (MCP) server, allowing the knowledge engine to plug directly into any existing or future agent frontend (OpenCode, OpenWebUI, Hermes Agent, Claude Desktop) without modifying backend code.

**Outcome:** The system enables local LLMs to navigate and query 6+ years of personal history on consumer hardware (NVIDIA RTX 3070 / RTX 4090 via `llama.cpp` / `vLLM`) with zero private data leakage, covered by **over 700 automated tests**.

---

## System Architecture Diagram

```mermaid
flowchart TD
    subgraph Ingestion["1. Multi-Source Ingestion (diary_ingestor)"]
        A1["Monolithic HTML Export<br/>(40MB File)"] --> B1["HTML & SLM Parser<br/>(BS4 + Qwen 3.5 4B)"]
        A2["JSON Chat Logs<br/>(OpenWebUI)"] --> B2["JSON Parser"]
        A3["Legacy Plaintext<br/>(Unstructured Notes)"] --> B3["Local SLM Parser<br/>(Qwen 3.5 4B)"]
        
        B1 & B2 & B3 --> C["Deduplication &<br/>Formatting"]
        C --> D[("SQLite Database<br/>(diary.db)")]
    end

    subgraph CoreEngine["2. Hierarchical Summarization (diary_core)"]
        D --> L0["Raw Daily Notes"]
        L0 -->|"Extract Events & Metrics via LLM"| L1["Level 1: Day Summaries"]
        L1 -->|"Aggregate 7 Days via LLM"| L2["Level 2: Week Summaries"]
        L2 -->|"Aggregate 4–5 Weeks via LLM"| L3["Level 3: Month Summaries"]
        L3 -->|"Aggregate 12 Months via LLM"| L4["Level 4: Year Summaries"]
    end

    subgraph Serving["3. MCP Tool Interface (mcp_server)"]
        D & L1 & L2 & L3 & L4 --> MCP["Model Context Protocol Server<br/>(FastMCP: stdio / HTTP)"]
        
        MCP --> T1["get_summary<br/>(Hierarchical Reading)"]
        MCP --> T2["search_diary & open_entry<br/>(Hybrid Search & Windowed Read)"]
        MCP --> T3["search_full_text<br/>(Bounded Excerpts)"]
        MCP --> T4["get_raw_entry<br/>(Targeted Ground Truth)"]
        MCP --> T5["list_entities<br/>(Entity Profiles)"]
        MCP --> T6["get_diary_architecture_help<br/>(Navigation Manual)"]
    end

    subgraph Harnesses["4. Connected Agent Harnesses"]
        MCP -->|"JSON-RPC / stdio / HTTP"| H1["OpenCode"]
        MCP --> H2["OpenWebUI"]
        MCP --> H3["Hermes Agent"]
        MCP --> H4["Claude Desktop"]
    end
```

---

## 1. Heterogeneous Multi-Source Ingestion & Local SLM Parsing

Real-world temporal text streams rarely share a single schema. To test ingestion across heterogeneous formats, the pipeline (`diary_ingestor`) processes three distinct legacy representations: a monolithic 40MB HTML export with hundreds of conversation sessions, structured JSON logs, and loose plaintext notes. Format-specific parsers extract timestamps, normalize conversation turns, and write clean records into a local SQLite database.

- **Monolithic HTML Parsing:** Used BeautifulSoup4 to traverse the 40MB HTML export, isolating individual conversation sessions, extracting timestamp headers, and preserving the prompt-response turn structure.
- **Local SLM for Unstructured Text & Classification:** Where standard regex failed on messy legacy `.txt` files and complex HTML dialogue blocks, I used a compact local model (**Qwen 3.5 4B via `llama.cpp` / `vLLM`**) to extract dates, identify daily boundaries, and categorize message turns into clean schema records.
- **Incremental Hash Deduplication:** Every entry gets a SHA-256 id from its date, time, role, file and text, so running the pipeline again adds nothing. Overlapping exports with different file names and Gemini replies whose markup changed between exports are recognised as the same message. An edited entry in a text diary replaces its old version.
- **Failures Are Not Data:** If the model is unreachable, a message stays unclassified and a diary stays unread until the next run. Nothing is filed under a guessed category or date.
- **SQLite Database with FTS5 Search:** Stored all normalized entries in a centralized SQLite database with an `FTS5` full-text index, enabling microsecond keyword lookups across the entire 6-year history.

> **Outcome:** Normalized **632 discrete daily entry bundles** spanning 2020–2026 into a ~90MB database, executing incremental updates with zero duplicate records.

---

## 2. Compute-Constrained Hierarchical Summarization & Cache Invalidation

Answering open-ended questions across multi-year text streams (such as tracking the onset and multi-month progression of an injury or project) requires searching the dataset without knowing target timestamps in advance. Ingesting the full 100MB+ corpus (~25M tokens) exceeds local context limits, while agent swarms scanning raw notes on consumer GPUs take days or incur massive cloud API costs. Meanwhile, vector RAG scatters matches across unrelated years, destroying timeline continuity.

To solve this, I engineered a pre-computed 4-tier hierarchical summarization engine (`diary_core`) that acts as a navigable roadmap of the entire 6-year corpus. By progressively abstracting raw notes into day, week, month, and year summaries, local agents can orient themselves at the macro level and drill down to exact dates without overflowing their context window:

```
                          [ Level 4: Year Summary (12 Months) ]
                                            ▲
                        [ Level 3: Month Summaries (4–5 Weeks) ]
                                            ▲
                         [ Level 2: Week Summaries (7 Days) ]
                                            ▲
                  [ Level 1: Daily Summaries (Target Day + Prior Context) ]
                                            ▲
                       [ Level 0: Raw Daily Notes (SQLite DB) ]
```

- **4-Tier Cascading Summaries:**
  - **Level 1 (Day Summaries):** Synthesizes raw daily entries while maintaining a rolling context window over preceding days, extracting key events, interpersonal notes, scalar metrics (sleep, energy, mood), and habit tags.
  - **Level 2 (Week Summaries):** Synthesizes 7 sequential daily summaries into weekly highlights and behavioral trends.
  - **Level 3 (Month Summaries):** Synthesizes 4–5 weekly summaries into monthly arcs and progress milestones.
  - **Level 4 (Year Summaries):** Synthesizes 12 monthly summaries into high-level annual overviews.
- **Hash-Based Stale Cache Invalidation:** Every summary stores a SHA-256 hash of its source (`source_hash`). When an entry is added or edited, only its day and the week, month and year above it are summarised again. The check compares hashes on every run, so an interrupted run is simply continued by the next one. The background days in a day prompt are not part of the hash: one edit does not ripple into the following week. Summaries made before this field existed are kept as they are until something under them changes.
- **Checked Model Output:** An answer that was cut off or has no narrative is requested once more and otherwise reported, never stored. An existing summary stays in place until its replacement is ready.
- **Weeks and Months:** Weeks follow ISO 8601 and may span two months. A week belongs to the month and year of its first recorded day.
- **Long Days:** If a day does not fit in the context window, chatbot replies are shortened first. If the author's own text is still too long, it is read in parts and summarised from the notes.
- **Local-First with Optional Cloud Backfill:** Built to run 100% locally via `llama.cpp` / `vLLM` on consumer GPUs for complete privacy. For users prioritizing initial setup speed over strict offline privacy, the pipeline can also send several day requests at once to a cloud endpoint (such as OpenRouter) to process the multi-year backlog in parallel, drastically reducing the time required compared to sequential local runs.

> **Outcome:** Synthesized 6 years of records into a complete 4-tier hierarchy on local consumer hardware (NVIDIA RTX 3070 / RTX 4090), enabling instant incremental updates whenever new journal entries are added.

---

## 3. Top-Down Agent Traversal & Token-Bounded Retrieval

Pre-computing a summary hierarchy creates the map, but an autonomous agent needs a clear navigation strategy to explore it. Without explicit traversal instructions, an agent easily falls into two failure modes: reading too many raw notes or low-level summaries quickly fills up the context window, while stopping prematurely at high-level week or month summaries leads to answering questions without checking the underlying ground-truth data, significantly increasing the risk of hallucination.

To resolve this tradeoff, I engineered a top-down traversal protocol paired with token-efficient MCP tools. When answering broad or comparative questions, the agent begins by scanning annual overviews to isolate the relevant timeframe, narrows candidate windows through monthly and weekly summaries, and retrieves raw daily notes only for confirmed dates to verify facts against ground truth before generating a response:

```
User Query: "Compare my sleep consistency and training routine between Summer 2024 and Summer 2025, and identify key drivers."

┌────────────────────────────────────────────────────────────────────────────────────────────────────────┐
│  Step 1: Anchor Macro Context                                                                          │
│  → get_summary(level="year", ["2024", "2025"])                                                         │
│  Agent establishes annual baseline trends, major life milestones, and overall health scores.          │
├────────────────────────────────────────────────────────────────────────────────────────────────────────┤
│  Step 2: Inspect Target Months                                                                         │
│  → get_summary(level="month", ["2024-06", "2024-07", "2025-06", "2025-07"])                            │
│  Agent compares monthly averages (sleep scores, workout frequency) and flags anomalous weeks.         │
├────────────────────────────────────────────────────────────────────────────────────────────────────────┤
│  Step 3: Drill Down into Notable Weeks                                                                 │
│  → get_summary(level="week", ["2024-06-10", "2025-06-16"])                                             │
│  Agent isolates specific drops in sleep quality linked to work deadlines and travel schedules.        │
├────────────────────────────────────────────────────────────────────────────────────────────────────────┤
│  Step 4: Targeted Ground Truth                                                                │
│  → get_raw_entry(["2024-06-14", "2025-06-18"])                                                         │
│  Agent retrieves exact journal text ONLY for 2 pivotal dates to extract concrete details and quotes.  │
└────────────────────────────────────────────────────────────────────────────────────────────────────────┘
Result: Synthesizes an accurate comparative report with zero cross-year confusion and minimal prompt bloat.
```

- **Top-Down Temporal Navigation:** Equips the agent with tools to navigate chronologically from macro to micro. By evaluating Annual and Monthly overviews first, the agent narrows a 6-year search space down to specific calendar weeks in 2 tool calls before reading raw notes.
- **Hybrid and Meaning Search (`search_diary` & `open_entry`):** Combines SQLite FTS5 word search with exact cosine search over local embedding vectors, merged by reciprocal rank fusion. `search_diary` defaults to `hybrid` mode for topics and events, and also supports `mode="meaning"` for feelings, themes and indirect phrasing. Results carry short snippets and ids; `open_entry(id)` opens a single entry or summary, centering long messages around the match with paging instead of dumping an entire day.
- **Bounded Search Excerpts:** Instead of dumping multi-kilobyte records upon a keyword match, `search_full_text` returns only the match and a fixed number of characters on each side (150 by default). It also reports the true number of hits and how they spread over the years, so the agent can narrow the search. This provides sufficient context to verify relevance without polluting the prompt.
- **Temporal Neighborhood Probing:** When an agent inspects a candidate date, the listing and search tools accept a date range for probing the adjacent days (e.g. ±3 days) to capture local continuity without pulling full multi-month logs.
- **Longitudinal Entity Tracking:** Exposes pre-indexed entity profiles (collaborators, recurring projects) across multi-year spans, allowing direct retrieval of subject-specific timelines without full database scans.
- **Token-Bounded Responses:** Reading tools stop at about 90,000 characters (roughly 20k tokens) by default. A shortened response says what is missing and which call returns it, so nothing is dropped silently. A request for a date that does not exist returns the nearest available ones, so agents need not list every date up front.

> **Outcome:** Structured top-down traversal keeps prompt token usage strictly bounded at each step, enabling local agents to complete complex multi-year queries that would otherwise saturate the context window and halt execution.

---

## 4. Harness-Agnostic Serving via Model Context Protocol (MCP)

Coupling knowledge storage directly to a specific user interface or proprietary agent framework creates immediate lock-in. To keep the knowledge engine fully modular, I exposed the entire retrieval pipeline as a standalone **Model Context Protocol (MCP)** server. This allows the knowledge engine to plug into any existing or future agent frontend without modifying backend code:

```
[ Desktop: OpenCode / Claude ] ──( stdio )──┐
                                            ▼
[ Web: OpenWebUI / Network   ] ──( HTTP )──► [ FastMCP Server :8008 ] ──► [ Local Storage ]
                                             │
                                             ├─ get_summary()        (Hierarchical Reading)
                                             ├─ search_diary()       (Hybrid / Meaning Search)
                                             ├─ open_entry()         (Windowed Entry Lookup)
                                             ├─ search_full_text()   (Bounded Excerpts)
                                             ├─ get_raw_entry()      (Ground Truth Lookup)
                                             └─ list_entities()      (Longitudinal Profiles)
```

- **Standardized FastMCP Tool Registry:** Exposes hierarchical summaries, bounded full-text search, and entity profiling as strongly-typed MCP tools with automatic JSON Schema validation.
- **Dual Transport Support:** Runs over standard I/O (`stdio`) for zero-overhead integration with desktop harnesses (OpenCode, Claude Desktop), and streamable HTTP for web-based frontends (OpenWebUI).
- **Strict Local-First Sovereignty:** Operates 100% locally with zero external network calls or telemetry, keeping personal text and queries strictly on local storage.

> **Outcome:** Enabled plug-and-play integration across 4 distinct agent harnesses (OpenCode, OpenWebUI, Hermes Agent, Claude Desktop) without modifying backend code or database schemas.

---

## Developer Quickstart & Execution

### Prerequisites
- Python 3.10+
- (Optional) Local `llama.cpp` / `vLLM` / `Ollama` server for offline local inference.

### 1. Installation
Clone the repository and install dependencies:
```bash
git clone https://github.com/AlexeiKramm/Local-First-Hierarchical-Knowledge-Engine.git
cd Local-First-Hierarchical-Knowledge-Engine
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configuration
Copy the template and adjust it:
```bash
cp .env.example .env
```

The main options for the ingestion pipeline:
```ini
# Global local LLM endpoint (used by both Ingestion and Summarization)
LLM_API_BASE=http://localhost:8080
LLM_MODEL=qwen3.5-4b

# Optional: Override endpoints separately if using distinct models
# INGESTOR_API_BASE=http://localhost:8080
# ANALYZER_API_BASE=http://localhost:8080
```

### 3. Ingestion & Summarization Pipeline
1. Place raw source files (monolithic Gemini `.html` exports, OpenWebUI `.json` logs, or `.txt` notes) into the raw data directory:
   ```bash
   mkdir -p data/raw_data
   # Place raw files inside data/raw_data/
   ```
2. Run everything, from reading the files to finished summaries:
   ```bash
   python auto_ingest.py
   ```

Run the same command whenever there are new files. It does only what is needed, continues after an interruption, lists anything it could not finish, and then exits with code 1.

| Option | Purpose |
|---|---|
| `--status` | Show what is stored and which summaries are missing or out of date. Changes nothing. |
| `--dry-run` | List the files that would be read, plus the status. |
| `--skip-analysis` | Add entries without summarising. |
| `--refresh-stale` | Also redo older summaries that miss entries or text. `--status` shows how many. |
| `--rescan-diary` | Read text diaries again even if unchanged, for example to correct misread dates. |
| `--data-dir DIR` | Use another folder with its own `raw_data/` and `diary.db`, for example for a trial run. |

Optional settings go in `config/ingest_config.json` (copy `config/ingest_config.example.json`). Environment variables and `.env` override the endpoints in that file, and command-line options override both. The `ingestor` section is the model that sorts Gemini chats and finds dates; the `analyzer` section is the one that writes summaries. Each takes an optional `reasoning_effort`, which is sent with every request: `"none"` suits the short ingestor questions, and `"low"` keeps summaries quick. Leave it out for servers that do not know the setting. The accepted values depend on the server.

The `summarization` section holds:

| Setting | Default | Meaning |
|---|---|---|
| `context_window`, `max_tokens` | 262144, 16384 | Match these to your model. `max_tokens` includes thinking. |
| `history_n` | 4 | Days of raw text given as background to a day summary. |
| `history_roles` | user, assistant | Use `["user"]` to leave chatbot replies out of that background and save prompt tokens. |
| `rollup_history_n` | 3 | Earlier weeks, months or years given as background to a rollup. |
| `concurrency` | 3 | Parallel day requests. Use 1 for a local server with one slot. |
| `temperature`, `timeout_seconds` | 0.3, 600 | Lower temperatures keep closer to the text. |

The run also brings the full-text index up to date, writing only what changed, because a full rebuild can take many minutes on a network share.

`python tools/repair_summaries.py --db data/diary.db` counts stored summaries that an older parser damaged and whose text can be restored without a model. Make a backup, then add `--apply` to restore them.

`python tools/measure_pipeline.py` measures calls and prompt sizes with a fake model, offline.

### 4. Optional: Hybrid Search Setup (Embeddings)

Hybrid search (`search_diary`) combines SQLite FTS5 word search with local embedding vectors. Summaries and all older tools work without it.

1. **Embedding server and model:**
   Download the GGUF model from `https://huggingface.co/Qwen/Qwen3-Embedding-0.6B-GGUF` and run `llama.cpp` with last-token pooling enabled:
   ```bash
   llama-server -m Qwen3-Embedding-0.6B-Q8_0.gguf --embedding --pooling last --port 8080
   ```
2. **Tokenizer file:**
   Download `https://huggingface.co/Qwen/Qwen3-Embedding-0.6B/resolve/main/tokenizer.json` and save it at `data/models/qwen3-embedding-0.6b-tokenizer.json` (or set `tokenizer_file` / `EMBEDDING_TOKENIZER_FILE` to where you saved it). The tokenizer is only needed when building or updating vectors, not when serving searches.
3. **Configuration:**
   Add an `"embedding"` section to `config/ingest_config.json`, or set environment variables (in `.env` or the process environment, which take priority over the JSON file):
   - `EMBEDDING_API_BASE` (`api_base` in JSON): the base URL before `/embeddings`, for example `http://localhost:8080/v1`. Leave empty to disable vector search.
   - `EMBEDDING_MODEL` (`model` in JSON): model name expected by the server (default `Qwen3-Embedding-0.6B-Q8`).
   - `EMBEDDING_API_KEY` (`api_key` in JSON): optional Bearer token.
   - `EMBEDDING_TOKENIZER_FILE` (`tokenizer_file` in JSON): path to `tokenizer.json` (relative paths count from the project root).
4. **Building and updating vectors:**
   Run the catch-up command to embed all entries and summaries (and update them incrementally on later runs):
   ```bash
   python tools/update_vectors.py --db data/diary.db
   ```
5. **Vector file and locking:**
   Vectors are stored in `diary-vectors.db` beside the resolved diary database file (no entry text is written to it). A companion lock file, `diary-vectors.db.lock`, coordinates readers and writers across processes and works on SMB/CIFS shares.
6. **Without an embedding server:**
   If no server is configured, the server is off, or no vectors exist yet, everything continues to work. `search_diary` falls back to word search and includes a `warning` explaining that only words were searched and why.

### 5. Verification
Execute the automated test suite covering ETL parsers, the summary pipeline, database migrations, FTS5 tokenization, hybrid vector search, and FastMCP schemas:
```bash
pytest
```

### 6. Connecting to Agent Harnesses

The knowledge engine connects to any MCP-compliant frontend (Claude Desktop, OpenWebUI, OpenCode, Hermes Agent) using your harness's standard MCP addition flow:

* **Standard I/O (`stdio`) Mode:** For desktop applications (e.g. Claude Desktop, OpenCode), register the server command in your client's MCP configuration. The client starts the server itself, and nothing is opened on the network. Use absolute paths, because clients start the server from their own folder, and point `command` at the virtual environment's Python (`venv\Scripts\python.exe` on Windows):
  ```json
  {
    "mcpServers": {
      "diary-knowledge-engine": {
        "command": "/path/to/project/venv/bin/python",
        "args": ["/path/to/project/mcp_server/mcp_server.py", "--mode", "stdio"]
      }
    }
  }
  ```

* **HTTP Mode (default):** For web-based or network frontends (e.g. OpenWebUI). HTTP mode listens on all network interfaces and does not start without a password. Generate one:
  ```bash
  python -c "import secrets; print(secrets.token_urlsafe(32))"
  ```
  Add it to `.env` in the project root, or set it as an environment variable, which takes priority:
  ```ini
  DIARY_MCP_PASSWORD=<password>
  ```
  Then launch the server:
  ```bash
  python -m mcp_server.mcp_server
  ```
  Add `http://localhost:8008/mcp` under your interface's MCP / Tool settings, or use the server's address if the frontend runs on another machine or in a container. The frontend must send the password with every request, in this header:
  ```
  Authorization: Bearer <password>
  ```
  If the frontend has a field for a Bearer token or API key, enter only the password there. If it takes custom headers, set the whole header, for example:
  ```json
  {
    "url": "http://localhost:8008/mcp",
    "headers": { "Authorization": "Bearer <password>" }
  }
  ```
  Requests without the right password get the status `401 Unauthorized`.

  > **Note:** Plain HTTP does not encrypt anything. The password and the diary text can be read by anyone who can intercept the traffic, so use HTTP mode only on a network you trust or through a VPN such as Tailscale.

* **Database location:** Both modes read `data/diary.db` in the project folder. To use another file, set the environment variable `DIARY_DB_PATH` for the server process (in the JSON above, through an `"env"` block). A relative path counts from the project root. The server takes only `DIARY_MCP_PASSWORD` from `.env`. A `DIARY_DB_PATH` in `.env` applies to the ingestion pipeline but not to the server, so if you change it there, set it for the server process too.

* **Without MCP (shell / any agent):** `scripts/diary_cli.py` calls the same tools directly from the command line, with no server or client config needed. See [scripts/README.md](scripts/README.md) for setup, examples, and a search workflow.
