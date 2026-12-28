# Using the diary tools without an MCP client

The tools in `mcp_server/mcp_server.py` are plain Python functions with an
`@mcp.tool()` decorator. An agent with a shell can call them directly through
`scripts/diary_cli.py`. It doesn't need an MCP client, a running server, or any
change to its harness config. This is the easiest route for a one-off question.

All tools are read-only. The data is a personal diary, so keep what you read
inside the task and quote only what the answer needs.

## Setup

The server is built on `mcp.server.fastmcp`, which exists only in **mcp 1.x**.
mcp 2.0 removed it, and importing the server under 2.x fails with
`No module named 'mcp.server.fastmcp'`. `requirements.txt` pins `mcp<2`.

Create the virtual environment **on a local disk, not inside the project
folder**, if the project lives on a network share. SMB/CIFS shares often can't
store symlinks, so a venv's `bin/python` link can vanish after creation.

```bash
uv venv ~/.venvs/knowledge-engine
uv pip install --python ~/.venvs/knowledge-engine/bin/python -r requirements.txt
PY=~/.venvs/knowledge-engine/bin/python
```

## Calling the tools

```bash
$PY scripts/diary_cli.py list                      # tools, signatures, one-line purpose
$PY scripts/diary_cli.py help search_full_text     # full docstring: when to use, args, returns
$PY scripts/diary_cli.py <tool> '<JSON object of keyword arguments>'
```

The script works from any directory. The arguments are always a JSON
**object**, never a list. Stdout carries only the tool's return value, which is
usually JSON, so you can redirect it to a file or pipe it into `jq`. Errors go to
stderr with exit code 2.

| Tool | Example arguments |
|---|---|
| `get_diary_architecture_help` | none. Returns the reading guide: how deep to go per question type, and what each field means |
| `search_diary` | `{"query": "felt stuck at work", "mode": "hybrid", "level": "raw", "limit": 20}` (`mode`: `hybrid` or `meaning`; `level`: `raw`, `summaries`, `day`, `week`, `month`, `year`; `role`: `both`, `user`, `assistant`) |
| `open_entry` | `{"id": "<id from search_diary>"}` (optional `offset` and `window_chars`, default 20,000; 0 returns the whole entry) |
| `search_full_text` | `{"query": "burnout", "scope": "user", "context_chars": 300, "date_from": "2026-01-01", "limit": 50}` |
| `list_summary_files` | `{"level": "month"}` (level: `day`, `week`, `month`, `year`) |
| `get_summary` | `{"level": "month", "target_dates": ["2026-02", "2026-03"], "fields": ["summary", "key_events"]}` (`fields` is optional) |
| `list_raw_files` | none, or `{"date_from": "2026-02", "date_to": "2026-03"}`. `list_summary_files` takes the same range |
| `get_raw_entry` | `{"target_dates": ["2026-02-15"], "role": "user"}` (role: `all`, `user`, `assistant`) |
| `list_entities` | none |
| `get_entity_profile` | `{"entity_id": "<id from list_entities>", "mode": "arc"}` (mode: `full`, `arc`, `mentions`) |

MCP clients get at most about 90,000 characters per response, with instructions for
fetching the rest. The CLI lifts that limit, because its output usually goes to a file.
Pass `"max_chars": 90000` to get the same paging here.

Only the tools that the server currently registers are callable. Functions that
are commented out of the server (for example `scan_scalar_metrics`) are refused.

From Python, without the CLI:

```python
import sys; sys.path.insert(0, "<project root>")
from mcp_server import mcp_server as s
print(s.search_full_text(query="burnout", scope="user"))
```

## Workflow for "when did I reflect on X?"

1. **Choose the right search tool.**
   - Use `search_diary` (`mode: "hybrid"`, the default) for most topics and events, or `mode: "meaning"` for feelings and themes that are rarely named directly. Write the query like the diary itself (people, places, things, feelings), not as a question. For open questions, run several differently worded queries with `limit: 30` or higher, and check `level: "summaries"` too, because `search_diary` returns the best matches, not every match.
   - Use `search_full_text` for names, exact terms, "did I ever mention X", or counting every mention. Search one distinctive word at a time: `scope: "user"` matches the query as one exact phrase, and the other scopes match entries with *any* of its words. Run both `scope: "user"` and `scope: "summaries"`, and merge the dates.
   - If a result has an `index_warning`, the search index is out of date and the listed entries are missing from indexed word searches (every scope except `search_full_text` with `scope: "user"`). Every `auto_ingest.py` run brings it up to date. To rebuild it without such a run, use this from the project root (it writes to the database):
     ```bash
     $PY -c "from mcp_server.db import *; rebuild_fts_index(get_db_connection('data/diary.db'))"
     ```
     This takes seconds on a local disk but can take many minutes on a network share. For a database on a share, stop anything that uses it, keep a backup, rebuild a local copy, and copy the result back.
2. **Use `total_hits` in `search_full_text` to count.** It counts all matches, whatever the `limit`. `"limit": 0` returns only the count. For more than 50 results, raise `limit` or page with `offset`.
3. **Open single hits with `open_entry`.** For candidates from `search_diary`, read `snippet`, `date`, `role` and `matched_by` first, then open only what looks relevant with `open_entry({"id": "<id>"})`. Long entries carry an `@position` suffix so `open_entry` centres a 20,000-character window around the match, and returns `previous`/`next` offsets to read more. Prefer `open_entry` to `get_raw_entry` for a single message, because a whole day can be huge.
4. **Read raw days into a file, not into your context.** When you do need a full day with `get_raw_entry`, a single raw day can be 200 KB or more, because many days are full chat exports. Redirect the output and pull out only the passages around the match:
   ```bash
   $PY scripts/diary_cli.py get_raw_entry '{"target_dates": ["2026-02-15"]}' > day.json
   grep -o '.\{600\}marathon.\{600\}' day.json
   ```
   `"role": "user"` leaves out the AI replies, which are usually most of the text. For the background of a day, `get_summary` at level `day` is much smaller than the raw entry.
5. **Check whose words a match is.** `scope: "user"` or `role: "user"` filters out AI replies, but the user's messages often contain **pasted** text: earlier AI answers, custom prompts, and AI-written weekly summaries. Before you quote a match as the user's reflection, read the surrounding raw text and label each quote as their own words, pasted text, or an AI summary.
6. **Report with dates.** For each date, give the context, a short quote of the user's own words, and any insight reached. Then list the patterns across dates.

A cheap model handles steps 3 to 6 well. Run them in a sub-agent and keep the results in a file rather than pulling full raw days into an expensive context.

## Running as a real MCP server

- `python -m mcp_server.mcp_server` starts the Streamable HTTP server on
  `0.0.0.0:8008/mcp`. It needs a password: set `DIARY_MCP_PASSWORD` as an environment
  variable or in the project's `.env`. Clients send it with every request as
  `Authorization: Bearer <password>`; without it they get a 401. Plain HTTP does not
  encrypt the password or the diary text, so use it only on a trusted network or
  through a VPN such as Tailscale.
- `python -m mcp_server.mcp_server --mode stdio` is for clients that start the server
  themselves. Nothing is opened on the network, and no password is needed.

`DIARY_DB_PATH` selects another database file for the server. The CLI always uses
`data/diary.db`. See the main README for client configuration.
