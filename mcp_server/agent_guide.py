"""
mcp_server/agent_guide.py
=========================
The text that teaches an agent how to use the diary tools.

SERVER_INSTRUCTIONS is sent by the MCP server at connection time. Some clients
never show it to the model, so MANUAL (returned by get_diary_architecture_help)
starts with the same text and then adds the detail.
"""

from __future__ import annotations

SERVER_INSTRUCTIONS = """\
This server holds one person's private diary (the user's) as a hierarchy: year > month > week > day \
summaries, then raw entries (the user's messages and an AI assistant's replies, verbatim).

Pick the tool by question:
- A period ("how was my March?") -> get_summary, starting one level above the question.
- A person -> get_entity_profile(name).
- "Did I ever mention X?" -> search_full_text(word), then read the dates it finds.
- One specific day, or exact words -> get_summary("day"), then get_raw_entry(role="user").

Rules:
- Summaries answer most questions. Go deeper only for a reason, and stop when you can cite dates and events.
- Batch dates in one call. Every summary's `source_units` lists the periods one level down.
- If a response says "truncated" or "next", there is more: follow it, or say that you did not read everything.
- State only what the tools returned, with dates. No hits is not proof that something never happened.
- Before a broad question, read get_diary_architecture_help() once."""

MANUAL = f"""\
=== DIARY DATABASE MANUAL ===

{SERVER_INSTRUCTIONS}

--- HOW DEEP TO READ ---

YEAR question ("How was my 2024?")
  Read: the year, ALL its months, then the weeks of the 2-3 most significant months.
  Not: days or raw entries, unless asked.
MONTH question ("How was February?", "the last 4 weeks")
  Read: the year (context), the month, ALL its weeks, then 1-2 notable days per week.
  Not: every day; raw entries, unless asked.
WEEK question ("the week of June 2nd")
  Read: the month (context), the week, ALL its days, then raw entries for 1-2 days that stand out.
DAY question ("What happened on January 15th?")
  Read: the month and week (context), the day, and ALWAYS that day's raw entry.
PERSON question ("How did things go with X?")
  Read: get_entity_profile, then day summaries for the key dates in its evidence_log.
  search_full_text(name) finds dates the profile does not cover.

Go one level deeper than this only if:
  - key_events match the question,
  - a score is extreme (see below),
  - the summary mentions a pivotal event without explaining it, or
  - the user asks for exact words.

--- FIELDS IN A SUMMARY ---

  summary, emotional_tone, overall_vibe, peak_moment   the period in brief
  key_events          what happened; the main filter for choosing where to look deeper
  scalar_metrics      energy, social connectedness, forward momentum and emotional valence, each
                      scored 1-5. Most periods score 2-3, so 1, 4 and 5 are the notable ones
  narrative_threads   ongoing life arcs, open or closed
  significant_delta, context_bridge   change from the previous period; what carries over
  relational_map, entity_mentions     people in the period
  growth_markers, coping_mechanisms, avoidance_signals, physiological_flags
  self_perception_snapshot, values_in_tension, questions_raised
  source_units        the periods one level down that this summary was built from. Entries added
                      to the diary later may be missing from it

To scan many periods cheaply: get_summary(level, dates, fields=["summary","key_events","scalar_metrics"]).
Then read the interesting ones in full.

--- EXAMPLES ---

"How was my February 2026?"
  1. get_summary("year", ["2026"]) and get_summary("month", ["2026-02"])
  2. get_summary("week", <source_units of that month>)
  3. get_summary("day", <1-2 notable days per week>), then answer.

"How was January 15th 2025?"
  1. get_summary("month", ["2025-01"]) and get_summary("week", ["2025-01-15"])
     A mid-week date returns a hint with the start of its week; request that.
  2. get_summary("day", ["2025-01-15"]) and get_raw_entry(["2025-01-15"], role="user"), then answer.

"When did I first write about running?"
  search_full_text("running"): results are oldest first. Try related words too.
"""
