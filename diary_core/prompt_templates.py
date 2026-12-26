"""
prompt_templates.py
===================
Every prompt used by the hierarchical summariser (day -> week -> month -> year).

HOW A PROMPT IS LAID OUT
  1. Task, rules and output format. These never change between two calls at the
     same level, so they come first: llama.cpp keeps the processed prefix and only
     has to read the new part of the next prompt.
  2. Background from earlier periods (historical mode only).
  3. The material to summarise.
  4. A two-line reminder. Small models follow the last thing they read, and the
     material can be long enough to push the format out of focus.

WHAT THE OUTPUT IS FOR
  * Index fields (OVERALL_VIBE ... CONTEXT_BRIDGE) are read by a search agent that
    decides which period to open next. They must be specific and dated.
  * Narrative fields (SUMMARY, EMOTIONAL_TONE, QUESTIONS_RAISED) are read by people
    and by the agent when it writes an answer.

TEMPORAL RULES
  Day and week summaries record only what was known at the time.
  Month and year summaries look back and may say how things turned out.

PLACEHOLDERS
    {date}              the period being summarised
    {entries}           raw entries (day) or child summaries (week, month, year)
    {history}           earlier periods, historical templates only
    {n}                 how many earlier periods are actually included
    {grandchild_items}  optional extra detail from two levels down, or empty

The section labels are a contract with ``llm_client`` and with the MCP server.
Renaming one means changing both.
"""

from __future__ import annotations

SYSTEM_PROMPT = (
    "You are a careful archivist who summarises a private diary. "
    "You report only what the text says and you follow the requested output format exactly."
)

# ─────────────────────────────────────────────────────────────────────────────
#  Rules shared by all levels
# ─────────────────────────────────────────────────────────────────────────────

_RULES = """\
RULES
1. Use only the material given below. Do not invent events, names, dates, causes, feelings or
   numbers. A short, true answer is better than a full-looking one.
2. If the material does not say, write "none" for a list or text field and "unknown" for a rating
   or date. Do not guess to fill a field.
3. Keep uncertainty. If the author was unsure, planning or worrying, say so ("planned to call",
   "worried that"). Do not turn a plan, fear or guess into something that happened.
4. Copy dates, names and numbers exactly. Write every date as YYYY-MM-DD.
5. Name people the way the material names them. Do not merge two people or guess a surname.
6. Do not diagnose. Describe what the author wrote, not a condition they might have."""

_DAY_SOURCE_RULES = """\
7. Each message is labelled [time - user] or [time - assistant].
   "user" is the author of the diary. Only these messages are evidence of what happened, what the
   author did, felt or thought.
   "assistant" is an AI chatbot replying to the author. Its advice, praise, theories and examples
   are not facts about the author. Use them only to understand what a user message refers to.
   Never list a chatbot suggestion as an event, an insight or a habit of the author.
8. If a user message quotes or pastes other text (an article, a prompt, someone's message), do not
   treat that text as the author's own experience."""

_ROLLUP_SOURCE_RULES = """\
7. The material is a set of {child}-level summaries, not the diary itself. You cannot check them, so
   do not add detail they lack or make a claim stronger than they do.
8. If two summaries disagree, prefer the more specific one, or state both.
9. Give each event the exact day it happened, taken from the summaries. Never use the first day of a
   week or month as a stand-in."""

_FORWARD_ONLY = (
    "Write from inside the period: record what was known and felt then, with no hindsight."
)
_RETROSPECTIVE = (
    "Look back over the whole period: say how threads developed and which patterns repeated. "
    "Call something a pattern only if at least two summaries show it, and give the dates."
)

# ─────────────────────────────────────────────────────────────────────────────
#  Output format
# ─────────────────────────────────────────────────────────────────────────────

_FORMAT_INTRO = """\
OUTPUT FORMAT
Plain text, no Markdown (no ** or #). Write every section below once, in this order, starting each
with its label in capitals and a colon. Text in <angle brackets> tells you what to write: replace it
and do not copy it. Where options are separated by |, choose exactly one."""

_VIBE = """\
OVERALL_VIBE: <THRIVING | POSITIVE | NEUTRAL | MIXED | NEGATIVE | CRISIS>
  (THRIVING: exceptionally good. POSITIVE: mostly good. NEUTRAL: flat or uneventful. MIXED: clear
  ups and clear downs. NEGATIVE: mostly low or stressed. CRISIS: acute distress or an emergency
  that the author describes, not merely a bad period.)"""

_TIME_OF_DAY = """\
TIME_OF_DAY_TEXTURE: <MORNING_HEAVY | EVENING_HEAVY | BALANCED | ALL_DAY>
  (when most of the activity or writing took place; BALANCED if unclear)"""

_INDEX_FIELDS = """\
KEY_EVENTS:
- [YYYY-MM-DD]: <one factual sentence: who did what> (<low | medium | high> significance)
  ({event_scope} One line per event. Write "none" if nothing happened.)

PEAK_MOMENT: <YYYY-MM-DD> — <the single most significant moment, in one sentence>

SCALAR_METRICS:
  ENERGY_LEVEL: <1-5 or unknown> (1 exhausted, 3 ordinary, 5 vibrant)
  SOCIAL_CONNECTEDNESS: <1-5 or unknown> (1 isolated, 3 ordinary contact, 5 deeply connected)
  FORWARD_MOMENTUM: <1-5 or unknown> (1 stuck, 3 steady, 5 clear progress)
  EMOTIONAL_VALENCE: <1-5 or unknown> (1 very distressed, 3 neutral, 5 very content)
  SCALAR_NOTES: <one sentence naming the evidence for the most notable rating>

NARRATIVE_THREADS:
- thread_<short_slug>: status: <new | ongoing | escalating | resolving | resolved | dormant>
  description: <one sentence: what this storyline is about>
  first_seen: <YYYY-MM-DD, the earliest date in the material or background, or unknown>
  last_active: <YYYY-MM-DD>
  (Storylines worth following over time, at most {max_threads}. Reuse a slug from the background if
  it is the same storyline.)

SIGNIFICANT_DELTA:
  mood_shift: <one sentence compared with the previous {level}>
  energy_shift: <one sentence>
  new_threads: <slugs, comma-separated, or none>
  resolved_threads: <slugs, comma-separated, or none>
  new_entities: <people or places not in the background, or none>
  notable_change: <one sentence>
  (Compare only with the background given below. If there is none, write FIRST_ENTRY on each line.)

PHYSIOLOGICAL_FLAGS:
  SLEEP: <normal | disrupted | poor | good | not_mentioned>
  ILLNESS: <illness, injury or symptom, or none>
  ENERGY_PATTERN: <how physical energy moved, or none>
  SOMATIC_NOTES: <body sensations mentioned, or none>
  SUBSTANCES: <alcohol, caffeine, medication or drugs mentioned, or none>

RELATIONAL_MAP:
- <name or role>: valence: <warm | neutral | tense | absent | conflicted | missing_them>
  interaction_type: <in person | call | messages | argument | mentioned only>
  emotional_weight: <low | medium | high>
  notable: <one sentence, or none>
  (One item per person {people_scope}. The author and the chatbot are not people here.)

ENTITY_MENTIONS:
- name_as_written: <the name or role exactly as written>
  normalized_name: <the same name in lower case with underscores, nothing added>
  valence: <warm | neutral | tense | conflicted | absent>
  interaction_summary: <one or two sentences: what happened, how the author felt, the outcome>
  source_date: <YYYY-MM-DD>
  (The same people as in RELATIONAL_MAP, or "none".)

AVOIDANCE_SIGNALS:
- No mention of <topic or person> despite <why the background makes it expected>
  (Needs evidence in the background. Otherwise write "none".)

GROWTH_MARKERS:
- <YYYY-MM-DD> — <an insight the author stated or something they did for the first time, or none>

COPING_MECHANISMS:
  OBSERVED: <what the author actually did when under strain, comma-separated, or none>
  PATTERN_NOTES: <one sentence, or none>

VALUES_IN_TENSION:
- Wants <X> but also <Y> — visible in <brief example>
  (Write "none" if the material shows no such conflict.)

SELF_PERCEPTION_SNAPSHOT:
  AGENCY: <high | medium | low | unknown>
  SELF_CRITICISM: <elevated | moderate | low | not_present>
  IDENTITY_NOTES: <one sentence, or none>
  NOTABLE_SELF_TALK: <a short exact quote about themselves, or none>

CONTEXT_BRIDGE:
  CARRYING_FROM_PREVIOUS: <unresolved matters inherited from the background, or none>
  OPEN_QUESTIONS_ENTERING: <questions open at the start, or none>
  SETS_UP_FOR_NEXT: <one sentence: what is unresolved at the end>"""

_NARRATIVE_FIELDS = """\
SUMMARY: <{sentences} sentences of plain prose, fewer if little happened. Say what happened and how
  it felt, in order, with names and dates. Lead with what mattered most to the author. Do not list
  what was not mentioned.>

EMOTIONAL_TONE: <one phrase describing how the mood moved>

QUESTIONS_RAISED:
- <an open question the author has, one per line, or none>"""

# ─────────────────────────────────────────────────────────────────────────────
#  Level-specific wording
# ─────────────────────────────────────────────────────────────────────────────

_LEVELS: dict[str, dict[str, str]] = {
    "day": {
        "child": "",
        "stance": _FORWARD_ONLY,
        "heading": "DIARY MESSAGES FOR {date}",
        "event_scope": "Include small events the author recorded.",
        "people_scope": "the author mentions",
        "max_threads": "8",
        "sentences": "6-10",
        "history": "BACKGROUND: the author's messages from the previous {n} recorded day(s)",
    },
    "week": {
        "child": "day",
        "stance": _FORWARD_ONLY,
        "heading": "DAY-LEVEL SUMMARIES FOR THE WEEK STARTING {date}",
        "event_scope": "Keep every high and medium event of each day.",
        "people_scope": "who appears in the summaries",
        "max_threads": "10",
        "sentences": "8-12",
        "history": "BACKGROUND: the previous {n} week(s), in brief",
    },
    "month": {
        "child": "week",
        "stance": _RETROSPECTIVE,
        "heading": "WEEK-LEVEL SUMMARIES FOR {date}",
        "event_scope": "Choose the 10-20 events that mattered most.",
        "people_scope": "who mattered this month",
        "max_threads": "12",
        "sentences": "10-15",
        "history": "BACKGROUND: the previous {n} month(s), in brief",
    },
    "year": {
        "child": "month",
        "stance": _RETROSPECTIVE,
        "heading": "MONTH-LEVEL SUMMARIES FOR {date}",
        "event_scope": "Choose the 15-25 events that shaped the year.",
        "people_scope": "who mattered this year",
        "max_threads": "15",
        "sentences": "15-20",
        "history": "BACKGROUND: the previous {n} year(s), in brief",
    },
}


def _build_template(level: str, historical: bool) -> str:
    """Compose one template from the shared blocks.

    Building all templates from the same blocks keeps the field definitions
    identical at every level, which is what lets an agent compare them.

    Args:
        level: "day", "week", "month" or "year".
        historical: Whether the template has a background section.

    Returns:
        A template string that still contains the ``str.format`` placeholders.
    """
    spec = _LEVELS[level]
    is_day = level == "day"

    def fill(block: str) -> str:
        # str.replace rather than str.format, so {date} and friends survive.
        for name in ("child", "event_scope", "people_scope", "max_threads", "sentences"):
            block = block.replace("{" + name + "}", spec[name])
        return block.replace("{level}", level)

    source = "the messages of one day" if is_day else f"{spec['child']}-level summaries"
    parts = [
        f"TASK\nWrite one {level}-level summary of the author's diary from {source}. {spec['stance']}",
        _RULES + "\n" + fill(_DAY_SOURCE_RULES if is_day else _ROLLUP_SOURCE_RULES),
        _FORMAT_INTRO,
        _VIBE,
    ]
    if level in ("day", "week"):
        parts.append(_TIME_OF_DAY)
    parts += [fill(_INDEX_FIELDS), fill(_NARRATIVE_FIELDS)]
    if historical:
        parts.append(
            f"=== {spec['history']} ===\n"
            "(For continuity only. Do not summarise it or list its events.)\n{history}"
        )
    parts.append(f"=== {spec['heading']} ===\n{{entries}}")
    if not is_day:
        parts.append("{grandchild_items}")
    parts.append(
        f"=== END OF MATERIAL ===\nNow write the {level}-level summary for {{date}} only, "
        "in the output format above.\nStart with OVERALL_VIBE: and end with QUESTIONS_RAISED:."
    )
    return "\n\n".join(parts) + "\n"


# ─────────────────────────────────────────────────────────────────────────────
#  Supporting prompts
# ─────────────────────────────────────────────────────────────────────────────

GRANDCHILD_INTRO = """\
=== MORE DETAIL ON THE SAME PERIOD ===
(The same days again at a finer level. Use this to check facts and dates. Do not count an event twice.)
"""

# Used only when one day is too long for the model's context window.
DAY_PART_NOTES = """\
TASK
This is PART OF ONE DAY ({part} of {parts}) of a private diary, too long to read in one go. Write notes
that someone else will use to summarise the whole day.

""" + _RULES + "\n" + _DAY_SOURCE_RULES + """

OUTPUT FORMAT
A plain bullet list in time order, one fact per bullet:
- [HH:MM] <what the author did, felt, decided or said, with names and exact numbers>
No introduction and no conclusion.

=== DIARY MESSAGES FOR {date}, PART {part} OF {parts} ===
{entries}
"""

DAY_NOTES_HEADER = "(This day was too long to read at once. These are notes taken from all of it.)\n"

RETRY_REMINDER = """\

Your previous answer could not be used: {problems}. Answer again. Write every section, keep each one
short, and make sure to reach SUMMARY, EMOTIONAL_TONE and QUESTIONS_RAISED.
"""

# ── Ingestion prompts (short answers, one call per message or line) ──────────

CLASSIFY_SYSTEM = """\
You are a message classifier. You get one user message and the start of the AI reply.
Decide what the USER message is about and answer with exactly one of these categories:
{categories}

Rules:
- Answer with the category name only, spelled as above. No other words or punctuation.
- Judge by the user message. Use the AI reply only if the user message is unclear by itself.
- Use "other" only if no other category fits.
"""

CLASSIFY_USER = """\
USER MESSAGE:
{user}

AI REPLY (start):
{response_preview}
"""

DATE_SYSTEM = """\
You are a date extraction assistant. You get one line from a diary file.
Decide whether the line is a date heading, meaning it starts a new diary entry.

Rules:
- If it is, answer with only that date as YYYY-MM-DD.
- If the line merely mentions a date inside a sentence, or has no year, answer NONE.
- Numeric dates are day first: 5.3.2022 is 2022-03-05.
- If the day is missing, use 01: "May 2022" is 2022-05-01.
- If the heading is a range of days, use the first day.
- No other words.
"""

DATE_USER = """\
DIARY SNIPPET:
\"\"\"{snippet}\"\"\"

DATE (YYYY-MM-DD or NONE):
"""

ENTITY_SYNTHESIS = """\
Below are dated notes about {entity} from a private diary.

{entity_timeline}

Using only these notes, describe how the author's relationship with {entity} developed: the main
phases with dates, recurring patterns, and what is still open. Say so where the notes are thin or
contradict each other. Do not guess at {entity}'s motives or diagnose anyone. Write 2-4 paragraphs.
"""


# ─────────────────────────────────────────────────────────────────────────────
#  Template registry
# ─────────────────────────────────────────────────────────────────────────────

TEMPLATES: dict[str, str] = {
    f"{level}_{mode}": _build_template(level, historical=mode == "historical")
    for mode in ("isolated", "historical")
    for level in _LEVELS
}
TEMPLATES["entity_synthesis"] = ENTITY_SYNTHESIS


def get_template(key: str) -> str:
    """Return a template by key.

    Args:
        key: For example "day_historical".

    Returns:
        The template text with its placeholders.

    Raises:
        KeyError: If the key is unknown.
    """
    if key not in TEMPLATES:
        raise KeyError(
            f"Unknown template key: {key!r}. Available: {list(TEMPLATES)}"
        )
    return TEMPLATES[key]
