"""
summarizer.py
=============
Builds prompts, calls the model and turns answers into SummaryUnit records.

This module does not decide *what* needs summarising (see ``staleness``) or in which
order (see ``hierarchy_builder``). It has two entry points:

  summarize_day()     raw entries of one day   -> day summary
  summarize_rollup()  child summaries          -> week, month or year summary

Neither touches the database, so days can be summarised from several threads at once.

Modes
  isolated     the period on its own
  historical   preceded by background from earlier periods
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Callable, Optional

from .llm_client import LLMClient, LLMError, LLMResponse
from .prompt_templates import (
    DAY_NOTES_HEADER,
    DAY_PART_NOTES,
    GRANDCHILD_INTRO,
    RETRY_REMINDER,
    SYSTEM_PROMPT,
    get_template,
)
from .response_parser import find_problems
from .schema import DayEntries, RawEntry, SummaryUnit
from .staleness import fingerprint_children, fingerprint_day
from .token_estimator import CHARS_PER_TOKEN, estimate as estimate_tokens

logger = logging.getLogger(__name__)

LogCallback = Callable[[str], None]

# Kept free for the chat template and for error in the token estimate.
SAFETY_TOKENS = 2000
# An assistant reply is never shortened below this many characters.
MIN_ASSISTANT_CHARS = 400
SHORTENED_MARK = " [... chatbot reply shortened]"
MAX_ATTEMPTS = 2

# Fields copied one-to-one from the parsed answer to the SummaryUnit.
_TEXT_FIELDS = (
    "summary", "emotional_tone", "energy_level", "social_connectedness", "forward_momentum",
    "overall_vibe", "time_of_day_texture", "peak_moment", "scalar_metrics", "narrative_threads",
    "significant_delta", "physiological_flags", "relational_map", "entity_mentions",
    "avoidance_signals", "growth_markers", "coping_mechanisms", "self_perception_snapshot",
    "values_in_tension", "context_bridge",
)

# What a parent sees of a child, in order: (heading, attribute).
_CONTEXT_FIELDS = (
    ("Summary", "summary"), ("Tone", "emotional_tone"), ("Events", "key_events"),
    ("Vibe", "overall_vibe"), ("Peak", "peak_moment"), ("Threads", "narrative_threads"),
    ("Metrics", "scalar_metrics"), ("Delta", "significant_delta"), ("Physio", "physiological_flags"),
    ("Relations", "relational_map"), ("Avoidance", "avoidance_signals"), ("Growth", "growth_markers"),
    ("Coping", "coping_mechanisms"), ("Self-perception", "self_perception_snapshot"),
    ("Values-tension", "values_in_tension"), ("Open questions", "questions_raised"),
    ("Bridge", "context_bridge"),
)
# Background only has to show where things stood, so it gets the short version.
_BRIEF_FIELDS = tuple(
    pair for pair in _CONTEXT_FIELDS
    if pair[1] in {"summary", "emotional_tone", "overall_vibe", "narrative_threads", "context_bridge"}
)


class SummaryQualityError(LLMError):
    """The model answered, but the answer is not fit to be stored."""


@dataclass
class SummarizationConfig:
    """Settings for one summarisation run.

    Attributes:
        mode: "isolated" or "historical".
        history_n: Calendar days of raw text given as background to a day.
        rollup_history_n: Earlier weeks, months or years given as background to a rollup.
        history_roles: Whose messages are included in the background days. None means everyone.
        context_window: The model's context size in tokens.
        output_budget: Tokens reserved for the answer.
        max_tokens: Limit sent to the model, thinking included.
        temperature: Sampling temperature.
        output_format: "section" or "json".
        custom_templates: Template overrides by key.
        concurrency: Day summaries requested at the same time.
        api_key: Kept for callers that still pass it. The client holds the key.
        inject_grandchild_data: Add material from two levels down to rollups.
        refresh_legacy: Also redo older summaries that look outdated.
    """

    mode: str = "isolated"
    history_n: int = 3
    context_window: int = 262_144
    output_budget: int = 1024
    max_tokens: int = 1024
    temperature: float = 0.3
    output_format: str = "section"
    custom_templates: dict[str, str] = field(default_factory=dict)
    concurrency: int = 1
    api_key: str = field(default="", repr=False)
    inject_grandchild_data: bool = False
    rollup_history_n: int = 3
    history_roles: Optional[tuple[str, ...]] = None
    refresh_legacy: bool = False

    def __post_init__(self) -> None:
        """Accept None for custom_templates and reject an impossible budget."""
        self.custom_templates = self.custom_templates or {}
        if self.prompt_budget <= 0:
            raise ValueError(
                f"context_window ({self.context_window}) must be larger than output_budget "
                f"({self.output_budget}) plus {SAFETY_TOKENS} tokens of safety margin"
            )

    @property
    def prompt_budget(self) -> int:
        """Tokens available for the prompt."""
        return self.context_window - self.output_budget - SAFETY_TOKENS

    def template(self, key: str) -> str:
        """Return the custom template for ``key``, or the built-in one."""
        return self.custom_templates.get(key) or get_template(key)


# ─────────────────────────────────────────────
#  Text assembly
# ─────────────────────────────────────────────

def format_summary(unit: SummaryUnit, brief: bool = False) -> str:
    """Render a summary as input for another prompt.

    Args:
        unit: The summary to render.
        brief: Only the fields that show where things stood.
    """
    lines = [f"[{unit.period_start} — {unit.period_end}]"]
    for heading, attribute in _BRIEF_FIELDS if brief else _CONTEXT_FIELDS:
        value = getattr(unit, attribute)
        if isinstance(value, list):
            value = "\n".join(f"- {item}" for item in value)
        if value:
            lines.append(f"{heading}:{chr(10) if chr(10) in value else ' '}{value}")
    return "\n".join(lines)


def join_summaries(units: list[SummaryUnit], brief: bool = False) -> str:
    """Render several summaries with a visible divider."""
    return "\n\n---\n\n".join(format_summary(unit, brief) for unit in units)


def shorten_assistant_replies(day: DayEntries, max_chars: int) -> DayEntries:
    """Shorten chatbot replies evenly until the day fits in ``max_chars``.

    The author's own messages are never touched. The result can still be too long
    if those alone exceed the limit.
    """
    replies = [e for e in day.entries if e.role == "assistant"]
    excess = len(day.combined_text) - max_chars
    if excess <= 0 or not replies:
        return day
    # Lower a common cap until enough is saved. Long replies lose text first.
    cap = max(len(e.text) for e in replies)
    while excess > 0 and cap > MIN_ASSISTANT_CHARS:
        cap = max(MIN_ASSISTANT_CHARS, int(cap * 0.8))
        saved = sum(max(0, len(e.text) - cap - len(SHORTENED_MARK)) for e in replies)
        excess = len(day.combined_text) - max_chars - saved

    def shorten(entry: RawEntry) -> RawEntry:
        if entry.role != "assistant" or len(entry.text) <= cap + len(SHORTENED_MARK):
            return entry
        return RawEntry(entry.date, entry.time, entry.source, entry.source_file,
                        entry.text[:cap] + SHORTENED_MARK, entry.role)

    return DayEntries(day.date, [shorten(e) for e in day.entries])


def split_text(text: str, max_chars: int) -> list[str]:
    """Split text into parts of at most ``max_chars``, at paragraph or line breaks if possible."""
    parts = []
    while len(text) > max_chars:
        cut = max(text.rfind("\n\n", max_chars // 2, max_chars), text.rfind("\n", max_chars // 2, max_chars))
        cut = cut if cut > 0 else max_chars
        parts.append(text[:cut].strip())
        text = text[cut:]
    return [part for part in parts + [text.strip()] if part]


# ─────────────────────────────────────────────
#  Summarizer
# ─────────────────────────────────────────────

class Summarizer:
    """Produces summaries from entries or from lower-level summaries."""

    def __init__(
        self,
        client: LLMClient,
        config: SummarizationConfig,
        log: Optional[LogCallback] = None,
    ):
        """Create a summarizer.

        Args:
            client: Where model calls go.
            config: Run settings.
            log: Receives progress messages for the person watching.
        """
        self.client = client
        self.config = config
        self.log = log or (lambda msg: None)

    # ── Days ───────────────────────────────────────────────────────────────

    def summarize_day(self, days: list[DayEntries], idx: int) -> SummaryUnit:
        """Summarise ``days[idx]``, using the days before it as background.

        Raises:
            LLMError: If the model is unavailable or gives no usable answer.
        """
        day = days[idx]
        entries_text = self._fit_day(day)
        prompt = self.build_day_prompt(days, idx, entries_text)
        response = self._ask(prompt, f"day {day.date}")
        mode = f"historical_{self.config.history_n}" if self.config.mode == "historical" else "isolated"
        return self._to_unit(
            response, "day", day.date, day.date,
            source_units=[day.date],
            source_entry_count=len(day.entries),
            source_hash=fingerprint_day(day),
            mode=mode,
        )

    def build_day_prompt(self, days: list[DayEntries], idx: int, entries_text: str) -> str:
        """Fill the day template with as many background days as fit, newest first."""
        day = days[idx]
        historical = self.config.mode == "historical"
        template = self.config.template(f"day_{'historical' if historical else 'isolated'}")
        room = self._max_chars - len(template) - len(entries_text)

        background: list[str] = []
        if historical:
            oldest = (date.fromisoformat(day.date) - timedelta(days=self.config.history_n)).isoformat()
            for previous in reversed(days[:idx]):
                if previous.date < oldest:
                    break
                text = previous.combined_text_filtered(self.config.history_roles)
                block = f"[{previous.date}]\n{text}"
                if len(block) + 2 > room:
                    break
                if text:
                    background.insert(0, block)
                    room -= len(block) + 2
        return template.format(
            date=day.date,
            entries=entries_text,
            history="\n\n".join(background) or "(none)",
            n=len(background),
        )

    def _fit_day(self, day: DayEntries) -> str:
        """Return the day's text, condensed only if it cannot fit in one prompt.

        Chatbot replies are shortened first. If the author's own text is still too
        long, the day is read in parts and the notes from all parts are used, so
        nothing is silently cut off.
        """
        mode = "historical" if self.config.mode == "historical" else "isolated"
        limit = self._max_chars - len(self.config.template(f"day_{mode}"))
        if len(day.combined_text) <= limit:
            return day.combined_text

        text = shorten_assistant_replies(day, limit).combined_text
        if len(text) <= limit:
            self.log(f"    {day.date} is long: chatbot replies were shortened to fit.")
            return text

        parts = split_text(text, self._max_chars - len(DAY_PART_NOTES))
        self.log(f"    {day.date} is too long for one prompt: reading it in {len(parts)} parts.")
        notes = []
        for number, part in enumerate(parts, start=1):
            prompt = DAY_PART_NOTES.format(date=day.date, part=number, parts=len(parts), entries=part)
            response = self._complete(prompt)
            if response.finish_reason == "length":
                raise SummaryQualityError(f"day {day.date}: notes for part {number} were cut off")
            notes.append(response.parsed.clean_text)
        combined = DAY_NOTES_HEADER + "\n".join(notes)
        if len(combined) > limit:
            raise SummaryQualityError(
                f"day {day.date} does not fit even as notes. Increase context_window."
            )
        return combined

    # ── Weeks, months, years ───────────────────────────────────────────────

    def summarize_rollup(
        self,
        unit: str,
        period_start: str,
        children: list[SummaryUnit],
        history: Optional[list[SummaryUnit]] = None,
        grandchildren: Optional[list[DayEntries | SummaryUnit]] = None,
    ) -> SummaryUnit:
        """Summarise child summaries into one week, month or year.

        Args:
            unit: "week", "month" or "year".
            period_start: Key the summary is stored under.
            children: Summaries of the level below, oldest first.
            history: Earlier summaries of the same level, oldest first.
            grandchildren: Optional material from two levels down.

        Raises:
            LLMError: If the model is unavailable or gives no usable answer.
        """
        prompt = self.build_rollup_prompt(unit, period_start, children, history or [], grandchildren or [])
        response = self._ask(prompt, f"{unit} {period_start}")
        return self._to_unit(
            response, unit, period_start, children[-1].period_end,
            source_units=[c.period_start for c in children],
            source_entry_count=sum(c.source_entry_count for c in children),
            source_hash=fingerprint_children(children),
            mode=self.config.mode,
        )

    def build_rollup_prompt(
        self,
        unit: str,
        period_start: str,
        children: list[SummaryUnit],
        history: list[SummaryUnit],
        grandchildren: list[DayEntries | SummaryUnit],
    ) -> str:
        """Fill a rollup template, giving up the least important material first.

        Order: extra detail (oldest first), background (oldest first), then the
        long form of the child summaries.
        """
        historical = self.config.mode == "historical"
        template = self.config.template(f"{unit}_{'historical' if historical else 'isolated'}")
        history = list(history) if historical else []
        extra = [
            f"[{g.date}]\n{g.combined_text}" if isinstance(g, DayEntries) else format_summary(g)
            for g in grandchildren
        ]
        brief_children = False
        while True:
            prompt = template.format(
                date=period_start,
                entries=join_summaries(children, brief=brief_children),
                history=join_summaries(history, brief=True) or "(none)",
                n=len(history),
                grandchild_items=GRANDCHILD_INTRO + "\n\n---\n\n".join(extra) if extra else "",
            )
            if len(prompt) <= self._max_chars:
                return prompt
            if extra:
                extra.pop(0)
            elif history:
                history.pop(0)
            elif not brief_children:
                self.log(f"    {unit} {period_start} is long: using the short form of its summaries.")
                brief_children = True
            else:
                raise SummaryQualityError(
                    f"{unit} {period_start} does not fit in the context window. Increase context_window."
                )

    # ── Entities ───────────────────────────────────────────────────────────

    def synthesize_entity(self, label: str, timeline: list[dict]) -> str:
        """Describe how the relationship with one person developed.

        Args:
            label: The person's name.
            timeline: Dicts with "period_start" and "note", oldest first.
        """
        items = [f"[{e['period_start']}]: {e['note']}" for e in timeline]
        template = self.config.template("entity_synthesis")
        while items and len(template) + sum(len(i) + 2 for i in items) > self._max_chars:
            items.pop(0)
        prompt = template.format(entity=label, entity_timeline="\n\n".join(items) or "(none)")
        return self._complete(prompt).parsed.clean_text

    # ── Model calls ────────────────────────────────────────────────────────

    @property
    def _max_chars(self) -> int:
        """Prompt budget in characters, system prompt already deducted."""
        return int(self.config.prompt_budget * CHARS_PER_TOKEN) - len(SYSTEM_PROMPT)

    def _complete(self, prompt: str) -> LLMResponse:
        """Send one prompt with the configured settings."""
        return self.client.complete(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=prompt,
            max_tokens=self.config.max_tokens,
            temperature=self.config.temperature,
            output_format=self.config.output_format,
            estimated_input_tokens=estimate_tokens(prompt).estimated_tokens,
        )

    def _ask(self, prompt: str, label: str) -> LLMResponse:
        """Ask for a summary, and once more if the answer is unusable or incomplete.

        Raises:
            SummaryQualityError: If no attempt produced a summary fit to store.
        """
        tokens = estimate_tokens(prompt).estimated_tokens
        self.log(f"→ {label}: ~{tokens:,} of {self.config.prompt_budget:,} prompt tokens")
        usable: Optional[LLMResponse] = None
        problems: list[str] = []
        for attempt in range(MAX_ATTEMPTS):
            reminder = RETRY_REMINDER.format(problems="; ".join(problems)) if attempt else ""
            response = self._complete(prompt + reminder)
            problems, fatal = find_problems(response.structured, response.finish_reason)
            if not problems:
                return response
            usable = usable if fatal else response
            self.log(f"    ⚠ {label}, attempt {attempt + 1}: {'; '.join(problems)}")
        if usable is None:
            raise SummaryQualityError(f"{label}: {'; '.join(problems)}")
        return usable

    def _to_unit(
        self, response: LLMResponse, unit: str, period_start: str, period_end: str, **metadata: object,
    ) -> SummaryUnit:
        """Combine the parsed answer with processing metadata."""
        fields = response.structured
        entities = fields.get("entities")
        return SummaryUnit(
            unit=unit,
            period_start=period_start,
            period_end=period_end,
            key_events=fields.get("key_events") or [],
            questions_raised=fields.get("questions_raised") or [],
            entities=entities if isinstance(entities, dict) else {},
            **{name: fields.get(name) for name in _TEXT_FIELDS},
            thinking_trace=response.parsed.thinking_trace,
            token_count_input=response.input_tokens,
            token_count_output=response.output_tokens,
            model_used=self.client.model_name,
            processing_time_seconds=round(response.elapsed_seconds, 2),
            timestamp_processed=datetime.now().isoformat(timespec="seconds"),
            **metadata,
        )
