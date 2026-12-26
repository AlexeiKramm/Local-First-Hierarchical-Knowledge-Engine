"""
hierarchy_builder.py
====================
Runs the summarisation pipeline: raw entries -> days -> weeks -> months -> years.

Each level is built from the stored summaries of the level below. At every level the
builder asks ``staleness`` what is missing or out of date, and does only that. An old
summary stays in place until its replacement has been saved, so a failed or
interrupted run never leaves a gap.
"""

from __future__ import annotations

import threading
import time
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from datetime import date
from functools import partial
from itertools import groupby
from typing import Callable, Optional

from .llm_client import LLMClient, LLMError, LLMUnavailableError
from .progress_manager import ProgressManager
from .schema import DayEntries, SummaryUnit
from .staleness import REMOVED, day_reason, rollup_reason
from .summarizer import SummarizationConfig, Summarizer

LogCallback = Callable[[str], None]
DateRange = tuple[str, str]

LEVELS = ("day", "week", "month", "year")
CHILD_LEVEL = {"week": "day", "month": "week", "year": "month"}

# Give up after this many connection failures in a row: the server is gone.
MAX_UNAVAILABLE = 2


class HierarchyBuilder:
    """Brings the stored summary hierarchy up to date.

    Attributes:
        failures: "level key: reason" for everything that could not be produced in
            the last run. A later run tries these again.
    """

    def __init__(
        self,
        client: LLMClient,
        progress: ProgressManager,
        config: SummarizationConfig,
        log: Optional[LogCallback] = None,
        pause_event: Optional[threading.Event] = None,
        stop_event: Optional[threading.Event] = None,
    ):
        """Create a builder.

        Args:
            client: Where model calls go.
            progress: Access to stored summaries.
            config: Run settings.
            log: Receives progress messages.
            pause_event: While set, no new work is started.
            stop_event: Once set, running requests finish and nothing new starts.
        """
        self.progress = progress
        self.config = config
        self.log = log or (lambda msg: None)
        self.pause_event = pause_event
        self.stop_event = stop_event
        self.failures: list[str] = []
        self._unavailable = 0
        self._summarizer = Summarizer(client=client, config=config, log=self.log)

    # ── Planning ───────────────────────────────────────────────────────────

    def plan(
        self, days: list[DayEntries], target_range: Optional[DateRange] = None,
    ) -> dict[str, dict[str, str]]:
        """Work out what a run would do, without calling a model.

        Returns:
            For each level, a dict of period key to reason.
        """
        stored = {level: self.progress.load_by_key(level) for level in LEVELS}
        pending = self.progress.pending_days()
        plan: dict[str, dict[str, str]] = {level: {} for level in LEVELS}
        plan["day"] = {day: REMOVED for day in sorted(self.progress.removed_days())}
        for day in days:
            if _in_range(day.date, day.date, target_range):
                reason = day_reason(day, stored["day"].get(day.date), pending, self.config.refresh_legacy)
                if reason:
                    plan["day"][day.date] = reason

        # Stand-ins for summaries that do not exist yet, so the levels above can be grouped.
        units = [
            stored["day"].get(d.date) or SummaryUnit("day", d.date, d.date) for d in days
        ]
        for level in LEVELS[1:]:
            parents = []
            for key, children in group_children(level, units):
                existing = self._existing(level, key, children, stored[level])
                redone = [c for c in children if c.period_start in plan[CHILD_LEVEL[level]]]
                reason = rollup_reason(children, existing, self.config.refresh_legacy)
                if not reason and redone:
                    reason = f"contains {len(redone)} updated {CHILD_LEVEL[level]}(s)"
                if reason and _in_range(children[0].period_start, children[-1].period_end, target_range):
                    plan[level][key] = reason
                parents.append(existing or SummaryUnit(level, key, children[-1].period_end))
            units = parents
        return plan

    # ── Running ────────────────────────────────────────────────────────────

    def run(
        self,
        days: list[DayEntries],
        levels: tuple[str, ...] = LEVELS,
        target_range: Optional[DateRange] = None,
        cascade_updates: bool = True,
    ) -> dict[str, list[SummaryUnit]]:
        """Produce every missing or outdated summary.

        Args:
            days: All days of the diary, oldest first. Days outside the target range
                are still needed as background.
            levels: Levels to produce.
            target_range: Only touch periods that overlap these dates. A week, month or
                year that does is always built from all of its children.
            cascade_updates: Refresh existing weeks, months and years when something
                below them changed. If False, only missing ones are created.

        Returns:
            For each requested level, the current summaries in range.
        """
        self.failures = []
        self._unavailable = 0
        results: dict[str, list[SummaryUnit]] = {}
        unfinished: set[str] = set()

        self._drop_removed_days()
        if "day" in levels:
            self.log("\n═══ DAY SUMMARIES ═══")
            unfinished = self._run_days(days, target_range)
        day_units = list(self.progress.load_by_key("day").values())
        results["day"] = [u for u in day_units if _in_range(u.period_start, u.period_end, target_range)]

        units = day_units
        for level in LEVELS[1:]:
            stored = self.progress.load_by_key(level)
            groups = group_children(level, units)
            if level in levels and not self._halted():
                self.log(f"\n═══ {level.upper()} SUMMARIES ═══")
                unfinished = self._run_rollups(
                    level, groups, stored, unfinished, days, target_range, cascade_updates,
                )
                stored = self.progress.load_by_key(level)
            units = [u for u in (self._existing(level, k, c, stored) for k, c in groups) if u]
            if level in levels:
                results[level] = [u for u in units if _overlaps(u, target_range)]

        if self.failures:
            self.log(f"\n⚠ {len(self.failures)} item(s) not finished. Run again to retry only those.")
        elif self._stopped():
            self.log("\n⏹ Stopped. Run again to continue.")
        else:
            self.log("\n✓ Pipeline complete.")
        return results

    def _drop_removed_days(self) -> None:
        """Delete summaries of days that lost all their entries, and everything above them.

        The levels above are rebuilt later in the same run. Deleting them first means that
        a week in which nothing is left does not linger.
        """
        for day in sorted(self.progress.removed_days()):
            self.log(f"  {day} has no entries any more: removing its summary.")
            self.progress.invalidate_unit("day", day)
            key = day
            for level in LEVELS[1:]:
                name = _parent_of(level, key)
                for stored in self.progress.completed_keys(level):
                    if (_parent_of("week", stored) if level == "week" else stored) == name:
                        self.progress.invalidate_unit(level, stored)
                        key = stored
            self.progress.clear_pending_day(day)

    def _run_days(self, days: list[DayEntries], target_range: Optional[DateRange]) -> set[str]:
        """Summarise the days that need it. Return the dates that failed.

        Requests run in worker threads. Saving stays on this thread, because a SQLite
        connection must not be shared between threads.
        """
        stored = self.progress.load_by_key("day")
        pending = self.progress.pending_days()
        todo = [
            idx for idx, day in enumerate(days)
            if _in_range(day.date, day.date, target_range)
            and day_reason(day, stored.get(day.date), pending, self.config.refresh_legacy)
        ]
        self.log(f"  {len(todo)} day(s) to summarise.")
        unfinished = {days[idx].date for idx in todo}
        done = 0
        queue = iter(todo)
        running: dict[Future, int] = {}
        with ThreadPoolExecutor(max_workers=max(1, self.config.concurrency)) as pool:
            while True:
                # Start work only as slots free up, so stop and pause take effect quickly.
                while len(running) < max(1, self.config.concurrency) and self._may_continue():
                    idx = next(queue, None)
                    if idx is None:
                        break
                    running[pool.submit(self._summarizer.summarize_day, days, idx)] = idx
                if not running:
                    return unfinished
                for future in wait(running, return_when=FIRST_COMPLETED).done:
                    key = days[running.pop(future)].date
                    summary = self._collect(future.result, f"day {key}")
                    if summary:
                        done += 1
                        unfinished.discard(key)
                        self._save(summary, f"{done}/{len(todo)}")
                        self.progress.clear_pending_day(key)

    def _run_rollups(
        self,
        level: str,
        groups: list[tuple[str, list[SummaryUnit]]],
        stored: dict[str, SummaryUnit],
        unfinished_children: set[str],
        days: list[DayEntries],
        target_range: Optional[DateRange],
        cascade_updates: bool,
    ) -> set[str]:
        """Produce one level of rollups in time order. Return the keys that are not up to date."""
        # A failed child has no fresh summary, and may have none at all, so its parent is
        # found by date rather than by looking for the child in the group.
        blocked = {_parent_of(level, child) for child in unfinished_children}
        unfinished: set[str] = set()
        by_date = {d.date: d for d in days} if self.config.inject_grandchild_data else {}
        for position, (key, children) in enumerate(groups):
            if not _in_range(children[0].period_start, children[-1].period_end, target_range):
                continue
            existing = self._existing(level, key, children, stored)
            reason = rollup_reason(children, existing, self.config.refresh_legacy)
            waiting = _parent_of(level, children[0].period_start) in blocked
            if not waiting and (not reason or (existing and not cascade_updates)):
                continue
            if waiting:
                self.failures.append(f"{level} {key}: waiting for an unfinished {CHILD_LEVEL[level]}")
                unfinished.add(key)
                continue
            if not self._may_continue():
                unfinished.add(key)
                continue

            earlier = [self._existing(level, k, c, stored) for k, c in groups[:position]]
            history = [u for u in earlier if u][-self.config.rollup_history_n:] if self.config.rollup_history_n else []
            detail = self._grandchildren(level, children, by_date)
            summary = self._collect(
                partial(self._summarizer.summarize_rollup, level, key, children, history, detail),
                f"{level} {key}",
            )
            if not summary:
                unfinished.add(key)
                continue
            self._save(summary, reason)
            # A week is keyed by its first day with entries. If an earlier day appeared,
            # the key moved, and the row under the old key would be a duplicate.
            if existing and existing.period_start != key:
                self.progress.invalidate_unit(level, existing.period_start)
            stored[key] = summary
        return unfinished

    def _grandchildren(
        self, level: str, children: list[SummaryUnit], by_date: dict[str, DayEntries],
    ) -> list[DayEntries | SummaryUnit]:
        """Return the material two levels down, if that option is on."""
        if not self.config.inject_grandchild_data:
            return []
        keys = [key for child in children for key in child.source_units]
        source = by_date if level == "week" else self.progress.load_by_key(CHILD_LEVEL[CHILD_LEVEL[level]])
        return [source[key] for key in keys if key in source]

    # ── Helpers ────────────────────────────────────────────────────────────

    def _collect(self, produce: Callable[[], SummaryUnit], label: str) -> Optional[SummaryUnit]:
        """Return the result of a model task, or record why there is none."""
        try:
            summary = produce()
        except LLMError as exc:
            self._unavailable += isinstance(exc, LLMUnavailableError)
            self.failures.append(f"{label}: {exc}")
            self.log(f"  ✗ {label}: {exc}")
            if self._unavailable == MAX_UNAVAILABLE:
                self.log("  ✗ The model server is not responding. Not starting anything else.")
            return None
        self._unavailable = 0
        return summary

    def _save(self, summary: SummaryUnit, note: str) -> None:
        """Store a summary and report it."""
        self.progress.save_unit(summary)
        self.log(
            f"  ✓ {summary.unit} {summary.period_start} ({note}; "
            f"{summary.token_count_input or '?'} tokens in, {summary.token_count_output or '?'} out, "
            f"{summary.processing_time_seconds:.1f}s)"
        )

    @staticmethod
    def _existing(
        level: str, key: str, children: list[SummaryUnit], stored: dict[str, SummaryUnit],
    ) -> Optional[SummaryUnit]:
        """Find the stored summary of a period, also under a week's former key."""
        if key in stored or level != "week":
            return stored.get(key)
        week = _parent_of("week", children[0].period_start)
        return next((u for k, u in stored.items() if _parent_of("week", k) == week), None)

    def _stopped(self) -> bool:
        """Return True once a stop was requested."""
        return bool(self.stop_event and self.stop_event.is_set())

    def _halted(self) -> bool:
        """Return True if no new work should start."""
        return self._stopped() or self._unavailable >= MAX_UNAVAILABLE

    def _may_continue(self) -> bool:
        """Wait while paused, then say whether new work may start."""
        while self.pause_event and self.pause_event.is_set() and not self._stopped():
            time.sleep(0.2)
        return not self._halted()


# ─────────────────────────────────────────────
#  Grouping
# ─────────────────────────────────────────────

def _parent_of(level: str, child_key: str) -> str:
    """Name the period that a child belongs to.

    Weeks follow ISO 8601, so 2025-12-29 to 2026-01-04 is one week. A week belongs to
    the month in which its first recorded day falls, which is how all stored summaries
    are organised.
    """
    if level == "week":
        year, week, _ = date.fromisoformat(child_key).isocalendar()
        return f"{year}-W{week:02d}"
    return child_key[:7] if level == "month" else child_key[:4]


def group_children(level: str, units: list[SummaryUnit]) -> list[tuple[str, list[SummaryUnit]]]:
    """Group summaries by the week, month or year they belong to.

    Args:
        level: The level being built.
        units: Summaries of the level below.

    Returns:
        (storage key, children) pairs in time order. A week's key is its first recorded
        day, a month's is YYYY-MM and a year's is YYYY.
    """
    ordered = sorted(units, key=lambda u: u.period_start)
    groups = []
    for name, members in groupby(ordered, key=lambda u: _parent_of(level, u.period_start)):
        children = list(members)
        groups.append((children[0].period_start if level == "week" else name, children))
    return groups


def _in_range(start: str, end: str, target_range: Optional[DateRange]) -> bool:
    """Return True if the period from ``start`` to ``end`` overlaps the target range.

    Keys may be shorter than a full date ("2026-01"), so both sides are compared at
    the precision of the key.
    """
    if target_range is None:
        return True
    first, last = target_range
    return end >= first[:len(end)] and start <= last[:len(start)]


def _overlaps(unit: SummaryUnit, target_range: Optional[DateRange]) -> bool:
    """Return True if a stored summary overlaps the target range."""
    return _in_range(unit.period_start, unit.period_end, target_range)
