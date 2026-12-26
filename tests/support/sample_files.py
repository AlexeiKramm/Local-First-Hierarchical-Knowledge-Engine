"""Invented diary files in every supported format.

Nobody in these texts exists. They contain deliberate traps for a summariser: plans
that did not happen, advice given only by the chatbot, a pasted article, an uncertain
cause, and a week that spans New Year.
"""

from __future__ import annotations

import html
import json
from datetime import datetime
from pathlib import Path

TEXT_DIARY = """\
28.12.2025
Skated on the lake with Otso for about 40 minutes. My left knee started to ache near the end.
Not sure if it was the skates or the fall on the stairs last week.

30.12.2025:
Knee still sore, 4/10. Skipped the gym. Planned to call the clinic but did not get round to it.
Finished chapter 3 of the grant report at 23.40.

January 2nd, 2026
Quiet day. Slept nine hours. Read on the sofa, meeting Priya was cancelled because she had a cold.
"""

CHAT = [
    ("2026-01-05T08:10:00", "Slept badly, maybe five hours. The grant report is due on 16 January and I "
     "have 2 of 6 chapters left. Knee is better, 2/10.",
     "That sounds tiring. You could try a 20-minute run and a meditation app, and you may be "
     "experiencing burnout. Great job on finishing four chapters!"),
    ("2026-01-05T21:30:00", "Did not run or meditate, I just walked to the shop. Argued with Otso on the "
     "phone about the summer cabin. He wants to sell his half, I do not. I said things I regret.",
     "Conflict with siblings is hard. Perhaps invite him for dinner on Saturday and apologise."),
    ("2026-01-07T19:00:00", "Physio appointment with Dr. Lind at 14:00. She thinks it is an irritated "
     "tendon, not a tear, but wants an MRI to be sure. The scan is on 20 January. I am a bit scared.",
     "An MRI is routine. You are very resilient."),
]

ACTIVITY = [
    ("Jan 9, 2026, 8:05:00 PM EET", "I called Otso and apologised. We agreed to keep the cabin until "
     "autumn and then decide. I feel lighter than I have all week.", "That is a mature step."),
    ("Jan 8, 2026, 6:00:00 PM EET", "Here is an article, what do you think of it? Headline: Runner "
     "quits job and moves to Lapland after knee surgery.", "It is a story about a life change."),
    ("Jan 8, 2026, 9:15:00 AM EET", "Chapter 5 of the grant report is done, only chapter 6 left. "
     "Coffee with Priya, she offered to proofread it on the 14th.", "Nice progress."),
]


def owui_export(chat: list[tuple[str, str, str]] = CHAT) -> list[dict]:
    """Build an Open WebUI export with one conversation."""
    messages = []
    for when, user, assistant in chat:
        stamp = int(datetime.fromisoformat(when).timestamp())
        messages.append({"role": "user", "content": user, "timestamp": stamp})
        reply = '<details type="reasoning" done="true">hidden</details>' + assistant
        messages.append({"role": "assistant", "content": reply, "timestamp": stamp + 20})
    return [{"title": "Evening notes", "chat": {"messages": messages}}]


def gemini_export(activity: list[tuple[str, str, str]] = ACTIVITY) -> str:
    """Build a Google "My Activity" page, newest activity first."""
    cells = "".join(
        '<div class="outer-cell mdl-cell"><div class="mdl-grid">'
        '<div class="header-cell">Gemini Apps</div>'
        '<div class="content-cell mdl-cell mdl-typography--body-1">'
        f"Prompted {html.escape(user)}<br>{when}<br><p>{html.escape(reply)}</p></div>"
        '<div class="content-cell mdl-cell mdl-typography--caption">Products: Gemini Apps</div>'
        "</div></div>"
        for when, user, reply in activity
    )
    return f"<html><body><div class='mdl-grid'>{cells}</div></body></html>"


def write_samples(raw_dir: Path) -> None:
    """Write one file of each format into ``raw_dir``."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    (raw_dir / "old_notes.txt").write_text(TEXT_DIARY, encoding="utf-8")
    (raw_dir / "chats.json").write_text(json.dumps(owui_export()), encoding="utf-8")
    (raw_dir / "MyActivity.html").write_text(gemini_export(), encoding="utf-8")
