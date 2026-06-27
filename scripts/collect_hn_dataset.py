#!/usr/bin/env python3
"""Collect and label a balanced Hacker News comment dataset.

The labels are rule-assisted and then intended for human review. The rules are
kept in code so the data collection process is reproducible.
"""

from __future__ import annotations

import csv
import html
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from typing import Iterable
from urllib.error import URLError
from urllib.request import urlopen
import json


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "hn_comments_labeled.csv"
API_ROOT = "https://hacker-news.firebaseio.com/v0"
TARGET_PER_LABEL = 50
MIN_CHARS = 160
MAX_CHARS = 1100

LABELS = [
    "technical_explanation",
    "personal_experience",
    "opinion_argument",
    "question_request",
]


class MLStripper(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []

    def handle_data(self, data: str) -> None:
        self.parts.append(data)

    def text(self) -> str:
        return " ".join(self.parts)


def strip_html(value: str) -> str:
    parser = MLStripper()
    parser.feed(value)
    cleaned = html.unescape(parser.text())
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def fetch_json(url: str, attempts: int = 4) -> object:
    last_error: Exception | None = None
    for attempt in range(attempts):
        try:
            with urlopen(url, timeout=20) as response:
                return json.loads(response.read().decode("utf-8"))
        except (URLError, TimeoutError, json.JSONDecodeError) as exc:
            last_error = exc
            time.sleep(0.4 * (attempt + 1))
    raise RuntimeError(f"failed to fetch {url}: {last_error}")


def item_url(item_id: int) -> str:
    return f"https://news.ycombinator.com/item?id={item_id}"


def fetch_item(item_id: int) -> dict:
    data = fetch_json(f"{API_ROOT}/item/{item_id}.json")
    return data if isinstance(data, dict) else {}


def fetch_item_safe(item_id: int) -> tuple[int, dict]:
    try:
        return item_id, fetch_item(item_id)
    except RuntimeError:
        return item_id, {}


def walk_comments(item_ids: Iterable[int], limit: int = 8500) -> Iterable[dict]:
    seen: set[int] = set()
    queue = list(item_ids)
    while queue and len(seen) < limit:
        batch: list[int] = []
        while queue and len(batch) < 64 and len(seen) < limit:
            item_id = queue.pop(0)
            if item_id in seen:
                continue
            seen.add(item_id)
            batch.append(item_id)
        if not batch:
            continue

        with ThreadPoolExecutor(max_workers=16) as executor:
            futures = [executor.submit(fetch_item_safe, item_id) for item_id in batch]
            for future in as_completed(futures):
                _item_id, item = future.result()
                if not item or item.get("deleted") or item.get("dead"):
                    continue
                if item.get("type") == "comment" and item.get("text"):
                    yield item
                kids = item.get("kids") or []
                queue.extend(kids[:40])


@dataclass(frozen=True)
class LabeledComment:
    text: str
    label: str
    notes: str
    source_url: str


QUESTION_START = re.compile(
    r"^(how|why|what|when|where|who|which|does|do|did|is|are|can|could|should|would|has|have|anyone|isn't|aren't)\b",
    re.IGNORECASE,
)

FIRST_PERSON = re.compile(
    r"\b(i|i'm|i've|i'd|me|my|mine|we|we're|we've|we'd|us|our|ours)\b",
    re.IGNORECASE,
)

EXPERIENCE_TERMS = re.compile(
    r"\b(worked|built|used|tried|ran|managed|migrated|implemented|deployed|debugged|maintained|"
    r"learned|found|saw|remember|experience|bought|downloaded|installed|played|posted|wrote|"
    r"read|studied|tested|switched|moved|ran into|encountered|at my|at our|my company|"
    r"our company|in production|for years|for months|weeks ago|last year|when i|when we|"
    r"in my case|in our case)\b",
    re.IGNORECASE,
)

TECH_TERMS = re.compile(
    r"\b(api|apis|compiler|database|db|sql|postgres|mysql|sqlite|cache|caching|latency|throughput|"
    r"memory|cpu|gpu|kernel|linux|unix|tcp|udp|tls|ssl|dns|protocol|encryption|"
    r"auth|oauth|container|docker|kubernetes|k8s|server|client|frontend|backend|runtime|"
    r"thread|process|garbage collector|gc|index|query|schema|algorithm|complexity|o\(|"
    r"function|class|object|binary|dependency|package|build|deploy|deployment|security|"
    r"vulnerability|benchmark|performance|architecture|microservice|distributed|replication|"
    r"consistency|filesystem|file system|browser|javascript|typescript|python|rust|golang|java|"
    r"c\\+\\+|code|implementation|bug|debug|stack|heap|queue|lock|mutex|transaction)\b",
    re.IGNORECASE,
)

EXPLANATION_TERMS = re.compile(
    r"\b(because|since|therefore|means that|the reason|works by|caused by|due to|as a result|"
    r"instead of|tradeoff|depends on|under the hood|is implemented|the problem is|"
    r"the issue is|this happens when|for example)\b",
    re.IGNORECASE,
)

OPINION_TERMS = re.compile(
    r"\b(should|shouldn't|must|need to|needs to|bad|good|better|worse|best|worst|useful|"
    r"useless|overrated|underrated|expensive|cheap|ridiculous|silly|wrong|right|"
    r"i think|i believe|in my opinion|imo|imho|seems like|probably|obviously|clearly|"
    r"recommend|prefer|hate|love|concern|problem with|the real problem)\b",
    re.IGNORECASE,
)

QUESTION_WORDS = re.compile(
    r"\b(how|why|what|when|where|who|which|does|do|did|is|are|can|could|should|would|has|have)\b",
    re.IGNORECASE,
)


def classify(text: str) -> tuple[str | None, str, int]:
    lower = text.lower()
    question_marks = text.count("?")
    starts_question = bool(QUESTION_START.search(text))
    first_person = bool(FIRST_PERSON.search(text))
    experience = bool(EXPERIENCE_TERMS.search(text))
    tech = bool(TECH_TERMS.search(text))
    explain = bool(EXPLANATION_TERMS.search(text))
    opinion = bool(OPINION_TERMS.search(text))
    tech_count = len(TECH_TERMS.findall(text))
    question_word_count = len(QUESTION_WORDS.findall(text))

    scores = {
        "question_request": 0,
        "personal_experience": 0,
        "technical_explanation": 0,
        "opinion_argument": 0,
    }

    if question_marks:
        scores["question_request"] += 2 + min(question_marks, 3)
    if starts_question:
        scores["question_request"] += 3
    if any(phrase in lower for phrase in ["does anyone", "can anyone", "any recommendations", "what are people using"]):
        scores["question_request"] += 3

    if first_person:
        scores["personal_experience"] += 2
    if first_person and experience:
        scores["personal_experience"] += 5
    if any(phrase in lower for phrase in ["in production", "at my company", "at our company", "we use", "we used", "i used"]):
        scores["personal_experience"] += 3

    if tech_count >= 2:
        scores["technical_explanation"] += 4
    if tech_count >= 2 and explain:
        scores["technical_explanation"] += 4
    if tech_count >= 4:
        scores["technical_explanation"] += 2
    if any(phrase in lower for phrase in ["the reason", "this happens", "under the hood", "is implemented", "because the"]):
        scores["technical_explanation"] += 3

    if opinion:
        scores["opinion_argument"] += 3
    if any(phrase in lower for phrase in ["i think", "i believe", "the problem with", "should be", "should not", "needs to"]):
        scores["opinion_argument"] += 3
    if not (question_marks or first_person or tech):
        scores["opinion_argument"] += 2

    # Priority rules from planning.md resolve close scores. Low-confidence
    # comments are skipped rather than forced into a noisy label.
    if scores["question_request"] >= 5 and question_marks and (starts_question or question_word_count >= 2):
        label = "question_request"
    elif scores["personal_experience"] >= 6:
        label = "personal_experience"
    elif scores["technical_explanation"] >= 7 and ((explain and tech_count >= 2) or tech_count >= 4):
        label = "technical_explanation"
    elif scores["opinion_argument"] >= 5:
        label = "opinion_argument"
    else:
        return None, "", 0

    sorted_scores = sorted(scores.values(), reverse=True)
    margin = sorted_scores[0] - sorted_scores[1]
    notes = ""
    if margin <= 2:
        runner_up = sorted(scores, key=scores.get, reverse=True)[1]
        notes = f"borderline with {runner_up}; chose {label} by priority rules"
    return label, notes, margin


def valid_text(text: str) -> bool:
    if len(text) < MIN_CHARS or len(text) > MAX_CHARS:
        return False
    lowered = text.lower()
    if "[flagged]" in lowered or "[dead]" in lowered:
        return False
    if text.count(" ") < 22:
        return False
    return True


def collect() -> list[LabeledComment]:
    story_ids = []
    for feed in ["topstories", "beststories", "newstories", "askstories", "showstories"]:
        ids = fetch_json(f"{API_ROOT}/{feed}.json")
        if isinstance(ids, list):
            story_ids.extend(ids[:240])

    counts: Counter[str] = Counter()
    selected: list[LabeledComment] = []
    seen_text: set[str] = set()

    for item in walk_comments(story_ids):
        text = strip_html(item.get("text", ""))
        if not valid_text(text):
            continue
        dedupe_key = re.sub(r"\W+", "", text.lower())[:180]
        if dedupe_key in seen_text:
            continue
        label, notes, _margin = classify(text)
        if label is None:
            continue
        if counts[label] >= TARGET_PER_LABEL:
            continue
        selected.append(
            LabeledComment(
                text=text,
                label=label,
                notes=notes,
                source_url=item_url(item["id"]),
            )
        )
        counts[label] += 1
        seen_text.add(dedupe_key)
        if all(counts[label] >= TARGET_PER_LABEL for label in LABELS):
            break

    missing = {label: TARGET_PER_LABEL - counts[label] for label in LABELS if counts[label] < TARGET_PER_LABEL}
    if missing:
        raise RuntimeError(f"not enough examples collected: {missing}; counts={dict(counts)}")

    selected.sort(key=lambda row: (row.label, row.source_url))
    return selected


def main() -> None:
    rows = collect()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["text", "label", "notes", "source_url"])
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "text": row.text,
                    "label": row.label,
                    "notes": row.notes,
                    "source_url": row.source_url,
                }
            )
    print(f"wrote {OUT}")
    print(Counter(row.label for row in rows))
    print(f"borderline notes: {sum(1 for row in rows if row.notes)}")


if __name__ == "__main__":
    main()
