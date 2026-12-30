"""Compare a README's counts and upcoming sessions with what ml4trading.io serves.

Run it through `scripts/check-surface-counts.sh`, which documents the exit codes.

The homepage computes its counts from the database on each request, so it is the
authority for them. Maven's schedule is the authority for sessions: the README lists
every upcoming one, the homepage only the first three, so each is compared with the
schedule and never with the other.
"""

from __future__ import annotations

import argparse
import importlib.util
import re
import sys
import urllib.request
from datetime import UTC, datetime, timedelta
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HOMEPAGE_URL = "https://ml4trading.io/"
HOMEPAGE_LESSONS = 3
# The README is regenerated once a day, so a session that has just run stays listed as
# upcoming until the next refresh. That is the refresh interval, not a drift.
REFRESH_INTERVAL = timedelta(days=1)

_spec = importlib.util.spec_from_file_location(
    "update_offerings", ROOT / ".github" / "scripts" / "update_offerings.py"
)
offerings = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(offerings)

NOUNS = {
    "primer topics": r"primers|primer\s+topics|topics",
    "agent skills": r"skills",
    "libraries": r"libraries|packages",
    "chapters": r"chapters",
    "case studies": r"case\s+studies",
}
_UNITS = ["two", "three", "four", "five", "six", "seven", "eight", "nine"]
_TEENS = [
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
]
_TENS = ["twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
WORDS = {word: n for n, word in enumerate(_UNITS + _TEENS, start=2)}
for _i, _ten in enumerate(_TENS, start=2):
    WORDS[_ten] = _i * 10
    for _n, _unit in enumerate(["one", *_UNITS], start=1):
        WORDS[f"{_ten}-{_unit}"] = _i * 10 + _n

# At most one line break, so a count wraps across lines but never across paragraphs.
_GAP = r"(?:[ \t]+\n?[ \t]*|\n[ \t]*)"
# Up to two adjectives may sit between the number and the noun ("six Python packages").
# A preposition or determiner there starts another phrase ("two notebooks per chapter").
_ADJECTIVE = r"(?!(?:of|per|in|on|for|from|to|by|with|across|and|or|the|a|an|each|every|is|are)\b)[a-z][\w-]*"
COUNT_RE = re.compile(
    rf"(?<![\w.,–-])(?<!S&P )(?P<number>\d[\d,]*|{'|'.join(sorted(WORDS, key=len, reverse=True))})(?![\w.-])\+?"
    rf"(?:{_GAP}{_ADJECTIVE}){{0,2}}?{_GAP}"
    rf"(?:{'|'.join(f'(?P<n{i}>{p})' for i, p in enumerate(NOUNS.values()))})\b",
    re.IGNORECASE,
)
BLOCK_RE = re.compile(r"<!-- offerings:all start -->(.*?)<!-- offerings:all end -->", re.S)
SESSION_RE = re.compile(r"\]\(https://maven\.com/p/(\w+)[^)\s]*\)(?: \(([^)]*)\))?")
RECORDING_RE = re.compile(r"[A-Z][a-z]{2} \d{1,2}")


class Unreadable(Exception):
    """An input that could not be compared, which must never read as agreement."""


class Homepage(HTMLParser):
    """The count cards' headings and the upcoming lessons, by Maven lesson id."""

    def __init__(self, body: str) -> None:
        super().__init__()
        self.headings: list[str] = []
        self.lessons: dict[str, str] = {}
        self._text: list[str] | None = None
        self._lesson = ""
        self.feed(body)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attributes = dict(attrs)
        classes = (attributes.get("class") or "").split()
        if tag == "a" and "home-lesson" in classes:
            self._lesson = attributes.get("data-measure-lesson") or attributes.get("href") or "?"
            self.lessons[self._lesson] = ""
        elif tag == "h3" or "home-lesson-when" in classes:
            self._text = []

    def handle_data(self, data: str) -> None:
        if self._text is not None:
            self._text.append(data)

    def handle_endtag(self, tag: str) -> None:
        if self._text is None:
            return
        text = " ".join("".join(self._text).split())
        if tag == "h3":
            self.headings.append(text)
            self._text = None
        elif tag == "span" and text.endswith("ET"):
            self.lessons[self._lesson] = text.replace(" · ", ", ")
            self._text = None


def counts_in(text: str) -> list[tuple[str, int, int, str]]:
    """Every (noun, value, line number, wording) that states how many of a noun there are."""
    # Emphasis, code and link brackets are blanked in place so offsets keep their line.
    plain = re.sub(r"[*`\[\]]", " ", text)
    found = []
    for match in COUNT_RE.finditer(plain):
        number = match["number"].lower()
        value = WORDS[number] if number in WORDS else int(number.replace(",", ""))
        noun = next(n for i, n in enumerate(NOUNS) if match[f"n{i}"])
        line = plain.count("\n", 0, match.start()) + 1
        found.append((noun, value, line, " ".join(match[0].split())))
    return found


def site_counts(page: Homepage) -> dict[str, int]:
    counts: dict[str, int] = {}
    for heading in page.headings:
        for noun, value, _, wording in counts_in(heading):
            if wording != heading:
                continue
            if counts.setdefault(noun, value) != value:
                raise Unreadable(f"the homepage states both {counts[noun]} and {value} {noun}")
    return counts


def readme_sessions(text: str) -> dict[str, str] | None:
    """Maven slug to rendered start for each upcoming session, or None without a block."""
    block = BLOCK_RE.search(text)
    if block is None:
        if "<!-- offerings:all" in text:
            raise Unreadable("only one of the two offerings markers is present")
        return None
    sessions = {}
    for slug, start in SESSION_RE.findall(block[1]):
        if start.endswith(" UTC"):
            sessions[slug] = start
        elif not RECORDING_RE.fullmatch(start):
            raise Unreadable(f"session {slug} carries no readable date: {start!r}")
    return sessions


def compare_sessions(
    where: str, listed: dict[str, str], required: dict[str, str], allowed: dict[str, str]
) -> list[str]:
    """Drift lines for a list that must hold `required` and may also hold `allowed`."""
    drift = [
        f"{where} omits session {slug} ({start})"
        for slug, start in required.items()
        if slug not in listed
    ]
    for slug, start in listed.items():
        expected = (required | allowed).get(slug)
        if expected is None:
            drift.append(f"{where} lists session {slug} ({start}), which is not due there")
        elif expected != start:
            drift.append(f"{where} dates session {slug} {start}; the schedule says {expected}")
    return drift


def fetch_homepage(url: str) -> Homepage:
    request = urllib.request.Request(url, headers={"User-Agent": offerings.USER_AGENT})
    with urllib.request.urlopen(request, timeout=30) as response:
        return Homepage(response.read().decode("utf-8"))


def fetch_schedule(url: str) -> dict:
    props = offerings.fetch_profile(url)
    # `collect` reads an absent list as an empty one, and an empty schedule agrees with a
    # README that lists nothing.
    if not isinstance((props.get("free_items") or {}).get("items"), list):
        raise Unreadable("the payload carries no list of free sessions")
    return props


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("readmes", nargs="*", type=Path, default=[ROOT / "README.md"])
    parser.add_argument("--homepage-url", default=HOMEPAGE_URL)
    parser.add_argument("--schedule-url", default=offerings.PROFILE_URL)
    parser.add_argument("--now", type=offerings.parse_instant, default=datetime.now(UTC))
    args = parser.parse_args()
    drift: list[str] = []
    unreadable: list[str] = []

    def read(label, function, *arguments):
        """The function's value, or None with the reason recorded."""
        try:
            return function(*arguments)
        except (Unreadable, OSError, ValueError, LookupError, SystemExit) as exc:
            unreadable.append(f"{label}: {exc or type(exc).__name__}")
            return None

    print(f"Read at {args.now:%Y-%m-%d %H:%M} UTC")
    page = read(args.homepage_url, fetch_homepage, args.homepage_url)
    figures = read(args.homepage_url, site_counts, page) if page else None
    if figures is not None:
        print("Site: " + (", ".join(f"{v} {n}" for n, v in figures.items()) or "no counts"))

    schedule = read(args.schedule_url, fetch_schedule, args.schedule_url)
    upcoming = just_ran = None
    if schedule is not None:
        lessons = read(args.schedule_url, offerings.collect, schedule, args.now - REFRESH_INTERVAL)
        if lessons is not None:
            starts = [(x["url"].rsplit("/", 1)[-1], x["start"]) for x in lessons[0]]
            upcoming = {slug: offerings.when(at) for slug, at in starts if at > args.now}
            just_ran = {slug: offerings.when(at) for slug, at in starts if at <= args.now}
            print(f"Schedule: {len(upcoming)} upcoming sessions")

    if page and upcoming is not None:
        first = {s: at.split(" / ")[0] for s, at in list(upcoming.items())[:HOMEPAGE_LESSONS]}
        drift += compare_sessions(args.homepage_url, page.lessons, first, {})

    for path in args.readmes:
        text = read(path, path.read_text, "utf-8")
        if text is None:
            continue
        counts = counts_in(text)
        sessions = read(path, readme_sessions, text)
        print(f"{path}: {len(counts)} counts, {len(sessions or {})} upcoming sessions")
        if not counts and sessions is None:
            unreadable.append(f"{path}: states no count and lists no sessions")
        for noun, value, line, wording in counts if figures is not None else []:
            if noun not in figures:
                unreadable.append(f'{path}:{line} "{wording}": the site renders no {noun} figure')
            elif value != figures[noun]:
                drift.append(f'{path}:{line} "{wording}": the site says {figures[noun]} {noun}')
        if sessions is not None and upcoming is not None:
            drift += compare_sessions(str(path), sessions, upcoming, just_ran)

    for line in drift:
        print(f"DRIFT {line}")
    for line in unreadable:
        print(f"NOT CHECKED {line}")
    if not drift and not unreadable:
        print("Every count and session list agrees")
    return 1 if drift else 2 if unreadable else 0


if __name__ == "__main__":
    sys.exit(main())
