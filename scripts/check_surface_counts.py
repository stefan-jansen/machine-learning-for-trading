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
import urllib.error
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
WORDS = {
    word: value
    for words, first, step in (
        ("one two three four five six seven eight nine ten eleven twelve thirteen fourteen", 1, 1),
        ("fifteen sixteen seventeen eighteen nineteen", 15, 1),
        ("twenty thirty forty fifty sixty seventy eighty ninety", 20, 10),
        ("hundred", 100, 0),
        ("thousand", 1000, 0),
    )
    for value, word in zip(range(first, 10**4, step or 10**4), words.split(), strict=False)
}

# What renders as nothing or as punctuation around a count: comments, tags, link targets,
# brackets, code marks and emphasis. A fenced block is program output and is dropped whole.
MARKUP_RE = re.compile(
    r"^(?P<indent>[ \t]*)(?P<fence>```+|~~~+).*?^(?P=indent)(?P=fence)[ \t]*$|<!--.*?-->|</?[a-z][^>]*>|\]\([^)\s]*\)"
    r"|[*`\[\]]|(?<!\w)_+|_+(?!\w)",
    re.S | re.M | re.I,
)
# At most one line break, so a count wraps across lines but never across paragraphs.
_GAP = r"(?:[ \t]+\n?[ \t]*|\n[ \t]*)"
_WORD = rf"(?:{'|'.join(sorted(WORDS, key=len, reverse=True))})(?!\w)"
_PHRASE = rf"{_WORD}(?:(?:-|{_GAP}|(?:(?<=hundred)|(?<=thousand)){_GAP}and{_GAP}){_WORD}){{0,7}}"
# Up to two adjectives may sit between the number and the noun ("six Python packages"). A
# preposition, determiner or verb there starts another phrase ("two in most chapters"), and
# so does a plural, which is then what the number counts ("two notebooks cover case studies").
_ADJECTIVE = (
    r"(?!(?:of|per|in|on|for|from|to|by|with|across|through|and|or|the|a|an|each|every|is|are)(?![\w-]))"
    r"(?![\w-]*[^\Wsui]s(?![\w-]))[a-z][\w-]*"
)
COUNT_RE = re.compile(
    rf"(?P<label>\bchapter[ \t]+)?(?<![\w.,–-])(?<!S&P )(?P<number>\d[\d,]*|{_PHRASE})(?![\w.-])\+?"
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
            href = attributes.get("href") or "no link"
            # A link that does not lead to Maven is no session; quoted, it equals no slug.
            on_maven = re.fullmatch(r"https://maven\.com/p/(\w+)(?:[?#].*)?", href)
            self._lesson = on_maven[1] if on_maven else repr(href)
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


def number(phrase: str) -> int:
    """`61` for "61", "sixty-one" or "sixty one", and `161` for "one hundred and sixty-one"."""
    if phrase[0].isdigit():
        return int(phrase.replace(",", ""))
    thousands = rest = 0
    for word in re.findall(r"[a-z]+", phrase.lower()):
        if word == "thousand":
            thousands, rest = max(rest, 1) * 1000, 0
        elif word == "hundred":
            rest = max(rest, 1) * 100
        elif word != "and":
            rest += WORDS[word]
    return thousands + rest


def counts_in(text: str) -> list[tuple[str, int, int, str]]:
    """Every (noun, value, line number, wording) that states how many of a noun there are."""
    # Markup is blanked in place, so every offset keeps its line.
    plain = MARKUP_RE.sub(lambda m: re.sub(r"[^\n]", " ", m[0]), text)
    found = []
    for match in COUNT_RE.finditer(plain):
        value = number(match["number"])
        # "One" before a plural is a pronoun ("one may skip chapters"), and "Chapter 12 case
        # studies" are those of one chapter.
        if value == 1 or match["label"]:
            continue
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


def readme_sessions(text: str) -> dict[str, str]:
    """Maven slug to rendered start for each upcoming session in the offerings block."""
    block = BLOCK_RE.search(text)
    if block is None:
        raise Unreadable("the offerings block or one of its two markers is missing")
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


class OnlyOK(urllib.request.HTTPErrorProcessor):
    """Refuse every final status but 200: urllib passes a 203 or a 206 as a success."""

    def http_response(self, request, response):
        response = super().http_response(request, response)
        if response.status != 200:
            raise urllib.error.HTTPError(
                request.full_url, response.status, response.reason, response.headers, response
            )
        return response

    https_response = http_response


def fetch_homepage(url: str) -> Homepage:
    request = urllib.request.Request(url, headers={"User-Agent": offerings.USER_AGENT})
    with urllib.request.urlopen(request, timeout=30) as response:
        return Homepage(response.read().decode("utf-8"))


def fetch_schedule(url: str) -> dict:
    props = offerings.fetch_profile(url)
    # `collect` reads an absent list as an empty one, and an empty schedule agrees with a
    # README that lists nothing.
    free = props.get("free_items") if isinstance(props, dict) else None
    if not isinstance(free, dict) or not isinstance(free.get("items"), list):
        raise Unreadable("the payload carries no list of free sessions")
    return props


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("readmes", nargs="*", type=Path, default=[ROOT / "README.md"])
    parser.add_argument(
        "--counts-only", action="store_true", help="compare no sessions and leave Maven unread"
    )
    parser.add_argument("--homepage-url", default=HOMEPAGE_URL)
    parser.add_argument("--schedule-url", default=offerings.PROFILE_URL)
    parser.add_argument("--now", type=offerings.parse_instant, default=datetime.now(UTC))
    args = parser.parse_args()
    # Both fetches go through `urlopen`, which uses the installed opener.
    urllib.request.install_opener(urllib.request.build_opener(OnlyOK))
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

    schedule = upcoming = just_ran = None
    if not args.counts_only:
        schedule = read(args.schedule_url, fetch_schedule, args.schedule_url)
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
        sessions = None if args.counts_only else read(path, readme_sessions, text)
        listed = "" if sessions is None else f", {len(sessions)} upcoming sessions"
        print(f"{path}: {len(counts)} counts{listed}")
        if not counts:
            unreadable.append(f"{path}: states no count that could be compared")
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
        print(f"Every count {'' if args.counts_only else 'and session list '}agrees")
    return 2 if unreadable else 1 if drift else 0


if __name__ == "__main__":
    sys.exit(main())
