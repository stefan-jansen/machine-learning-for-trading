#!/usr/bin/env python3
"""Refresh the courses, workshops, and free lessons block in README.md.

Every offering this repository advertises is scheduled on Maven, and a date in
a README goes stale silently. The July 30, 2026 reader's guide sat at the top of
this file for four weeks after it ran, and readers kept signing up for it.

So the offerings are not written by hand. The public instructor profile at
https://maven.com/stefan-jansen embeds the schedule as JSON in its Next.js
payload, needs no authentication, and is the same record the Maven pages
themselves render. This script reads it, drops everything already past, and
rewrites one marked region of README.md:

    <!-- offerings:all start -->  ... <!-- offerings:all end -->

There used to be a second region, a one-line "Next free session" callout under the
intro. A cron that runs daily cannot keep a callout about a session that starts at
11:00 ET honest: it reads as "next" for about twenty hours after it has happened,
which it did on the Sep 30 session. The courses section carries the same sessions
with their dates attached, where a past one is visibly past.

Discount codes come from a second source: the published copy of the course hub's offer
record at OFFERS_URL. Each course link in the block carries the code that copy has running on
that course, and only that one, so a new code appears and an ended one disappears on the next
daily run with no edit here. A copy that cannot be read stops the run.

Outside those markers, only tracking queries on existing marketing URLs change;
the visible copy and affiliate links stay hand-edited.

    update_offerings.py            # rewrite README.md in place
    update_offerings.py --check    # exit 1 if the block is out of date
    update_offerings.py --print    # render to stdout, touch nothing

The block also carries the free sessions that have already run, because their
Maven pages keep taking registrations and send the recording: the same payload
holds a moving window of recent ones, so they stay current with no second
source and no hand-maintained list to go stale.

Times come back as UTC instants and are rendered in both US Eastern, which is
what every other channel says, and UTC, which a reader in any timezone can
convert without knowing US daylight-saving rules. A past session renders as a
date alone, since the clock time of something that has happened says nothing.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
import urllib.error
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import parse_qs, parse_qsl, urlencode, urlsplit, urlunsplit
from zoneinfo import ZoneInfo

PROFILE_URL = "https://maven.com/stefan-jansen"
COURSES_URL = "https://ml4trading.io/courses/"
README = Path(__file__).resolve().parents[2] / "README.md"
_tag_spec = importlib.util.spec_from_file_location(
    "marketing_links", Path(__file__).with_name("marketing_links.py")
)
marketing_links = importlib.util.module_from_spec(_tag_spec)
_tag_spec.loader.exec_module(marketing_links)
EASTERN = ZoneInfo("America/New_York")
RESEARCH_SERIES_ID = "4a6aef"
RESEARCH_SERIES_LESSONS = {"cf69b8", "b7d06f", "bb56cd"}
# Current public discount codes. The course hub keeps the record in a private repository and
# publishes this copy of it; a code or a deadline changes there, never here. Each offer names a
# Maven course slug, its code and its window as two instants, the end excluded:
#   {"schema": 1, "offers": [{"course": "research-to-production", "code": "R2P-DEC",
#     "starts": "2026-12-04T00:00:00-05:00", "ends": "2027-01-04T00:00:00-05:00"}]}
OFFERS_URL = "https://gist.githubusercontent.com/stefan-jansen/e66c6a8095dea9cd14efed3f22f5de43/raw/offers.json"
OFFERS_SCHEMA = 1
COURSE_PATH = re.compile(r"^/stefan-jansen/([a-z0-9-]+)(?:/|$)")
USER_AGENT = "ml4t-readme-offerings"

NEXT_DATA_RE = re.compile(
    r'<script id="__NEXT_DATA__" type="application/json">(.*?)</script>', re.S
)

# What a reader is actually choosing between, keyed by Maven course slug. Maven
# carries no theme field - its own grouping is by format and date, which is the cut
# the three tables used to make. A reader does not arrive asking "what is scheduled
# and what is self-paced"; they arrive asking "is this about trading or about
# agents", so the themes are stated here and the schedule fills them in.
#
# A slug absent from this map lands in OTHER_THEME rather than being dropped: a
# newly launched course must never vanish from the front page because nobody
# updated a dict, which is the failure #1130 and #1132 were both instances of.
THEMES = {
    "ml4t-foundations": "ml4t",
    "research-to-production": "ml4t",
    "ml4t-ai-agents": "ml4t",
    "agent-engineering": "agents",
    "loop-engineering": "coding-agents",
}
OTHER_THEME = "ml4t"

# Rendered in this order, each with the heading and the one line under it.
THEME_ORDER = ["ml4t", "agents", "coding-agents"]
THEME_HEADINGS = {
    "ml4t": (
        "Machine Learning for Trading",
        "The workflow this repository implements, taught end to end.",
    ),
    "agents": (
        "Agentic systems",
        "Designing multi-agent systems whose reasoning can be audited.",
    ),
    "coding-agents": (
        "Coding agents",
        "Getting reliable work out of the agents you code with.",
    ),
}

# Displayed names. Maven's course_name carries the "ML for Trading:" prefix that the
# section heading above the table already supplies, and repeating it four times on
# one page is most of why the offerings block reads as a wall.
DISPLAY_NAMES = {
    "ml4t-foundations": "Foundations",
    "research-to-production": "Research to Production",
}

# One-line positioning per offering, keyed by Maven course slug, for the courses
# whose own course_description is marketing-page prose too long for a table row.
# A course absent here falls back to its course_description, so a newly launched
# cohort never renders an empty cell on the front page; see blurb_for().
BLURBS = {
    "research-to-production": "Take one research idea from a question to a costed, "
    "monitored strategy, with the evidence trail that makes the result checkable.",
    "agent-engineering": "Go from agent fundamentals to a live multi-agent system, "
    "with an evaluation harness that says whether it works.",
    "loop-engineering": "Get reliable work out of coding agents: harness design, "
    "verification, and recovery from a bad run.",
    "ml4t-foundations": "Build the ML for Trading pipeline yourself, end to end, and "
    "the evidence to say what it does and does not establish.",
}


def fetch_profile(url: str = PROFILE_URL) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=30) as resp:
        body = resp.read().decode("utf-8", "ignore")
    match = NEXT_DATA_RE.search(body)
    if not match:
        raise SystemExit(f"no __NEXT_DATA__ payload in {url}; the page layout changed")
    return json.loads(match.group(1))["props"]["pageProps"]


def fetch_offers(url: str = OFFERS_URL) -> list[dict]:
    """The published offers, each with its window parsed, or ValueError naming what is wrong.

    A copy that cannot be read stops the run rather than rendering the block without codes:
    dropping a running discount from every link is a change nobody asked for.
    """
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=30) as resp:
        copy = json.loads(resp.read().decode("utf-8"))
    return parse_offers(copy)


def parse_offers(copy: dict) -> list[dict]:
    if copy.get("schema") != OFFERS_SCHEMA:
        raise ValueError(f"offers copy has schema {copy.get('schema')!r}, not {OFFERS_SCHEMA}")
    parsed = []
    for offer in copy.get("offers", []):
        try:
            parsed.append(
                {
                    "course": offer["course"],
                    "code": offer["code"],
                    "starts": datetime.fromisoformat(offer["starts"]),
                    "ends": datetime.fromisoformat(offer["ends"]),
                }
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"offers copy holds an unreadable offer {offer!r}: {exc}") from exc
    return parsed


def with_offer(url: str, offers: list[dict], now: datetime) -> str:
    """The course link with the code that applies to its course now, and no other code.

    The code goes first in the query, where the tracking refresh leaves it. A code the link
    carried before is dropped, so an ended code leaves the README on the first run after its
    window closes.
    """
    parts = urlsplit(url)
    course = COURSE_PATH.match(parts.path)
    slug = course.group(1) if course else None
    query = [(k, v) for k, v in parse_qsl(parts.query) if k != "promoCode"]
    code = next(
        (o["code"] for o in offers if o["course"] == slug and o["starts"] <= now < o["ends"]),
        None,
    )
    if code:
        query.insert(0, ("promoCode", code))
    return urlunsplit(parts._replace(query=urlencode(query)))


def parse_instant(value: str | None) -> datetime | None:
    if not value:
        return None
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(UTC)


def when(start: datetime, *, long: bool = False) -> str:
    """`Wed, Sep 2, 12:00 PM ET / 16:00 UTC`, or the spelled-out form."""
    local = start.astimezone(EASTERN)
    day = local.strftime("%A, %B %-d, %Y" if long else "%a, %b %-d")
    return f"{day}, {local.strftime('%-I:%M %p')} ET / {start.strftime('%H:%M')} UTC"


def span(start: datetime, end: datetime | None) -> str:
    """`Sep 16 – Dec 2, 2026` across days, `Sep 19, 2026` within one."""
    first = start.astimezone(EASTERN)
    if end is None or end.astimezone(EASTERN).date() == first.date():
        return first.strftime("%b %-d, %Y")
    return f"{first.strftime('%b %-d')} – {end.astimezone(EASTERN).strftime('%b %-d, %Y')}"


def collect(
    props: dict, now: datetime, offers: list[dict] | None = None
) -> tuple[list[dict], list[dict], list[dict]]:
    """Return (upcoming free lessons, upcoming live cohorts, standing offerings).

    The first two are dated and sort soonest first. The third is what a reader can
    buy today that carries no date, and it exists because a table keyed on a start
    date shows nothing for an offering that has none: `ml4t-foundations` sells a
    self-paced seat and was absent from the README entirely, and
    `research-to-production` disappears from it between cohorts, which on
    2026-09-24 was both full courses missing from the page at once.

    Every course link carries the code `offers` has running on that course at `now`.
    """
    offers = offers or []
    lessons = []
    for item in props.get("free_items", {}).get("items", []):
        start = parse_instant(item.get("start_datetime"))
        if item["slug"] == RESEARCH_SERIES_ID or start is None or start <= now:
            continue
        lessons.append(
            {
                "title": item["title"],
                "url": f"https://maven.com/p/{item['slug']}",
                "start": start,
                "minutes": item.get("duration_minutes"),
            }
        )

    # Every scheduled cohort, from `course_cohorts`, not one per course from
    # `next_live_cohort`. That field holds a single cohort, so a course with two
    # dates on the calendar advertised only the nearer one: `agent-engineering`
    # was listed on Maven for Oct 3 and Nov 21, 2026 and the README showed Oct 3
    # alone. It is also None while a cohort is running with no successor
    # scheduled, which dropped `research-to-production` out of the table entirely.
    # `course_cohorts` is keyed by `course_id`, so the course record supplies the
    # name, slug and description and the cohort supplies the dates.
    courses_by_id = {
        course.get("course_id") or course.get("id"): course
        for course in props.get("courses", []) + props.get("paid_workshop_courses", [])
    }

    cohorts = []
    for cohort in props.get("course_cohorts", []):
        # A self-paced entry has no start date and belongs in no schedule; an
        # unlisted one is not on sale. Neither is a date a reader can act on.
        if cohort.get("visibility") != "listed" or cohort.get("type") != "live":
            continue
        if (cohort.get("attrs") or {}).get("is_live") is False:
            continue
        course = courses_by_id.get(cohort.get("course_id"))
        if course is None:
            continue
        start = parse_instant(cohort.get("start_date"))
        if start is None or start <= now:
            continue
        slug = course["course_slug"]
        url = with_offer(f"https://maven.com/stefan-jansen/{slug}", offers, now)
        cohorts.append(
            {
                "title": course["course_name"],
                "slug": slug,
                "url": url,
                "start": start,
                "end": parse_instant(cohort.get("end_date")),
                "format": course.get("course_format"),
                "description": (course.get("course_description") or "").strip(),
            }
        )

    # What a reader can act on with no date attached. A listed self-paced cohort is
    # one: the seat is on sale and the start is whenever the reader starts. A full
    # course with nothing scheduled is the other, because the course page keeps
    # selling and collecting a waitlist while a cohort runs. A workshop is not: it
    # is a single event, so with no date there is nothing to point anyone at.
    scheduled = {c["slug"] for c in cohorts}
    standing = []
    for course in courses_by_id.values():
        slug = course.get("course_slug")
        self_paced = any(
            cohort.get("course_id") == (course.get("course_id") or course.get("id"))
            and cohort.get("type") == "self_paced"
            and cohort.get("visibility") == "listed"
            for cohort in props.get("course_cohorts", [])
        )
        if self_paced:
            mode = "Self-paced, start any time"
        elif slug not in scheduled and course.get("course_format") == "full_course":
            mode = "Next cohort not yet scheduled"
        else:
            continue
        standing.append(
            {
                "title": course["course_name"],
                "slug": slug,
                "url": with_offer(f"https://maven.com/stefan-jansen/{slug}", offers, now),
                "mode": mode,
                "description": (course.get("course_description") or "").strip(),
            }
        )

    return (
        sorted(lessons, key=lambda x: x["start"]),
        sorted(cohorts, key=lambda x: x["start"]),
        sorted(standing, key=lambda x: x["title"]),
    )


def recent_lessons(
    props: dict, now: datetime, *, within_days: int = 120, limit: int = 3
) -> list[dict]:
    """The free sessions that have already run and still take registrations.

    A past lesson page keeps taking registrations and sends the recording, so the
    sessions that already happened are a signup route and not dead weight. Maven's
    profile payload carries a moving window of free items, upcoming and recent
    together, so this list stays current on the same daily refresh as the rest of
    the block and never needs a second source.

    Bounded twice, because an unbounded list would grow into a wall of links and an
    old session's page sells a cohort that has since run: `within_days` drops the
    stale ones, `limit` keeps the line readable.
    """
    out = []
    for item in props.get("free_items", {}).get("items", []):
        start = parse_instant(item.get("start_datetime"))
        if item["slug"] == RESEARCH_SERIES_ID or start is None or start > now:
            continue
        if (now - start).days > within_days:
            continue
        out.append(
            {
                "title": item["title"],
                "url": f"https://maven.com/p/{item['slug']}",
                "start": start,
            }
        )
    return sorted(out, key=lambda x: x["start"], reverse=True)[:limit]


# A free lesson has no course slug to key on - Maven gives it an opaque one
# (`efe730`) - so its theme is read off the title. Most specific first: a session
# about coding agents says so, a session that names trading belongs with the
# trading material however many times it says "agent", and what is left that
# mentions an agent at all is agentic systems.
LESSON_THEME_KEYWORDS = [
    ("coding agent", "coding-agents"),
    ("trading", "ml4t"),
    ("agent", "agents"),
]


def theme_for_lesson(title: str) -> str:
    lowered = title.lower()
    for keyword, theme in LESSON_THEME_KEYWORDS:
        if keyword in lowered:
            return theme
    return OTHER_THEME


def display_name(slug: str, course_name: str) -> str:
    return DISPLAY_NAMES.get(slug, course_name)


def blurb_for(cohort: dict) -> str:
    """The `What you leave with` cell, never empty.

    A hand-written BLURBS entry wins. Absent one - which is every newly launched
    cohort, since the table is edited by hand and the schedule is not - fall back
    to the profile's own course_description, first sentence only. PR #887 shipped
    an empty cell for `ml4t-ai-agents` this way, on the front page of the repo.
    """
    written = BLURBS.get(cohort["slug"])
    if written:
        return written
    description = cohort.get("description", "")
    if not description:
        raise SystemExit(
            f"{cohort['slug']}: no BLURBS entry and no course_description on the Maven "
            "profile, so the offerings table would ship an empty cell. Add a BLURBS entry."
        )
    first, _, _ = description.partition(". ")
    return first.rstrip(".") + "."


def render_all(
    lessons: list[dict],
    cohorts: list[dict],
    standing: list[dict],
    recent: list[dict] | None = None,
) -> str:
    """One table per theme, each followed by that theme's free sessions.

    The three tables this replaces were cut by scheduling mechanics - dated cohort,
    undated course, free lesson - which is the generator's own distinction and not a
    question anybody arrives with. It also buried the self-paced course: `Foundations`
    is the one most readers of this repository want and it sat alone under a heading
    reading "Courses with no date on the calendar", which says nothing is happening.

    A `When` cell therefore carries a date span, `Self-paced` or `Waitlist`, and the
    standing offerings sort first so a reader can start today without reading a date
    column to find out they can.
    """
    by_theme: dict[str, dict[str, list]] = {
        theme: {"offerings": [], "lessons": [], "recent": []} for theme in THEME_ORDER
    }

    for item in standing:
        theme = THEMES.get(item["slug"], OTHER_THEME)
        by_theme[theme]["offerings"].append(
            {
                "sort": (0, item["title"]),
                "when": "Self-paced" if "Self-paced" in item["mode"] else "Waitlist",
                "title": display_name(item["slug"], item["title"]),
                "url": item["url"],
                "campaign": marketing_links.campaign_for_url(item["url"]),
                "content": "readme_offering_" + item["slug"].replace("-", "_"),
                "blurb": blurb_for(item),
            }
        )
    # One row per course, carrying every date it is scheduled for. Advertising only
    # the nearer of two cohorts was #1130; advertising both as two rows with the same
    # title and the same blurb is the same information twice.
    merged: dict[str, dict] = {}
    for item in cohorts:
        row = merged.get(item["slug"])
        if row is None:
            theme = THEMES.get(item["slug"], OTHER_THEME)
            row = merged[item["slug"]] = {
                "theme": theme,
                "sort": (1, item["start"].isoformat()),
                "spans": [],
                "starts": [],
                "title": display_name(item["slug"], item["title"]),
                "url": item["url"],
                "blurb": blurb_for(item),
            }
        # A temporary cohort offer must survive the merge with other dates.
        if "promoCode" in parse_qs(urlsplit(item["url"]).query):
            row["url"] = item["url"]
        row["spans"].append(span(item["start"], item["end"]))
        row["starts"].append(item["start"])
    for row in merged.values():
        theme = row.pop("theme")
        row["when"] = " · ".join(row.pop("spans"))
        starts = set(row.pop("starts"))
        row["campaign"] = marketing_links.campaign_for_url(
            row["url"], next(iter(starts)) if len(starts) == 1 else None
        )
        slug = urlsplit(row["url"]).path.rsplit("/", 1)[-1]
        row["content"] = "readme_offering_" + slug.replace("-", "_")
        by_theme[theme]["offerings"].append(row)
    for lesson in lessons:
        by_theme[theme_for_lesson(lesson["title"])]["lessons"].append(lesson)
    for lesson in recent or []:
        by_theme[theme_for_lesson(lesson["title"])]["recent"].append(lesson)

    has_upcoming_series_lesson = any(
        urlsplit(lesson["url"]).path.rsplit("/", 1)[-1] in RESEARCH_SERIES_LESSONS
        for lesson in lessons
    )
    out: list[str] = []
    for theme in THEME_ORDER:
        group = by_theme[theme]
        if not group["offerings"] and not group["lessons"] and not group["recent"]:
            continue
        heading, standfirst = THEME_HEADINGS[theme]
        out += [f"### {heading}", "", standfirst, ""]

        if group["offerings"]:
            out += [
                "| When | Offering | What you leave with |",
                "|------|----------|---------------------|",
            ]
            for item in sorted(group["offerings"], key=lambda x: x["sort"]):
                url = marketing_links.build(
                    item["url"], "github", "readme", item["campaign"], item["content"]
                )
                out.append(f"| {item['when']} | [{item['title']}]({url}) | {item['blurb']} |")
            out.append("")

        if group["lessons"]:
            session_links = []
            for lesson in group["lessons"]:
                lesson_id = urlsplit(lesson["url"]).path.split("/")[2]
                url = marketing_links.build(
                    lesson["url"],
                    "github",
                    "readme",
                    marketing_links.campaign_for_url(lesson["url"], lesson["start"]),
                    "readme_lesson_" + lesson_id,
                )
                session_links.append(f"[{lesson['title']}]({url}) ({when(lesson['start'])})")
            sessions = " · ".join(session_links)
            out += [
                f"**Free live sessions**, with the recording sent to everyone who registers: {sessions}",
                "",
            ]

        if group["recent"]:
            past_links = []
            for lesson in group["recent"]:
                lesson_id = urlsplit(lesson["url"]).path.split("/")[2]
                url = marketing_links.build(
                    lesson["url"],
                    "github",
                    "readme",
                    marketing_links.campaign_for_url(lesson["url"], lesson["start"]),
                    "readme_recording_" + lesson_id,
                )
                day = lesson["start"].astimezone(EASTERN).strftime("%b %-d")
                past_links.append(f"[{lesson['title']}]({url}) ({day})")
            out += [
                "**Recent sessions**, recording free on registration: " + " · ".join(past_links),
                "",
            ]

    if has_upcoming_series_lesson:
        series_url = marketing_links.build(
            f"https://maven.com/lls/{RESEARCH_SERIES_ID}",
            "github",
            "readme",
            f"lesson_{RESEARCH_SERIES_ID}",
            f"readme_lesson_{RESEARCH_SERIES_ID}",
        )
        out += [
            f"**Free lesson series:** [Build a Research Agent: Decisions, Workflows and Tools]({series_url})",
            "",
        ]

    if not out:
        out += [
            f"Nothing is on the calendar right now. [Courses and workshops]({COURSES_URL}) "
            "lists new dates as they are scheduled.",
            "",
        ]

    out.append(
        "*Between cohorts, the [**Insights** newsletter](https://insights.ml4trading.io/) "
        "covers the same ground weekly, source by source.*"
    )
    return "\n".join(out)


def tag_readme_urls(text: str, rendered_block: str) -> str:
    """Tag direct destinations while preserving every visible word."""
    url_pattern = re.compile(r'https://[^\s)<>"\']+')
    planned = {}
    for url in url_pattern.findall(rendered_block):
        parts = urlsplit(url)
        tags = parse_qs(parts.query)
        if "utm_campaign" in tags and "utm_content" in tags:
            planned[(parts.hostname, parts.path)] = (
                tags["utm_campaign"][0],
                tags["utm_content"][0],
            )

    def tagged(match):
        url = match.group()
        parts = urlsplit(url)
        if parts.hostname not in {"maven.com", "ml4trading.io", "insights.ml4trading.io"}:
            return url
        path_id = re.sub(r"[^a-z0-9]+", "_", parts.path.lower()).strip("_") or "home"
        # A placement tag written by hand outside the generated block is the only record of
        # where a link sits, and two links to one path are two placements. Keep an explicit
        # utm_content when the rendered block has no tag for this path, or every link to
        # /primer/ reports as readme_resources_primer and the placements become one row.
        own_content = parse_qs(parts.query).get("utm_content", [None])[0]
        campaign, content = planned.get(
            (parts.hostname, parts.path),
            (
                marketing_links.campaign_for_url(url),
                own_content or "readme_resources_" + path_id,
            ),
        )
        return marketing_links.build(url, "github", "readme", campaign, content)

    return url_pattern.sub(tagged, text)


def splice(text: str, name: str, body: str) -> str:
    start, end = f"<!-- offerings:{name} start -->", f"<!-- offerings:{name} end -->"
    pattern = re.compile(re.escape(start) + r".*?" + re.escape(end), re.S)
    if not pattern.search(text):
        raise SystemExit(f"markers {start} / {end} not found in {README}")
    return pattern.sub(f"{start}\n{body}\n{end}", text)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="exit 1 if README is out of date")
    ap.add_argument("--print", dest="show", action="store_true", help="render to stdout only")
    ap.add_argument(
        "--tag-only", action="store_true", help="Update URLs without changing copy or dates"
    )
    args = ap.parse_args()

    try:
        props = fetch_profile()
    except (urllib.error.URLError, TimeoutError) as exc:
        print(f"could not read {PROFILE_URL}: {exc}", file=sys.stderr)
        return 2

    try:
        offers = fetch_offers()
    except (urllib.error.URLError, TimeoutError, ValueError) as exc:
        print(f"could not read the offers copy {OFFERS_URL}: {exc}", file=sys.stderr)
        return 2

    now = datetime.now(UTC)
    lessons, cohorts, standing = collect(props, now, offers)
    allblock = render_all(lessons, cohorts, standing, recent_lessons(props, now))
    allblock = tag_readme_urls(allblock, allblock)

    if args.show:
        print(allblock)
        return 0

    original = README.read_text()
    updated = tag_readme_urls(
        original if args.tag_only else splice(original, "all", allblock), allblock
    )

    if updated == original:
        print("README offerings are current")
        return 0
    if args.check:
        print(
            "README offerings are stale; run .github/scripts/update_offerings.py", file=sys.stderr
        )
        return 1

    README.write_text(updated)
    print(
        f"README updated: {len(cohorts)} cohorts, {len(standing)} without a date, "
        f"{len(lessons)} free lessons"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
