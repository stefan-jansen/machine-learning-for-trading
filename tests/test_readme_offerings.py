"""`collect` reads every scheduled cohort, and every offering that carries no date.

The README's cohort table is generated from the Maven profile. Until 2026-09-24 it
was built from each course's `next_live_cohort`, which holds a single cohort, so a
course with two dates on the calendar advertised only the nearer one and a course
whose current cohort was already running advertised nothing at all. Both shapes are
in the live payload, and neither is visible in the rendered block, which is why this
ran for months without anyone noticing.

The same table shows nothing at all for an offering with no start date, which on
2026-09-24 was both full courses at once: `ml4t-foundations` sells a self-paced
seat and `research-to-production` had a cohort in session with no successor. They
render from `collect`'s third list.
"""

import importlib.util
import json
import re
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest

REPO = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location(
    "update_offerings", REPO / ".github" / "scripts" / "update_offerings.py"
)
offerings = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(offerings)

NOW = datetime(2026, 9, 24, tzinfo=UTC)


def test_closed_future_workshop_is_not_advertised_as_an_upcoming_offering():
    props = json.loads((REPO / "tests/fixtures/maven_closed_workshop_2026_10_19.json").read_text())
    _, cohorts, standing = offerings.collect(props, datetime(2026, 10, 19, tzinfo=UTC))
    assert {row["slug"] for row in cohorts} == {
        "agent-engineering",
        "research-to-production",
        "ml4t-ai-agents",
    }
    assert all(row["slug"] != "loop-engineering" for row in standing)
    rendered = offerings.render_all([], cohorts, standing)
    assert "loop-engineering" not in rendered
    assert "Nov 21, 2026" in rendered


def _course(
    course_id: int,
    slug: str,
    name: str,
    next_live: dict | None = None,
    fmt: str = "workshop",
) -> dict:
    return {
        "course_id": course_id,
        "course_slug": slug,
        "course_name": name,
        "course_description": f"{name}. Second sentence.",
        "course_format": fmt,
        "next_live_cohort": next_live,
    }


def _cohort(course_id: int, start: str, **over) -> dict:
    base = {
        "course_id": course_id,
        "start_date": start,
        "end_date": start,
        "visibility": "listed",
        "type": "live",
        "name": "Cohort",
    }
    base.update(over)
    return base


def _props(courses: list[dict], cohorts: list[dict]) -> dict:
    return {
        "courses": [],
        "paid_workshop_courses": courses,
        "course_cohorts": cohorts,
        "free_items": {"items": []},
    }


def test_two_future_cohorts_of_one_course_both_render():
    """The shape that hid `agent-engineering` Cohort 4, Nov 21 2026."""
    props = _props(
        [_course(1, "agent-engineering", "Agents", {"start_date": "2026-10-03T14:00:00Z"})],
        [
            _cohort(1, "2026-10-03T14:00:00Z"),
            _cohort(1, "2026-11-21T15:00:00Z"),
        ],
    )
    _, cohorts, _ = offerings.collect(props, NOW)
    assert [c["start"].date().isoformat() for c in cohorts] == ["2026-10-03", "2026-11-21"]


def test_a_course_with_no_next_live_cohort_still_renders_its_scheduled_one():
    """`next_live_cohort` is None while a cohort runs with no successor booked."""
    props = _props(
        [_course(2, "research-to-production", "R2P", None)],
        [_cohort(2, "2026-12-01T14:00:00Z")],
    )
    _, cohorts, _ = offerings.collect(props, NOW)
    assert [c["slug"] for c in cohorts] == ["research-to-production"]


def test_past_unlisted_and_self_paced_cohorts_are_dropped():
    """The negative control: reading `course_cohorts` must not widen what is advertised."""
    props = _props(
        [_course(3, "workshop", "Workshop", None)],
        [
            _cohort(3, "2026-06-27T14:00:00Z"),  # past
            _cohort(3, "2026-12-01T14:00:00Z", visibility="unlisted"),
            _cohort(3, None, type="self_paced"),
            _cohort(3, "2026-12-08T14:00:00Z"),  # the only one a reader can book
        ],
    )
    _, cohorts, _ = offerings.collect(props, NOW)
    assert [c["start"].date().isoformat() for c in cohorts] == ["2026-12-08"]


def test_a_cohort_whose_course_is_absent_is_dropped():
    """`course_cohorts` covers the whole school; only listed courses have a URL."""
    props = _props([_course(4, "kept", "Kept", None)], [_cohort(99, "2026-12-01T14:00:00Z")])
    _, cohorts, _ = offerings.collect(props, NOW)
    assert cohorts == []


def test_a_self_paced_course_is_advertised_although_it_has_no_date():
    """The `ml4t-foundations` shape: one listed cohort, type self_paced, no dates."""
    props = _props(
        [_course(5, "ml4t-foundations", "Foundations", None, fmt="full_course")],
        [_cohort(5, None, type="self_paced")],
    )
    _, cohorts, standing = offerings.collect(props, NOW)
    assert cohorts == []
    assert [(c["slug"], c["mode"]) for c in standing] == [
        ("ml4t-foundations", "Self-paced, start any time")
    ]


def test_a_full_course_between_cohorts_is_advertised_without_a_date():
    """The `research-to-production` shape: in session on NOW, nothing scheduled after."""
    props = _props(
        [_course(6, "research-to-production", "R2P", None, fmt="full_course")],
        [_cohort(6, "2026-09-16T04:00:00Z", end_date="2026-12-02T21:00:00Z")],
    )
    _, cohorts, standing = offerings.collect(props, NOW)
    assert cohorts == []
    assert [(c["slug"], c["mode"]) for c in standing] == [
        ("research-to-production", "Next cohort not yet scheduled")
    ]


def test_a_full_course_with_a_date_is_not_also_listed_as_standing():
    """The negative control on the standing list: it must not duplicate the table."""
    props = _props(
        [_course(7, "research-to-production", "R2P", None, fmt="full_course")],
        [_cohort(7, "2026-12-01T14:00:00Z")],
    )
    _, cohorts, standing = offerings.collect(props, NOW)
    assert [c["slug"] for c in cohorts] == ["research-to-production"]
    assert standing == []


def test_a_workshop_between_cohorts_is_not_advertised():
    """A workshop is one event: with no date there is nothing to point a reader at."""
    props = _props(
        [_course(8, "loop-engineering", "Loop", None)],
        [_cohort(8, "2026-07-18T14:00:00Z")],
    )
    _, cohorts, standing = offerings.collect(props, NOW)
    assert cohorts == []
    assert standing == []


def test_an_undated_offering_shares_the_dated_table():
    """One table per theme, so a self-paced seat and a cohort sit in the same one.

    The two tables this replaces were cut by scheduling mechanics, which put the
    course most readers of the repository want under a heading reading "Courses with
    no date on the calendar". The `When` cell carries the distinction instead.
    """
    props = _props(
        [_course(9, "ml4t-foundations", "Foundations", None, fmt="full_course")],
        [_cohort(9, None, type="self_paced")],
    )
    lessons, cohorts, standing = offerings.collect(props, NOW)
    block = offerings.render_all(lessons, cohorts, standing)
    assert "| When | Offering | What you leave with |" in block
    assert "| Self-paced | [Foundations](" in block
    target = urlsplit(re.search(r"\[Foundations\]\(([^)]+)\)", block).group(1))
    assert target.netloc == "maven.com"
    assert target.path == "/stefan-jansen/ml4t-foundations"
    assert "| Offering | How it runs | What you leave with |" not in block
    assert "Nothing is on the calendar right now" not in block


def test_an_undated_offering_sorts_above_a_dated_one():
    """A reader who can start today should not read a date column to find that out."""
    props = _props(
        [
            _course(9, "ml4t-foundations", "Foundations", None, fmt="full_course"),
            _course(10, "research-to-production", "R2P", None, fmt="full_course"),
        ],
        [_cohort(9, None, type="self_paced"), _cohort(10, "2026-12-03T14:00:00Z")],
    )
    block = offerings.render_all(*offerings.collect(props, NOW))
    assert block.index("| Self-paced |") < block.index("| Dec 3, 2026 |")


def test_two_cohorts_of_one_course_render_as_one_row_carrying_both_dates():
    """#1130 required both dates to appear; two identical rows is not how.

    The title and the blurb come from the course, so a second cohort repeats every
    cell but the date. The dates merge into the one row instead.
    """
    props = _props(
        [_course(11, "agent-engineering", "Agent Engineering", None)],
        [_cohort(11, "2026-10-03T14:00:00Z"), _cohort(11, "2026-11-21T14:00:00Z")],
    )
    block = offerings.render_all(*offerings.collect(props, NOW))
    assert "| Oct 3, 2026 \u00b7 Nov 21, 2026 |" in block
    assert block.count("[Agent Engineering]") == 1


def test_an_unmapped_slug_still_renders():
    """A new course must not vanish from the front page because a dict was not updated.

    That is the failure #1130 and #1132 were both instances of, and a theme map is a
    fresh way to reintroduce it. Negative control for the OTHER_THEME fallback: the
    slug is absent from THEMES and the row is still on the page.
    """
    assert "brand-new-course" not in offerings.THEMES
    props = _props(
        [_course(12, "brand-new-course", "Brand New", None)],
        [_cohort(12, "2026-10-03T14:00:00Z")],
    )
    block = offerings.render_all(*offerings.collect(props, NOW))
    target = urlsplit(re.search(r"\[Brand New\]\(([^)]+)\)", block).group(1))
    assert target.netloc == "maven.com"
    assert target.path == "/stefan-jansen/brand-new-course"


def test_a_theme_with_nothing_scheduled_renders_no_heading():
    """An empty theme heading reads as an offering that was cancelled."""
    props = _props(
        [_course(13, "loop-engineering", "Loop", None)],
        [_cohort(13, "2026-10-24T14:00:00Z")],
    )
    block = offerings.render_all(*offerings.collect(props, NOW))
    assert "### Coding agents" in block
    assert "### Agentic systems" not in block


def test_display_names_drop_the_prefix_the_heading_already_carries():
    assert (
        offerings.display_name("ml4t-foundations", "ML for Trading: Foundations") == "Foundations"
    )
    assert (
        offerings.display_name(
            "research-to-production", "ML for Trading: From Research to Production"
        )
        == "Research to Production"
    )
    # A course with no entry keeps whatever Maven calls it.
    assert (
        offerings.display_name("agent-engineering", "Engineering a Thing") == "Engineering a Thing"
    )


def test_a_free_lesson_is_themed_by_title_most_specific_first():
    """The keywords overlap on purpose, so the order is the behaviour under test."""
    theme = offerings.theme_for_lesson
    # Names both "coding agents" and nothing else: the specific rule wins.
    assert theme("How to Be Productive with Coding Agents, Beyond Code") == "coding-agents"
    # Names agents twice and trading once; trading is checked first and wins.
    assert theme("How AI Agents Change the ML for Trading Workflow") == "ml4t"
    assert theme("Why Multi-Agent Systems Break, and How To Fix It") == "agents"
    # Negative control: no keyword at all falls back rather than being dropped.
    assert theme("A session about nothing in particular") == offerings.OTHER_THEME


def test_generated_paid_links_preserve_the_direct_course_and_campaign_across_refreshes():
    props = _props(
        [_course(10, "research-to-production", "R2P", None, fmt="full_course")],
        [_cohort(10, "2026-12-03T17:00:00Z")],
    )
    block = offerings.render_all(*offerings.collect(props, NOW))
    target = urlsplit(re.search(r"\[Research to Production\]\(([^)]+)\)", block).group(1))
    assert (target.netloc, target.path) == ("maven.com", "/stefan-jansen/research-to-production")
    assert parse_qs(target.query) == {
        "utm_source": ["github"],
        "utm_medium": ["readme"],
        "utm_campaign": ["r2p_20261203"],
        "utm_content": ["readme_offering_research_to_production"],
    }
    assert offerings.tag_readme_urls(block, block) == offerings.tag_readme_urls(
        offerings.tag_readme_urls(block, block), block
    )


def test_a_multicohort_row_does_not_claim_its_single_link_promotes_one_specific_cohort():
    props = _props(
        [_course(11, "agent-engineering", "Agent Engineering", None)],
        [_cohort(11, "2026-10-03T14:00:00Z"), _cohort(11, "2026-11-21T14:00:00Z")],
    )
    block = offerings.render_all(*offerings.collect(props, NOW))
    target = urlsplit(re.search(r"\[Agent Engineering\]\(([^)]+)\)", block).group(1))
    assert parse_qs(target.query)["utm_campaign"] == ["agent_workshop"]


def test_a_tag_only_refresh_cannot_change_the_copy_discount_destination_or_affiliate():
    props = _props(
        [_course(10, "research-to-production", "R2P", None, fmt="full_course")],
        [_cohort(10, "2026-12-03T17:00:00Z")],
    )
    original = (
        "[Course](https://maven.com/stefan-jansen/research-to-production?promoCode=R2P-OCT) "
        "[Primer](https://ml4trading.io/primer/) [Book](https://amzn.to/4eigy2F)\n"
    )
    block = offerings.render_all(*offerings.collect(props, NOW))
    refreshed = offerings.tag_readme_urls(original, block)
    target = urlsplit(re.search(r"\[Course\]\(([^)]+)\)", refreshed).group(1))
    assert parse_qs(target.query)["promoCode"] == ["R2P-OCT"]
    assert parse_qs(target.query)["utm_campaign"] == ["r2p_20261203"]
    assert "[Book](https://amzn.to/4eigy2F)" in refreshed
    pattern = r"https://[^\s)]+"
    assert re.sub(pattern, "URL", original) == re.sub(pattern, "URL", refreshed)
    primer = urlsplit(re.search(r"\[Primer\]\(([^)]+)\)", refreshed).group(1))
    assert primer.path == "/primer/"
    assert parse_qs(primer.query)["utm_source"] == ["github"]


def test_a_generated_free_lesson_has_its_native_campaign_and_stays_a_direct_signup_link():
    props = _props([], [])
    props["free_items"] = {
        "items": [
            {
                "title": "Agents for research",
                "slug": "166231",
                "start_datetime": "2026-10-21T15:00:00Z",
                "duration_minutes": 30,
            }
        ]
    }
    block = offerings.render_all(*offerings.collect(props, NOW))
    target = urlsplit(re.search(r"\[Agents for research\]\(([^)]+)\)", block).group(1))
    assert target.netloc == "maven.com"
    assert target.path == "/p/166231"
    assert parse_qs(target.query)["utm_campaign"] == ["agent_ll_20261021"]
    assert parse_qs(target.query)["utm_content"] == ["readme_lesson_166231"]


def test_research_series_links_to_the_series_while_members_are_upcoming():
    props = _props([], [])
    props["free_items"]["items"] = [
        {
            "slug": "4a6aef",
            "title": "Build a Research Agent",
            "start_datetime": "2026-11-12T16:00:00Z",
        },
        {"slug": "bb56cd", "title": "Open-Source Tools", "start_datetime": "2026-11-25T16:00:00Z"},
    ]
    now = datetime(2026, 11, 12, 20, tzinfo=UTC)
    block = offerings.render_all(*offerings.collect(props, now))
    target = urlsplit(re.search(r"https://maven.com/lls/4a6aef[^)]+", block).group())
    assert parse_qs(target.query) == {
        "utm_source": ["github"],
        "utm_medium": ["readme"],
        "utm_campaign": ["lesson_4a6aef"],
        "utm_content": ["readme_lesson_4a6aef"],
    }
    assert "/p/4a6aef" not in block
    assert "/p/bb56cd" in block
    after = datetime(2026, 11, 25, 17, tzinfo=UTC)
    assert "/lls/4a6aef" not in offerings.render_all(*offerings.collect(props, after))


OFFERS_COPY = {
    "schema": 1,
    "record_commit": "abc",
    "offers": [
        {
            "course": "ml4t-ai-agents",
            "code": "LL25-TRADING",
            "saving": "$100",
            "starts": "2026-12-28T00:00:00-05:00",
            "ends": "2027-01-04T00:00:00-05:00",
        },
        {
            "course": "ml4t-foundations",
            "code": "LL25-FOUNDATIONS",
            "saving": "$200",
            "starts": "2026-12-27T00:00:00-05:00",
            "ends": "2027-01-04T00:00:00-05:00",
        },
    ],
}


def _offer_props() -> dict:
    return _props(
        [
            _course(1, "ml4t-ai-agents", "Trading workshop"),
            _course(9, "ml4t-foundations", "Foundations", None, fmt="full_course"),
        ],
        [_cohort(1, "2027-01-30T15:00:00Z"), _cohort(9, None, type="self_paced")],
    )


def _link(block: str, title: str):
    return urlsplit(re.search(rf"\[{title}\]\(([^)]+)\)", block).group(1))


def test_an_offer_in_the_published_copy_puts_its_code_on_the_course_link():
    """The code comes from the hub's record, for a dated cohort and a self-paced seat alike."""
    offers = offerings.parse_offers(OFFERS_COPY)
    now = datetime(2026, 12, 31, 7, tzinfo=UTC)
    block = offerings.render_all(*offerings.collect(_offer_props(), now, offers))
    workshop = parse_qs(_link(block, "Trading workshop").query)
    assert workshop["promoCode"] == ["LL25-TRADING"]
    assert workshop["utm_campaign"] == ["trading_workshop_20270130"]
    assert parse_qs(_link(block, "Foundations").query)["promoCode"] == ["LL25-FOUNDATIONS"]
    # The tracking refresh keeps the code.
    assert "promoCode=LL25-TRADING" in offerings.tag_readme_urls(block, block)


def test_an_offer_leaves_the_link_when_its_window_closes():
    offers = offerings.parse_offers(OFFERS_COPY)
    last = datetime(2027, 1, 4, 4, 59, tzinfo=UTC)  # Jan 3, 23:59 Eastern
    assert "promoCode=LL25-TRADING" in offerings.render_all(
        *offerings.collect(_offer_props(), last, offers)
    )
    after = datetime(2027, 1, 4, 7, tzinfo=UTC)  # the next daily run
    assert "promoCode" not in offerings.render_all(
        *offerings.collect(_offer_props(), after, offers)
    )
    before = datetime(2026, 12, 28, 4, 59, tzinfo=UTC)  # Dec 27, 23:59 Eastern
    block = offerings.render_all(*offerings.collect(_offer_props(), before, offers))
    assert "promoCode=LL25-TRADING" not in block
    assert "promoCode=LL25-FOUNDATIONS" in block


def test_an_offer_on_another_course_leaves_a_link_without_a_code():
    copy = {**OFFERS_COPY, "offers": [{**OFFERS_COPY["offers"][0], "course": "agent-engineering"}]}
    offers = offerings.parse_offers(copy)
    now = datetime(2026, 12, 31, 7, tzinfo=UTC)
    assert "promoCode" not in offerings.render_all(*offerings.collect(_offer_props(), now, offers))


def test_an_unreadable_offers_copy_is_refused():
    """A copy in a shape this script does not know must stop the run, not drop every code."""
    with pytest.raises(ValueError, match="schema"):
        offerings.parse_offers({**OFFERS_COPY, "schema": 2})
    broken = {**OFFERS_COPY, "offers": [{"course": "ml4t-ai-agents", "code": "X"}]}
    with pytest.raises(ValueError, match="unreadable offer"):
        offerings.parse_offers(broken)


def test_hand_written_placement_tag_survives_a_refresh():
    """Two links to one path are two placements, and the refresh must not merge them.

    ``tag_readme_urls`` keyed its replacement on ``(hostname, path)`` alone and fell back
    to a path-derived ``utm_content``, so a placement tag written by hand outside the
    generated block was overwritten. Both README links to ``/primer/`` then reported as
    ``readme_resources_primer`` and the edition-guidance clicks were counted under
    Companion Resources.
    """
    text = (
        "- [primers](https://ml4trading.io/primer/?utm_source=github&utm_medium=readme"
        "&utm_campaign=ml4t_resources&utm_content=readme_reading_path) up top\n"
        "- [primers](https://ml4trading.io/primer/) further down\n"
    )
    out = offerings.tag_readme_urls(text, "")

    assert "utm_content=readme_reading_path" in out, (
        "the hand-written placement tag was overwritten by the path-derived default"
    )
    assert "utm_content=readme_resources_primer" in out, (
        "the untagged link should still receive the path-derived default"
    )


def _free(slug: str, title: str, start: str) -> dict:
    return {"slug": slug, "title": title, "start_datetime": start, "duration_minutes": 60}


def _free_props(items: list[dict]) -> dict:
    return {
        "courses": [],
        "paid_workshop_courses": [],
        "course_cohorts": [],
        "free_items": {"items": items},
    }


def test_a_session_that_already_ran_is_advertised_for_its_recording():
    """`collect` drops every past free item, so the README advertised none of them.

    A past lesson page keeps taking registrations and sends the recording, which is
    the signup route the README was throwing away: on 2026-12-02 the live payload
    held two sessions that had run in the previous fortnight and the generated block
    named neither.
    """
    props = _free_props(
        [
            _free("bb56cd", "Open-Source Tools for ML Trading Research", "2026-11-25T16:00:00Z"),
            _free("71e502", "ML for Trading: From Data to AI Agents", "2026-12-23T16:00:00Z"),
        ]
    )
    now = datetime(2026, 12, 2, tzinfo=UTC)

    recent = offerings.recent_lessons(props, now)
    assert [r["slug"] if "slug" in r else r["url"] for r in recent] == [
        "https://maven.com/p/bb56cd"
    ]
    assert [lesson["title"] for lesson in offerings.collect(props, now)[0]] == [
        "ML for Trading: From Data to AI Agents"
    ]


def test_an_old_session_is_not_advertised_and_the_newest_come_first():
    """A session whose page sells a cohort that has since run is worse than silence."""
    props = _free_props(
        [
            _free("aaaaaa", "Trading Research Workflow", "2026-01-05T16:00:00Z"),
            _free("bbbbbb", "ML Trading Costs", "2026-11-04T16:00:00Z"),
            _free("cccccc", "ML Trading Labels", "2026-11-18T16:00:00Z"),
            _free("dddddd", "ML Trading Backtests", "2026-11-25T16:00:00Z"),
            _free("eeeeee", "ML Trading Features", "2026-10-28T16:00:00Z"),
        ]
    )
    now = datetime(2026, 12, 2, tzinfo=UTC)

    recent = offerings.recent_lessons(props, now)
    assert [r["url"].rsplit("/", 1)[-1] for r in recent] == ["dddddd", "cccccc", "bbbbbb"]
    assert all("aaaaaa" not in r["url"] for r in recent), "a January session is stale copy"


def test_the_lesson_series_is_excluded_from_the_recordings_line():
    """`RESEARCH_SERIES_ID` is the series landing page, not a session with a recording."""
    props = _free_props(
        [_free(offerings.RESEARCH_SERIES_ID, "Build a Research Agent", "2026-11-20T16:00:00Z")]
    )
    assert offerings.recent_lessons(props, datetime(2026, 12, 2, tzinfo=UTC)) == []


def test_a_recording_renders_with_its_date_alone_and_its_own_placement_tag():
    """A past session's clock time says nothing, and a recording click is not a signup.

    The placement tag has to differ from the live-session one, or the two kinds of
    click land in the same `utm_content` bucket and neither can be read.
    """
    props = _free_props([_free("bb56cd", "ML Trading Research Tools", "2026-11-25T16:00:00Z")])
    now = datetime(2026, 12, 2, tzinfo=UTC)

    rendered = offerings.render_all([], [], [], offerings.recent_lessons(props, now))

    assert "**Recent sessions**" in rendered
    assert "(Nov 25)" in rendered
    assert "11:00 AM ET" not in rendered
    assert "utm_content=readme_recording_bb56cd" in rendered


def test_a_theme_with_only_a_recording_still_renders_its_heading():
    """The group filter dropped a theme whose only entry was a past session."""
    props = _free_props([_free("bb56cd", "ML Trading Research Tools", "2026-11-25T16:00:00Z")])
    now = datetime(2026, 12, 2, tzinfo=UTC)

    rendered = offerings.render_all([], [], [], offerings.recent_lessons(props, now))

    assert "### Machine Learning for Trading" in rendered
    assert "Nothing is on the calendar" not in rendered
