"""`scripts/check-surface-counts.sh` against a local copy of the two sites it reads.

Every test runs the script itself and reads its exit code. The homepage is an excerpt of
the page as served, the schedule is served in the payload shape Maven uses, and the
README's session list is rendered by the generator that writes the real one.
"""

import importlib.util
import json
import os
import re
import subprocess
import sys
import threading
from datetime import datetime
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
SCRIPT = REPO / "scripts" / "check-surface-counts.sh"
HOMEPAGE = (REPO / "tests" / "fixtures" / "homepage_2026_12_30.html").read_text()
_spec = importlib.util.spec_from_file_location(
    "update_offerings", REPO / ".github" / "scripts" / "update_offerings.py"
)
offerings = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(offerings)

NOW = "2026-12-30T12:00:00Z"
TWO_SESSIONS = {"c08373": "2027-01-07T16:00:00Z", "f4e7f5": "2027-01-21T16:00:00Z"}
FOUR_SESSIONS = TWO_SESSIONS | {"aaaaaa": "2027-01-28T16:00:00Z", "bbbbbb": "2027-02-04T16:00:00Z"}
COUNTS = """\
ML4T is six Python packages, one per stage of that workflow, and the book that derives them.

## The Workflow, and the Six Packages

Nine case studies run the length of the book. One directory per chapter, 24 providers.

- **[137 primer topics](https://ml4trading.io/primer/)** - one page per concept, covering what a
  chapter assumes you know.
- **[61 agent skills](https://ml4trading.io/agent-lab/skills/)** - task recipes.
"""


def _payload(sessions: dict[str, str]) -> dict:
    items = [
        {"slug": slug, "title": f"Trading session {slug} (live)", "start_datetime": start}
        for slug, start in sessions.items()
    ]
    return {"free_items": {"items": items}}


def _schedule(sessions: dict[str, str]) -> str:
    body = json.dumps({"props": {"pageProps": _payload(sessions)}})
    return f'<script id="__NEXT_DATA__" type="application/json">{body}</script>'


def _readme(sessions: dict[str, str], counts: str = COUNTS, now: str = NOW) -> str:
    props = _payload(sessions)
    at = datetime.fromisoformat(now.replace("Z", "+00:00"))
    block = offerings.render_all(*offerings.collect(props, at), offerings.recent_lessons(props, at))
    return (
        f"{counts}\n<!-- offerings:all start -->\n"
        f"{offerings.tag_readme_urls(block, block)}\n<!-- offerings:all end -->\n"
    )


def _homepage(sessions: dict[str, str], page: str = HOMEPAGE) -> str:
    """The served page with its lesson list showing the first three of `sessions`."""
    template = re.search(r" *<li>.*?</li>\n", page, re.S)[0]
    items = ""
    for slug, start in list(sessions.items())[:3]:
        local = datetime.fromisoformat(start.replace("Z", "+00:00")).astimezone(offerings.EASTERN)
        items += (
            template.replace("c08373", slug)
            .replace("Thu, Jan 7", local.strftime("%a, %b %-d"))
            .replace("11:00 AM", local.strftime("%-I:%M %p"))
        )
    return page[: page.index('<ul class="home-lessons">')] + f'<ul class="home-lessons">\n{items}'


@pytest.fixture
def check(tmp_path):
    """Run the script against a README, a homepage and a schedule; `status` breaks a page."""
    pages: dict[str, tuple[int, str]] = {}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            status, body = pages[self.path]
            self.send_response(status)
            self.end_headers()
            self.wfile.write(body.encode())

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
    base = f"http://127.0.0.1:{server.server_port}"

    def run(
        readme, homepage, schedule, *, now=NOW, homepage_status=200, schedule_status=200, options=()
    ):
        pages["/home"] = (homepage_status, homepage)
        pages["/schedule"] = (schedule_status, schedule)
        path = tmp_path / "README.md"
        if readme is not None:
            path.write_text(readme)
        command = [str(SCRIPT), str(path), *options, "--now", now]
        command += ["--homepage-url", f"{base}/home", "--schedule-url", f"{base}/schedule"]
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            check=False,
            env={**os.environ, "PYTHON": sys.executable, "no_proxy": "*"},
        )
        return result.returncode, result.stdout + result.stderr

    yield run
    server.shutdown()
    server.server_close()


def test_agreement_exits_zero(check):
    code, out = check(_readme(TWO_SESSIONS), _homepage(TWO_SESSIONS), _schedule(TWO_SESSIONS))
    assert code == 0, out
    assert "5 counts, 2 upcoming sessions" in out
    assert "Read at 2026-12-30 12:00 UTC" in out


def test_a_newly_published_primer_makes_the_readme_wrong(check):
    homepage = _homepage(TWO_SESSIONS).replace("137 Primer Topics", "138 Primer Topics")
    code, out = check(_readme(TWO_SESSIONS), homepage, _schedule(TWO_SESSIONS))
    assert code == 1, out
    assert '"137 primer topics": the site says 138 primer topics' in out


def test_two_figures_for_one_noun_are_unreadable(check):
    homepage = _homepage(TWO_SESSIONS).replace(">Agent Lab<", ">138 Primer Topics<")
    code, out = check(_readme(TWO_SESSIONS), homepage, _schedule(TWO_SESSIONS))
    assert code == 2, out
    assert "states both 137 and 138 primer topics" in out


@pytest.mark.parametrize(
    ("right", "wrong", "reported"),
    [
        ("137 primer topics", "112 primers", "the site says 137 primer topics"),
        ("six Python packages", "five Python packages", "the site says 6 libraries"),
        ("Nine case studies", "Eight end-to-end case studies", "the site says 9 case studies"),
        ("Nine case studies", "Eight case\nstudies", "the site says 9 case studies"),
        ("61 agent skills", "**60** agent skills", "the site says 61 agent skills"),
        ("61 agent skills", "__60__ agent skills", "the site says 61 agent skills"),
        ("61 agent skills", "<b>60</b> agent skills", "the site says 61 agent skills"),
        ("61 agent skills", "One hundred sixty-one agent skills", "says 61 agent skills"),
        ("61 agent skills", "a hundred and sixty one agent skills", "says 61 agent skills"),
        ("Nine case studies", "## Chapter\nEight case studies", "the site says 9 case studies"),
        ("Nine case studies", "Eight hands-on case studies", "the site says 9 case studies"),
        ("One directory", "The book's twenty-six chapters. One directory", "says 27 chapters"),
    ],
    ids=[
        "112 primers",
        "word",
        "adjective",
        "wrapped",
        "bold",
        "underscores",
        "tag",
        "hundred",
        "hundred and",
        "after a heading",
        "hands-on",
        "hyphenated",
    ],
)
def test_mismatch_exits_nonzero(check, right, wrong, reported):
    assert right in COUNTS
    readme = _readme(TWO_SESSIONS, COUNTS.replace(right, wrong))
    code, out = check(readme, _homepage(TWO_SESSIONS), _schedule(TWO_SESSIONS))
    assert code == 1, out
    assert reported in out


def test_numbers_that_count_something_else_are_not_compared(check):
    """A matcher that takes every number for a count buries a real drift in noise."""
    other = (
        "\nPart II (6-10) and chapters 11-15 use 24 providers, 100 ETFs and 16 GB of disk.\n"
        "Expect two notebooks in most chapters, three of the libraries, and one case study.\n"
        "The 2027 edition will revise some later chapters.\n"
        "The S&P 500 options case studies run in 2027. A list of 12\n\nchapters follows.\n"
        "Two notebooks cover case studies. One may skip chapters. Read the Chapter **12** case studies.\n"
        "\n```\n    ```\n300 packages\n```\n- Run it:\n  ```\n  63 packages checked\n  ```\n"
    )
    readme = _readme(TWO_SESSIONS, COUNTS + other)
    code, out = check(readme, _homepage(TWO_SESSIONS), _schedule(TWO_SESSIONS))
    assert code == 0, out
    assert "5 counts" in out


def test_absent_figure_is_reported_not_passed(check):
    homepage = _homepage(TWO_SESSIONS).replace("137 Primer Topics", "Primer Topics")
    code, out = check(_readme(TWO_SESSIONS), homepage, _schedule(TWO_SESSIONS))
    assert code == 2, out
    assert '"137 primer topics": the site renders no primer topics figure' in out


def test_four_sessions_is_not_a_mismatch(check):
    homepage = _homepage(FOUR_SESSIONS)
    assert homepage.count("<li>") == 3
    code, out = check(_readme(FOUR_SESSIONS), homepage, _schedule(FOUR_SESSIONS))
    assert code == 0, out
    assert "4 upcoming sessions" in out


def test_missing_future_session_is_a_mismatch(check):
    code, out = check(_readme(TWO_SESSIONS), _homepage(FOUR_SESSIONS), _schedule(FOUR_SESSIONS))
    assert code == 1, out
    assert "README.md omits session aaaaaa" in out
    assert "README.md omits session bbbbbb" in out

    code, out = check(_readme(FOUR_SESSIONS), _homepage(TWO_SESSIONS), _schedule(FOUR_SESSIONS))
    assert code == 1, out
    assert "/home omits session aaaaaa" in out
    assert "bbbbbb" not in out


def test_changed_start_time_is_a_mismatch(check):
    moved = TWO_SESSIONS | {"c08373": "2027-01-07T17:00:00Z"}
    code, out = check(_readme(TWO_SESSIONS), _homepage(moved), _schedule(moved))
    assert code == 1, out
    assert "README.md dates session c08373 Thu, Jan 7, 11:00 AM ET / 16:00 UTC" in out

    code, out = check(_readme(moved), _homepage(TWO_SESSIONS), _schedule(moved))
    assert code == 1, out
    assert "/home dates session c08373 Thu, Jan 7, 11:00 AM ET" in out


def test_a_session_stays_listed_until_the_next_daily_refresh(check):
    """The README refresh runs once a day; the homepage drops a session as it starts."""
    readme = _readme(TWO_SESSIONS)
    homepage = _homepage({"f4e7f5": TWO_SESSIONS["f4e7f5"]})
    before = check(readme, homepage, _schedule(TWO_SESSIONS), now="2027-01-07T15:59:00Z")
    after = check(readme, homepage, _schedule(TWO_SESSIONS), now="2027-01-08T10:00:00Z")
    stale = check(readme, homepage, _schedule(TWO_SESSIONS), now="2027-01-08T16:01:00Z")
    assert before[0] == 1 and "/home omits session c08373" in before[1]
    assert after[0] == 0, after[1]
    assert stale[0] == 1 and "README.md lists session c08373" in stale[1]


def test_a_renamed_session_is_the_same_session(check):
    renamed = _schedule(TWO_SESSIONS).replace("Trading session c08373", "ReAct and planning")
    assert "ReAct and planning" in renamed
    code, out = check(_readme(TWO_SESSIONS), _homepage(TWO_SESSIONS), renamed)
    assert code == 0, out


def test_an_undated_session_is_not_due_anywhere(check):
    schedule = _schedule(TWO_SESSIONS | {"cccccc": None})
    code, out = check(_readme(TWO_SESSIONS), _homepage(TWO_SESSIONS), schedule)
    assert code == 0, out


def test_an_empty_schedule_agrees_with_no_sessions(check):
    code, out = check(_readme({}), _homepage({}), _schedule({}))
    assert code == 0, out
    assert "Schedule: 0 upcoming sessions" in out


def test_unreadable_readme_exits_nonzero(check):
    homepage, schedule = _homepage(TWO_SESSIONS), _schedule(TWO_SESSIONS)
    code, out = check(None, homepage, schedule)
    assert code == 2 and "README.md: [Errno 2]" in out, out

    readme = _readme(TWO_SESSIONS)
    code, out = check(readme, homepage, schedule, homepage_status=503)
    assert code == 2 and "/home: HTTP Error 503" in out, out
    code, out = check(readme, homepage, schedule, schedule_status=404)
    assert code == 2 and "/schedule: HTTP Error 404" in out, out

    # A 203 is a page some intermediary changed, and it parses like the real one.
    code, out = check(readme, homepage, schedule, homepage_status=203)
    assert code == 2 and "/home: HTTP Error 203" in out, out
    code, out = check(readme, homepage, schedule, schedule_status=203)
    assert code == 2 and "/schedule: HTTP Error 203" in out, out


def test_a_drift_beside_an_outage_keeps_the_outage_exit_code(check):
    """The workflow retries on exit 2, so a drift must not turn a partial run into a final one."""
    readme = _readme(TWO_SESSIONS, COUNTS.replace("137 primer", "112 primer"))
    homepage, schedule = _homepage(TWO_SESSIONS), _schedule(TWO_SESSIONS)
    code, out = check(readme, homepage, schedule, schedule_status=503)
    assert code == 2, out
    assert "DRIFT" in out and "NOT CHECKED" in out


def test_a_readme_without_sessions_can_have_its_counts_compared(check):
    homepage, schedule = _homepage(TWO_SESSIONS), _schedule(TWO_SESSIONS)
    code, out = check(COUNTS, homepage, schedule, options=["--counts-only"], schedule_status=503)
    assert code == 0, out
    assert "Every count agrees" in out and "upcoming sessions" not in out
    wrong = COUNTS.replace("137 primer", "112 primer")
    code, out = check(wrong, homepage, schedule, options=["--counts-only"])
    assert code == 1, out


@pytest.mark.parametrize("link", ["/p/c08373", "c08373"])
def test_a_homepage_lesson_that_does_not_lead_to_maven_is_a_mismatch(check, link):
    homepage = re.sub(r"https://maven.com/p/c08373[^\"]*", link, _homepage(TWO_SESSIONS))
    code, out = check(_readme(TWO_SESSIONS), homepage, _schedule(TWO_SESSIONS))
    assert code == 1, out
    assert "/home omits session c08373" in out


def test_a_count_above_a_thousand_is_read_whole(check):
    readme = _readme(TWO_SESSIONS, COUNTS.replace("137 primer", "One thousand two hundred primer"))
    homepage = _homepage(TWO_SESSIONS).replace("137 Primer", "1,200 Primer")
    code, out = check(readme, homepage, _schedule(TWO_SESSIONS))
    assert code == 0, out


def test_a_homepage_lesson_is_known_by_its_link(check):
    homepage = re.sub(r' data-measure-lesson="\w+"', "", _homepage(TWO_SESSIONS))
    code, out = check(_readme(TWO_SESSIONS), homepage, _schedule(TWO_SESSIONS))
    assert code == 0, out


@pytest.mark.parametrize(
    ("readme", "schedule", "reported"),
    [
        (_readme({}), _schedule({}).replace("free_items", "items"), "no list of free sessions"),
        (_readme({}), _schedule({}).replace('{"items": []}', '["x"]'), "no list of free sessions"),
        (_readme({}), _schedule({}).replace('{"free_items": {"items": []}}', "null"), "no list of"),
        (_readme({}).replace("all end", "end"), _schedule({}), "the offerings block or one of"),
        (COUNTS, _schedule({}), "the offerings block or one of"),
        (_readme({}, "Nothing to compare here.\n"), _schedule({}), "states no count"),
    ],
    ids=[
        "schedule moved",
        "schedule reshaped",
        "no schedule",
        "half a block",
        "no block",
        "no count",
    ],
)
def test_input_that_reads_as_empty_is_not_agreement(check, readme, schedule, reported):
    code, out = check(readme, _homepage({}), schedule)
    assert code == 2, out
    assert reported in out
