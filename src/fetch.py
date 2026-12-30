"""Polite downloader for House of Commons Hansard XML.

Discover sittings from the official sitting calendar and
download them. The bulk run can be stopped and resumed.

Server-politeness rules:
  * one request at a time, at least MIN_DELAY_SECONDS apart
  * a User-Agent that names the project
  * cache everything under data/raw/ and never re-download a cached file
"""

from __future__ import annotations

import re
import time
from pathlib import Path

import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"

BASE = "https://www.ourcommons.ca"
USER_AGENT = "bilingual-hansard research project (academic, non-commercial)"
MIN_DELAY_SECONDS = 1.5  # never go below 1 second

# Calendar widget used by the official document viewer. publicationTypeId=37
# is the House "sitting day publications" calendar (read from the page source).
CALENDAR_URL = (
    BASE + "/documentviewer/en/SessionPublicationCalendarsWidget"
    "?organization=HOC&publicationTypeId=37&parliament={parl}&session={sess}"
)

_last_request_time = 0.0
_session = requests.Session()
_session.headers["User-Agent"] = USER_AGENT


def polite_get(url: str) -> requests.Response:
    """GET a URL, waiting so that requests are at least MIN_DELAY_SECONDS apart."""
    global _last_request_time
    wait = MIN_DELAY_SECONDS - (time.monotonic() - _last_request_time)
    if wait > 0:
        time.sleep(wait)
    try:
        return _session.get(url, timeout=60)
    finally:
        _last_request_time = time.monotonic()


def sitting_xml_url(parl: int, sess: int, sitting: int, lang: str) -> str:
    """Build the XML URL, e.g. (44, 1, 306, 'E') -> .../441/Debates/306/HAN306-E.XML."""
    num = f"{sitting:03d}"
    return f"{BASE}/Content/House/{parl}{sess}/Debates/{num}/HAN{num}-{lang}.XML"


def sitting_xml_path(parl: int, sess: int, sitting: int, lang: str) -> Path:
    """Local cache path: data/raw/{parl}{sess}/HAN{nnn}-{E|F}.XML."""
    return RAW_DIR / f"{parl}{sess}" / f"HAN{sitting:03d}-{lang}.XML"


def download_cached(url: str, path: Path) -> tuple[Path | None, str]:
    """Download url to path unless path already exists.

    Returns (path or None, status) where status is 'cached', 'ok', or
    'http_<code>' / 'error_<ExceptionName>' on failure. Failures write nothing.
    """
    if path.exists() and path.stat().st_size > 0:
        return path, "cached"
    try:
        resp = polite_get(url)
    except requests.RequestException as exc:
        return None, f"error_{type(exc).__name__}"
    if resp.status_code != 200:
        return None, f"http_{resp.status_code}"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(resp.content)
    return path, "ok"


def parse_calendar(html: str, parl: int, sess: int) -> list[tuple[int, str]]:
    """Extract (sitting_number, 'YYYY-MM-DD') pairs from a calendar widget page.

    Each sitting appears as <div class="2015-12-03"><a href=".../42-1/house/sitting-1/hansard">.
    """
    pattern = re.compile(
        r'<div class="(\d{4}-\d{2}-\d{2})">\s*<a href="/documentviewer/en/'
        + rf"{parl}-{sess}/house/sitting-(\d+)/hansard"
    )
    found = {int(num): date for date, num in pattern.findall(html)}
    return sorted(found.items())


def get_sitting_calendar(parl: int, sess: int) -> list[tuple[int, str]]:
    """Return the list of (sitting, date) for a session, caching the calendar HTML."""
    path = RAW_DIR / "calendars" / f"calendar_{parl}{sess}.html"
    _, status = download_cached(CALENDAR_URL.format(parl=parl, sess=sess), path)
    if not path.exists():
        raise RuntimeError(f"Calendar download failed for {parl}-{sess}: {status}")
    return parse_calendar(path.read_text(encoding="utf-8"), parl, sess)


# ---------------------------------------------------------------------------
# Bulk download
# ---------------------------------------------------------------------------

import csv
import sys
from datetime import datetime, timezone

# Sessions in scope (42nd Parliament to the present).
SESSIONS = [(42, 1), (43, 1), (43, 2), (44, 1), (45, 1)]
FETCH_LOG = RAW_DIR / "fetch_log.csv"
LOG_FIELDS = ["timestamp_utc", "parliament", "session", "sitting", "date", "lang", "url", "status"]


def planned_files(sessions=SESSIONS) -> list[dict]:
    """Every (session, sitting, language) file needed, from the calendars."""
    plan = []
    for parl, sess in sessions:
        for num, date in get_sitting_calendar(parl, sess):
            for lang in ("E", "F"):
                plan.append({"parliament": parl, "session": sess, "sitting": num,
                             "date": date, "lang": lang,
                             "url": sitting_xml_url(parl, sess, num, lang),
                             "path": sitting_xml_path(parl, sess, num, lang)})
    return plan


def log_attempt(item: dict, status: str) -> None:
    """Append one row to data/raw/fetch_log.csv (created with a header if new)."""
    new = not FETCH_LOG.exists()
    with open(FETCH_LOG, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        if new:
            w.writeheader()
        w.writerow({"timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    **{k: item[k] for k in LOG_FIELDS if k in item}, "status": status})


def fetch_all(dry_run: bool = False) -> None:
    """Download every planned file not already cached. Safe to stop and re-run."""
    plan = planned_files()
    todo = [p for p in plan if not (p["path"].exists() and p["path"].stat().st_size > 0)]
    sittings = len({(p["parliament"], p["session"], p["sitting"]) for p in plan})
    est_min = len(todo) * (MIN_DELAY_SECONDS + 0.3) / 60  # +0.3 s for transfer time
    print(f"{sittings} sittings, {len(plan)} files planned, {len(plan) - len(todo)} already cached, "
          f"{len(todo)} to download (~{est_min:.0f} min at {MIN_DELAY_SECONDS}s spacing)")
    if dry_run:
        return
    counts = {}
    for i, item in enumerate(todo, 1):
        _, status = download_cached(item["url"], item["path"])
        log_attempt(item, status)
        counts[status] = counts.get(status, 0) + 1
        if i % 100 == 0 or i == len(todo):
            print(f"  {i}/{len(todo)} {counts}", flush=True)
    print("done:", counts)


if __name__ == "__main__":
    fetch_all(dry_run="--dry-run" in sys.argv)
