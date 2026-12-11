"""Download 10-K filings from SEC EDGAR.

The only module that talks to the SEC. Rules (sec.gov, checked 2026-12-08):
- a User-Agent that identifies you (name + contact email), read from SEC_USER_AGENT in .env;
- at most 10 requests/second (we stay well below);
- no API key.
"""
import os
import time
from dataclasses import dataclass
from pathlib import Path

import requests

# Ticker -> CIK of the company that FILED the FY2021-2023 10-Ks (checked against
# https://www.sec.gov/files/company_tickers.json). That file maps a ticker to its filer today, which can differ.
TICKERS: dict[str, int] = {
    "aapl": 320193,
    "amzn": 1018724,
    "googl": 1652044,
    "jnj": 200406,
    "jpm": 19617,
    "ko": 21344,
    "msft": 789019,
    "nvda": 1045810,
    "tsla": 1318605,
    "xom": 34088,   # Exxon Mobil Corp, filer of the FY2021-2023 10-Ks; company_tickers.json now maps XOM
                    # to ExxonMobil Holdings Corp (CIK 2115436), a newer holding company without those filings
}

SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
SUBMISSIONS_PAGE_URL = "https://data.sec.gov/submissions/{name}"   # older history pages (filings["files"])
ARCHIVES_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{accession_nodash}/{document}"
RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "filings" / "raw"   # git-ignored cache
MIN_INTERVAL = 0.2   # seconds between requests (≤ 5 per second)
TIMEOUT = 30         # seconds per request: without it, a stalled connection hangs the download forever


@dataclass(frozen=True)
class FilingRef:
    """One 10-K, as listed in EDGAR. This is what manifest.json stores (one dict per filing)."""
    ticker: str
    cik: int
    fiscal_year: int          # the company's own label: see fiscal_year_of()
    period_of_report: str     # "2022-12-31": end of the fiscal period (EDGAR's reportDate)
    filed_date: str           # "2023-02-21": EDGAR's filingDate
    accession: str            # "0000021344-23-000011", with dashes as EDGAR gives it
    url: str                  # the primary document


_session: requests.Session | None = None
_last_request = 0.0   # time.monotonic() of the previous request, for the pacing


class EdgarError(Exception):
    """EDGAR did not give what we expected (a missing or duplicated 10-K). Raised so the download fails loudly."""


def _get(url: str) -> requests.Response:
    """The only function that makes HTTP requests: User-Agent, pacing and status check in one place.

    Same idea as the credential proxy: one exit point, so the SEC's rules are enforced once.
    """
    global _session, _last_request
    if _session is None:
        # Lazily, not at import time: SEC_USER_AGENT comes from .env, and whoever imports this module
        # (ingest.py) calls load_dotenv() first. Reading it at import time is the GUARDRAILS bug in hook.py.
        user_agent = os.getenv("SEC_USER_AGENT")
        if not user_agent:
            raise RuntimeError("SEC_USER_AGENT is not set: add 'SEC_USER_AGENT=Your Name your@email' to .env "
                               "(the SEC requires a User-Agent that identifies you)")
        _session = requests.Session()   # reuses the TCP/TLS connection across requests
        _session.headers["User-Agent"] = user_agent   # requests already sends Accept-Encoding: gzip, deflate

    # Pacing: never more than one request every MIN_INTERVAL seconds, measured with a monotonic clock
    # (time.time() can jump if the system clock changes).
    wait = MIN_INTERVAL - (time.monotonic() - _last_request)
    if wait > 0:
        time.sleep(wait)
    _last_request = time.monotonic()

    response = _session.get(url, timeout=TIMEOUT)
    response.raise_for_status()   # a 403 (bad User-Agent) or 404 must stop us, not be parsed as data
    return response


def submissions(cik: int) -> dict:
    """The company's submissions JSON: metadata + the list of its filings."""
    return _get(SUBMISSIONS_URL.format(cik=cik)).json()


def _rows(arrays: dict) -> list[dict]:
    """EDGAR gives the filings as parallel lists (form[i], accessionNumber[i], ... describe the same filing).

    zip(*) turns them into one dict per filing, so the rest of the code reads row["form"], not arrays["form"][i].
    """
    keys = ("form", "accessionNumber", "filingDate", "reportDate", "primaryDocument")
    return [dict(zip(keys, values)) for values in zip(*(arrays[k] for k in keys))]


def list_10k(ticker: str, years: range = range(2021, 2024)) -> list[FilingRef]:
    """The original 10-Ks (not 10-K/A) whose fiscal year is in `years`, sorted by year.

    Raises EdgarError if a year has no 10-K or more than one: better to stop here, at the source,
    than to freeze an incomplete corpus and find out later in the check or the evals.
    """
    cik = TICKERS[ticker]
    data = submissions(cik)
    rows = _rows(data["filings"]["recent"])   # the most recent ~1000 filings (or at least one year)

    by_year: dict[int, list[dict]] = {}

    def collect(page_rows: list[dict]) -> None:
        for row in page_rows:
            # Exact match: "10-K/A" (an amendment) and "10-K405" (old form) are excluded on purpose.
            if row["form"] != "10-K" or not row["reportDate"]:
                continue
            fiscal_year = fiscal_year_of(row["reportDate"])
            if fiscal_year in years:
                by_year.setdefault(fiscal_year, []).append(row)

    collect(rows)
    # "recent" may not reach back to the first year we need: then walk the older pages, one by one,
    # only until nothing is missing (each page is one more request to the SEC).
    for page in data["filings"].get("files", []):
        if all(y in by_year for y in years):
            break
        older = _get(SUBMISSIONS_PAGE_URL.format(name=page["name"])).json()
        collect(_rows(older))   # the older pages hold the same parallel lists at the top level

    refs = []
    for year in years:
        found = by_year.get(year, [])
        if len(found) != 1:
            accessions = [r["accessionNumber"] for r in found]
            raise EdgarError(f"{ticker} (CIK {cik}): expected one 10-K for fiscal year {year}, found "
                             f"{len(found)} {accessions}. If it is 0, check the CIK (a company that changed "
                             f"its CIK keeps its old filings under the old one).")
        row = found[0]
        refs.append(FilingRef(
            ticker=ticker,
            cik=cik,
            fiscal_year=year,
            period_of_report=row["reportDate"],
            filed_date=row["filingDate"],
            accession=row["accessionNumber"],
            url=document_url(cik, row["accessionNumber"], row["primaryDocument"]),
        ))
    return refs


def fiscal_year_of(period_of_report: str) -> int:
    """The company's own fiscal-year label, from the date its fiscal period ends ("YYYY-MM-DD").

    Rule: the year in which the period ends, EXCEPT periods ending in the first week of January,
    which belong to the previous year. Companies with a 52/53-week year end it on a weekday near
    December 31 (JNJ: the Sunday closest to it), so it sometimes lands on January 1-3 of the next year:
    JNJ's FY2022 ended on 2023-01-01. NVDA is different: its year ends in late January and it names it
    after that year (FY2023 ended on 2023-01-29), so a day-of-month cutoff separates the two cases.
    """
    year, month, day = (int(part) for part in period_of_report.split("-"))
    if month == 1 and day <= 7:
        return year - 1
    return year


def document_url(cik: int, accession: str, document: str) -> str:
    """The primary document's URL. In the path, the CIK has no leading zeros and the accession no dashes."""
    return ARCHIVES_URL.format(cik=cik, accession_nodash=accession.replace("-", ""), document=document)


def _decode(raw: bytes) -> str:
    """The same text whether it comes from the SEC or from the cache.

    Most filings are UTF-8 (or plain ASCII); some older ones are Windows-1252, where smart quotes
    are bytes that are not valid UTF-8. Decoding the same bytes the same way keeps runs reproducible.
    """
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("cp1252", errors="replace")


def fetch(ref: FilingRef) -> str:
    """The primary document's HTML, cached in RAW_DIR/<accession>.html.

    The cache keeps the bytes exactly as the SEC sent them: a re-run (or a change in the extraction)
    does not hit the SEC again, and the frozen text can always be rebuilt from the same source.
    """
    path = RAW_DIR / f"{ref.accession}.html"
    if not path.exists():
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        raw = _get(ref.url).content
        tmp = path.with_suffix(".part")   # write then rename: an interrupted download never leaves a half file
        tmp.write_bytes(raw)
        tmp.replace(path)
    return _decode(path.read_bytes())
