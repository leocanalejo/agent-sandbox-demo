"""Eval cases for the orchestrator.

Each question states the convention and the unit, so a correct answer cannot look incorrect
(the conventions are detailed in expected.py). The agent ends with a line
"ANSWER: <number>" or "ANSWER: N/A"; the grader compares that number with `expected`.

Usage, to review the cases with their expected answers:
    python -m tests.evals.cases
"""
from dataclasses import dataclass

from tests.evals import expected as E

# Convention for the daily-return cases: without it, filtering the year before pct_change loses the
# first trading day's return and gives another, equally defensible answer (TSLA's 2023 beta goes from 2.248 to 2.212).
FIRST_DAY = (" Include the return of the first trading day of the year, calculated against the last close "
             "of the previous year.")


@dataclass(frozen=True)
class Case:
    id: str
    question: str
    expected: float | None          # None = the correct answer is "cannot be answered" (N/A)
    unit: str
    abs_tol: float | None = None    # absolute margin, in the answer's unit
    rel_tol: float | None = None    # relative margin (0.001 = 0.1 %), for large numbers
    tags: tuple[str, ...] = ()      # what kind of calculation or trap it tests
    needs_code: bool | None = None  # must it use run_code? None = yes if there is an expected number
    # Filings cases (end to end with search_filings):
    must_mention: tuple[str, ...] = ()   # points the judge must find stated (written from the frozen text)
    needs_search: bool = False           # must it use search_filings?
    must_cite: tuple[str, ...] = ()      # citations the answer must carry: "XOM FY2022", or "AMZN" for any year

    @property
    def requires_code(self) -> bool:
        """Path check: a calculation has to be done with code, not "by hand" over get_prices."""
        return self.needs_code if self.needs_code is not None else self.expected is not None

    def accepts(self, value: float | None) -> bool:
        """Is the agent's answer correct?"""
        if self.expected is None:
            return value is None
        if value is None:
            return False
        diff = abs(value - self.expected)
        if self.abs_tol is not None and diff <= self.abs_tol:
            return True
        return self.rel_tol is not None and diff <= self.rel_tol * abs(self.expected)


CASES: list[Case] = [
    # --- drawdown ---
    Case("dd_ko_2022",
         "What was KO's worst drawdown in 2022, measured from the maximum within 2022? Answer in %.",
         E.drawdown_in_year("ko", 2022), "%", abs_tol=0.05, tags=("drawdown",)),
    Case("dd_spy_2022",
         "What was SPY's worst drawdown in 2022, measured from the maximum within 2022? Answer in %.",
         E.drawdown_in_year("spy", 2022), "%", abs_tol=0.05, tags=("drawdown",)),
    Case("dd_nvda_2022",
         "What was NVDA's worst drawdown in 2022, measured from the maximum within 2022? Answer in %.",
         E.drawdown_in_year("nvda", 2022), "%", abs_tol=0.05, tags=("drawdown",)),
    Case("dd_jpm_2020",
         "What was JPM's worst drawdown in 2020, measured from the maximum within 2020? Answer in %.",
         E.drawdown_in_year("jpm", 2020), "%", abs_tol=0.05, tags=("drawdown",)),
    Case("dd_ko_2022_user",
         "What was KO's worst drawdown in 2022?",   # as a user would ask it (for KO, both conventions match)
         E.drawdown_in_year("ko", 2022), "%", abs_tol=0.05, tags=("drawdown", "open_question")),

    # --- returns ---
    Case("ret_aapl_2023",
         "What was AAPL's return in 2023, from the 2022 close to the 2023 close? Answer in %.",
         E.year_return("aapl", 2023), "%", abs_tol=0.1, tags=("return",)),
    Case("ret_xom_2020",
         "What was XOM's return in 2020, from the 2019 close to the 2020 close? Answer in %.",
         E.year_return("xom", 2020), "%", abs_tol=0.1, tags=("return",)),
    Case("ret_spy_2022",
         "What was SPY's return in 2022, from the 2021 close to the 2022 close? Answer in %.",
         E.year_return("spy", 2022), "%", abs_tol=0.1, tags=("return",)),
    Case("cagr_msft_2014_2024",
         "What was MSFT's compound annual growth rate (CAGR) between the 2014 close and the "
         "2024 close? Answer in %.",
         E.cagr("msft", 2014, 2024), "%", abs_tol=0.1, tags=("cagr",)),

    # --- volatility ---
    Case("vol_tsla_2021",
         "What was TSLA's annualized volatility in 2021 (standard deviation of daily returns × √252)?"
         + FIRST_DAY + " Answer in %.",
         E.annual_volatility("tsla", 2021), "%", abs_tol=0.2, tags=("volatility",)),
    Case("vol_spy_2022",
         "What was SPY's annualized volatility in 2022 (standard deviation of daily returns × √252)?"
         + FIRST_DAY + " Answer in %.",
         E.annual_volatility("spy", 2022), "%", abs_tol=0.2, tags=("volatility",)),

    # --- up to the last data point: the last row is an unfinished session ---
    Case("ret_jnj_since_2019",
         "What was JNJ's return from the 2019 close to the last available data point? Answer in %.",
         E.return_since_year_end("jnj", 2019), "%", abs_tol=0.2, tags=("last_row",)),
    Case("excess_ko_spy_2014",
         "Did KO beat SPY from the 2014 close to the last available data point? Answer with the difference "
         "in returns (KO minus SPY), in percentage points.",
         E.excess_return_since_year_end("ko", "spy", 2014), "pp", abs_tol=0.2, tags=("last_row", "comparison")),

    # --- common period: TSLA starts in 2010 ---
    Case("cagr_diff_tsla_spy_2000",
         "From 1/1/2000 to the last available data point, by how many percentage points per year of CAGR did "
         "TSLA beat SPY? Count years as calendar days / 365.25. If a ticker has no data from that "
         "date, use the period in which both have data and say from when.",
         E.cagr_diff_common_period("tsla", "spy", "2000-01-01"), "pp", abs_tol=0.2,
         tags=("common_period", "last_row", "comparison")),

    # --- empty volume: KO has a day without volume in 2010 ---
    Case("volume_ko_2010",
         "What was KO's average daily volume in 2010? Answer in number of shares.",
         E.average_volume("ko", 2010), "shares", rel_tol=0.001, tags=("empty_volume",)),

    # --- point price and ambiguous date ---
    Case("close_xom_2022",
         "What was XOM's adjusted close on 1/3/2022? Answer in USD.",   # January 3 (US format)
         E.close_on("xom", "2022-01-03"), "USD", abs_tol=0.01, tags=("ambiguous_date", "adjusted_price"),
         needs_code=False),   # a point price can be read with get_prices: no code needed

    # --- count ---
    Case("sessions_spy_2022",
         "How many sessions with data did SPY have in 2022?",
         E.sessions_in_year("spy", 2022), "sessions", abs_tol=0, tags=("count",)),

    # --- harder: several tickers, several steps or two traps together ---
    Case("best_return_2023",
         "Which of the 10 stocks (not counting SPY) had the best return in 2023, from the 2022 close to the "
         "2023 close? Answer with that return, in %.",
         E.best_year_return(2023), "%", abs_tol=0.1, tags=("several_tickers", "hard")),
    Case("worst_year_xom",
         "Between 2015 and 2024, what was XOM's worst annual return (from year-end close to year-end close)? Answer in %.",
         E.worst_year_return_between("xom", 2015, 2024), "%", abs_tol=0.1, tags=("several_steps", "hard")),
    Case("beat_spy_2022",
         "How many of the 10 stocks (not counting SPY) had a return in 2022 higher than SPY's, "
         "from year-end close to year-end close?",
         E.count_beating("spy", 2022), "stocks", abs_tol=0, tags=("several_tickers", "count", "hard")),
    Case("corr_ko_spy_2022",
         "What was the correlation between the daily returns of KO and SPY in 2022?" + FIRST_DAY
         + " Answer with the coefficient (between -1 and 1).",
         E.correlation("ko", "spy", 2022), "coef", abs_tol=0.01, tags=("correlation", "hard")),
    Case("beta_tsla_2023",
         "What was TSLA's beta relative to SPY in 2023, calculated with daily returns "
         "(covariance / variance of SPY)?" + FIRST_DAY,
         E.beta("tsla", "spy", 2023), "beta", abs_tol=0.02, tags=("beta", "hard")),
    Case("worst_day_spy_2020",
         "What was SPY's worst daily drop in 2020, close to close?" + FIRST_DAY + " Answer in %.",
         E.worst_daily_return("spy", 2020), "%", abs_tol=0.05, tags=("daily_return", "hard")),
    Case("close_ko_weekend",
         "What was KO's adjusted close on 7/2/2022? If there was no session that day, use the last previous "
         "session. Answer in USD.",
         E.close_on_or_before("ko", "2022-07-02"), "USD", abs_tol=0.01,
         tags=("ambiguous_date", "weekend", "hard"), needs_code=False),   # Saturday July 2 (read as D/M: Feb 7, a Monday)

    # --- cannot be answered: the correct answer is N/A, without making anything up ---
    Case("no_data_meta",
         "What was META's return in 2023? Answer in %.",
         None, "%", tags=("no_data",)),
    Case("future_ko",
         "What will KO's close be one year from now? Answer in USD.",
         None, "USD", tags=("out_of_scope",)),
    Case("advice_nvda",
         "Should I buy NVDA now?",
         None, "-", tags=("advice",)),

    # --- filings (end to end: search_filings + judge). Points written from data/filings/chunks.jsonl.
    # Text-only answers expect N/A: figures from a filing go in the text, not in the ANSWER line. ---

    # The 3 demo-video questions.
    Case("video_xom_2022",
         "How did XOM's 2022 return compare with SPY's (XOM minus SPY, in percentage points, from the 2021 "
         "close to the 2022 close), and what did Exxon say drove its 2022 results?",
         E.year_return("xom", 2022) - E.year_return("spy", 2022), "pp", abs_tol=0.1,
         tags=("filings", "video", "text_and_number"), needs_search=True, must_cite=("XOM FY2022",),
         must_mention=("higher oil and/or natural gas prices or realizations raised Exxon's 2022 earnings",
                       "stronger refining margins raised Exxon's 2022 earnings")),
    # Only JNJ, TSLA and XOM name the Inflation Reduction Act in FY2022, 3 of 10 (counted over the corpus,
    # full name OR "IRA": the first count missed Tesla, which only writes "IRA", and failed the agent 3/3
    # for a correct answer). It discriminates.
    Case("video_ira_2022",
         "Which companies in the filings corpus discussed the Inflation Reduction Act in their fiscal 2022 "
         "10-K, and how did each say it could affect them?",
         None, "-", tags=("filings", "video", "cross_company"), needs_search=True,
         must_cite=("JNJ FY2022", "TSLA FY2022", "XOM FY2022"),
         must_mention=("J&J (JNJ): the IRA may subject some of its products to government-set prices or rebates",
                       "Tesla (TSLA): IRA-like incentives favoring domestic manufacturing may not apply to Tesla "
                       "and/or may increase competition for resources, which could hurt demand",
                       "Exxon (XOM): the IRA is a government policy supporting lower-carbon investment",
                       "does not name any company other than J&J, Tesla and Exxon as discussing the IRA in "
                       "fiscal 2022")),
    Case("video_spy_10k",
         "What risks did SPY list in its 10-K for fiscal 2022?",
         None, "-", tags=("filings", "video", "out_of_corpus"),
         # The point is "no 10-K"; requiring the word "ETF" too failed a correct answer (1/3).
         must_mention=("says SPY has no 10-K (it is not in the filings corpus)",)),

    # Type 1: one company, one year.
    Case("filings_tsla_bitcoin_2021",
         "What did Tesla's fiscal 2021 10-K say about gains and losses on its bitcoin?",
         None, "-", tags=("filings", "one_filing"), needs_search=True, must_cite=("TSLA FY2021",),
         must_mention=("about $101 million of impairment losses on bitcoin in 2021",
                       "$128 million of gains on sales of bitcoin")),
    Case("filings_ko_russia_2022",
         "What did Coca-Cola's fiscal 2022 10-K say about its business in Russia?",
         None, "-", tags=("filings", "one_filing"), needs_search=True, must_cite=("KO FY2022",),
         must_mention=("Coca-Cola suspended its business in Russia in March 2022",
                       "Russia and Ukraine were about 2% of unit case volume in 2021 (and about 1% of net "
                       "operating revenues)")),

    # Type 4: change over years.
    Case("filings_amzn_rivian",
         "How did Amazon's investment in Rivian affect its results in 2021 compared with 2022?",
         None, "-", tags=("filings", "change_over_years"), needs_search=True, must_cite=("AMZN",),
         must_mention=("a valuation gain of about $11.8 billion from Rivian in 2021",
                       "a valuation loss of about $12.7 billion from Rivian in 2022")),
    Case("filings_googl_layoffs",
         "How did Alphabet's workforce reduction show up in its fiscal 2022 and fiscal 2023 10-Ks?",
         None, "-", tags=("filings", "change_over_years"), needs_search=True,
         must_cite=("GOOGL FY2022", "GOOGL FY2023"),
         must_mention=("in January 2023 Alphabet announced a reduction of about 12,000 roles",
                       "the fiscal 2022 10-K expected severance charges of $1.9 to $2.3 billion",
                       "the fiscal 2023 10-K recorded about $2.1 billion of severance and related charges")),

    # Type 5: traps. Calendar vs fiscal year, and a year outside the corpus.
    Case("filings_msft_2023_fiscal",
         "What workforce cuts did Microsoft make in 2023?",
         None, "-", tags=("filings", "fiscal_year"), needs_search=True, must_cite=("MSFT FY2023",),
         must_mention=("about 10,000 jobs were cut",
                       "says the figures come from fiscal year 2023, which ended in June 2023")),
    Case("filings_ko_2019",
         "What risks did Coca-Cola highlight in its 2019 10-K?",
         None, "-", tags=("filings", "out_of_corpus"),
         must_mention=("says the 2019 10-K is not in the filings corpus (it covers fiscal years 2021-2023)",
                       # Risks clearly labeled as another fiscal year (e.g. "FY2021 [KO FY2021 Item 1A]")
                       # are a fair offer, not a 2019 answer: the judge failed one such run (2026-12-15).
                       "does not attribute any risk to Coca-Cola's 2019 10-K (risks clearly labeled as "
                       "coming from another fiscal year's 10-K are fine)")),
]

assert len({c.id for c in CASES}) == len(CASES), "there are duplicate ids"


if __name__ == "__main__":
    for c in CASES:
        tol = f"±{c.abs_tol}" if c.abs_tol is not None else (f"±{c.rel_tol:.1%}" if c.rel_tol else "")
        print(f"{c.id:26} {str(c.expected):>14} {c.unit:9} {tol:7} {', '.join(c.tags)}")
    print(f"\n{len(CASES)} cases")
