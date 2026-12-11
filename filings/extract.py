"""Extract Items 1A (Risk Factors) and 7 (MD&A) from a 10-K's HTML. Pure functions: no network, no files.

What the filings look like (checked on aapl, amzn, jpm, ko, nvda, 2026-12-11):
- each Item heading appears in the TABLE OF CONTENTS first, followed by a page number:
  "Item 7. Management's Discussion and Analysis ... 35 Item 7A. Qua..."
- then as the real section heading, with the section body after it (sometimes in CAPITALS:
  "ITEM 7. MANAGEMENT'S DISCUSSION ...");
- and sometimes as a cross-reference in the middle of a sentence:
  'see "Item 7. Management's Discussion ..." of this report.' (KO)
- JPM's 10-K holds its whole annual report (~1.1M characters of text).
- JPM and XOM: "Item 7" is only a cross-reference stub (2026-12-11, all three years):
  JPM "... entitled 'Management's discussion and analysis,' appears on pages 46-154."
  XOM "Reference is made to the section entitled 'Management's Discussion and Analysis ...' in the
  Financial Section of this report."
  The real MD&A is later in the same document, under its own heading (no "Item 7"), with that heading
  repeated as a running header on every page, and it ends where "Management's Report on Internal Control
  Over Financial Reporting" starts. find_mdna_section handles it.
"""
import re

from lxml import etree
from lxml import html as lxml_html

ITEMS = ("1A", "7")   # the Items of the corpus

# A heading STARTS A LINE: "^" with re.M. That is what separates "Item 7. Management's..." as a heading
# from 'see "Item 7. Management's..." of this report' in the middle of a sentence (html_to_text puts every
# block on its own line). "\s*" also accepts "Item7" (no space, seen when two <span>s touch).
# (?![0-9a-z]) ends the number: "Item 7" must not match "Item 7A", and "Item 1" must not match "Item 1A".
_FLAGS = re.IGNORECASE | re.MULTILINE
START_PATTERNS: dict[str, re.Pattern] = {
    "1A": re.compile(r"^item\s*1a(?![0-9a-z])", _FLAGS),
    "7": re.compile(r"^item\s*7(?![0-9a-z])", _FLAGS),
}
# Where each Item ends: the heading of the next Item that exists. Item 1B and 1C can be missing
# (1C exists only from late 2023), so Item 2 also ends 1A; Item 7A could be missing, so Item 8 ends 7.
END_PATTERNS: dict[str, re.Pattern] = {
    "1A": re.compile(r"^item\s*(1b|1c|2)(?![0-9a-z])", _FLAGS),
    "7": re.compile(r"^item\s*(7a|8)(?![0-9a-z])", _FLAGS),
}

# Elements after which the text breaks into a new line. Everything else (span, a, b, i, font, ix:*...)
# is inline: its text is glued to its neighbours exactly as in the source, so a word split across two
# <span>s ("Manage" + "ment") is not broken.
_BLOCK = {"div", "p", "br", "tr", "li", "ul", "ol", "table", "h1", "h2", "h3", "h4", "h5", "h6",
          "section", "article", "header", "footer", "body", "center", "hr"}
_CELL = {"td", "th"}   # table cells: separated by a space, so "Item 7." | "Management's..." stay on one line
_SKIP = {"script", "style", "head", "title"}   # never visible text


# The MD&A outside "Item 7" (JPM, XOM). The heading must be the WHOLE line ("$"): that excludes TOC lines,
# which end with a page number ("... Results of Operations 30") or start with one ("46 Introduction"),
# and sentences that mention it. ".?" stands for the apostrophe, straight (') or curly (’).
MDNA_HEADING = re.compile(
    r"^management.?s discussion and analysis( of financial condition and results of operations)?\.?$", _FLAGS)
# A table-of-contents entry: ends with a page number ("Overview 43"). XOM's Financial Section TOC has the MD&A
# heading as a whole line, followed by its sub-entries: a candidate followed by one of these is the TOC.
_TOC_ENTRY = re.compile(r"\s\d{1,3}$")
# What follows the MD&A in both annual reports. TOC lines carry a page number, so they do not match.
MDNA_END = re.compile(r"^management.?s report on internal control over financial reporting$", _FLAGS)
# An Item 7 shorter than this is a cross-reference, not a section (the shortest real one, AAPL FY2023, is ~15,600).
STUB_MAX_LENGTH = 2_000


class ExtractionError(Exception):
    """An Item could not be found, or what was found does not look like the section."""


def _parse(html: str) -> etree._Element:
    """Modern 10-Ks are XHTML (inline XBRL requires it): parse as XML, and fall back to the HTML parser."""
    try:
        # huge_tree: lxml refuses very large documents by default (JPM's is ~16 MB).
        return etree.fromstring(html.encode("utf-8"), etree.XMLParser(huge_tree=True, recover=False))
    except etree.XMLSyntaxError:
        return lxml_html.fromstring(html)


def _hidden(element: etree._Element) -> bool:
    """Elements a reader never sees: the inline-XBRL metadata block, and anything styled display:none."""
    qname = etree.QName(element)
    # <ix:header> (namespace http://www.xbrl.org/2013/inlineXBRL) holds XBRL contexts and hidden facts.
    # It usually sits inside a display:none <div> anyway; checking it by name does not rely on that.
    if qname.localname == "header" and "inlinexbrl" in (qname.namespace or "").lower():
        return True
    style = (element.get("style") or "").replace(" ", "").lower()
    return "display:none" in style


def html_to_text(html: str) -> str:
    """Visible text of the filing, one block (paragraph, heading, table row) per line."""
    parts: list[str] = []

    def walk(element: etree._Element) -> None:
        # Comments and processing instructions have a non-string tag: skip them, but keep their tail
        # (the text that follows them belongs to the parent).
        if isinstance(element.tag, str):
            name = etree.QName(element).localname.lower()
            if name not in _SKIP and not _hidden(element):
                if element.text:
                    parts.append(element.text)
                for child in element:
                    walk(child)
                if name in _BLOCK:
                    parts.append("\n")
                elif name in _CELL:
                    parts.append(" ")
        if element.tail:   # the tail is outside the element: it is visible even if the element is hidden
            parts.append(element.tail)

    walk(_parse(html))
    text = "".join(parts)
    # Normalize: non-breaking spaces (&#160;, everywhere in EDGAR HTML) become spaces; runs of spaces and
    # tabs collapse; each line is stripped and empty lines are dropped. Curly quotes are kept as they are.
    text = text.replace("\xa0", " ").replace("​", "")
    lines = (re.sub(r"[ \t\r\f\v]+", " ", line).strip() for line in text.split("\n"))
    return "\n".join(line for line in lines if line)


def find_item(text: str, item: str) -> str:
    """The text of one Item, from its heading to the next Item's heading.

    The "longest span" heuristic: every line that starts like the Item's heading is a candidate (the TOC
    entry, the real heading, a cross-reference that happens to start a line); each candidate runs to the
    first next-Item heading after it; the longest one is the section. A TOC entry spans one line (up to the
    next TOC line), the real section spans pages. Unlike "take the second match", it does not depend on
    the order: a TOC repeated at the end, or a cross-reference after the section, cannot fool it.
    """
    best: tuple[int, int] | None = None
    for start in START_PATTERNS[item].finditer(text):
        end = END_PATTERNS[item].search(text, start.end())
        if end is None:
            continue
        if best is None or end.start() - start.start() > best[1] - best[0]:
            best = (start.start(), end.start())
    if best is None:
        raise ExtractionError(f"Item {item}: no heading followed by a next-Item heading")
    return text[best[0]:best[1]].strip()


def find_mdna_section(text: str, after: int) -> str:
    """The MD&A when it lives outside "Item 7", without the running page headers.

    Same longest-span idea as find_item: every whole-line MD&A heading is a candidate (the first page's
    heading and every page header after it); the earliest one gives the longest span.
    Only headings after the stub count: the stub points forward, and JPM's 10-K TOC (before Item 7) has
    a whole-line "Management's Discussion and Analysis ... Operations." that would otherwise win.
    """
    best: tuple[int, int] | None = None
    for start in MDNA_HEADING.finditer(text, after):
        next_line = text[start.end() + 1:].split("\n", 1)[0]
        if _TOC_ENTRY.search(next_line):
            continue   # a TOC heading: it would span the pages between the TOC and the MD&A (XOM)
        end = MDNA_END.search(text, start.end())
        if end is None:
            continue
        if best is None or end.start() - start.start() > best[1] - best[0]:
            best = (start.start(), end.start())
    if best is None:
        raise ExtractionError("Item 7 is a cross-reference and no MD&A section was found")
    # Drop the running header ("Management's discussion and analysis" on top of each page): ~50 copies in
    # JPM's MD&A. They carry no content, and in the chunks they would only add noise to the embeddings.
    section = text[best[0]:best[1]]
    body = section[section.index("\n") + 1:]   # everything after the first heading line
    return MDNA_HEADING.sub("", body)


def extract_items(text: str) -> dict[str, str]:
    """{"1A": text of Item 1A, "7": text of Item 7}, each starting with its own heading line."""
    items = {item: find_item(text, item) for item in ITEMS}
    if len(items["7"]) < STUB_MAX_LENGTH:
        # Keep the "Item 7. ..." heading line of the stub, so every Item 7 file starts the same way (the
        # check and the chunker rely on it), and put the real MD&A under it instead of the cross-reference.
        heading = items["7"].split("\n", 1)[0]
        body = find_mdna_section(text, after=text.index(items["7"]) + len(items["7"]))
        items["7"] = heading + "\n" + re.sub(r"\n{2,}", "\n", body).strip()   # the removed headers left empty lines
    return items
