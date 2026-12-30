from docsentry.ingest.chunking import chunk_policy, naive_chunks
from docsentry.ingest.pdf import load_pdf, strip_repeated_lines

from .conftest import POLICY


def test_boilerplate_stripped():
    raw = load_pdf(POLICY, strip_boilerplate=False).text
    clean = load_pdf(POLICY, strip_boilerplate=True).text
    assert raw.count("IRDA Reg. No. 115") >= 20
    assert "IRDA Reg. No. 115" not in clean


def test_strip_repeated_lines_keeps_unique_content():
    pages = ["HEADER\nalpha", "HEADER\nbeta", "HEADER\ngamma", "HEADER\ndelta"]
    assert strip_repeated_lines(pages) == ["alpha", "beta", "gamma", "delta"]


def test_every_standard_exclusion_is_its_own_chunk():
    chunks = chunk_policy(POLICY, "p", "structure")
    codes = {c.clause_code for c in chunks if c.clause_code}
    # the wording itself skips Excl07
    expected = {f"Excl{n:02d}" for n in range(1, 19)} - {"Excl07"}
    assert expected <= codes


def test_exception_stays_with_its_rule():
    chunks = {c.clause_code: c for c in chunk_policy(POLICY, "p", "structure") if c.clause_code}
    excl03 = chunks["Excl03"].body.lower()
    assert "within 30 days" in excl03 and "accident" in excl03
    assert "cataract" in chunks["Excl02"].body.lower()


def test_breadcrumb_and_citation_ids():
    chunks = chunk_policy(POLICY, "p", "structure")
    excl = next(c for c in chunks if c.clause_code == "Excl01")
    assert excl.text.startswith("[Part II of Policy > I) Exclusions > Standard Exclusions")
    assert excl.citation_id == "Excl01"
    dental = [c for c in chunks if c.citation_id == "Specific Exclusions #3"]
    assert dental and "dental" in dental[0].body.lower()


def test_nested_lists_do_not_split_definitions():
    chunks = chunk_policy(POLICY, "p", "structure")
    illness = next(c for c in chunks if c.title == "Illness")
    assert "it needs ongoing or long-term" in illness.body  # nested "1." stayed inside item 22


def test_chunk_sizes_bounded():
    for c in chunk_policy(POLICY, "p", "structure"):
        assert len(c.body) < 2300, c.citation_id


def test_naive_chunks_overlap_and_pages():
    doc = load_pdf(POLICY)
    chunks = naive_chunks(doc, "p", size=1000, overlap=150)
    assert chunks[0].text[-150:] == chunks[1].text[:150]
    assert chunks[-1].page_end == len(doc.pages)
