import json
from pathlib import Path

import pytest

from docsentry.embeddings import HashingEmbedder
from docsentry.extraction.extract import extract_with_regex, parse_date
from docsentry.extraction.schemas import ClaimFields
from docsentry.store.vectorstore import InMemoryStore, ingest_policy, rrf_fuse

from .conftest import POLICY


def test_rrf_rewards_agreement():
    fused = rrf_fuse({"dense": ["a", "b", "c"], "keyword": ["b", "a", "d"]})
    assert {fused[0][0], fused[1][0]} == {"a", "b"}
    assert fused[-1][0] in {"c", "d"}


@pytest.fixture(scope="module")
def store():
    e = HashingEmbedder()
    s = InMemoryStore(e)
    ingest_policy(s, e, POLICY, "icici", "structure")
    return s


def test_hybrid_search_finds_waiting_period_clause(store):
    res = store.search("icici", "cataract surgery waiting period within first year", k=6)
    assert "Excl02" in [r.citation_id for r in res]


def test_get_by_citation(store):
    parts = store.get_by_citation("icici", "Excl01")
    assert parts and "36 months" in parts[0].content


def test_parse_date_formats():
    assert str(parse_date("05/03/2026")) == "2026-03-05"
    assert str(parse_date("15th October 2026")) == "2026-10-15"


def test_merge_prefers_first_and_unions_items():
    a = ClaimFields(patient_name="A", line_items=[{"description": "x", "amount": 1}])
    b = ClaimFields(patient_name="B", diagnosis="D", line_items=[{"description": "x", "amount": 1},
                                                                  {"description": "y", "amount": 2}])
    m = a.merge(b)
    assert m.patient_name == "A" and m.diagnosis == "D" and len(m.line_items) == 2


def test_regex_baseline_reads_its_own_layout_only():
    from docsentry.ingest.pdf import load_document

    gt = {json.loads(ln)["claim_id"]: json.loads(ln) for ln in Path("data/eval/ground_truth.jsonl").read_text().splitlines()}
    v1 = extract_with_regex(load_document("data/eval/claims/C001/claim_form.pdf").text)
    assert v1.patient_name == gt["C001"]["fields"]["patient_name"]
    v2 = extract_with_regex(load_document("data/eval/claims/C002/claim_form.pdf").text)
    assert v2.patient_name is None  # different form layout -> regex silently misses


@pytest.mark.parametrize("cid,expected", [("C001", "approve"), ("C013", "reject"), ("C018", "reject"),
                                          ("C032", "needs_review"), ("C015", "approve")])
def test_full_graph_offline(settings, cid, expected):
    from docsentry.pipeline import ClaimPipeline, build_deps

    deps = build_deps(settings)
    ingest_policy(deps.store, deps.store.embedder, POLICY, "icici-ghf", "structure")
    gt = next(json.loads(ln) for ln in Path("data/eval/ground_truth.jsonl").read_text().splitlines()
              if json.loads(ln)["claim_id"] == cid)
    files = sorted(str(p) for p in Path(f"data/eval/claims/{cid}").glob("*.pdf"))
    r = ClaimPipeline(deps).run(files, "icici-ghf", gt["policy_context"])
    assert r["decision"] == expected, r["route_reasons"]
    names = [s["name"] for s in r["trace"]["spans"]]
    assert names.count("node.extract_document") == len(files)
    assert names[-1] == "node.route"


def test_scanned_document_without_vision_goes_to_human(settings):
    from docsentry.pipeline import ClaimPipeline, build_deps

    deps = build_deps(settings)
    ingest_policy(deps.store, deps.store.embedder, POLICY, "icici-ghf", "structure")
    gt = next(json.loads(ln) for ln in Path("data/eval/ground_truth.jsonl").read_text().splitlines()
              if json.loads(ln)["claim_id"] == "C004")
    assert gt["layout"]["scanned_claim_form"]
    files = sorted(str(p) for p in Path("data/eval/claims/C004").glob("*.pdf"))
    r = ClaimPipeline(deps).run(files, "icici-ghf", gt["policy_context"])
    assert r["route"] == "human_review"
    assert any(d.get("scanned") for d in r["documents"])


def test_eval_reports_na_for_empty_categories(settings, tmp_path):
    from docsentry.evaluation.runners import run_e2e

    path = run_e2e(settings, str(tmp_path), ids=["C001", "C002"])
    report = json.loads((tmp_path / "e2e_latest.json").read_text())
    assert report["metrics"]["citation_accuracy_on_rejects"] is None   # no expected rejects in this subset
    assert "n/a" in path.read_text()
