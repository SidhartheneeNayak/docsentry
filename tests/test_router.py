from docsentry.agent.graph import decide_route

OK = {"name": "date_order", "passed": True, "detail": "", "severity": "info"}


def state(decision="approve", conf=0.9, cited=(), findings=(), checks=(OK,), **kw):
    s = {"checks": list(checks), "findings": list(findings),
         "reasoned": {"decision": decision, "confidence": conf, "cited_clause_ids": list(cited), "rationale": ""}}
    s.update(kw)
    return s


REJECT_RULE = {"rule": "specific_disease_wait", "clause_hint": "Excl02", "effect": "reject", "detail": ""}


def test_auto_approve_when_nothing_fires():
    assert decide_route(state(), 0.75)["route"] == "auto_approve"


def test_auto_reject_requires_agreement_on_clause():
    assert decide_route(state("reject", cited=["Excl02"], findings=[REJECT_RULE]), 0.75)["route"] == "auto_reject"
    # model rejects but cites a different clause -> human
    assert decide_route(state("reject", cited=["Excl04"], findings=[REJECT_RULE]), 0.75)["route"] == "human_review"
    # model approves while a rule says reject -> human
    assert decide_route(state("approve", findings=[REJECT_RULE]), 0.75)["route"] == "human_review"


def test_model_reject_without_rule_goes_to_human():
    assert decide_route(state("reject", cited=["Excl09"]), 0.75)["route"] == "human_review"


def test_low_confidence_goes_to_human():
    r = decide_route(state(conf=0.5), 0.75)
    assert r["route"] == "human_review" and "confidence" in r["route_reasons"][0]


def test_failed_or_unverifiable_checks_go_to_human():
    bad = {"name": "bank_ifsc", "passed": False, "detail": "x", "severity": "review"}
    unk = {"name": "hospital_pincode", "passed": None, "detail": "api down", "severity": "review"}
    assert decide_route(state(checks=[bad]), 0.75)["route"] == "human_review"
    assert decide_route(state(checks=[unk]), 0.75)["route"] == "human_review"


def test_review_rule_and_errors_and_missing_model():
    late = {"rule": "late_filing", "clause_hint": "x", "effect": "review", "detail": ""}
    assert decide_route(state(findings=[late]), 0.75)["route"] == "human_review"
    assert decide_route(state(errors=["boom"]), 0.75)["route"] == "human_review"
    s = state()
    s["reasoned"] = None
    assert decide_route(s, 0.75)["route"] == "human_review"


def test_unresolved_validation_feedback_goes_to_human():
    assert decide_route(state(reason_feedback="bad citation"), 0.75)["route"] == "human_review"
