from src.eval_llm import score_tickets
from src.llm import validate_ticket


def test_validate_ticket_accepts_exact_schema():
    ticket = validate_ticket({
        "title": "Dark car missed",
        "severity": "S2",
        "verdict": "Real failure",
        "suspected_cause": "low_light",
        "explanation": "The scene is dark. The detector missed the car.",
    })
    assert ticket["severity"] == "S2"


def test_validate_ticket_rejects_invalid_cause():
    try:
        validate_ticket({"title": "x", "severity": "S2", "verdict": "Real failure", "suspected_cause": "made_up", "explanation": "x"})
    except ValueError:
        pass
    else:
        raise AssertionError("invalid cause was accepted")


def test_score_tickets_counts_accuracy_and_failed_json():
    cases = [{"id": "001"}, {"id": "002"}]
    labels = {"001": {"verdict": "Real failure", "suspected_cause": "low_light"}, "002": {"verdict": "Eval artifact", "suspected_cause": "truncation"}}
    tickets = {"001": {"verdict": "Real failure", "suspected_cause": "low_light"}, "002": {"status": "failed"}}
    scores = score_tickets(cases, labels, tickets, [1.0, 3.0])
    assert scores["verdict_accuracy"] == 0.5
    assert scores["cause_accuracy"] == 0.5
    assert scores["invalid_json_rate"] == 0.5
