"""Model watch regressions without external services."""
from datetime import date
import json

import pytest

from tools.evaluations import models


def test_eight_families_are_retrievable():
    rows = json.loads((models.DOC / "families.json").read_text())
    assert models.review(rows, max(date.fromisoformat(row["reviewed"]) for row in rows.values()))
    with pytest.raises(ValueError, match="missing required"):
        models.review({}, date.today())
    rows["Claude"]["evidence"].append("missing evidence fixture")
    with pytest.raises(ValueError, match="recheck the evidence"):
        models.review(rows, date.today())


def test_short_window_is_not_a_withdrawal():
    old = {"Qwen/A": "a", "Qwen/B": "b"}
    new = {"Qwen/A": "c", "Qwen/C": "d"}
    assert list(models.changes(old, new)) == [
        ("revised", "Qwen/A", "c"), ("new", "Qwen/C", "d"), ("outside-window", "Qwen/B", "b")
    ]


def test_scan_is_read_only_and_partial_scan_never_advances(tmp_path):
    path = tmp_path / "observed.json"
    path.write_text("{}")

    def loader(name):
        return {name: "link"}

    def missing(name):
        if name == "Claude":
            raise TimeoutError
        return loader(name)

    assert models.scan(False, path, loader)
    assert not models.scan(True, path, missing)
    assert path.read_text() == "{}"
    assert models.scan(True, path, loader)
    assert set(json.loads(path.read_text())) == set(models.FEEDS)


def test_card_links_are_local_and_normalized():
    html = ('<a href="https://example.org/gpt-test">offsite</a>'
            '<a href="/gpt-test/?utm=1">card</a><a href="/gpt-test#p">again</a>')
    assert models.parse_feed("OpenAI", html) == {"/gpt-test": "link"}
    with pytest.raises(ValueError):
        models.parse_feed("Claude", "<html>please retry</html>")


def test_hub_revision_must_belong_to_selected_org():
    payload = json.dumps([{"id": "Qwen/Example", "sha": "c" * 40}])
    assert models.parse_feed("Qwen", payload) == {"Qwen/Example": "c" * 40}
    with pytest.raises(ValueError):
        models.parse_feed("zai-org", payload)


def test_supplementary_case_cannot_be_silently_lost():
    rows = json.loads((models.DOC / "families.json").read_text())
    today = max(date.fromisoformat(row["reviewed"]) for row in rows.values())
    case = rows["MiniMax"]["additional_cases"][0]
    case["evidence"] = ["unavailable source fixture"]
    with pytest.raises(ValueError, match="MiniMax: source or claim changed"):
        models.review(rows, today)
    case["evidence"] = ["MiniMax"]
    case["question"] = "absentfixturewordwithoutmatches"
    assert not models.review(rows, today)
