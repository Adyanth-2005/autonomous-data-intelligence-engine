"""The public demo's access code (constant-time check, per-address lockout), the visitor address behind the tunnel,
the fair-use limits per visitor, and private visitor uploads."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location("access_gate", Path(__file__).parents[1] / "ui" / "access_gate.py")
access_gate = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(access_gate)  # type: ignore[union-attr]
AccessGate, client_address = access_gate.AccessGate, access_gate.client_address
RateLimit, VisitorUploads, wait_words = access_gate.RateLimit, access_gate.VisitorUploads, access_gate.wait_words


def test_the_right_code_opens_and_a_wrong_one_does_not():
    gate = AccessGate("  s3cret-code ")
    assert gate.enabled
    assert gate.check("1.2.3.4", "s3cret-code ") and not gate.check("1.2.3.4", "s3cret-cod")


def test_without_a_code_the_gate_is_open():
    gate = AccessGate("")
    assert not gate.enabled and gate.check("1.2.3.4", "anything")


def test_repeated_wrong_codes_lock_only_that_address_until_the_window_passes():
    gate = AccessGate("right", max_failures=3, window_s=60)
    for t in range(3):
        assert not gate.check("9.9.9.9", "wrong", now=float(t))
    assert gate.locked("9.9.9.9", now=10.0)
    assert not gate.check("9.9.9.9", "right", now=10.0)  # locked: even the right code waits
    assert gate.check("8.8.8.8", "right", now=10.0)  # other visitors are not affected
    assert gate.check("9.9.9.9", "right", now=63.0)  # the oldest failures have expired


def test_the_visitor_address_comes_from_the_tunnel_header():
    assert client_address({"CF-Connecting-IP": "203.0.113.7", "Host": "x"}) == "203.0.113.7"
    assert client_address({"cf-connecting-ip": " 203.0.113.8 "}) == "203.0.113.8"
    assert client_address({"Host": "localhost:8501"}) == "local"


def test_the_tables_of_visitor_addresses_cannot_grow_without_bound(monkeypatch):
    monkeypatch.setattr(access_gate, "MAX_TRACKED", 2)
    gate = AccessGate("right", max_failures=3, window_s=60)
    gate.check("1.1.1.1", "wrong", now=0.0)
    gate.check("2.2.2.2", "wrong", now=1.0)
    gate.check("3.3.3.3", "wrong", now=100.0)  # the first two have expired and are forgotten
    assert set(gate._failures) == {"3.3.3.3"}
    limit = RateLimit({"question": ((1, 60.0),)})
    limit.take("question", "1.1.1.1", now=0.0)
    limit.take("question", "2.2.2.2", now=1.0)
    limit.take("question", "3.3.3.3", now=100.0)
    assert list(limit._hits) == [("question", "3.3.3.3")]


def test_a_visitor_gets_a_few_quick_actions_then_waits_for_the_oldest_to_leave_the_window():
    limit = RateLimit({"question": ((3, 60.0), (5, 3600.0))})
    assert [limit.take("question", "1.1.1.1", now=t) for t in (0.0, 1.0, 2.0)] == [0.0, 0.0, 0.0]
    assert limit.take("question", "1.1.1.1", now=10.0) == 50.0  # the first of the last three leaves the minute at 60
    assert limit.take("question", "2.2.2.2", now=10.0) == 0.0  # other visitors are not affected
    assert limit.take("question", "1.1.1.1", now=60.5) == 0.0
    assert limit.take("question", "1.1.1.1", now=121.0) == 0.0
    assert limit.take("question", "1.1.1.1", now=200.0) == 3400.0  # five in the hour: wait for the first to leave it
    assert limit.take("analysis", "1.1.1.1", now=200.0) == 0.0  # a kind without rules is not limited


def test_a_refused_action_is_not_counted():
    limit = RateLimit({"upload": ((1, 60.0),)})
    assert limit.take("upload", "1.1.1.1", now=0.0) == 0.0
    assert limit.take("upload", "1.1.1.1", now=30.0) == 30.0
    assert limit.take("upload", "1.1.1.1", now=59.0) == 1.0  # the refusal at 30 did not restart the minute
    assert limit.take("upload", "1.1.1.1", now=60.5) == 0.0


def test_a_visitor_upload_is_shown_only_to_its_uploader_and_survives_a_restart(tmp_path):
    path = tmp_path / "visitor_uploads.json"
    uploads = VisitorUploads(path, max_total=2)
    assert uploads.visible("bank", "1.1.1.1") and not uploads.owned("bank")  # the demo's own datasets: everyone
    uploads.add("my_sales_1a2b3c4d", "1.1.1.1")
    assert uploads.owned("my_sales_1a2b3c4d") and uploads.visible("my_sales_1a2b3c4d", "1.1.1.1")
    assert not uploads.visible("my_sales_1a2b3c4d", "2.2.2.2")
    assert "1.1.1.1" not in path.read_text(encoding="utf-8")  # only a salted hash of the address is kept
    again = VisitorUploads(path, max_total=2)  # a UI restart reads the same salt and owners
    assert again.visible("my_sales_1a2b3c4d", "1.1.1.1") and not again.visible("my_sales_1a2b3c4d", "2.2.2.2")
    again.add("my_sales_1a2b3c4d", "2.2.2.2")  # the same file uploaded by a second visitor: both see it
    assert again.visible("my_sales_1a2b3c4d", "2.2.2.2") and not again.full()
    again.add("notes_9f8e7d6c", "3.3.3.3")
    assert again.full()


@pytest.mark.parametrize("content", ["not json", "[1, 2]", '{"owners": {"x": "not a list"}}'])
def test_an_unreadable_uploads_file_starts_empty(tmp_path, content):
    path = tmp_path / "visitor_uploads.json"
    path.write_text(content, encoding="utf-8")
    uploads = VisitorUploads(path)
    assert not uploads.owned("x") and uploads.visible("x", "1.1.1.1")


@pytest.mark.parametrize(("seconds", "words"), [(0.2, "1 second"), (45, "45 seconds"), (89, "89 seconds"),
                                                (89.5, "2 minutes"), (90, "2 minutes"), (600, "10 minutes"),
                                                (5340, "89 minutes"), (5400, "2 hours"), (86400, "24 hours")])
def test_wait_times_are_said_in_words_and_rounded_up(seconds, words):
    assert wait_words(seconds) == words
