"""Tests for Section 9.5 (conversation state). Pure Python."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "ch09", "modules"))
import memory as M
import pytest


def test_history_cost_closed_forms():
    assert M.history_cost(4, 10, 5) == 4 * 5 + 10 * (1 + 2 + 3 + 4)          # quadratic in T
    assert M.history_cost(10, 10, 0, w=3) == 10 * (1 + 2) + 10 * 3 * 8       # linear once t > w
    assert M.history_cost(10, 10, 0, w=100) == M.history_cost(10, 10, 0)    # window larger than history = full
    with pytest.raises(ValueError):
        M.history_cost(-1, 1)


def test_state_tracker_overwrites_on_correction_and_keeps_provenance():
    st = M.StateTracker([("handler", r"now handled by ([A-Z][a-z]+)")])
    st.update(1, "It is now handled by Omar.").update(5, "chatter about Ana").update(9, "Yes, now handled by Mei.")
    assert st.get("handler") == "Mei" and st.slots["handler"][1] == 9
    assert st.history == [(1, "handler", None, "Omar"), (9, "handler", "Omar", "Mei")]
    assert "handler: Mei (from turn 9)" in M.render_state(st)


def test_window():
    assert M.window([1, 2, 3, 4], 2) == [3, 4] and M.window([1, 2], 0) == []
