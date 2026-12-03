"""Section 9.5: conversation state across turns, from first principles. Pure Python.

history_cost     total prompt tokens processed over T turns for each memory strategy (closed forms)
window           keep the last w turns
StateTracker     structured conversation state: typed slots updated by deterministic extraction rules, with
                 provenance (turn index) and overwrite-on-correction semantics
render_state     the state as a compact, delimited block for the prompt
"""
import re


def history_cost(T, u, s=0, w=None, state_tokens=0):
    """Prompt tokens summed over turns 1..T with a fixed system prompt of s tokens and u tokens per turn
    (user + assistant). Full history: turn t sends s + t*u, total T*s + u*T(T+1)/2 (quadratic).
    Window of w turns: turn t sends s + min(t, w)*u (linear once t > w). Structured state adds state_tokens."""
    if T < 0 or u < 0 or s < 0:
        raise ValueError("non-negative arguments required")
    if w is None:
        return T * s + u * T * (T + 1) // 2 + T * state_tokens
    return sum(s + min(t, w) * u + state_tokens for t in range(1, T + 1))


def window(turns, w):
    return turns[-w:] if w > 0 else []


class StateTracker:
    """Slots with provenance. Rules map a regex to a slot; a later match overwrites (corrections win)."""
    def __init__(self, rules):
        self.rules = [(slot, re.compile(rx)) for slot, rx in rules]
        self.slots = {}                       # slot -> (value, turn index)
        self.history = []                     # (turn, slot, old, new) for audit

    def update(self, turn_idx, text):
        for slot, rx in self.rules:
            for m in rx.finditer(text):
                new = m.group(1); old = self.slots.get(slot, (None, None))[0]
                if new != old:
                    self.history.append((turn_idx, slot, old, new))
                    self.slots[slot] = (new, turn_idx)
        return self

    def get(self, slot):
        return self.slots.get(slot, (None, None))[0]


def render_state(tracker):
    lines = [f"- {k}: {v} (from turn {t})" for k, (v, t) in sorted(tracker.slots.items())]
    return "Conversation state (maintained by the application):\n" + "\n".join(lines)
