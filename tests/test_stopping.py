import numpy as np

from infimum.core.state import State
from infimum.core.stopping import StoppingRule


def make_state(k=1, g=(1.0, 1.0), d=(1.0, 0.0), alpha=1.0):
    d = None if d is None else np.array(d)
    return State(k=k, x=np.zeros(2), f=0.0, g=np.array(g), d=d, alpha=alpha)


def test_keeps_going_when_nothing_triggers():
    assert StoppingRule()(make_state()) is None


def test_gtol_at_initial_point():
    state = make_state(k=0, g=(0.0, 0.0), d=None, alpha=None)
    assert StoppingRule()(state) == "gtol"


def test_no_step_yet_does_not_trigger_xtol():
    state = make_state(k=0, d=None, alpha=None)
    assert StoppingRule()(state) is None


def test_xtol_on_tiny_step():
    state = make_state(alpha=1e-14)
    assert StoppingRule(xtol=1e-12)(state) == "xtol"


def test_xtol_none_disables_rule():
    state = make_state(alpha=1e-14)
    assert StoppingRule(xtol=None)(state) is None


def test_maxits_at_exactly_maxits():
    rule = StoppingRule(maxits=10)
    assert rule(make_state(k=9)) is None
    assert rule(make_state(k=10)) == "maxits"


def test_gtol_takes_priority_over_maxits():
    state = make_state(k=10, g=(0.0, 0.0))
    assert StoppingRule(maxits=10)(state) == "gtol"
