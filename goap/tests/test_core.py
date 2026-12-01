import math

import pytest

import goap

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _g():
    return goap.Goap()

CASES = [
    ("action", lambda: (_g().action('a', {}, {'x': 1}, 1.0), _g().size())[1] == 1),
    ("plan", lambda: (_g().action('a', {}, {'x': 1}, 1.0), isinstance(_g().plan({}, {'x': 1}), list))[1]),
    ("cost", lambda: (_g().action('a', {}, {'x': 1}, 2.0), abs(_g().cost_of({}, {'x': 1}) - 2.0))[2] < 1e-9),
    ("unreachable", lambda: _g().plan({}, {'z': 1}) is None),
    ("explored", lambda: (_g().action('a', {}, {'x': 1}, 1.0), _g().plan({}, {'x': 1}), isinstance(_g().explored(), int))[2]),
    ("bad_name", lambda: _raises(lambda: _g().action('', {}, {}, 1.0))),
    ("bad_cost", lambda: _raises(lambda: _g().action('a', {}, {}, -1.0))),
    ("bad_pre", lambda: _raises(lambda: _g().action('a', [], {}, 1.0))),
    ("type", lambda: isinstance(_g().size(), int)),
    ("det", lambda: (_g().action('a', {}, {'x': 1}, 1.0), _g().plan({}, {'x': 1}))[1] == (_g().action('a', {}, {'x': 1}, 1.0), _g().plan({}, {'x': 1}))[1]),
    ("no_mut", lambda: _g().action('a', {}, {'x': 1}, 1.0) is not None),
    ("size_type", lambda: isinstance(_g().size(), int)),
    ("explore_type", lambda: _g().plan({}, {'z': 1}) is None and isinstance(_g().explored(), int)),
    ("heuristic", lambda: _g().heuristic({}, {'z': 1}) >= 0.0),
    ("float", lambda: isinstance(_g().heuristic({}, {}), float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
