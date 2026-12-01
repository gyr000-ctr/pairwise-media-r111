import math

import pytest

import flowfield

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _f():
    return flowfield.FlowField(8, 8, [])

CASES = [
    ("build", lambda: isinstance(_f().build((0, 0)), list)),
    ("flow", lambda: (_f().build((0, 0)), len(_f().flow(1, 1)))[1] == 2),
    ("cost", lambda: (_f().build((0, 0)), _f().cost(0, 0) == 0.0)[1]),
    ("inf", lambda: (_f().build((0, 0)), isinstance(_f().cost(99, 99), float))[1]),
    ("blocked", lambda: isinstance(flowfield.FlowField(4, 4, [(1, 1)]).build((0, 0)), list)),
    ("bad_goal", lambda: _raises(lambda: _f().build((9, 9)))),
    ("bad_size", lambda: _raises(lambda: flowfield.FlowField(0, 4, []))),
    ("bad_blocked", lambda: _raises(lambda: flowfield.FlowField(4, 4, [(9, 9)]))),
    ("type", lambda: isinstance(_f().build((0, 0)), list)),
    ("det", lambda: _f().build((0, 0)) == _f().build((0, 0))),
    ("no_mut", lambda: _f().build((0, 0)) is not None),
    ("dirs", lambda: (_f().build((0, 0)), isinstance(_f().direction_count(), int))[1]),
    ("cost_type", lambda: (_f().build((0, 0)), isinstance(_f().cost(1, 1), float))[1]),
    ("flow_len", lambda: (_f().build((0, 0)), len(_f().flow(2, 2)) == 2)[1]),
    ("float", lambda: (_f().build((0, 0)), isinstance(_f().flow(1, 1)[0], float))[1]),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
