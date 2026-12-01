import math

import pytest

import questgraph

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _q():
    return questgraph.QuestGraph()

CASES = [
    ("require", lambda: (_q().require('a', 'b'), _q().size())[1] == 2),
    ("layers", lambda: (_q().require('a', 'b'), isinstance(_q().layers(), dict))[1]),
    ("component", lambda: (_q().require('a', 'b'), _q().component('a') == _q().component('b'))[1]),
    ("cycle", lambda: (_q().require('a', 'b'), _q().require('b', 'a'))[1] is False),
    ("exclude", lambda: (_q().require('a', 'b'), _q().exclude('a', 'b'), isinstance(_q().conflicts(), list))[2]),
    ("bad_self", lambda: _raises(lambda: _q().require('a', 'a'))),
    ("bad_name", lambda: _raises(lambda: _q().require('', 'b'))),
    ("bad_pair", lambda: _raises(lambda: _q().require('a'))),
    ("type", lambda: isinstance(_q().size(), int)),
    ("det", lambda: (_q().require('a', 'b'), _q().layers()) != None),
    ("no_mut", lambda: _q().require('a', 'b') is not None),
    ("size_type", lambda: isinstance(_q().size(), int)),
    ("conf_type", lambda: isinstance(_q().conflicts(), list)),
    ("comp_type", lambda: (_q().require('a', 'b'), isinstance(_q().component('a'), int))[1]),
    ("int_layers", lambda: (_q().require('a', 'b'), all(isinstance(v, int) for v in _q().layers().values()))[1]),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
