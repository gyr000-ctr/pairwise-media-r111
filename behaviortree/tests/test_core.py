import math

import pytest

import behaviortree

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _b():
    return behaviortree.BehaviorTree()

CASES = [
    ("add", lambda: (_b().add('root', 'sequence', [], 1), _b().size())[1] == 1),
    ("tick", lambda: (_b().add('leaf', 'leaf', [], 1), isinstance(_b().tick('leaf'), str))[1]),
    ("status", lambda: (_b().add('leaf', 'leaf', [], 1), _b().tick('leaf') in ('success', 'failure', 'running'))[1]),
    ("set", lambda: (_b().add('leaf', 'leaf', [], 1), isinstance(_b().set('k', 1), bool))[1]),
    ("version", lambda: (_b().add('leaf', 'leaf', [], 1), _b().set('k', 1), _b().version() >= 1)[2]),
    ("bad_kind", lambda: _raises(lambda: _b().add('x', 'bogus', [], 1))),
    ("bad_name", lambda: _raises(lambda: _b().add('', 'leaf', [], 1))),
    ("bad_fails", lambda: _raises(lambda: _b().add('p', 'parallel', [], 0))),
    ("missing", lambda: _raises(lambda: _b().tick('zz'))),
    ("type", lambda: isinstance(_b().size(), int)),
    ("det", lambda: (_b().add('leaf', 'leaf', [], 1), _b().version())[1] == (_b().add('leaf', 'leaf', [], 1), _b().version())[1]),
    ("no_mut", lambda: _b().add('leaf', 'leaf', [], 1) is not None),
    ("ver_type", lambda: isinstance(_b().version(), int)),
    ("get", lambda: (_b().add('leaf', 'leaf', [], 1), isinstance(_b().get('k'), type(None)))[1]),
    ("status_type", lambda: (_b().add('leaf', 'leaf', [], 1), isinstance(_b().tick('leaf'), str))[1]),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
