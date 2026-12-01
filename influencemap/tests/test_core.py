import math

import pytest

import influencemap

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _i():
    return influencemap.InfluenceMap(8, 8, 2, 0.9)

CASES = [
    ("add", lambda: isinstance(_i().add(0, 0, 1, 1.0), bool)),
    ("step", lambda: (_i().add(0, 0, 1, 1.0), isinstance(_i().step(), float))[1]),
    ("value", lambda: (_i().add(0, 0, 1, 1.0), _i().step(), isinstance(_i().value(0, 0), float))[2]),
    ("smooth", lambda: isinstance(_i().smoothness(), float)),
    ("decay", lambda: isinstance(_i().decay_of(2.0), float)),
    ("bad_radius", lambda: _raises(lambda: influencemap.InfluenceMap(8, 8, 0, 0.9))),
    ("bad_decay", lambda: _raises(lambda: influencemap.InfluenceMap(8, 8, 2, 1.5))),
    ("bad_coord", lambda: _raises(lambda: _i().add(9, 9, 1, 1.0))),
    ("type", lambda: isinstance(_i().add(0, 0, 1, 1.0), bool)),
    ("det", lambda: (_i().add(0, 0, 1, 1.0), _i().step(), _i().value(0, 0)) == (_i().add(0, 0, 1, 1.0), _i().step(), _i().value(0, 0))),
    ("nan", lambda: _raises(lambda: _i().add(float('nan'), 0, 1, 1.0))),
    ("no_mut", lambda: _i().add(0, 0, 1, 1.0) is not None),
    ("val_type", lambda: (_i().add(0, 0, 1, 1.0), _i().step(), isinstance(_i().value(1, 1), float))[2]),
    ("smooth_type", lambda: isinstance(_i().smoothness(), float)),
    ("decay_type", lambda: isinstance(_i().decay_of(1.0), float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
