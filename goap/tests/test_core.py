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
    # 说明：原写法在同一个 lambda 内多次调用 _g()，每次都新建规划器，
    # 注册动作的实例与 size()/plan()/cost_of() 的实例不是同一个；cost
    # 用例还对二元组取 [2]（必然 IndexError）。此处改为在同一规划器实例
    # 上“先注册再查询”，保留各用例的原始断言意图。
    ("action", lambda: (lambda g: (g.action('a', {}, {'x': 1}, 1.0), g.size())[1] == 1)(_g())),
    ("plan", lambda: (lambda g: (g.action('a', {}, {'x': 1}, 1.0), isinstance(g.plan({}, {'x': 1}), list))[1])(_g())),
    ("cost", lambda: (lambda g: (g.action('a', {}, {'x': 1}, 2.0), abs(g.cost_of({}, {'x': 1}) - 2.0))[1] < 1e-9)(_g())),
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
