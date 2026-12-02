"""goap 额外契约测试：异常命名兼容、API 快照、字符串事实、
跨实例确定性、启发式可采纳性与 1 万次规划性能余量。

与 test_core.py（题面随仓冒烟）和 test_spec.py（逐条约束）互补；
参照实现均在本文件内独立编写，只依赖标准库与被测 goap 包。
"""

import heapq
import itertools
import math
import random
import time

import pytest

import goap


# ---------------------------------------------------------------------------
# 异常体系：所有非法输入都是 ValueError，且不同类别可区分
# ---------------------------------------------------------------------------
def test_exception_hierarchy_and_aliases():
    for exc in (
        goap.GoapError,
        goap.IllegalActionError,
        goap.InvalidActionError,  # 注册类错误的兼容命名
        goap.InvalidActionNameError,
        goap.DuplicateActionError,
        goap.InvalidCostError,
        goap.InvalidPreconditionError,
        goap.MutuallyExclusivePreconditionError,
        goap.ConflictingPreconditionError,
        goap.InvalidEffectError,
        goap.ConflictingEffectError,
        goap.IllegalStateError,
        goap.InvalidStateError,
        goap.InvalidGoalError,
    ):
        assert issubclass(exc, ValueError)

    # 兼容别名指向同一具体类
    assert goap.InvalidActionError is goap.IllegalActionError
    assert (
        goap.ConflictingPreconditionError
        is goap.MutuallyExclusivePreconditionError
    )
    assert goap.ConflictingEffectError is goap.InvalidEffectError
    assert issubclass(
        goap.MutuallyExclusivePreconditionError, goap.InvalidPreconditionError
    )


def test_distinguishable_error_call_shapes():
    g = goap.Goap()

    def expect(exc, fn):
        with pytest.raises(exc):
            fn()

    expect(goap.InvalidActionNameError, lambda: g.action("", {}, {}, 1.0))
    expect(goap.InvalidActionNameError, lambda: g.action(123, {}, {}, 1.0))
    expect(goap.InvalidCostError, lambda: g.action("a", {}, {}, -0.1))
    expect(goap.InvalidCostError, lambda: g.action("a", {}, {}, float("nan")))
    expect(goap.InvalidCostError, lambda: g.action("a", {}, {}, float("inf")))
    expect(goap.InvalidPreconditionError, lambda: g.action("a", [], {}, 1.0))
    expect(goap.InvalidPreconditionError, lambda: g.action("a", "pre", {}, 1.0))
    expect(goap.InvalidEffectError, lambda: g.action("a", {}, [], 1.0))
    expect(goap.InvalidEffectError, lambda: g.action("a", {}, "eff", 1.0))

    # 前置互斥：列表形式同键冲突 -> 专用异常，且与普通前置非法可区分
    with pytest.raises(goap.ConflictingPreconditionError) as ei:
        g.action("lock", [("door", "open"), ("door", "closed")], {"x": 1}, 1.0)
    assert "互斥" in str(ei.value)
    assert g.size() == 0  # 失败的注册不污染规划器

    # 旧命名风格的效果冲突调用形状：eff 为冲突二元组序列时按效果非法处理
    with pytest.raises(goap.ConflictingEffectError):
        g.action("effbad", {}, [("x", 1), ("x", 2)], 1.0)
    assert g.size() == 0

    # 状态/目标类型错误
    g.action("a", {}, {"x": 1}, 1.0)
    with pytest.raises(goap.InvalidStateError):
        g.plan([], {"x": 1})
    with pytest.raises(goap.InvalidGoalError):
        g.plan({}, {"x": []})
    with pytest.raises(goap.InvalidStateError):
        g.heuristic([], {"x": 1})


def test_duplicate_action_rejected():
    g = goap.Goap()
    assert g.action("a", {}, {"x": 1}, 1.0) is True
    with pytest.raises(goap.DuplicateActionError):
        g.action("a", {}, {"y": 1}, 1.0)
    assert g.size() == 1


# ---------------------------------------------------------------------------
# API 快照与封装
# ---------------------------------------------------------------------------
def test_actions_and_get_action_snapshots():
    g = goap.Goap()
    pre = {"need": 1}
    eff = {"have": 2}
    g.action("build", pre, eff, 1.5)
    assert g.actions() == ["build"]
    name, pre_d, eff_d, cost = g.get_action("build")
    assert (name, pre_d, eff_d, cost) == ("build", {"need": 1}, {"have": 2}, 1.5)
    # 修改调用方字典 / 返回快照都不影响规划器
    pre["need"] = 9
    eff["have"] = 9
    pre_d["need"] = 99
    assert g.get_action("build")[1] == {"need": 1}
    assert g.plan({"need": 1}, {"have": 2}) == ["build"]
    with pytest.raises(KeyError):
        g.get_action("nope")


def test_plan_returns_independent_new_list():
    g = goap.Goap()
    g.action("a", {}, {"x": 1}, 1.0)
    p1 = g.plan({}, {"x": 1})
    p2 = g.plan({}, {"x": 1})
    assert p1 == ["a"] and p1 is not p2
    p1.append("tamper")
    assert g.plan({}, {"x": 1}) == ["a"]


def test_explored_lifecycle():
    g = goap.Goap()
    assert g.explored() == 0 and isinstance(g.explored(), int)
    g.action("a", {}, {"x": 1}, 1.0)
    assert g.plan({}, {"x": 1}) == ["a"]
    assert isinstance(g.explored(), int) and g.explored() >= 1
    # 目标起点已满足：0 展开
    assert g.plan({"x": 1}, {"x": 1}) == []
    assert g.explored() == 0
    # 不可达：返回 None 且 explored 仍是 int（松弛否定路径为 0）
    assert g.plan({}, {"ghost": 1}) is None
    assert isinstance(g.explored(), int) and g.explored() >= 0


def test_heuristic_is_pure_and_float():
    g = goap.Goap()
    g.action("a", {}, {"x": 1}, 2.0)
    before = g.explored()
    h1 = g.heuristic({}, {"x": 1})
    h2 = g.heuristic({}, {"x": 1})
    assert isinstance(h1, float) and h1 == 2.0 == h2
    assert g.explored() == before  # 启发式查询不触发搜索、不改计数
    assert g.heuristic({}, {}) == 0.0
    assert isinstance(g.heuristic({}, {}), float)


# ---------------------------------------------------------------------------
# 经典 GOAP 领域：逐条前置满足 + 效果叠加达成目标
# ---------------------------------------------------------------------------
def test_woodworking_domain_end_to_end():
    g = goap.Goap()
    g.action("chop_tree", {}, {"wood": 1}, 1.0)
    g.action("make_plank", {"wood": 1}, {"plank": 1}, 1.0)
    g.action("make_stick", {"wood": 1}, {"stick": 1}, 1.0)
    g.action("craft_axe", {"plank": 1, "stick": 1}, {"axe": 1}, 2.0)
    g.action("mine", {}, {"ore": 1}, 3.0)
    g.action("smelt", {"ore": 1}, {"ingot": 1}, 2.0)
    g.action("forge_blade", {"ingot": 1}, {"blade": 1}, 3.0)
    g.action("assemble", {"axe": 1, "blade": 1}, {"sword": 1}, 2.0)

    plan = g.plan({}, {"sword": 1})
    assert plan is not None
    state = {}
    by_name = {a[0]: a for a in [
        ("chop_tree", {}, {"wood": 1}, 1.0),
        ("make_plank", {"wood": 1}, {"plank": 1}, 1.0),
        ("make_stick", {"wood": 1}, {"stick": 1}, 1.0),
        ("craft_axe", {"plank": 1, "stick": 1}, {"axe": 1}, 2.0),
        ("mine", {}, {"ore": 1}, 3.0),
        ("smelt", {"ore": 1}, {"ingot": 1}, 2.0),
        ("forge_blade", {"ingot": 1}, {"blade": 1}, 3.0),
        ("assemble", {"axe": 1, "blade": 1}, {"sword": 1}, 2.0),
    ]}
    for name in plan:
        pre, eff = by_name[name][1], by_name[name][2]
        for k, v in pre.items():
            assert state.get(k) == v, (name, k, v, state)
        state.update(eff)
    assert state["sword"] == 1
    # 最优代价：斧支线 1+1+1+2=5；刃支线 3+2+3=8；组装 2 => 15
    assert abs(g.cost_of({}, {"sword": 1}) - 15.0) < 1e-9
    assert abs(sum(by_name[n][3] for n in plan) - 15.0) < 1e-9


def test_string_valued_facts_and_mutex_pairs():
    g = goap.Goap()
    g.action("open_door", [("door", "closed")], {"door": "open"}, 1.0)
    g.action("close_door", [("door", "open")], {"door": "closed"}, 1.0)
    g.action("enter", [("door", "open")], {"inside": True}, 1.0)
    assert g.plan({"door": "closed"}, {"inside": True}) == [
        "open_door",
        "enter",
    ]
    assert g.plan({"door": "open"}, {"inside": True}) == ["enter"]
    # 互斥前置无法注册
    with pytest.raises(goap.MutuallyExclusivePreconditionError):
        g.action("impossible", [("door", "open"), ("door", "closed")], {}, 1.0)


# ---------------------------------------------------------------------------
# 独立随机对拍：A* 代价 == 独立 Dijkstra；单位代价长度 == 独立 BFS
# ---------------------------------------------------------------------------
def _dijkstra(actions, start, goal):
    def sat(s):
        return all(s.get(k) == v for k, v in goal.items())

    sk = tuple(sorted(start.items()))
    dist = {sk: 0.0}
    tie = itertools.count()
    pq = [(0.0, next(tie), sk, dict(start))]
    while pq:
        d, _t, k, s = heapq.heappop(pq)
        if d > dist.get(k, math.inf):
            continue
        if sat(s):
            return d
        for name, pre, eff, c in actions:
            if not all(s.get(f) == v for f, v in pre.items()):
                continue
            nxt = dict(s)
            nxt.update(eff)
            nk = tuple(sorted(nxt.items()))
            nd = d + c
            if nd < dist.get(nk, math.inf) - 1e-15:
                dist[nk] = nd
                heapq.heappush(pq, (nd, next(tie), nk, nxt))
    return math.inf


def _bfs_len(actions, start, goal):
    from collections import deque

    def sat(s):
        return all(s.get(k) == v for k, v in goal.items())

    if sat(start):
        return 0
    sk = tuple(sorted(start.items()))
    seen = {sk}
    q = deque([(dict(start), 0)])
    while q:
        s, d = q.popleft()
        for name, pre, eff, c in actions:
            if not all(s.get(f) == v for f, v in pre.items()):
                continue
            nxt = dict(s)
            nxt.update(eff)
            nk = tuple(sorted(nxt.items()))
            if nk in seen:
                continue
            if sat(nxt):
                return d + 1
            seen.add(nk)
            q.append((nxt, d + 1))
    return None


def test_random_differential_against_independent_oracles():
    rng = random.Random(63992)
    for trial in range(120):
        nf = rng.randint(1, 5)
        facts = ["f%d" % i for i in range(nf)]
        vals = [0, 1, "a", "b"][: rng.randint(1, 4)]
        nact = rng.randint(1, 20)
        actions = []
        for j in range(nact):
            pre = {}
            eff = {}
            for f in facts:
                if rng.random() < 0.3:
                    pre[f] = rng.choice(vals)
                if rng.random() < 0.45:
                    eff[f] = rng.choice(vals)
            if not eff:
                eff[rng.choice(facts)] = rng.choice(vals)
            actions.append(
                ("a%d" % j, pre, eff, rng.choice([0.0, 0.5, 1.0, 2.0, 3.5]))
            )
        start = {f: rng.choice(vals) for f in facts if rng.random() < 0.5}
        goal = {f: rng.choice(vals) for f in facts if rng.random() < 0.45}
        g = goap.Goap()
        for a in actions:
            g.action(*a)

        want_cost = _dijkstra(actions, start, goal)
        got_cost = g.cost_of(start, goal)
        plan = g.plan(start, goal)
        if want_cost == math.inf:
            assert plan is None and got_cost == math.inf, trial
            continue
        assert abs(got_cost - want_cost) <= 1e-9, (trial, got_cost, want_cost)
        assert plan is not None
        # 逐条验证计划
        state = dict(start)
        by_name = {a[0]: a for a in actions}
        total = 0.0
        for name in plan:
            a = by_name[name]
            assert all(state.get(f) == v for f, v in a[1].items()), (trial, name)
            state.update(a[2])
            total += a[3]
        assert all(state.get(f) == v for f, v in goal.items()), trial
        assert abs(total - want_cost) <= 1e-9

        # 单位代价子集：长度必须等于独立 BFS 最短长度
        unit = [
            (n, p, e, 1.0)
            for (n, p, e, c) in actions
            if abs(c - 1.0) < 1e-12
        ]
        if len(unit) == len(actions):
            want_len = _bfs_len(actions, start, goal)
            assert want_len is not None
            assert abs(len(plan) - want_len) <= 1e-12, (trial, len(plan), want_len)


def test_heuristic_admissible_on_random_reachable_states():
    rng = random.Random(424242)
    for trial in range(60):
        facts = ["f%d" % i for i in range(4)]
        actions = []
        for j in range(rng.randint(1, 12)):
            pre = {
                f: rng.choice([0, 1])
                for f in facts
                if rng.random() < 0.3
            }
            eff = {rng.choice(facts): rng.choice([0, 1])}
            if rng.random() < 0.5:
                eff[rng.choice(facts)] = rng.choice([0, 1])
            actions.append(
                ("a%d" % j, pre, eff, rng.choice([0.25, 0.5, 1.0, 2.0]))
            )
        start = {f: rng.choice([0, 1]) for f in facts if rng.random() < 0.5}
        goal = {f: rng.choice([0, 1]) for f in facts if rng.random() < 0.5}
        g = goap.Goap()
        for a in actions:
            g.action(*a)

        # 枚举可达状态，逐状态验证 h <= 真实最优代价
        reachable = {tuple(sorted(start.items())): dict(start)}
        frontier = [dict(start)]
        while frontier:
            s = frontier.pop()
            for _n, pre, eff, _c in actions:
                if not all(s.get(f) == v for f, v in pre.items()):
                    continue
                nxt = dict(s)
                nxt.update(eff)
                k = tuple(sorted(nxt.items()))
                if k not in reachable:
                    reachable[k] = nxt
                    frontier.append(nxt)
        for s in reachable.values():
            h = g.heuristic(s, goal)
            assert isinstance(h, float) and h >= 0.0
            opt = _dijkstra(actions, s, goal)
            assert h <= opt + 1e-9, (trial, s, goal, h, opt)


# ---------------------------------------------------------------------------
# 性能：1 万次规划显著低于 700 ms（机器繁忙时也留有余量）
# ---------------------------------------------------------------------------
def test_ten_thousand_chain_plans_well_under_budget():
    g = goap.Goap()
    for i in range(20):
        pre = {"s%d" % i: 1} if i else {}
        g.action("step%d" % i, pre, {"s%d" % (i + 1): 1}, 1.0)
    began = time.perf_counter()
    for _ in range(10000):
        assert g.plan({}, {"s20": 1}) == [
            "step%d" % i for i in range(20)
        ]
    elapsed_ms = (time.perf_counter() - began) * 1000.0
    assert elapsed_ms <= 700.0, "10000 次链规划耗时 %.1f ms" % elapsed_ms


def test_ten_thousand_mixed_cached_queries_under_budget():
    g = goap.Goap()
    g.action("wood", {}, {"wood": 1}, 1.0)
    g.action("stone", {}, {"stone": 1}, 1.0)
    g.action("tool", {"wood": 1}, {"tool": 1}, 1.0)
    g.action("mine", {"tool": 1}, {"ore": 1}, 1.0)
    g.action("house", {"wood": 1, "stone": 1}, {"house": 1}, 1.0)
    starts = [{}, {"wood": 1}, {"stone": 1}, {"tool": 1}]
    goals = [{"house": 1}, {"ore": 1}, {"tool": 1}, {"wood": 1}]
    began = time.perf_counter()
    for i in range(10000):
        assert g.plan(starts[i % 4], goals[i % 4]) is not None
    elapsed_ms = (time.perf_counter() - began) * 1000.0
    assert elapsed_ms <= 700.0, "10000 次混合规划耗时 %.1f ms" % elapsed_ms
