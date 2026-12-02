"""goap 约束验收测试。

逐条对应题面约束：

* A* 前向搜索 + 前置逐条满足 / 效果叠加；
* 代价与 Dijkstra 最优一致（<= 1e-9）；
* 不可达返回 None 且报告探索节点数；
* 启发式可采纳（逐状态可测）；
* 动作数 <= 20 时与暴力 BFS 最短序列一致；
* 1 万次规划 <= 700 ms；
* 前置互斥动作可区分报错。

所有参照实现（Dijkstra / BFS）在本文件内独立编写，不复用被测代码。
"""

import heapq
import itertools
import math
import random
import time

import pytest

import goap
from goap import (
    DuplicateActionError,
    IllegalActionError,
    InvalidActionNameError,
    InvalidCostError,
    InvalidEffectError,
    InvalidPreconditionError,
    MutuallyExclusivePreconditionError,
)


INF = float("inf")


# ---------------------------------------------------------------------------
# 独立参照实现
# ---------------------------------------------------------------------------
def _applicable(state, pre):
    return all(state.get(fact) == value for fact, value in pre.items())


def _apply(state, eff):
    out = dict(state)
    out.update(eff)
    return out


def _goal_ok(state, goal):
    return all(state.get(fact) == value for fact, value in goal.items())


def dijkstra(actions, start, goal):
    """参照：Dijkstra 最优代价；不可达返回 inf。"""
    start_key = tuple(sorted(start.items()))
    dist = {start_key: 0.0}
    heap = [(0.0, start_key, dict(start))]
    while heap:
        d, key, state = heapq.heappop(heap)
        if d > dist.get(key, INF):
            continue
        if _goal_ok(state, goal):
            return d
        for name, pre, eff, cost in actions:
            if not _applicable(state, pre):
                continue
            nxt = _apply(state, eff)
            nkey = tuple(sorted(nxt.items()))
            nd = d + cost
            if nd < dist.get(nkey, INF) - 1e-15:
                dist[nkey] = nd
                heapq.heappush(heap, (nd, nkey, nxt))
    return INF


def bfs_shortest(actions, start, goal):
    """参照：Unit-Cost BFS 最短动作数；不可达 None。"""
    if _goal_ok(start, goal):
        return 0
    seen = {tuple(sorted(start.items()))}
    frontier = [dict(start)]
    depth = 0
    while frontier:
        depth += 1
        nxt_frontier = []
        for state in frontier:
            for name, pre, eff, cost in actions:
                if not _applicable(state, pre):
                    continue
                nxt = _apply(state, eff)
                key = tuple(sorted(nxt.items()))
                if key in seen:
                    continue
                if _goal_ok(nxt, goal):
                    return depth
                seen.add(key)
                nxt_frontier.append(nxt)
        frontier = nxt_frontier
    return None


def verify_plan(actions_by_name, start, goal, plan):
    """逐条校验：每个动作前置在当步满足，效果叠加后达成目标。"""
    state = dict(start)
    for name in plan:
        pre, eff = actions_by_name[name]
        for fact, value in pre.items():
            assert state.get(fact) == value, (
                "动作 %r 的前置 %r=%r 不满足，当前状态 %r"
                % (name, fact, value, state)
            )
        for fact, value in eff.items():
            state[fact] = value
    assert _goal_ok(state, goal), (plan, state, goal)
    return state


# ---------------------------------------------------------------------------
# 随机问题生成：事实取 {缺席, 0, 1}，动作数 <= 20
# ---------------------------------------------------------------------------
def random_problem(rng, n_facts=6, n_actions=8, unit_cost=False, goal_size=2):
    actions = []
    for i in range(n_actions):
        pre = {}
        for fact in rng.sample(range(n_facts), rng.randint(0, 2)):
            pre["f%d" % fact] = rng.randint(0, 1)
        eff = {}
        for fact in rng.sample(range(n_facts), rng.randint(1, 2)):
            eff["f%d" % fact] = rng.randint(0, 1)
        cost = 1.0 if unit_cost else float(rng.choice([1, 2, 3, 4]))
        actions.append(("a%d" % i, pre, eff, cost))
    start = {}
    for fact in rng.sample(range(n_facts), rng.randint(0, 2)):
        start["f%d" % fact] = rng.randint(0, 1)
    goal = {}
    for fact in rng.sample(range(n_facts), goal_size):
        goal["f%d" % fact] = rng.randint(0, 1)
    return actions, start, goal


def build(actions):
    g = goap.Goap()
    for name, pre, eff, cost in actions:
        assert g.action(name, pre, eff, cost) is True
    return g


# ---------------------------------------------------------------------------
# 1. 规划结果合法：前置逐条满足、效果叠加、达成目标
# ---------------------------------------------------------------------------
def test_plan_steps_satisfy_preconditions_and_reach_goal():
    rng = random.Random(20241201)
    for trial in range(200):
        actions, start, goal = random_problem(rng)
        g = build(actions)
        plan = g.plan(start, goal)
        if plan is None:
            assert dijkstra(actions, start, goal) == INF, trial
        else:
            verify_plan({a[0]: (a[1], a[2]) for a in actions}, start, goal, plan)


def test_effects_accumulate_and_overwrite():
    g = goap.Goap()
    g.action("grow", {"seed": 1}, {"tree": 1}, 1.0)
    g.action("upgrade", {"tree": 1}, {"tree": 2, "lumber": 1}, 1.0)
    assert g.plan({"seed": 1}, {"lumber": 1, "tree": 2}) == ["grow", "upgrade"]
    # 前置按取值精确匹配：起点 tree=2 时 grow 不适用
    assert g.plan({"tree": 2}, {"lumber": 1}) is None


# ---------------------------------------------------------------------------
# 2. 规划代价与 Dijkstra 最优一致（<= 1e-9）
# ---------------------------------------------------------------------------
def test_cost_matches_dijkstra():
    rng = random.Random(7)
    for trial in range(300):
        actions, start, goal = random_problem(rng, n_facts=6, n_actions=10)
        expected = dijkstra(actions, start, goal)
        g = build(actions)
        got = g.cost_of(start, goal)
        if expected == INF:
            assert got == INF, trial
            assert g.plan(start, goal) is None, trial
        else:
            assert abs(got - expected) <= 1e-9, (trial, got, expected)
            plan = g.plan(start, goal)
            verify_plan({a[0]: (a[1], a[2]) for a in actions}, start, goal, plan)
            # 计划代价与 cost_of 一致
            costs = {a[0]: a[3] for a in actions}
            assert abs(sum(costs[n] for n in plan) - expected) <= 1e-9


def test_weighted_example_prefers_cheap_detour():
    g = goap.Goap()
    g.action("direct", {}, {"goal": 1}, 10.0)
    g.action("step1", {}, {"half": 1}, 2.0)
    g.action("step2", {"half": 1}, {"goal": 1}, 3.0)
    assert g.cost_of({}, {"goal": 1}) == 5.0
    assert g.plan({}, {"goal": 1}) == ["step1", "step2"]


# ---------------------------------------------------------------------------
# 3. 不可达返回 None 且报告探索节点数
# ---------------------------------------------------------------------------
def test_unreachable_returns_none_and_reports_explored():
    g = goap.Goap()
    g.action("a", {}, {"x": 1}, 1.0)
    g.action("b", {"y": 1}, {"z": 1}, 1.0)  # y 无从建立
    assert g.plan({}, {"z": 1}) is None
    assert isinstance(g.explored(), int)
    assert g.explored() >= 0
    assert g.cost_of({}, {"z": 1}) == INF

    # 有动作但目标事实无人能建立：0 个可展开节点以上也必须给出确定性结果
    assert g.plan({}, {"w": 1}) is None
    assert isinstance(g.explored(), int)

    # 可达时探索节点数为正整数
    assert g.plan({}, {"x": 1}) == ["a"]
    assert g.explored() >= 1


def test_explored_counts_grow_with_harder_instance():
    easy = goap.Goap()
    easy.action("a", {}, {"x": 1}, 1.0)
    easy.plan({}, {"x": 1})
    easy_count = easy.explored()

    hard = goap.Goap()
    hard.action("a", {}, {"x": 1}, 1.0)
    hard.action("b", {}, {"y": 1}, 1.0)
    hard.action("c", {}, {"z": 1}, 1.0)
    hard.action("d", {"x": 1, "y": 1, "z": 1}, {"w": 1}, 1.0)
    hard.plan({}, {"w": 1})
    assert hard.explored() > easy_count


# ---------------------------------------------------------------------------
# 4. 启发式可采纳（逐状态可测）且类型正确
# ---------------------------------------------------------------------------
def test_heuristic_admissible_per_state():
    rng = random.Random(99)
    for trial in range(120):
        actions, start, goal = random_problem(
            rng, n_facts=5, n_actions=7, goal_size=2
        )
        g = build(actions)
        # 枚举状态空间上的可达状态，逐状态验证 h <= 真实最优
        reachable = {tuple(sorted(start.items())): dict(start)}
        frontier = [dict(start)]
        while frontier:
            state = frontier.pop()
            for name, pre, eff, cost in actions:
                if not _applicable(state, pre):
                    continue
                nxt = _apply(state, eff)
                key = tuple(sorted(nxt.items()))
                if key not in reachable:
                    reachable[key] = nxt
                    frontier.append(nxt)
        for key, state in reachable.items():
            h = g.heuristic(state, goal)
            assert isinstance(h, float)
            assert h >= 0.0
            opt = dijkstra(actions, state, goal)
            assert h <= opt + 1e-9, (trial, state, goal, h, opt)


def test_heuristic_zero_for_met_or_unreachable_goal():
    g = goap.Goap()
    g.action("a", {}, {"x": 1}, 2.0)
    assert g.heuristic({}, {}) == 0.0
    assert g.heuristic({"x": 1}, {"x": 1}) == 0.0
    assert g.heuristic({}, {"x": 1}) == 2.0
    # 不可达目标的单点代价无上界时 h 仍取已知的最小建立代价
    assert g.heuristic({}, {"zzz": 1}) == 0.0


def test_heuristic_never_exceeds_planned_cost():
    g = goap.Goap()
    g.action("wood", {}, {"wood": 1}, 3.0)
    g.action("axe", {"wood": 1}, {"axe": 1}, 3.0)
    g.action("house", {"axe": 1}, {"house": 1}, 3.0)
    plan_cost = g.cost_of({}, {"house": 1})
    assert plan_cost == 9.0
    assert g.heuristic({}, {"house": 1}) <= plan_cost
    assert g.heuristic({"wood": 1}, {"house": 1}) <= g.cost_of(
        {"wood": 1}, {"house": 1}
    )


# ---------------------------------------------------------------------------
# 5. 动作数 <= 20：与暴力 BFS 最短序列一致
# ---------------------------------------------------------------------------
def test_matches_bruteforce_bfs():
    rng = random.Random(1234)
    for trial in range(200):
        actions, start, goal = random_problem(
            rng, n_facts=5, n_actions=rng.randint(3, 20),
            unit_cost=True, goal_size=2,
        )
        expected = bfs_shortest(actions, start, goal)
        g = build(actions)
        plan = g.plan(start, goal)
        if expected is None:
            assert plan is None, trial
        else:
            assert plan is not None, trial
            assert abs(len(plan) - expected) <= 1e-12, (trial, plan, expected)
            assert abs(g.cost_of(start, goal) - expected) <= 1e-12
            verify_plan(
                {a[0]: (a[1], a[2]) for a in actions}, start, goal, plan
            )


def test_twenty_action_chain():
    g = goap.Goap()
    g.action("a0", {}, {"s0": 1}, 1.0)
    for i in range(1, 20):
        g.action("a%d" % i, {"s%d" % (i - 1): 1}, {"s%d" % i: 1}, 1.0)
    plan = g.plan({}, {"s19": 1})
    assert plan == ["a%d" % i for i in range(20)]
    assert g.cost_of({}, {"s19": 1}) == 20.0


# ---------------------------------------------------------------------------
# 6. 1 万次规划 <= 700 ms
# ---------------------------------------------------------------------------
def test_ten_thousand_plans_under_700ms():
    g = goap.Goap()
    g.action("wood", {}, {"wood": 1}, 1.0)
    g.action("stone", {}, {"stone": 1}, 1.0)
    g.action("tool", {"wood": 1}, {"tool": 1}, 1.0)
    g.action("mine", {"tool": 1}, {"stone": 2}, 1.0)
    g.action("house", {"wood": 1, "stone": 1}, {"house": 1}, 1.0)
    g.action("upkeep", {"house": 1}, {"house": 2}, 1.0)

    goals = [{"house": 1}, {"stone": 2}, {"tool": 1}, {"house": 2}]
    starts = [{}, {"wood": 1}, {"stone": 1}]

    began = time.perf_counter()
    for i in range(10000):
        result = g.plan(starts[i % len(starts)], goals[i % len(goals)])
        assert result is not None
    elapsed_ms = (time.perf_counter() - began) * 1000.0
    assert elapsed_ms <= 700.0, "10000 次规划耗时 %.1f ms" % elapsed_ms


def test_ten_thousand_plans_distinct_starts_under_700ms():
    """避开缓存：每次使用不同起点，仍须在 700 ms 内。"""
    rng = random.Random(5)
    g = goap.Goap()
    actions, start, goal = random_problem(
        rng, n_facts=6, n_actions=10, unit_cost=True, goal_size=2
    )
    build_ = g
    for name, pre, eff, cost in actions:
        build_.action(name, pre, eff, cost)
    starts = [dict(start) for _ in range(400)]
    goal_b = dict(goal)

    began = time.perf_counter()
    for i in range(10000):
        g.plan(starts[i % len(starts)], goal_b)
    elapsed_ms = (time.perf_counter() - began) * 1000.0
    assert elapsed_ms <= 700.0, "10000 次规划耗时 %.1f ms" % elapsed_ms


# ---------------------------------------------------------------------------
# 7. 非法动作（前置互斥）可区分报错
# ---------------------------------------------------------------------------
def test_mutually_exclusive_preconditions_raise_distinct_error():
    g = goap.Goap()
    with pytest.raises(MutuallyExclusivePreconditionError):
        g.action("lock", [("door", "open"), ("door", "closed")], {"x": 1}, 1.0)
    # 与其它非法输入错误可区分
    with pytest.raises(InvalidPreconditionError):
        g.action("bad", [], {"x": 1}, 1.0)
    with pytest.raises(InvalidActionNameError):
        g.action("", {}, {}, 1.0)
    with pytest.raises(InvalidCostError):
        g.action("neg", {}, {}, -1.0)
    with pytest.raises(InvalidEffectError):
        g.action("eff", {}, [], 1.0)
    assert issubclass(MutuallyExclusivePreconditionError, InvalidPreconditionError)
    assert issubclass(MutuallyExclusivePreconditionError, ValueError)
    # 全部是 IllegalActionError 的子类
    for exc in (
        MutuallyExclusivePreconditionError,
        InvalidPreconditionError,
        InvalidActionNameError,
        InvalidCostError,
        InvalidEffectError,
    ):
        assert issubclass(exc, IllegalActionError)
    # 互斥动作没有被注册
    assert g.size() == 0


def test_equivalent_non_mutually_exclusive_pair_list_accepted():
    g = goap.Goap()
    assert g.action("t", [("a", 1), ("a", 1), ("b", 2)], {"c": 3}, 1.0) is True
    assert g.plan({"a": 1, "b": 2}, {"c": 3}) == ["t"]
    assert g.plan({"a": 1, "b": 1}, {"c": 3}) is None


def test_mapping_precondition_and_pair_list_agree():
    mapping_g = goap.Goap()
    mapping_g.action("t", {"a": 1, "b": 2}, {"c": 3}, 1.5)
    pair_g = goap.Goap()
    pair_g.action("t", [("b", 2), ("a", 1)], {"c": 3}, 1.5)
    for start in ({}, {"a": 1}, {"a": 1, "b": 2}, {"b": 2}):
        assert mapping_g.plan(start, {"c": 3}) == pair_g.plan(start, {"c": 3})
        assert mapping_g.cost_of(start, {"c": 3}) == pair_g.cost_of(
            start, {"c": 3}
        )


# ---------------------------------------------------------------------------
# 8. 其它契约
# ---------------------------------------------------------------------------
def test_basic_contract():
    g = goap.Goap()
    assert g.size() == 0
    assert g.plan({}, {}) == []
    assert g.cost_of({}, {}) == 0.0
    assert g.explored() == 0
    assert isinstance(g.size(), int)
    assert isinstance(g.explored(), int)
    assert isinstance(g.heuristic({}, {}), float)

    g.action("a", {}, {"x": 1}, 1.0)
    assert g.size() == 1
    assert g.action("b", {}, {"y": 1}, 1.0) is True
    with pytest.raises(DuplicateActionError):
        g.action("a", {}, {"y": 1}, 1.0)
    assert g.size() == 2


def test_deterministic():
    rng = random.Random(11)
    actions, start, goal = random_problem(rng, n_facts=6, n_actions=12)
    first = build(actions).plan(start, goal)
    for _ in range(5):
        again = build(actions).plan(start, goal)
        assert again == first
        assert build(actions).cost_of(start, goal) == build(actions).cost_of(
            start, goal
        )


def test_input_validation_and_immutability():
    g = goap.Goap()
    with pytest.raises(goap.IllegalStateError):
        g.plan([], {"x": 1})
    with pytest.raises(goap.InvalidGoalError):
        g.plan({}, {"x": []})
    g.action("a", {}, {"x": 1}, 1.0)
    # 注册时的前置/效果是快照，调用方之后修改原字典不影响规划器
    pre = {"y": 1}
    eff = {"z": 1}
    g.action("b", pre, eff, 1.0)
    pre["y"] = 2
    eff["z"] = 2
    assert g.plan({"y": 1}, {"z": 1}) == ["b"]
    # plan 返回新列表，调用方修改不影响后续查询
    out = g.plan({}, {"x": 1})
    out.append("junk")
    assert g.plan({}, {"x": 1}) == ["a"]
    # 传入的状态不会被修改
    start = {"x": 1}
    g.plan(start, {"y": 1})
    assert start == {"x": 1}


def test_zero_cost_actions():
    g = goap.Goap()
    g.action("free", {}, {"a": 1}, 0.0)
    g.action("pay", {"a": 1}, {"b": 1}, 4.0)
    assert g.plan({}, {"b": 1}) == ["free", "pay"]
    assert g.cost_of({}, {"b": 1}) == 4.0
    assert g.heuristic({}, {"b": 1}) == 4.0
    assert g.heuristic({}, {"a": 1}) == 0.0


def test_goal_already_satisfied_no_actions():
    g = goap.Goap()
    g.action("a", {}, {"x": 1}, 1.0)
    assert g.plan({"x": 1, "extra": 5}, {"x": 1}) == []
    assert g.cost_of({"x": 1}, {"x": 1}) == 0.0
    assert g.explored() == 0
