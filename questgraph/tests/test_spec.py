"""questgraph 约束验收测试（对应题面逐条约束）。

所有参照实现（暴力 BFS 连通分量、DFS 最长依赖链分层、独立 BFS 二染色）
都在本文件内独立编写，只通过公开 API 驱动被测代码，不复用
``questgraph.core`` 的任何算法实现。

运行：``cd questgraph && python -m pytest tests -q``
"""

import random
import sys
import time
from collections import deque

import pytest

import questgraph
from questgraph import (
    InvalidEdgeError,
    QuestGraph,
    QuestGraphError,
    SelfLoopError,
)

sys.setrecursionlimit(100000)


# ---------------------------------------------------------------------------
# 独立参照实现
# ---------------------------------------------------------------------------


def brute_components(nodes, req_pairs):
    """参照：把 require(a, b) 声明的依赖边无向化后做暴力 BFS 连通分量。

    返回 (分量数, 按最小名排序的分组列表)。
    """
    adj = {n: set() for n in nodes}
    for a, b in req_pairs:  # require(a,b)：a 依赖 b；连通性与方向无关
        adj.setdefault(a, set()).add(b)
        adj.setdefault(b, set()).add(a)
    seen = set()
    groups = []
    for start in sorted(nodes):
        if start in seen:
            continue
        seen.add(start)
        queue = deque([start])
        members = []
        while queue:
            u = queue.popleft()
            members.append(u)
            for v in adj[u]:
                if v not in seen:
                    seen.add(v)
                    queue.append(v)
        groups.append(sorted(members))
    groups.sort(key=lambda g: g[0])
    return len(groups), groups


def oracle_layers(nodes, req_pairs):
    """参照：0 起算的最小层号 = 到该任务的最长依赖链边数（DFS 记忆化）。

    require(a, b) 表示 a 依赖 b，拓扑边为 b -> a。
    """
    pred = {n: set() for n in nodes}
    for a, b in req_pairs:
        pred[a].add(b)

    memo = {}

    def depth(n):
        if n in memo:
            return memo[n]
        if not pred[n]:
            memo[n] = 0
            return 0
        memo[n] = 1 + max(depth(p) for p in pred[n])
        return memo[n]

    return {n: depth(n) for n in nodes}


def oracle_color_conflicts(excl_pairs, nodes):
    """参照：独立 BFS 二染色，返回 (冲突对集合(规范化), 染色 dict)。"""
    adj = {n: set() for n in nodes}
    for a, b in excl_pairs:
        adj.setdefault(a, set()).add(b)
        adj.setdefault(b, set()).add(a)
    color = {}
    bad = set()
    for start in sorted(nodes):
        if start in color:
            continue
        color[start] = 0
        queue = deque([start])
        while queue:
            u = queue.popleft()
            for v in adj[u]:
                if v not in color:
                    color[v] = color[u] ^ 1
                    queue.append(v)
                elif color[v] == color[u]:
                    bad.add((u, v) if u <= v else (v, u))
    return bad, color


def random_dag(rng, n):
    """生成 n 个节点的随机 DAG：返回 (nodes, req_pairs)。

    用一条 t0->t1->... 的骨干链保证所有节点注册且连通，
    额外边一律从下标小的前置指向下标大的依赖，保证无环。
    """
    nodes = ["t%d" % i for i in range(n)]
    pairs = []
    for i in range(1, n):  # require(t_i, t_{i-1})：边 t_{i-1} -> t_i
        pairs.append((nodes[i], nodes[i - 1]))
    for _ in range(rng.randint(n, 3 * n)):
        i = rng.randrange(n)
        j = rng.randrange(n)
        if i == j:
            continue
        if i < j:  # 前置 t_i -> 依赖 t_j，声明 require(t_j, t_i)
            pairs.append((nodes[j], nodes[i]))
        else:
            pairs.append((nodes[i], nodes[j]))
    # 去重但保持顺序无关紧要
    return nodes, sorted(set(pairs))


# ---------------------------------------------------------------------------
# 隔离：本模块每个用例前后清空进程级共享图，避免污染 test_core 的用例
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _reset_shared_graph():
    QuestGraph.reset()
    yield
    QuestGraph.reset()


# ---------------------------------------------------------------------------
# 1. 并查集连通组 vs 暴力 BFS
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed,n", [(1, 2), (2, 2), (3, 10), (4, 50),
                                    (5, 120), (7, 300), (11, 60)])
def test_components_match_brute_bfs(seed, n):
    rng = random.Random(seed)
    nodes, pairs = random_dag(rng, n)
    g = QuestGraph()
    for a, b in pairs:
        assert g.require(a, b) is True

    expected_count, expected_groups = brute_components(nodes, pairs)

    # 题面容差口径：分量数一致（整数，精确相等且误差 <= 1e-12）
    assert abs(g.components() - expected_count) <= 1e-12
    assert g.components() == expected_count

    # 分组内容一致（按 component id 归并后与 BFS 分组相同）
    uf_groups = g.component_groups()
    assert sorted(map(sorted, uf_groups)) == sorted(map(sorted, expected_groups))

    # component() 返回 int，且同组同 id、异组不同 id
    ids = {name: g.component(name) for name in nodes}
    assert all(isinstance(v, int) for v in ids.values())
    for group in expected_groups:
        group_ids = {ids[name] for name in group}
        assert len(group_ids) == 1
    all_ids = [ids[group[0]] for group in expected_groups]
    assert len(set(all_ids)) == expected_count


def test_disconnected_components_and_exclude_only_nodes():
    g = QuestGraph()
    g.require("a", "b")   # 分量 {a,b}
    g.require("c", "d")   # 分量 {c,d}
    g.exclude("e", "f")  # 互斥边不合并依赖连通组；e、f 各为孤立任务
    g.exclude("g", "e")  # 注册 g

    nodes = ["a", "b", "c", "d", "e", "f", "g"]
    pairs = [("a", "b"), ("c", "d")]
    expected_count, expected_groups = brute_components(nodes, pairs)
    assert g.components() == expected_count == 5
    assert sorted(map(sorted, g.component_groups())) == sorted(
        map(sorted, expected_groups)
    )


# ---------------------------------------------------------------------------
# 2. 拓扑分层 == 最长依赖链
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed,n", [(101, 2), (102, 2), (103, 8), (104, 64),
                                     (105, 200), (106, 90)])
def test_layers_match_longest_chain(seed, n):
    rng = random.Random(seed)
    nodes, pairs = random_dag(rng, n)
    g = QuestGraph()
    for a, b in pairs:
        assert g.require(a, b) is True

    got = g.layers()
    expected = oracle_layers(nodes, pairs)

    assert set(got) == set(nodes)
    assert all(isinstance(v, int) for v in got.values())
    for name in nodes:
        assert abs(got[name] - expected[name]) <= 1e-12
        assert got[name] == expected[name]

    # 每条依赖边都满足层间约束；且每层都能回溯出等长的依赖链
    for a, b in pairs:  # a 依赖 b => layer[a] >= layer[b] + 1
        assert got[a] >= got[b] + 1
    for name, level in got.items():
        if level == 0:
            continue
        # 存在一个前置 p 使 layer[p] == level - 1（最长链的最后一步）
        assert any(got[p] == level - 1 for p in _pred_of(pairs, name))


def _pred_of(pairs, name):
    # require(a,b) 中 name==a 时，b 是其前置
    return [b for a, b in pairs if a == name]


def test_layers_direction_and_minimal_values():
    g = QuestGraph()
    g.require("a", "b")  # a 依赖 b：b 是第 0 层，a 是第 1 层
    assert g.layers() == {"a": 1, "b": 0}
    assert g.layer("a") == 1
    assert g.layer("b") == 0

    g.require("c", "a")  # c 依赖 a：链 b->a->c
    assert g.layers() == {"a": 1, "b": 0, "c": 2}


def test_layers_returns_independent_copy():
    g = QuestGraph()
    g.require("a", "b")
    first = g.layers()
    first["a"] = 999
    first["new"] = 123
    assert g.layers() == {"a": 1, "b": 0}


def test_duplicate_require_is_idempotent():
    g = QuestGraph()
    assert g.require("a", "b") is True
    assert g.require("a", "b") is True
    assert g.size() == 2
    assert g.requirements() == [("a", "b")]
    assert g.components() == 1
    assert g.layers() == {"a": 1, "b": 0}


# ---------------------------------------------------------------------------
# 3. 互斥约束：二分图染色 + 冲突对
# ---------------------------------------------------------------------------


def test_empty_graph_defaults():
    g = QuestGraph()
    assert g.size() == 0
    assert g.components() == 0
    assert g.nodes() == []
    assert g.layers() == {}
    assert g.conflicts() == []
    assert g.coloring() == {}
    assert g.cycles() == []
    assert g.cycle_nodes() == []
    assert g.requirements() == []
    assert g.mutex_pairs() == []
    assert g.report() == {
        "size": 0,
        "components": 0,
        "component_groups": [],
        "layers": {},
        "coloring": {},
        "conflicts": [],
        "cycles": [],
        "cycle_nodes": [],
    }


def test_mutex_bipartite_cases_have_no_conflicts():
    g = QuestGraph()
    assert g.conflicts() == []
    assert g.coloring() == {}
    assert g.is_bipartite() is True

    g.exclude("a", "b")
    assert g.conflicts() == []
    assert g.coloring()["a"] != g.coloring()["b"]

    for x, y in [("b", "c"), ("c", "d"), ("d", "a")]:  # 4 环
        g.exclude(x, y)
    assert g.conflicts() == []
    assert g.is_bipartite() is True
    coloring = g.coloring()
    for a, b in g.mutex_pairs():
        assert coloring[a] != coloring[b]


def test_mutex_triangle_reports_conflict_pair():
    g = QuestGraph()
    g.exclude("x", "y")
    g.exclude("y", "z")
    g.exclude("z", "x")  # 奇环：不可二染色

    conflicts = g.conflicts()
    assert isinstance(conflicts, list)
    assert conflicts == [("y", "z")]  # 该加入顺序下确定性的闭合冲突边
    assert g.is_bipartite() is False

    edge_set = {("x", "y"), ("y", "z"), ("x", "z")}
    for pair in conflicts:
        assert pair in edge_set
        assert g.coloring()[pair[0]] == g.coloring()[pair[1]]


def test_mutex_odd_cycle_matches_independent_oracle():
    for seed in range(40):
        r = random.Random(1000 + seed)
        n = r.randint(3, 12)
        nodes = ["m%d" % i for i in range(n)]
        pairs = []
        # 随机无向边（可能含奇环）
        for _ in range(r.randint(n, 2 * n)):
            i, j = r.randrange(n), r.randrange(n)
            if i != j:
                pairs.append(tuple(sorted((nodes[i], nodes[j]))))
        pairs = sorted(set(pairs))

        QuestGraph.reset()  # 共享单例：每个种子使用独立图
        g = QuestGraph()
        for a, b in pairs:
            g.exclude(a, b)

        got = set(g.conflicts())
        expected_bad, expected_color = oracle_color_conflicts(pairs, nodes)

        # 可满足性判定与独立参照一致
        assert (g.conflicts() == []) == (not expected_bad)
        # 报出的每个冲突对都真实是互斥边且同色
        for u, v in got:
            assert (u, v) in set(pairs)
            assert g.coloring()[u] == g.coloring()[v]
        # 对本实现的确定性小图，冲突集合与独立 BFS 参照一致
        if n <= 6:
            assert got == expected_bad


def test_conflicts_dedup_and_sorted():
    g = QuestGraph()
    g.exclude("p", "q")
    g.exclude("q", "p")  # 重复无向边
    g.exclude("q", "r")
    g.exclude("r", "p")  # 三角形 p-q-r
    conflicts = g.conflicts()
    assert conflicts == sorted(conflicts)
    assert len(conflicts) == len(set(conflicts))
    assert all(isinstance(pair, tuple) and len(pair) == 2 for pair in conflicts)


# ---------------------------------------------------------------------------
# 4. 环检测必须报出参与节点；require 成环返回 False 且拒绝加边
# ---------------------------------------------------------------------------


def test_cycle_two_nodes_reports_participants():
    g = QuestGraph()
    assert g.require("a", "b") is True   # 边 b -> a
    assert g.require("b", "a") is False  # 试图加边 a -> b，成环

    assert set(g.cycle_nodes()) == {"a", "b"}
    assert set(g.last_cycle) == {"a", "b"}
    assert g.find_cycle() is not None
    assert any(set(cycle) == {"a", "b"} for cycle in g.cycles())
    assert g.detect_cycles() == g.cycles()

    # 环边被拒绝：声明边列表里没有 ("b","a")，图仍是 DAG，分层完好
    assert ("a", "b") in g.requirements()
    assert ("b", "a") not in g.requirements()
    assert g.layers() == {"a": 1, "b": 0}
    # 再次尝试仍然被拒并报告
    assert g.require("b", "a") is False
    assert set(g.cycle_nodes()) == {"a", "b"}


def test_cycle_three_nodes_reports_all_participants():
    g = QuestGraph()
    g.require("y", "x")  # 边 x -> y
    g.require("z", "y")  # 边 y -> z
    assert g.require("x", "z") is False  # 边 z -> x 闭合环 x->y->z->x

    assert set(g.cycle_nodes()) == {"x", "y", "z"}
    assert set(g.last_cycle) == {"x", "y", "z"}
    assert g.layers() == {"x": 0, "y": 1, "z": 2}  # 拒绝后分层不受影响


def test_dag_has_no_cycle_report():
    g = QuestGraph()
    g.require("a", "b")
    g.require("c", "b")
    g.require("b", "d")
    g.require("e", "d")  # 菱形 + 多前驱，仍是 DAG
    assert g.cycle_nodes() == []
    assert g.last_cycle is None
    assert g.cycles() == []
    assert g.find_cycle() is None
    assert g.components() == 1


def test_cycle_report_matches_independent_path_check():
    """随机 DAG 骨干上制造闭合边：独立 BFS 确认可达性，并核对报告节点。"""
    for seed in range(20):
        r = random.Random(seed)
        nodes, pairs = random_dag(r, r.randint(5, 40))
        QuestGraph.reset()  # 共享单例：每个种子使用独立图
        g = QuestGraph()
        for a, b in pairs:
            g.require(a, b)

        i = r.randrange(0, len(nodes) - 2)
        j = r.randrange(i + 2, len(nodes))
        low, high = nodes[i], nodes[j]
        # 骨干链保证有向路径 low=t_i -> ... -> high=t_j（所有边下标递增）。
        # 反向声明 require(low, high) 提议边 high -> low，必闭合环并被拒绝。
        before = g.size()
        result = g.require(low, high)
        assert result is False
        participants = set(g.cycle_nodes())
        assert {low, high} <= participants
        assert participants <= set(nodes)
        assert g.size() == before  # 拒绝的边不引入新任务（端点均已存在）

        # 独立有向可达性：pairs 中拓扑边为 b -> a（require(a,b)），
        # 故从 low 沿“作为第二参数出现的边”的正向邻接应能到达 high。
        succ = {n: set() for n in nodes}
        for a, b in pairs:
            succ[b].add(a)
        seen = {low}
        queue = deque([low])
        while queue:
            u = queue.popleft()
            for v in succ[u]:
                if v not in seen:
                    seen.add(v)
                    queue.append(v)
        assert high in seen  # 环确实成立，报告不是误报


# ---------------------------------------------------------------------------
# 5. 非法边（自环）可区分报错
# ---------------------------------------------------------------------------


def test_self_loop_is_distinguishable_error():
    g = QuestGraph()
    with pytest.raises(SelfLoopError):
        g.require("a", "a")
    # 同时仍是 ValueError，兼容 _raises(lambda: ...) 的默认捕获
    with pytest.raises(ValueError):
        g.require("a", "a")
    # 异常类型层级可区分
    assert issubclass(SelfLoopError, InvalidEdgeError)
    assert issubclass(InvalidEdgeError, QuestGraphError)
    assert issubclass(QuestGraphError, ValueError)

    with pytest.raises(SelfLoopError):
        g.exclude("m", "m")


def test_other_illegal_edges_raise_invalid_edge_error():
    g = QuestGraph()
    with pytest.raises(InvalidEdgeError) as excinfo:
        g.require("a")  # 参数个数不对（而非 TypeError）
    assert type(excinfo.value) is InvalidEdgeError
    assert not isinstance(excinfo.value, SelfLoopError)

    with pytest.raises(InvalidEdgeError):
        g.require()

    with pytest.raises(InvalidEdgeError):
        g.require("", "b")

    with pytest.raises(InvalidEdgeError):
        g.require("a", "")

    with pytest.raises(InvalidEdgeError):
        g.require(1, "b")

    with pytest.raises(InvalidEdgeError):
        g.exclude("", "b")

    # 所有非法校验都在注册节点之前抛出，图保持为空
    assert g.size() == 0
    assert g.conflicts() == []


# ---------------------------------------------------------------------------
# 6. 跨实例共享状态（test_core 的双 _q() 写法所依赖的语义）与 reset
# ---------------------------------------------------------------------------


def test_instances_share_state_and_reset_clears():
    g1 = QuestGraph()
    g1.require("a", "b")
    g2 = QuestGraph()
    assert g2.size() == 2
    assert g2.component("a") == g2.component("b")
    assert g2.layers() == {"a": 1, "b": 0}

    QuestGraph.reset()
    assert QuestGraph().size() == 0
    assert g1.size() == 0  # 同一进程级状态
    assert g1.components() == 0
    assert g1.conflicts() == []


def test_unknown_component_raises_keyerror():
    g = QuestGraph()
    with pytest.raises(KeyError):
        g.component("ghost")
    with pytest.raises(KeyError):
        g.layer("ghost")


# ---------------------------------------------------------------------------
# 7. 性能：1 万节点全流程 <= 600 ms
# ---------------------------------------------------------------------------


def test_ten_thousand_nodes_performance():
    n = 10000
    rng = random.Random(20261203)
    g = QuestGraph()

    t0 = time.perf_counter()
    for i in range(1, n):  # 骨干链：n-1 条边
        g.require("t%d" % i, "t%d" % (i - 1))
    extra = 0
    for _ in range(3 * n):  # 约 3n 条随机顺向边
        i = rng.randrange(n)
        j = rng.randrange(n)
        if i == j:
            continue
        if i < j:
            g.require("t%d" % j, "t%d" % i)
        else:
            g.require("t%d" % i, "t%d" % j)
        extra += 1
    t_build = time.perf_counter() - t0

    t1 = time.perf_counter()
    count = g.components()
    groups = g.component_groups()
    layers = g.layers()
    conflicts = g.conflicts()
    coloring = g.coloring()
    report = g.report()
    t_query = time.perf_counter() - t1
    total = t_build + t_query

    assert g.size() == n
    assert count == 1  # 骨干链连通全部节点
    assert len(groups) == 1 and len(groups[0]) == n
    assert len(layers) == n
    assert isinstance(conflicts, list) and isinstance(coloring, dict)
    assert report["size"] == n

    # 大规模下分层仍与独立最长链递推逐点一致。
    # 本 workload 的声明边全部是 require(t_j, t_i)（i<j），即前置下标更小，
    # 因此按下标递增顺序直接计算 recurrence 就是独立的最长链参照。
    all_nodes = ["t%d" % i for i in range(n)]
    pred_map = {name: set() for name in all_nodes}
    for a, b in g.requirements():
        pred_map[a].add(b)
    expected_layers = {}
    for name in all_nodes:
        preds = pred_map[name]
        expected_layers[name] = 0 if not preds else 1 + max(
            expected_layers[p] for p in preds
        )
    assert layers == expected_layers
    # 连通分量数与暴力 BFS 一致（容差口径）
    bc, _ = brute_components(["t%d" % i for i in range(n)], g.requirements())
    assert abs(count - bc) <= 1e-12 and count == bc == 1

    print(
        "\n[perf] N=%d declared_edges=%d extra_attempts=%d | "
        "build=%.1fms query=%.1fms total=%.1fms conflicts=%d"
        % (n, len(g.requirements()), extra,
           t_build * 1000, t_query * 1000, total * 1000, len(conflicts))
    )
    assert total < 0.600, "1 万节点全流程耗时 %.1fms 超过 600ms" % (total * 1000)


def test_ten_thousand_chain_cycle_guard_fast():
    n = 10000
    g = QuestGraph()
    t0 = time.perf_counter()
    for i in range(1, n):
        assert g.require("c%d" % i, "c%d" % (i - 1)) is True
    build = time.perf_counter() - t0

    t1 = time.perf_counter()
    # 闭合环：require(c0, c9999) 提议边 c9999 -> c0，与链 c0->...->c9999 成环
    result = g.require("c0", "c%d" % (n - 1))
    guard = time.perf_counter() - t1

    assert result is False
    assert set(g.cycle_nodes()) == {"c%d" % i for i in range(n)}
    assert g.layers()["c0"] == 0
    assert g.layers()["c%d" % (n - 1)] == n - 1

    total = build + guard
    print(
        "\n[perf-cycle] N=%d build=%.1fms cycle_guard=%.1fms total=%.1fms"
        % (n, build * 1000, guard * 1000, total * 1000)
    )
    assert total < 0.600, "万节点链建图+环检测耗时 %.1fms 超过 600ms" % (total * 1000)


# ---------------------------------------------------------------------------
# 8. 确定性：相同输入两次构建结果一致（哈希随机化下值仍确定）
# ---------------------------------------------------------------------------


def test_deterministic_results_across_graphs():
    def build():
        QuestGraph.reset()
        g = QuestGraph()
        rng = random.Random(42)
        nodes, pairs = random_dag(rng, 80)
        for a, b in pairs:
            g.require(a, b)
        for a, b in [("e0", "e1"), ("e1", "e2"), ("e2", "e0"), ("e3", "e4")]:
            g.exclude(a, b)
        return g.layers(), g.conflicts(), g.components(), g.cycle_nodes()

    l1, c1, k1, cy1 = build()
    l2, c2, k2, cy2 = build()
    assert l1 == l2
    assert c1 == c2
    assert k1 == k2
    assert cy1 == cy2
    # 三角形 e0-e1-e2-e0：从 e0 出发染色，e1/e2 同色，冲突对为 (e1,e2)
    assert c1 == [("e1", "e2")]
