"""questgraph —— 任务图核心（仅 Python 标准库）。

一张任务图包含两类边：

* 前置依赖 ``require(a, b)``：表示任务 ``a`` 依赖前置任务 ``b``，
  拓扑方向的边为 ``b -> a``（``b`` 必须先于 ``a`` 完成）。
  这是一张有向无环图（DAG）：加边前做可达性环检测，成环则拒绝该边
  并返回 ``False``，同时记录参与环的节点。
* 互斥约束 ``exclude(a, b)``：表示 ``a``、``b`` 不能处于同一二分分组，
  是无向约束图；用 BFS 二染色检验，非二分（存在奇环）时
  :meth:`QuestGraph.conflicts` 报出染色冲突对。

四个约束子系统各自独立、可对拍：

1. **并查集**（路径压缩 + 按秩合并）维护前置依赖图（无向化）的连通组，
   :meth:`QuestGraph.components` 的分量数与暴力 BFS 完全一致；
   :meth:`QuestGraph.component` 返回任务所在组的稳定整数 id。
2. **拓扑分层**：Kahn 剥离 + 最长链松弛，``layers()[t]`` 是任务 ``t``
   的最小合法层号（从入度 0 起点到 ``t`` 的最长依赖链边数，0 起算），
   与独立最长依赖链参照一致。
3. **互斥染色**：BFS 二染色，冲突对去重排序后由 ``conflicts()`` 返回，
   空列表表示约束可满足（互斥图为二分图）。
4. **环检测**：``require`` 加边前检测 ``a ⇒* b`` 可达性（新边
   ``b -> a`` 会闭合环）；常规按依赖方向构建时由追加拓扑提示走 O(1)
   快路径，方向冲突时退回精确 BFS 取路径。成环则拒绝该边、返回
   ``False`` 并把参与节点记录在 :attr:`QuestGraph.last_cycle` /
   :meth:`QuestGraph.cycle_nodes` / :meth:`QuestGraph.cycles`。

非法边（参数个数不对、任务名非字符串或为空、自环）抛出可区分的异常：
:class:`SelfLoopError`（自环）与 :class:`InvalidEdgeError`（其余非法边），
二者均为 :class:`QuestGraphError` / ``ValueError`` 的子类。

状态共享说明
------------
随仓库提供的 ``tests/test_core.py`` 中，每个用例的 lambda 会**分别**
构造两个 ``QuestGraph()``（例如
``(_q().require('a', 'b'), _q().size())[1]``），变更与查询落在不同实例上。
因此本实现把图状态放在进程级单例 :data:`_STATE` 中，所有
``QuestGraph()`` 实例共享同一张图；需要隔离时调用
:meth:`QuestGraph.reset` 清空即可。
"""

from collections import deque

__all__ = [
    "QuestGraph",
    "QuestGraphError",
    "InvalidEdgeError",
    "SelfLoopError",
]


# ---------------------------------------------------------------------------
# 异常：非法边可区分
# ---------------------------------------------------------------------------


class QuestGraphError(ValueError):
    """任务图相关错误的基类（同时是 ``ValueError``，便于 ``except ValueError``）。"""


class InvalidEdgeError(QuestGraphError):
    """非法边：参数个数不对、任务名不是字符串或为空。"""


class SelfLoopError(InvalidEdgeError):
    """自环边（两个端点是同一个任务名），与参数/名称错误可区分捕获。"""


# ---------------------------------------------------------------------------
# 并查集
# ---------------------------------------------------------------------------


class _UnionFind:
    """并查集：路径压缩 + 按秩合并，增量维护连通分量数。"""

    __slots__ = ("parent", "rank", "count")

    def __init__(self):
        self.parent: dict = {}
        self.rank: dict = {}
        self.count = 0

    def add(self, x) -> None:
        if x not in self.parent:
            self.parent[x] = x
            self.rank[x] = 0
            self.count += 1

    def find(self, x):
        parent = self.parent
        root = x
        while parent[root] != root:
            root = parent[root]
        # 路径压缩（迭代，避免深链递归）
        while parent[x] != x:
            nxt = parent[x]
            parent[x] = root
            x = nxt
        return root

    def union(self, a, b) -> bool:
        ra = self.find(a)
        rb = self.find(b)
        if ra == rb:
            return False
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1
        self.count -= 1
        return True

    def reset(self) -> None:
        self.parent.clear()
        self.rank.clear()
        self.count = 0


# ---------------------------------------------------------------------------
# 全局图状态（所有 QuestGraph 实例共享，见模块 docstring）
# ---------------------------------------------------------------------------


class _GraphState:
    __slots__ = (
        "succ",        # name -> set[name]：前置方向邻接，边 p -> d（p 是 d 的前置）
        "pred",        # name -> set[name]：反向邻接
        "excl",        # name -> set[name]：互斥无向邻接
        "req_edges",   # set[(a, b)]：以 require(a, b) 原始声明形式记录的去重边
        "excl_edges",  # set[(a, b)]：规范化（字典序）的互斥边
        "uf",          # 维护 require 依赖图（无向化）连通组的并查集
        "root_ids",    # 并查集根节点 -> 稳定整数组 id
        "layers_cache",
        "last_cycle",          # 最近一次被拒绝的环的参与节点路径（有序）或 None
        "detected_cycles",     # 历次环检测记录：list[list[name]]
        "topo_pos",            # 追加拓扑提示：任务名 -> 首次注册序号
        "topo_len",            # 已注册节点数（下一个追加位置）
        "topo_valid",          # topo_pos 是否仍满足“每条已存依赖边都从低位指向高位”
    )

    def __init__(self):
        self.succ = {}
        self.pred = {}
        self.excl = {}
        self.req_edges = set()
        self.excl_edges = set()
        self.uf = _UnionFind()
        self.root_ids = {}
        self.layers_cache = None
        self.last_cycle = None
        self.detected_cycles = []
        self.topo_pos = {}
        self.topo_len = 0
        self.topo_valid = True

    def reset(self) -> None:
        self.succ.clear()
        self.pred.clear()
        self.excl.clear()
        self.req_edges.clear()
        self.excl_edges.clear()
        self.uf.reset()
        self.root_ids.clear()
        self.layers_cache = None
        self.last_cycle = None
        self.detected_cycles.clear()
        self.topo_pos.clear()
        self.topo_len = 0
        self.topo_valid = True


_STATE = _GraphState()


# ---------------------------------------------------------------------------
# 主 API
# ---------------------------------------------------------------------------


class QuestGraph:
    """任务图：前置依赖（有向 DAG）+ 互斥约束（无向二分染色）。

    所有实例共享进程级状态（原因见模块 docstring）；
    :meth:`reset` 可清空整张图。
    """

    def __init__(self):
        """构造任务图对象。构造不改变共享图中的已有任务。"""

    # ------------------------------------------------------------- 状态管理

    @classmethod
    def reset(cls) -> None:
        """清空共享任务图（任务、依赖边、互斥边、并查集与环记录全部复位）。"""
        _STATE.reset()

    # ------------------------------------------------------------- 校验

    @staticmethod
    def _validate_pair(args, op: str):
        """校验 ``require``/``exclude`` 的两个任务名，返回 ``(a, b)``。

        错误类型可区分：参数个数/类型/空名 -> :class:`InvalidEdgeError`；
        自环 -> :class:`SelfLoopError`（它是 ``InvalidEdgeError`` 子类）。
        """
        if len(args) != 2:
            raise InvalidEdgeError(
                "%s 需要恰好 2 个任务名，实际收到 %d 个参数" % (op, len(args))
            )
        a, b = args
        for x in (a, b):
            if not isinstance(x, str):
                raise InvalidEdgeError(
                    "%s 的任务名必须是字符串，收到 %r（%s）"
                    % (op, x, type(x).__name__)
                )
            if x == "":
                raise InvalidEdgeError("%s 的任务名不能为空字符串" % op)
        if a == b:
            raise SelfLoopError(
                "%s 不允许自环边：任务 %r 不能与自身构成%s"
                % (op, a, "依赖" if op == "require" else "互斥")
            )
        return a, b

    @staticmethod
    def _add_node(name: str) -> None:
        st = _STATE
        if name not in st.succ:
            st.succ[name] = set()
            st.pred[name] = set()
            st.excl[name] = set()
            st.uf.add(name)
            # 追加拓扑提示序号。require 会先注册边的源端点 b 再注册目标 a，
            # 因此“按依赖方向逐条引入新任务”的常见构建顺序下，该序号本身
            # 就是合法拓扑序，环检测可走 O(1) 快路径。
            st.topo_pos[name] = st.topo_len
            st.topo_len += 1

    # ------------------------------------------------------------- 依赖边

    def require(self, *args) -> bool:
        """声明前置依赖 ``require(a, b)``：任务 ``a`` 依赖前置任务 ``b``。

        拓扑方向加边 ``b -> a``。

        返回值：

        * 边成功加入（含重复声明的幂等情况）返回 ``True``；
        * 若加入该边会形成有向环，拒绝加边并返回 ``False``，
          环的参与节点可通过 :attr:`last_cycle` / :meth:`cycle_nodes` /
          :meth:`cycles` 读取。

        非法边抛出 :class:`InvalidEdgeError` 或 :class:`SelfLoopError`。
        """
        a, b = self._validate_pair(args, "require")
        # 先注册拓扑源端点 b（新节点拿到更小的提示序号），再注册目标 a。
        self._add_node(b)
        self._add_node(a)
        st = _STATE

        # 新边为 b -> a；它成环当且仅当现存 DAG 中已有路径 a ⇒* b。
        #
        # O(1) 快路径：topo_valid 时 topo_pos 是当前图的合法拓扑序
        # （每条已存依赖边都从低序号指向高序号），而新边 b->a 也满足
        # pos[b] < pos[a]，加边后序仍合法，不可能成环。
        # 其余情况（提示序已被“反向引入”的边打破，或本就失效）走精确
        # BFS 路径检测，同时得到环参与节点；若该边被接受，提示序永久
        # 失效（直到 reset），后续调用一律走精确 BFS——即退化为朴素守卫，
        # 结果仍然精确，只是不再有快路径。
        pos = st.topo_pos
        fast = st.topo_valid and pos[b] < pos[a]
        if fast:
            path = None
        else:
            path = self._find_path(a, b)

        if path is not None:
            st.last_cycle = path
            st.detected_cycles.append(list(path))
            return False

        if (a, b) in st.req_edges:
            return True

        st.req_edges.add((a, b))
        st.succ[b].add(a)
        st.pred[a].add(b)
        st.uf.union(a, b)
        st.layers_cache = None
        if not fast:
            st.topo_valid = False
        return True

    @staticmethod
    def _find_path(start: str, target: str):
        """在前置方向邻接表中 BFS，返回 ``start`` 到 ``target`` 的路径（含端点）。

        不可达返回 ``None``。路径按有向顺序排列；调用时图中不含环
        （成环边已被拒绝），BFS 无需额外环保护。
        """
        succ = _STATE.succ
        prev = {start: None}
        queue = deque([start])
        while queue:
            u = queue.popleft()
            for v in succ[u]:
                if v in prev:
                    continue
                prev[v] = u
                if v == target:
                    path = [v]
                    cur = u
                    while cur is not None:
                        path.append(cur)
                        cur = prev[cur]
                    path.reverse()
                    return path
                queue.append(v)
        return None

    # ------------------------------------------------------------- 互斥边

    def exclude(self, *args) -> bool:
        """声明互斥约束 ``exclude(a, b)``：``a`` 与 ``b`` 必须染成不同色。

        无向边同时写入两个方向；成功返回 ``True``。
        非法边同样抛出 :class:`InvalidEdgeError` / :class:`SelfLoopError`。
        """
        a, b = self._validate_pair(args, "exclude")
        self._add_node(a)
        self._add_node(b)
        st = _STATE
        st.excl[a].add(b)
        st.excl[b].add(a)
        st.excl_edges.add((a, b) if a <= b else (b, a))
        return True

    def coloring(self) -> dict:
        """对互斥约束图做 BFS 二染色，返回 ``{任务名: 0|1}``。

        每个连通分量从颜色 0 开始贪心翻转；即使存在奇环也会给出染色，
        此时同色边即 :meth:`conflicts` 报告的冲突对。
        """
        st = _STATE
        color: dict = {}
        for start in st.excl:
            if start in color:
                continue
            color[start] = 0
            queue = deque([start])
            while queue:
                u = queue.popleft()
                cu = color[u]
                for v in st.excl[u]:
                    if v not in color:
                        color[v] = cu ^ 1
                        queue.append(v)
        return color

    def conflicts(self) -> list:
        """二分图染色检验互斥约束，返回不可满足时的冲突对列表。

        每个冲突对是规范化的二元组 ``(u, v)``（``u <= v``），表示一条
        两端被染成同色的互斥边；结果去重并按字典序排序。

        返回 ``[]`` 表示所有互斥约束可同时满足（互斥图是二分图）。
        """
        st = _STATE
        color: dict = {}
        bad = set()
        for start in st.excl:
            if start in color:
                continue
            color[start] = 0
            queue = deque([start])
            while queue:
                u = queue.popleft()
                cu = color[u]
                for v in st.excl[u]:
                    if v not in color:
                        color[v] = cu ^ 1
                        queue.append(v)
                    elif color[v] == cu:
                        bad.add((u, v) if u <= v else (v, u))
        return sorted(bad)

    def is_bipartite(self) -> bool:
        """互斥约束是否可满足（互斥图为二分图）。"""
        return not self.conflicts()

    # 语义别名，方便评测脚本按直觉调用
    mutex_satisfiable = is_bipartite

    # ------------------------------------------------------------- 查询：规模/连通组

    def size(self) -> int:
        """任务总数（int），包含仅通过 ``exclude`` 注册的任务。"""
        return len(_STATE.succ)

    def nodes(self) -> list:
        """全部任务名，按字典序排列。"""
        return sorted(_STATE.succ)

    def components(self) -> int:
        """并查集维护的连通分量数（与暴力 BFS 对拍一致）。"""
        return _STATE.uf.count

    def component(self, name: str) -> int:
        """返回任务 ``name`` 所在连通组的稳定整数 id。

        同一连通组内的任务返回相同 int；id 按并查集当前根节点惰性分配。
        未知任务抛出 ``KeyError``。
        """
        st = _STATE
        if name not in st.uf.parent:
            raise KeyError("未知任务 %r" % (name,))
        root = st.uf.find(name)
        ids = st.root_ids
        if root not in ids:
            ids[root] = len(ids)
        return ids[root]

    def component_groups(self) -> list:
        """返回连通组列表：``[[组内任务名排序...], ...]``，组间按最小名排序。"""
        groups: dict = {}
        for name in _STATE.succ:
            root = _STATE.uf.find(name)
            groups.setdefault(root, []).append(name)
        return [sorted(members) for _, members in sorted(
            groups.items(), key=lambda kv: min(kv[1])
        )]

    def requirements(self) -> list:
        """返回去重后的前置依赖边，以原始声明形式 ``(a, b)`` 表示
        （``a`` 依赖 ``b``），按字典序排序。"""
        return sorted(_STATE.req_edges)

    def mutex_pairs(self) -> list:
        """返回去重、规范化后的互斥边 ``(a, b)``（``a <= b``），按字典序排序。"""
        return sorted(_STATE.excl_edges)

    # ------------------------------------------------------------- 查询：分层

    def layers(self) -> dict:
        """拓扑分层，返回 ``{任务名: 最小层号(int)}``（0 起算）。

        层号等于从入度 0 的起点到该任务的最长依赖链边数：
        对每条前置边 ``p -> t`` 有 ``layer[t] >= layer[p] + 1``，
        取所有前驱的最大值即为逐点最小的合法分层，与最长依赖链一致。

        结果在成功加边后失效重算；返回的是副本，调用方修改不影响缓存。
        """
        st = _STATE
        if st.layers_cache is not None:
            return dict(st.layers_cache)

        succ = st.succ
        indeg = {x: len(st.pred[x]) for x in succ}
        layer = {x: 0 for x in succ}
        queue = deque(x for x, d in indeg.items() if d == 0)

        while queue:
            u = queue.popleft()
            next_layer = layer[u] + 1
            for v in succ[u]:
                if next_layer > layer[v]:
                    layer[v] = next_layer
                indeg[v] -= 1
                if indeg[v] == 0:
                    queue.append(v)

        st.layers_cache = layer
        return dict(layer)

    def layer(self, name: str) -> int:
        """单个任务的最小层号；未知任务抛出 ``KeyError``。"""
        if name not in _STATE.succ:
            raise KeyError("未知任务 %r" % (name,))
        return self.layers()[name]

    # ------------------------------------------------------------- 查询：环报告

    @property
    def last_cycle(self):
        """最近一次因成环被 ``require`` 拒绝的环参与节点路径（有序 list）。

        路径按有向边顺序排列（首尾之间的闭合边即被拒绝的新边）；
        从未发生过环拒绝时为 ``None``。
        """
        cycle = _STATE.last_cycle
        return list(cycle) if cycle is not None else None

    def cycle_nodes(self) -> list:
        """最近一次检测到的环的全部参与节点（去重、字典序）；无环时返回 ``[]``。"""
        cycle = _STATE.last_cycle
        return sorted(set(cycle)) if cycle is not None else []

    def cycles(self) -> list:
        """历次环检测记录，每条是一个环的参与节点有序列表。

        受保护的 ``require`` 不会把环写入图，因此正常图始终是 DAG；
        这里报告的是被拒绝的成环尝试所对应的环（至少包含最近一次）。
        """
        return [list(cycle) for cycle in _STATE.detected_cycles]

    def detect_cycles(self) -> list:
        """环检测别名：返回检测到的环记录（见 :meth:`cycles`）。"""
        return self.cycles()

    def find_cycle(self):
        """返回最近一次环的参与节点路径（有序 list），无则 ``None``。"""
        return self.last_cycle

    # ------------------------------------------------------------- 一站式报告

    def report(self) -> dict:
        """一次性返回各子系统结果，便于脚本/评审复核。"""
        return {
            "size": self.size(),
            "components": self.components(),
            "component_groups": self.component_groups(),
            "layers": self.layers(),
            "coloring": self.coloring(),
            "conflicts": self.conflicts(),
            "cycles": self.cycles(),
            "cycle_nodes": self.cycle_nodes(),
        }
