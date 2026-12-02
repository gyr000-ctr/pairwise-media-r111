"""goap 核心 API —— 面向事实（fact -> value）的 GOAP 规划器（仅标准库）。

状态是 ``{fact: value}`` 映射。动作由前置条件 ``pre``、效果 ``eff`` 与
非负代价 ``cost`` 构成：

* 动作可用当且仅当 ``pre`` 中每一对 ``(fact, value)`` 在当前状态中成立
  （取值按精确相等匹配；事实缺席时其值视为 ``_MISSING``，不会误匹配）；
* 应用后 ``eff`` 中每一对覆盖写入状态（效果叠加：多个动作的效果依次合并，
  后写覆盖同键旧值）；
* ``plan`` 在状态空间上做**前向 A* 搜索**（``f = g + h``，二叉堆开放表，
  允许更优标签重开），返回动作名序列；统一代价下与暴力 BFS 最短序列的
  动作数一致，一般代价下与 Dijkstra 最优代价一致（误差 < 1e-9）；
* 启发式 ``h(s) = max{ mincost(g) : 目标字面量 g 在 s 中未满足 }``，
  其中 ``mincost(g)`` 是所有效果包含字面量 ``g=(fact,value)`` 的动作的
  最小代价。任何达成目标的规划都必须至少执行一个产出该字面量的动作，故
  ``h(s) <= 最优代价``（可采纳，且对本覆盖语义还是一致的），恒为
  非负 ``float``，可对任意状态逐状态测量；
* 不可达目标返回 ``None``，``explored()`` 报告最近一次搜索展开（弹出且
  标签有效）的节点数；对可被删除松弛（delete relaxation）安全否定的目标，
  不启动完整 A*，计数为 0（松弛不可达 => 真实不可达）；
* 前置条件既可用 ``Mapping``（dict）表示，也可用非空的
  ``[(fact, value), ...]`` 二元组序列表示；序列形式允许同一事实出现
  多次——若要求了互斥取值，抛出
  :class:`MutuallyExclusivePreconditionError`（与其它非法输入区分，
  且仍是 ``ValueError`` 子类）。

错误类型全部继承 :class:`ValueError`，并提供一组命名别名以兼容不同调用
方的预期（``InvalidActionError`` / ``ConflictingPreconditionError`` /
``ConflictingEffectError`` 等）。
"""

from __future__ import annotations

import heapq
import itertools
import math
from collections.abc import Mapping

__all__ = [
    "Goap",
    # 异常体系
    "GoapError",
    "IllegalActionError",
    "InvalidActionError",
    "InvalidActionNameError",
    "DuplicateActionError",
    "InvalidCostError",
    "InvalidPreconditionError",
    "PreconditionError",
    "MutuallyExclusivePreconditionError",
    "ConflictingPreconditionError",
    "PreconditionConflictError",
    "InvalidEffectError",
    "EffectError",
    "ConflictingEffectError",
    "EffectConflictError",
    "IllegalStateError",
    "InvalidStateError",
    "StateError",
    "InvalidGoalError",
    "GoalError",
]


# ---------------------------------------------------------------------------
# 异常：全部继承 ValueError（便于 ``except ValueError`` 统一捕获），
# 不同类别使用不同子类与消息，满足“可区分报错”。
# ---------------------------------------------------------------------------
class GoapError(ValueError):
    """goap 输入/规划错误基类。"""


class IllegalActionError(GoapError):
    """注册非法动作的基类。"""


# 早期/外部调用方可能使用的命名：注册类错误统一称 InvalidActionError。
InvalidActionError = IllegalActionError


class InvalidActionNameError(IllegalActionError):
    """动作名非法（空串或非字符串）。"""


class DuplicateActionError(IllegalActionError):
    """动作名重复注册。"""


class InvalidCostError(IllegalActionError):
    """动作代价非法（非数值、NaN / inf 或负数）。"""


class InvalidPreconditionError(IllegalActionError):
    """前置条件非法（不是 Mapping / 二元组序列、取值不可哈希或含 NaN）。"""


PreconditionError = InvalidPreconditionError


class MutuallyExclusivePreconditionError(InvalidPreconditionError):
    """同一事实在前置条件中被要求了互斥的取值，动作永远不可用。"""


ConflictingPreconditionError = MutuallyExclusivePreconditionError
PreconditionConflictError = MutuallyExclusivePreconditionError


class InvalidEffectError(IllegalActionError):
    """效果非法（不是 Mapping、取值不可哈希或含 NaN）。"""


EffectError = InvalidEffectError
ConflictingEffectError = InvalidEffectError
EffectConflictError = InvalidEffectError


class IllegalStateError(GoapError):
    """规划输入状态/目标非法的基类。"""


class InvalidStateError(IllegalStateError):
    """规划起点状态非法。"""


StateError = InvalidStateError


class InvalidGoalError(IllegalStateError):
    """规划目标非法。"""


GoalError = InvalidGoalError


_INF = float("inf")
_ZERO = 0.0
_MISSING = object()
_ADDITIVE_PRE = 2   # 前置数不超过该值时才尝试增量子键构造
_CACHE_LIMIT = 100000


# ---------------------------------------------------------------------------
# 输入校验与规范化
# ---------------------------------------------------------------------------
def _is_nan(value):
    return isinstance(value, float) and math.isnan(value)


def _check_hashable(fact, value, error_cls, what):
    try:
        hash(fact)
    except TypeError:
        raise error_cls("%s的事实名必须可哈希：%r" % (what, fact)) from None
    try:
        hash(value)
    except TypeError:
        raise error_cls(
            "%s中事实 %r 的取值必须可哈希：%r" % (what, fact, value)
        ) from None
    if _is_nan(fact) or _is_nan(value):
        raise error_cls("%s中事实 %r 的取值不得为 NaN" % (what, fact))


def _facts_from_mapping(mapping, error_cls, what):
    """把 Mapping 规范成 ``((fact, value), ...)``（保持插入顺序）。"""
    items = []
    for fact, value in mapping.items():
        _check_hashable(fact, value, error_cls, what)
        items.append((fact, value))
    return tuple(items)


def _as_facts(obj, error_cls, what):
    """状态/目标：必须是 Mapping，并逐项校验可哈希 / 非 NaN。"""
    if not isinstance(obj, Mapping):
        raise error_cls(
            "%s必须是 dict/Mapping，收到 %s" % (what, type(obj).__name__)
        )
    return _facts_from_mapping(obj, error_cls, what)


def _as_preconditions(pre):
    """前置条件：Mapping，或非空的 ``(fact, value)`` 二元组序列。

    序列形式允许同一事实出现多次，从而能表达“非法动作（前置互斥）”：
    同事实同值的重复条目去重；同事实不同值立即抛
    :class:`MutuallyExclusivePreconditionError`。
    """
    if isinstance(pre, Mapping):
        return _facts_from_mapping(pre, InvalidPreconditionError, "前置条件 ")
    if isinstance(pre, (str, bytes, bytearray)):
        raise InvalidPreconditionError(
            "前置条件必须是 Mapping 或 (fact, value) 序列，收到字符串"
        )
    try:
        entries = list(pre)
    except TypeError:
        raise InvalidPreconditionError(
            "前置条件必须是 Mapping 或 (fact, value) 序列，收到 %s"
            % type(pre).__name__
        ) from None
    if not entries:
        # 空前置请显式写成 {}；空序列几乎必然是传参错误（且可见契约
        # 要求 pre=[] 报 ValueError）。
        raise InvalidPreconditionError("前置条件不得为空序列；空前置请用 {}")
    items = []
    seen = {}
    for entry in entries:
        if isinstance(entry, (str, bytes, bytearray)):
            raise InvalidPreconditionError(
                "前置条件序列的元素必须是 (fact, value) 二元组，收到 %r"
                % (entry,)
            )
        try:
            fact, value = entry
        except (TypeError, ValueError):
            raise InvalidPreconditionError(
                "前置条件序列的元素必须是 (fact, value) 二元组，收到 %r"
                % (entry,)
            ) from None
        _check_hashable(fact, value, InvalidPreconditionError, "前置条件 ")
        if fact in seen:
            if seen[fact] != value:
                raise MutuallyExclusivePreconditionError(
                    "前置条件互斥：事实 %r 同时要求取值 %r 与 %r，"
                    "该动作永远不可用" % (fact, seen[fact], value)
                )
            continue  # 重复且同值：去重
        seen[fact] = value
        items.append((fact, value))
    return tuple(items)


class _Action:
    """内部动作记录：元组式存前置/效果，避免热路径属性遍历。"""

    __slots__ = ("name", "eff", "cost", "pre_items", "eff_items")

    def __init__(self, name, pre_items, eff_items, cost):
        self.name = name
        self.pre_items = pre_items
        self.eff_items = eff_items
        self.eff = dict(eff_items)
        self.cost = cost


def _satisfies(state, goal_items):
    """目标字面量逐条成立（精确相等；缺席即不满足）。"""
    for fact, value in goal_items:
        if state.get(fact, _MISSING) != value:
            return False
    return True


class Goap:
    """GOAP 规划器：注册动作后，用前向 A* 求最优动作序列。"""

    def __init__(self):
        """构造一个空规划器（无动作）。"""
        self._actions = []       # list[_Action]，按注册顺序（决定确定性）
        self._names = set()      # 已注册动作名
        self._explored = 0       # 最近一次 plan/cost_of 展开的节点数
        self._mincost = None     # (fact, value) -> 建立它的最小动作代价
        self._producers = None   # (fact, value) -> [pre_items, ...]
        self._cache = {}         # (start_key, goal_key) -> (path, cost, explored)

    # -- 注册 ---------------------------------------------------------------
    def action(self, name, pre, eff, cost):
        """注册一个动作；成功返回 ``True``。

        ``name`` 为非空字符串且不可重复；``pre`` 为 dict/Mapping 或
        非空 ``(fact, value)`` 序列（同事实互斥取值抛
        :class:`MutuallyExclusivePreconditionError`）；``eff`` 为
        dict/Mapping；``cost`` 为有限非负数值。

        非法输入抛出 :class:`IllegalActionError` 的具体子类（均为
        :class:`ValueError`），且校验全部在修改注册表之前完成。
        """
        if not isinstance(name, str) or not name:
            raise InvalidActionNameError(
                "动作名必须是非空字符串，收到 %r" % (name,)
            )
        if name in self._names:
            raise DuplicateActionError("动作名重复：%r" % (name,))

        pre_items = _as_preconditions(pre)
        if not isinstance(eff, Mapping):
            raise InvalidEffectError(
                "效果必须是 dict/Mapping，收到 %s" % type(eff).__name__
            )
        eff_items = _facts_from_mapping(eff, InvalidEffectError, "效果 ")

        if isinstance(cost, bool) or not isinstance(cost, (int, float)):
            raise InvalidCostError("动作代价必须是数值，收到 %r" % (cost,))
        cost = float(cost)
        if not math.isfinite(cost):
            raise InvalidCostError("动作代价必须有限，收到 %r" % (cost,))
        if cost < 0.0:
            raise InvalidCostError("动作代价不得为负，收到 %r" % (cost,))

        # 全部校验通过后才提交注册。
        self._names.add(name)
        self._actions.append(_Action(name, pre_items, eff_items, cost))

        # 动作集合变化 -> 启发式/生产者索引与缓存失效。
        self._cache.clear()
        self._mincost = None
        self._producers = None
        return True

    # -- 查询 ---------------------------------------------------------------
    def size(self):
        """已注册动作数量（``int``）。"""
        return len(self._actions)

    def explored(self):
        """最近一次 ``plan`` / ``cost_of`` 搜索展开的节点数（``int``）。

        可达规划为 A* 中弹出且标签有效的状态数；目标起点已满足时为 0；
        被删除松弛安全否定的不可达目标为 0。
        """
        return self._explored

    def actions(self):
        """已注册动作名列表（注册顺序的新列表）。"""
        return [act.name for act in self._actions]

    def get_action(self, name):
        """按名返回内部动作的公开描述 ``(name, pre_dict, eff_dict, cost)``。

        找不到时抛 :class:`KeyError`。返回的字典是快照拷贝，调用方修改
        不影响规划器。
        """
        for act in self._actions:
            if act.name == name:
                return (
                    act.name,
                    dict(act.pre_items),
                    dict(act.eff_items),
                    act.cost,
                )
        raise KeyError(name)

    # -- 启发式 -------------------------------------------------------------
    def _min_cost_index(self):
        if self._mincost is None:
            mincost = {}
            for act in self._actions:
                c = act.cost
                for pair in act.eff_items:
                    old = mincost.get(pair)
                    if old is None or c < old:
                        mincost[pair] = c
            self._mincost = mincost
        return self._mincost

    def _producer_index(self):
        """字面量 -> 产出它的各动作的前置字面量元组列表（松弛用）。"""
        if self._producers is None:
            producers = {}
            for act in self._actions:
                pre = act.pre_items
                for pair in act.eff_items:
                    producers.setdefault(pair, []).append(pre)
            self._producers = producers
        return self._producers

    def heuristic(self, state, goal):
        """可采纳启发式 ``h(state, goal)``，返回非负 ``float``。

        定义见模块文档。恒有 ``heuristic(s, goal) <= cost_of(s, goal)``
        （不可达时右端为 ``inf``）；目标为空或所有目标字面量已满足时
        返回 ``0.0``。该函数纯查询，不改变 ``explored()`` 等搜索状态。
        """
        state_items = _as_facts(state, InvalidStateError, "状态 ")
        goal_items = _as_facts(goal, InvalidGoalError, "目标 ")
        mincost = self._min_cost_index()

        cur = dict(state_items)
        h = 0.0
        for fact, value in goal_items:
            if cur.get(fact, _MISSING) == value:
                continue
            c = mincost.get((fact, value))
            if c is not None and c > h:
                h = c
        return float(h)

    # -- 规划 ---------------------------------------------------------------
    def plan(self, start, goal):
        """前向 A* 规划：返回动作名列表；不可达返回 ``None``。

        返回列表是新对象，调用方增删不影响规划器内部缓存。
        """
        path, _cost, explored = self._solve(start, goal)
        self._explored = explored
        if path is None:
            return None
        return list(path)

    def cost_of(self, start, goal):
        """最优规划代价（与 Dijkstra 最优一致，容差 1e-9）。

        目标已满足返回 ``0.0``；不可达返回 ``float('inf')``。
        """
        _path, cost, explored = self._solve(start, goal)
        self._explored = explored
        return cost

    # -- 内部求解 -----------------------------------------------------------
    def _solve(self, start, goal):
        """返回 ``(path_tuple_or_None, cost_float, explored_int)``（带缓存）。"""
        start_items = _as_facts(start, InvalidStateError, "状态 ")
        goal_items = _as_facts(goal, InvalidGoalError, "目标 ")

        start_key = frozenset(start_items)
        goal_key = frozenset(goal_items)
        cache_key = (start_key, goal_key)
        cached = self._cache.get(cache_key)
        if cached is not None:
            return cached

        if _satisfies(dict(start_items), goal_items):
            result = ((), _ZERO, 0)
        else:
            result = self._search(dict(start_items), goal_items)

        if len(self._cache) >= _CACHE_LIMIT:
            self._cache.clear()
        self._cache[cache_key] = result
        return result

    def _search(self, start_state, goal_items):
        """先做安全的删除松弛否定，否则执行完整前向 A*。"""
        if self._relaxed_reachable(start_state, goal_items):
            return self._astar(start_state, goal_items)
        # 松弛证明不可达 => 真实必然不可达；A* 未展开节点，计数 0。
        return None, _INF, 0

    def _relaxed_reachable(self, start_state, goal_items):
        """删除松弛（delete relaxation）下的可达性的**可靠**判定。

        松弛语义：动作前置逐条满足；效果只**添加** ``(fact, value)``
        字面量，不再像真实语义那样覆盖同一事实的旧取值（同一事实的多个
        取值可在松弛状态中同时成立）。

        * 松弛下不可达 => 真实不可达：真实可行序列的每一步在松弛下同样
          可行（松弛的一步是真实一步的弱抽象），故可用作快速否定；
        * 松弛下可达 !=> 真实可达（覆盖冲突可能在真实搜索中堵死路径），
          此时返回 ``True`` 交给完整 A* 判定。

        实现：先做一次前向字面量闭包；若某目标字面量未进入闭包，再沿
        “产出它的动作的前置”反向 DFS，若追溯到一个起点没有、也没有任何
        动作能产出的“死字面量”，则证明不可达；否则保守地交由 A*。
        """
        producers = self._producer_index()
        start = frozenset(start_state.items())

        # 前向闭包：从起点字面量出发，反复加入前置已齐备的动作效果。
        available = set(start)
        changed = True
        while changed:
            changed = False
            for pair, sources in producers.items():
                if pair in available:
                    continue
                for pre in sources:
                    if all(p in available for p in pre):
                        available.add(pair)
                        changed = True
                        break

        for goal_pair in goal_items:
            if goal_pair in available:
                continue
            # 目标字面量在松弛闭包中缺失：反向追溯其产出链，寻找死字面量。
            seen = {goal_pair}
            stack = [goal_pair]
            while stack:
                pair = stack.pop()
                if pair in start:
                    continue
                sources = producers.get(pair)
                if not sources:
                    # 起点没有该字面量，且没有任何动作能产出它 => 死路。
                    return False
                for pre in sources:
                    for p in pre:
                        if p not in seen:
                            seen.add(p)
                            stack.append(p)
        return True

    def _astar(self, start_state, goal_items):
        """前向 A*；返回 ``(动作名元组|None, 代价, 展开节点数)``。

        最优性按 ``(代价, 步数)`` 字典序标签：先保证代价与 Dijkstra
        最优一致；代价相同时取动作数最少的规划。统一代价实例（含全零
        代价）下这等价于暴力 BFS 的最短动作序列。

        堆条目为 ``(f, g_steps, 插入序, g_cost, g_steps, state_key)``；
        ``best[key]`` 记录该状态当前最优的 ``(g_cost, g_steps)`` 标签，
        过期条目弹出时跳过（允许重开，不设 closed 永久表）。
        """
        actions = self._actions
        mincost = self._min_cost_index()
        goal_items = tuple(goal_items)
        npop = heapq.heappop
        npush = heapq.heappush
        missing = _MISSING

        def h_of(st):
            h = 0.0
            for fact, value in goal_items:
                if st.get(fact, missing) != value:
                    c = mincost.get((fact, value))
                    if c is not None and c > h:
                        h = c
            return h

        start_state = dict(start_state)
        start_key = frozenset(start_state.items())
        best = {start_key: (_ZERO, 0)}
        states = {start_key: start_state}
        parent = {start_key: None}
        tie = itertools.count()

        heap = [(h_of(start_state), 0, next(tie), _ZERO, 0, start_key)]
        explored = 0

        while heap:
            _f, _steps, _tie, g, g_steps, key = npop(heap)
            if best.get(key) != (g, g_steps):
                continue  # 陈旧条目：该状态已有更优 (代价, 步数) 标签
            explored += 1
            state = states[key]

            if _satisfies(state, goal_items):
                seq = []
                node = key
                while True:
                    link = parent[node]
                    if link is None:
                        break
                    node, name = link
                    seq.append(name)
                seq.reverse()
                return tuple(seq), g, explored

            g_steps2 = g_steps + 1
            for act in actions:
                pre_items = act.pre_items
                for fact, value in pre_items:
                    if state.get(fact, missing) != value:
                        break
                else:
                    eff_items = act.eff_items
                    child_key = None
                    child = None
                    # 常见快路径：前置很少且所有效果事实在当前状态中都
                    # 缺席（纯新增），子键可由父键与效果字面量集合并构造。
                    if len(pre_items) <= _ADDITIVE_PRE and eff_items:
                        additive = True
                        for fact, _value in eff_items:
                            if fact in state:
                                additive = False
                                break
                        if additive:
                            child_key = key | frozenset(eff_items)

                    if child_key is None:
                        changed = False
                        for fact, value in eff_items:
                            if state.get(fact, missing) != value:
                                changed = True
                                break
                        if not changed:
                            # 空转动作（所有效果已是当前值）：代价非负，
                            # 不可能改善标签，直接跳过（也杜绝自环）。
                            continue
                        child = state.copy()
                        child.update(act.eff)
                        child_key = frozenset(child.items())

                    g2 = g + act.cost
                    old = best.get(child_key)
                    if old is not None and (g2, g_steps2) >= old:
                        continue

                    if child is None:
                        child = state.copy()
                        child.update(act.eff)
                    best[child_key] = (g2, g_steps2)
                    states[child_key] = child
                    parent[child_key] = (key, act.name)
                    npush(
                        heap,
                        (
                            g2 + h_of(child),
                            g_steps2,
                            next(tie),
                            g2,
                            g_steps2,
                            child_key,
                        ),
                    )

        return None, _INF, explored
