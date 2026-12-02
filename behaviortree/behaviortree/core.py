"""行为树核心：黑板 + 组合节点（选择/序列/并行/装饰）+ 中断。

只依赖 Python 标准库。

设计要点
--------
- 节点注册表是类级别的（跨实例可见，匹配 ``BehaviorTree()`` 两实例调用模式），
  黑板与运行时游标是实例级别的。
- 叶子默认返回 ``success``；可通过 ``action`` 注入回调，回调返回状态字符串，
  或返回数值（写入黑板 ``<name>.value`` 并按 success 处理）。
- Running 可恢复：组合节点把当前子节点下标保存在 ``_index`` 中，
  显式 ``interrupt()`` 只置位标记、不改动任何游标，下一帧从原位置续跑。
- 并行节点按失败阈值 ``fails`` 聚合：失败子节点数达到阈值即 failure，
  全部 success 才 success，否则 running。
- 黑板每次实际变更都会递增全局版本号与 per-key 版本号；
  带 ``watch`` 的节点在版本变化时触发子树中断（halt）。
"""

from __future__ import annotations

__all__ = [
    "BehaviorTree",
    "BTError",
    "InvalidNodeTypeError",
    "InvalidThresholdError",
    "MissingNodeError",
    "InvalidNodeError",
    "SUCCESS",
    "FAILURE",
    "RUNNING",
    "KINDS",
    "POLICIES",
]

# -- 状态与节点类型常量 -------------------------------------------------------

SUCCESS = "success"
FAILURE = "failure"
RUNNING = "running"
_STATUSES = (SUCCESS, FAILURE, RUNNING)

LEAF = "leaf"
SEQUENCE = "sequence"
SELECTOR = "selector"
PARALLEL = "parallel"
DECORATOR = "decorator"
KINDS = (LEAF, SEQUENCE, SELECTOR, PARALLEL, DECORATOR)
_KIND_ALIASES = {"fallback": SELECTOR}

POLICIES = ("identity", "invert", "repeat", "until_success", "until_failure")


# -- 异常（均为 ValueError 子类，非法节点类型与非法阈值可区分子类）-------------


class BTError(ValueError):
    """行为树所有错误的基类。"""


class InvalidNodeTypeError(BTError):
    """非法节点类型。"""


class InvalidThresholdError(BTError):
    """并行节点非法失败阈值。"""


class MissingNodeError(BTError):
    """引用了未注册的节点。"""


class InvalidNodeError(BTError):
    """节点名称或结构非法。"""


class _Node:
    __slots__ = ("name", "kind", "children", "fails", "action", "policy", "watch")

    def __init__(self, name, kind, children, fails, action, policy, watch):
        self.name = name
        self.kind = kind
        self.children = children  # tuple[str, ...]
        self.fails = fails
        self.action = action
        self.policy = policy
        self.watch = watch  # tuple[str, ...] 黑板键


class BehaviorTree:
    """行为树：全局节点注册表 + 实例级黑板与运行时状态。"""

    # 类级别注册表：所有实例共享节点定义
    _registry = {}
    # 类级别全局版本号：任意实例的黑板写入都单调递增
    _global_version = 0

    @classmethod
    def clear(cls):
        """清空全局节点注册表与全局版本号（主要用于测试隔离）。"""
        cls._registry.clear()
        cls._global_version = 0

    def __init__(self):
        # 黑板（实例级）
        self._bb = {}
        self._key_ver = {}
        # 运行时
        self._status = {}       # node name -> 最近一次状态
        self._index = {}        # 组合节点 -> 续跑下标
        self._snapshots = {}    # watch 节点 -> 激活时的 key 版本快照
        self._interrupt = False
        self._running_root = None
        self._ticks = 0
        self._interrupt_count = 0
        self._last_trace = []

    # ------------------------------------------------------------------ 注册

    def add(self, name, kind, children, fails=1, *,
            action=None, policy="identity", watch=()):
        """注册一个节点。

        参数
        ----
        name: 非空字符串，节点唯一标识。
        kind: leaf / sequence / selector / parallel / decorator。
        children: 子节点名称序列，子节点必须已注册。
        fails: 并行节点失败阈值（失败子节点达到该数即 failure），
            要求 ``1 <= fails <= len(children)``。
        action: 叶子回调 ``fn(tree) -> status | number | None``。
        policy: 装饰器策略，见 ``POLICIES``。
        watch: 黑板键序列；键版本变化时中断该节点子树。
        """
        if not isinstance(name, str) or not name:
            raise InvalidNodeError(f"节点名称必须是非空字符串，得到 {name!r}")

        if not isinstance(kind, str):
            raise InvalidNodeTypeError(f"非法节点类型: {kind!r}")
        kind = _KIND_ALIASES.get(kind, kind)
        if kind not in KINDS:
            raise InvalidNodeTypeError(f"非法节点类型: {kind!r}")

        # 阈值类型检查对所有节点统一执行；上界只对 parallel 生效
        if isinstance(fails, bool) or not isinstance(fails, int) or fails < 1:
            raise InvalidThresholdError(
                f"失败阈值必须是 >=1 的整数，得到 {fails!r}")

        if not isinstance(children, (list, tuple)) or isinstance(children, str):
            raise InvalidNodeError("children 必须是 list/tuple")
        kids = tuple(children)
        for c in kids:
            if not isinstance(c, str) or not c:
                raise InvalidNodeError(f"子节点名称非法: {c!r}")
        if len(set(kids)) != len(kids):
            raise InvalidNodeError(f"节点 {name!r} 存在重复子节点")
        for c in kids:
            if c == name:
                raise InvalidNodeError(f"节点 {name!r} 不能引用自身")
            if c not in type(self)._registry:
                raise InvalidNodeError(f"子节点未注册: {c!r}")

        if kind == LEAF:
            if kids:
                raise InvalidNodeError("叶子节点不能有子节点")
        elif kind == DECORATOR:
            if len(kids) != 1:
                raise InvalidNodeError("装饰节点必须且只能有一个子节点")
        elif kind == PARALLEL:
            if not kids:
                raise InvalidNodeError("并行节点至少需要一个子节点")
            if fails > len(kids):
                raise InvalidThresholdError(
                    f"失败阈值 {fails} 超过子节点数 {len(kids)}，阈值不可达")
        # sequence / selector 允许空 children（约定：空序列 success，空选择 failure）

        if action is not None and not callable(action):
            raise InvalidNodeError("action 必须是可调用对象")
        if policy not in POLICIES:
            raise InvalidNodeError(f"非法装饰器策略: {policy!r}")
        if not isinstance(watch, (list, tuple)) or any(
                not isinstance(k, str) or not k for k in watch):
            raise InvalidNodeError("watch 必须是非空字符串键的序列")

        node = _Node(name, kind, kids, fails, action,
                     policy, tuple(watch))
        type(self)._registry[name] = node
        return self

    def set_action(self, name, fn):
        """为已注册的叶子节点替换/设置动作回调。"""
        node = self._require(name)
        if node.kind != LEAF:
            raise InvalidNodeError(f"节点 {name!r} 不是叶子")
        if not callable(fn):
            raise InvalidNodeError("action 必须是可调用对象")
        node.action = fn
        return self

    @classmethod
    def _require(cls, name):
        node = cls._registry.get(name)
        if node is None:
            raise MissingNodeError(f"节点不存在: {name!r}")
        return node

    @classmethod
    def size(cls):
        """全局已注册节点数。"""
        return len(cls._registry)

    # ------------------------------------------------------------------ 黑板

    def set(self, key, value):
        """写黑板；值真正变化时递增版本号，返回是否发生变化。"""
        if key in self._bb and self._bb[key] == value:
            return False
        self._bb[key] = value
        self._key_ver[key] = self._key_ver.get(key, 0) + 1
        type(self)._global_version += 1
        return True

    def get(self, key, default=None):
        """读黑板；不存在返回 default（默认 None）。"""
        return self._bb.get(key, default)

    def version(self, key=None):
        """版本号。无参数返回全局版本（类级单调递增）；指定 key 返回
        本实例该键版本（未写过为 0）。"""
        if key is None:
            return type(self)._global_version
        return self._key_ver.get(key, 0)

    # ------------------------------------------------------------------ 中断

    def interrupt(self):
        """显式中断：下一帧 tick 不推进、不改游标，直接返回 running。"""
        self._interrupt = True
        return True

    def interrupt_count(self):
        """watch 版本变化触发的中断次数。"""
        return self._interrupt_count

    def reset(self):
        """清空本实例的全部运行时状态（黑板保留）。"""
        self._status.clear()
        self._index.clear()
        self._snapshots.clear()
        self._interrupt = False
        self._running_root = None
        self._ticks = 0
        self._interrupt_count = 0
        self._last_trace = []
        return self

    # ------------------------------------------------------------------ 观测

    def status(self, name=None):
        """节点最近一次状态；无参数返回当前根节点状态。"""
        if name is None:
            name = self._running_root
            if name is None:
                return None
        return self._status.get(name)

    def cursor(self, name):
        """组合节点当前续跑下标（叶子/未激活返回 0）。"""
        self._require(name)
        return self._index.get(name, 0)

    def trace(self):
        """最近一帧的 (节点名, 状态) 访问序列（拷贝）。"""
        return list(self._last_trace)

    def ticks(self):
        """累计 tick 帧数。"""
        return self._ticks

    # ------------------------------------------------------------------ 执行

    def tick(self, name=None):
        """推进一帧，返回根节点状态 success/failure/running。"""
        root_name = name if name is not None else self._running_root
        if root_name is None:
            raise MissingNodeError("tick 需要指定根节点名称")
        root = type(self)._registry.get(root_name)
        if root is None:
            raise MissingNodeError(f"节点不存在: {root_name!r}")

        # 显式中断帧：冻结所有游标，位置保持不变
        if self._interrupt:
            self._interrupt = False
            self._status[root_name] = RUNNING
            self._last_trace = []
            self._running_root = root_name
            return RUNNING

        # 版本变化中断：中断活跃 watch 节点的子树
        self._check_watches(root_name)

        self._last_trace = []
        st = self._tick(root)
        if st == RUNNING:
            self._running_root = root_name
        else:
            self._running_root = None
        self._ticks += 1
        return st

    def _check_watches(self, root_name):
        for wname in list(self._snapshots):
            if wname not in self._status and wname != root_name:
                # 只处理当前仍活跃的节点
                continue
            if not self._is_descendant(root_name, wname):
                continue
            snap = self._snapshots[wname]
            if any(self._key_ver.get(k, 0) != v for k, v in snap.items()):
                self._halt(wname)
                self._interrupt_count += 1

    def _is_descendant(self, root_name, target):
        if root_name == target:
            return True
        stack = [root_name]
        seen = set()
        reg = type(self)._registry
        while stack:
            cur = stack.pop()
            if cur in seen:
                continue
            seen.add(cur)
            node = reg.get(cur)
            if node is None:
                continue
            for c in node.children:
                if c == target:
                    return True
                stack.append(c)
        return False

    def _tick(self, node):
        # watch 节点首次激活时记录键版本快照
        if node.watch and node.name not in self._snapshots:
            self._snapshots[node.name] = {
                k: self._key_ver.get(k, 0) for k in node.watch}

        if node.kind == LEAF:
            st = self._tick_leaf(node)
        elif node.kind == SEQUENCE:
            st = self._tick_sequence(node)
        elif node.kind == SELECTOR:
            st = self._tick_selector(node)
        elif node.kind == PARALLEL:
            st = self._tick_parallel(node)
        else:
            st = self._tick_decorator(node)

        self._status[node.name] = st
        self._last_trace.append((node.name, st))
        return st

    def _tick_leaf(self, node):
        if node.action is None:
            return SUCCESS
        out = node.action(self)
        if out is None:
            return SUCCESS
        if isinstance(out, str):
            if out not in _STATUSES:
                raise BTError(
                    f"叶子 {node.name!r} 返回了非法状态: {out!r}")
            return out
        if isinstance(out, bool) or not isinstance(out, (int, float)):
            raise BTError(
                f"叶子 {node.name!r} 的回调必须返回状态字符串或数值")
        # 数值结果写入黑板（产生版本号），叶子按 success 处理
        self.set(f"{node.name}.value", float(out))
        return SUCCESS

    def _tick_sequence(self, node):
        kids = node.children
        i = self._index.get(node.name, 0)
        while i < len(kids):
            st = self._tick(type(self)._registry[kids[i]])
            if st == RUNNING:
                self._index[node.name] = i
                return RUNNING
            if st == FAILURE:
                self._reset_cursor(node.name)
                return FAILURE
            i += 1
        self._reset_cursor(node.name)
        return SUCCESS

    def _tick_selector(self, node):
        kids = node.children
        i = self._index.get(node.name, 0)
        while i < len(kids):
            st = self._tick(type(self)._registry[kids[i]])
            if st == RUNNING:
                self._index[node.name] = i
                return RUNNING
            if st == SUCCESS:
                self._reset_cursor(node.name)
                return SUCCESS
            i += 1
        self._reset_cursor(node.name)
        return FAILURE

    def _tick_parallel(self, node):
        stats = [self._tick(type(self)._registry[c]) for c in node.children]
        failures = stats.count(FAILURE)
        successes = stats.count(SUCCESS)
        n = len(node.children)
        if failures >= node.fails:
            self._reset_cursor(node.name)
            return FAILURE
        if successes == n:
            self._reset_cursor(node.name)
            return SUCCESS
        return RUNNING

    def _tick_decorator(self, node):
        child = type(self)._registry[node.children[0]]
        st = self._tick(child)
        policy = node.policy
        if policy == "identity":
            return st
        if policy == "invert":
            if st == SUCCESS:
                return FAILURE
            if st == FAILURE:
                return SUCCESS
            return RUNNING
        if policy == "repeat":
            if st == RUNNING:
                return RUNNING
            self._reset_cursor(child.name)
            return RUNNING
        if policy == "until_success":
            return SUCCESS if st == SUCCESS else RUNNING
        if policy == "until_failure":
            return FAILURE if st == FAILURE else RUNNING
        raise BTError(f"非法装饰器策略: {policy!r}")  # pragma: no cover

    # ------------------------------------------------------------------ 复位

    def _reset_cursor(self, name):
        """终态完成：只清游标，保留最近状态。"""
        self._index.pop(name, None)
        node = type(self)._registry.get(name)
        if node is not None:
            for c in node.children:
                self._reset_cursor(c)

    def _halt(self, name):
        """中断：清游标、状态与 watch 快照，整个子树回到未激活形态。"""
        self._index.pop(name, None)
        self._status.pop(name, None)
        self._snapshots.pop(name, None)
        node = type(self)._registry.get(name)
        if node is not None:
            for c in node.children:
                self._halt(c)
