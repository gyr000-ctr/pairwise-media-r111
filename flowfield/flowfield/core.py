"""flowfield 核心 API：目标点反向 Dijkstra 积分场 + 8 方向量化流向量。

仅使用 Python 标准库。

约定：
- 8 邻接网格，直边代价 1.0，斜边代价 sqrt(2)，图无向，故反向 Dijkstra
  与正向 Dijkstra 的最短代价完全一致。
- 阻挡格不参与松弛（不可作为中继、不可被穿过），但仍可查询，查询结果为
  代价 inf、流向量 (0, 0)。
- 流向量在积分场算完后独立选取：取 8 邻居中积分值最小者的方向，量化为
  8 个单位向量之一，固定方向顺序打破平局，必然指向积分值严格更小的邻居。
- 不可达格 / 阻挡格 / 越界查询：代价 inf，流向量 (0, 0)。
"""

import heapq
import math

__all__ = [
    "FlowField",
    "FlowFieldError",
    "InvalidGoalError",
    "InvalidBlockedError",
]

# 斜边代价与对角单位向量分量
_D2 = math.sqrt(2.0)
_DI = math.sqrt(2.0) / 2.0


class FlowFieldError(ValueError):
    """flowfield 参数错误基类（仍是 ValueError）。"""


class InvalidGoalError(FlowFieldError):
    """非法目标点：坐标越界或落在阻挡格上。"""


class InvalidBlockedError(FlowFieldError):
    """非法阻挡格：坐标越界或坐标格式错误。"""


def _is_int(v):
    # 显式排除 bool 之外的非整型输入
    return isinstance(v, int) and not isinstance(v, bool)


class FlowField:
    def __init__(self, w, h, blocked):
        if not (_is_int(w) and _is_int(h)) or w <= 0 or h <= 0:
            raise ValueError(
                "grid size must be positive integers, got %r x %r" % (w, h)
            )

        self._w = w
        self._h = h
        # 外围填充一圈阻挡格，邻居扫描时无需再做边界判断
        stride = w + 2
        self._stride = stride
        n = (h + 2) * stride
        self._n = n

        block = bytearray(n)
        for x in range(stride):
            block[x] = 1
            block[(h + 1) * stride + x] = 1
        row_start = 0
        right_col = w + 1
        for _y in range(h + 2):
            block[row_start] = 1
            block[row_start + right_col] = 1
            row_start += stride

        if blocked is not None:
            for cell in blocked:
                try:
                    bx, by = cell
                except (TypeError, ValueError) as exc:
                    raise InvalidBlockedError(
                        "blocked cell must be an (x, y) pair, got %r" % (cell,)
                    ) from exc
                if not (
                    _is_int(bx)
                    and _is_int(by)
                    and 0 <= bx < w
                    and 0 <= by < h
                ):
                    raise InvalidBlockedError(
                        "blocked cell out of bounds: %r" % (cell,)
                    )
                block[(by + 1) * stride + (bx + 1)] = 1
        self._block = block

        # (内部索引偏移 u->v, 边代价, 流向量 u->v 的 x/y 分量)
        # 流向量在松弛后按最小代价邻居独立选取，方向即 u 指向该邻居
        self._neighbors = (
            (-stride - 1, _D2, -_DI, -_DI),
            (-stride,     1.0,  0.0, -1.0),
            (-stride + 1, _D2,  _DI, -_DI),
            (-1,          1.0, -1.0,  0.0),
            (1,           1.0,  1.0,  0.0),
            (stride - 1,  _D2, -_DI,  _DI),
            (stride,      1.0,  0.0,  1.0),
            (stride + 1,  _D2,  _DI,  _DI),
        )

        self._dist = None
        self._flow_x = None
        self._flow_y = None

    # ------------------------------------------------------------------
    # 建场
    # ------------------------------------------------------------------
    def build(self, goal):
        """从目标点反向执行 Dijkstra，返回行优先的积分场（list[float]）。"""
        w, h, stride = self._w, self._h, self._stride
        try:
            gx, gy = goal
        except (TypeError, ValueError) as exc:
            raise InvalidGoalError(
                "goal must be an (x, y) pair, got %r" % (goal,)
            ) from exc
        if not (_is_int(gx) and _is_int(gy) and 0 <= gx < w and 0 <= gy < h):
            raise InvalidGoalError("goal out of bounds: %r" % (goal,))

        start = (gy + 1) * stride + (gx + 1)
        if self._block[start]:
            raise InvalidGoalError("goal lies on a blocked cell: %r" % (goal,))

        n = self._n
        inf = math.inf
        block = self._block
        neighbors = self._neighbors

        dist = [inf] * n
        flow_x = [0.0] * n
        flow_y = [0.0] * n
        dist[start] = 0.0

        heap = [(0.0, start)]
        pop = heapq.heappop
        push = heapq.heappush

        while heap:
            d, u = pop(heap)
            if d != dist[u]:
                # 过期的堆条目
                continue
            for offset, weight, _vx, _vy in neighbors:
                v = u + offset
                if block[v]:
                    continue
                nd = d + weight
                if nd < dist[v]:
                    dist[v] = nd
                    push(heap, (nd, v))

        # 积分场完成后独立选取流向量：8 邻居中代价最小者，
        # 按固定方向顺序打破平局，保证结果确定且与下降方向严格一致。
        for u in range(n):
            du = dist[u]
            if du == inf or du == 0.0 or block[u]:
                continue
            best_d = inf
            best_off = None
            best_vx = best_vy = 0.0
            for offset, _weight, vx, vy in neighbors:
                v = u + offset
                dv = dist[v]
                if dv < best_d:
                    best_d = dv
                    best_off = offset
                    best_vx, best_vy = vx, vy
            # 可达格必然存在代价严格更小的可达邻居
            if best_off is not None and best_d < du:
                flow_x[u] = best_vx
                flow_y[u] = best_vy

        self._dist = dist
        self._flow_x = flow_x
        self._flow_y = flow_y

        # 返回去掉外围填充后的逻辑网格（行优先），拷贝一份避免外部改写内部状态
        result = []
        extend = result.extend
        for y in range(1, h + 1):
            base = y * stride + 1
            extend(dist[base:base + w])
        return result

    # ------------------------------------------------------------------
    # 查询
    # ------------------------------------------------------------------
    def _ensure_built(self):
        """未显式建场时惰性建场，默认目标点 (0, 0)。

        默认目标点不可用（阻挡等）时保持未建场，查询回退为 inf / 零向量。
        """
        if self._dist is None:
            if not self._block[self._stride + 1]:
                self.build((0, 0))

    def _index(self, x, y):
        if (
            _is_int(x)
            and _is_int(y)
            and 0 <= x < self._w
            and 0 <= y < self._h
        ):
            return (y + 1) * self._stride + (x + 1)
        return -1

    def cost(self, x, y):
        """返回格点最短代价；阻挡/不可达/越界/未建场一律返回 inf。"""
        self._ensure_built()
        if self._dist is None:
            return math.inf
        idx = self._index(x, y)
        if idx < 0:
            return math.inf
        return self._dist[idx]

    def flow(self, x, y):
        """返回量化到 8 方向的流向量单位向量；无方向处为 (0.0, 0.0)。"""
        self._ensure_built()
        if self._dist is None:
            return (0.0, 0.0)
        idx = self._index(x, y)
        if idx < 0:
            return (0.0, 0.0)
        return (self._flow_x[idx], self._flow_y[idx])

    def direction_count(self):
        """流向量量化方向数（含零向量语义外的 8 个移动方向）。"""
        return 8
