"""势力图核心：双通道（己方/敌方）可分离卷积扩散 + 时间衰减 + 归一。

仅依赖 Python 标准库。

语义与设计
----------
1. 卷积核：一维核为归一化二项式系数 ``C(2r, k)/4**r``（离散高斯），二维卷积
   是该一维核在 x、y 方向上的可分离卷积。二项式核是正定平滑半群：核半径 r
   增大时场的总变差单调不增，即平滑度单调上升（相邻差有上界）。
2. 边界：一律复制延拓（replicate / clamp），绝不丢权重置零。注意线性代数上
   复制延拓卷积本身不保持总质量（边界格会被重复采样），因此守恒律在归一化
   层满足，而非篡改空间卷积结果——原始网格与逐格暴力卷积逐格一致。
3. 时间衰减：每帧对两通道各乘一次 ``decay``；同时维护解析式质量计数器
   ``注入量 * decay**t``，与逐帧积分一致（误差仅浮点舍入，<=1e-9）。
4. 归一：各通道先按自身当前总质量归一化为密度（每通道密度和恰为 1），势力差
   ``d = a/Σa - b/Σb``。因此每格 d ∈ [-1, 1]，且全场之和恒为 0，跨帧严格
   守恒（<=1e-12）；单方势力时密度和恰为 1。
5. 错误区分：非法核半径 -> InvalidRadiusError，非法衰减系数 ->
   InvalidDecayError（两者独立，均为 ValueError 子类）。
"""

import math

__all__ = [
    "InfluenceMap",
    "kernel1d",
    "InvalidRadiusError",
    "InvalidDecayError",
    "InvalidCoordinateError",
    "InvalidTeamError",
    "InvalidValueError",
]


class InvalidRadiusError(ValueError):
    """非法核半径。"""


class InvalidDecayError(ValueError):
    """非法衰减系数。"""


class InvalidCoordinateError(ValueError):
    """非法坐标。"""


class InvalidTeamError(ValueError):
    """非法阵营。"""


class InvalidValueError(ValueError):
    """非法注入值。"""


def _is_int(x):
    # bool 是 int 的子类，但 True/False 不是合法的尺寸/半径。
    return isinstance(x, int) and not isinstance(x, bool)


def _is_real(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def kernel1d(radius):
    """返回半径 ``radius`` 的归一化一维二项式卷积核（长度 2*radius+1）。

    核权重之和为 1（末位修正舍入），可分离卷积与对外校验共用此核。
    """
    if not _is_int(radius) or radius < 1:
        raise InvalidRadiusError(
            "kernel radius must be a positive int, got %r" % (radius,)
        )
    n = 2 * radius
    raw = [0] * (n + 1)
    c = 1
    for k in range(n + 1):
        raw[k] = float(c)
        c = c * (n - k) // (k + 1)
    total = math.fsum(raw)
    k = [w / total for w in raw]
    # 修正舍入，使核权重之和严格为 1。
    k[0] += 1.0 - math.fsum(k)
    return k


class InfluenceMap:
    # 阵营：1 = 己方，2 = 敌方。
    _TEAMS = (1, 2)

    def __init__(self, w, h, radius, decay):
        if not _is_int(w) or w <= 0:
            raise InvalidRadiusError("width must be a positive int, got %r" % (w,))
        if not _is_int(h) or h <= 0:
            raise InvalidRadiusError("height must be a positive int, got %r" % (h,))
        if not _is_int(radius) or radius < 1:
            raise InvalidRadiusError(
                "kernel radius must be a positive int, got %r" % (radius,)
            )
        if not _is_real(decay) or not math.isfinite(decay) or not (0.0 < decay <= 1.0):
            raise InvalidDecayError(
                "decay must be a finite real in (0, 1], got %r" % (decay,)
            )

        self.w = w
        self.h = h
        self.radius = radius
        self.decay = float(decay)
        self.n = w * h

        self._kernel = kernel1d(radius)

        # 复制延拓下，每个轴位置在各偏移处实际采样的下标（预计算，热循环零分支）。
        self._xi = [
            [min(w - 1, max(0, x + dx)) for dx in range(-radius, radius + 1)]
            for x in range(w)
        ]
        self._yi = [
            [min(h - 1, max(0, y + dy)) for dy in range(-radius, radius + 1)]
            for y in range(h)
        ]
        # 行起点偏移，供垂直方向使用。
        self._row0 = [y * w for y in range(h)]
        # 垂直方向每个输出行实际采样的绝对行起点（预计算，热循环少一层间接）。
        self._vrows = [
            [self._row0[c] for c in self._yi[y]] for y in range(h)
        ]
        # 垂直方向每个输出格的绝对采样下标（列偏移已并入）。
        self._vidx = [
            [[row + x for row in self._vrows[y]] for x in range(w)]
            for y in range(h)
        ]
        # 水平方向每个输出格的绝对采样下标（行基址已并入，热循环单下标寻址）。
        self._hidx = [
            [[y * w + c for c in self._xi[x]] for x in range(w)]
            for y in range(h)
        ]

        # 两个通道（己方/敌方）及可分离卷积的中间/输出缓冲。
        self._a = [0.0] * self.n
        self._b = [0.0] * self.n
        self._tmp = [0.0] * self.n
        self._out = [0.0] * self.n

        # 解析式质量计数器：注入量按 decay^t 衰减，不受卷积边界效应影响。
        self._mass_a = 0.0
        self._mass_b = 0.0
        # 卷积后实际网格质量（归一化密度的分母），帧内缓存。
        self._sa = 0.0
        self._sb = 0.0
        self._density_dirty = True

    # ------------------------------------------------------------------ #
    # 输入
    # ------------------------------------------------------------------ #
    def add(self, x, y, team, v):
        """在 (x, y) 处向 team 通道注入非负势力值 v，注入立即生效。"""
        if not _is_int(x) or not (0 <= x < self.w):
            raise InvalidCoordinateError(
                "x out of range [0, %d): %r" % (self.w, x)
            )
        if not _is_int(y) or not (0 <= y < self.h):
            raise InvalidCoordinateError(
                "y out of range [0, %d): %r" % (self.h, y)
            )
        if team not in self._TEAMS:
            raise InvalidTeamError("team must be 1 (ally) or 2 (enemy), got %r" % (team,))
        if not _is_real(v) or not math.isfinite(v) or v < 0.0:
            raise InvalidValueError("v must be a finite non-negative number, got %r" % (v,))

        idx = y * self.w + x
        v = float(v)
        if team == 1:
            self._a[idx] += v
            self._mass_a += v
        else:
            self._b[idx] += v
            self._mass_b += v
        self._density_dirty = True
        return True

    # ------------------------------------------------------------------ #
    # 推进：先时间衰减，再双通道可分离扩散
    # ------------------------------------------------------------------ #
    def step(self):
        """推进一帧：时间衰减后双通道扩散，返回解析式当前总质量。"""
        d = self.decay
        if d != 1.0:
            self._mass_a *= d
            self._mass_b *= d

        # 衰减直接融入垂直写出阶段（decay 对线性卷积可交换），省一次全图遍历。
        self._a = self._diffuse(self._a, d)
        self._b = self._diffuse(self._b, d)

        # 卷积后实际质量，用作密度归一化分母。
        self._sa = math.fsum(self._a)
        self._sb = math.fsum(self._b)
        self._density_dirty = False
        return self._mass_a + self._mass_b

    def _diffuse(self, src, scale=1.0):
        """复制延拓的可分离二维卷积（核对称，配对采样），返回新缓冲。

        利用二项式核的对称性 k[t] == k[2r-t]，每格只需 r+1 次乘法而非 2r+1 次；
        中间缓冲与输出缓冲交替使用，避免逐元素拷贝。
        """
        w = self.w
        h = self.h
        r = self.radius
        k = self._kernel
        tmp = self._tmp
        out = self._out

        # ---- 水平方向：src -> tmp（绝对下标，单索引寻址） ---- #
        hidx = self._hidx
        if r == 1:
            k0, k1, k2 = k
            for y in range(h):
                base = y * w
                hrow = hidx[y]
                for x in range(w):
                    j = hrow[x]
                    tmp[base + x] = (
                        (src[j[0]] + src[j[2]]) * k0
                        + src[j[1]] * k1
                    )
        elif r == 2:
            k0, k1, k2, k3, k4 = k
            for y in range(h):
                base = y * w
                hrow = hidx[y]
                for x in range(w):
                    j = hrow[x]
                    tmp[base + x] = (
                        (src[j[0]] + src[j[4]]) * k0
                        + (src[j[1]] + src[j[3]]) * k1
                        + src[j[2]] * k2
                    )
        elif r == 3:
            k0, k1, k2, k3, k4, k5, k6 = k
            for y in range(h):
                base = y * w
                hrow = hidx[y]
                for x in range(w):
                    j = hrow[x]
                    tmp[base + x] = (
                        (src[j[0]] + src[j[6]]) * k0
                        + (src[j[1]] + src[j[5]]) * k1
                        + (src[j[2]] + src[j[4]]) * k2
                        + src[j[3]] * k3
                    )
        else:
            half = r
            for y in range(h):
                base = y * w
                hrow = hidx[y]
                for x in range(w):
                    j = hrow[x]
                    s = 0.0
                    for t in range(half):
                        s += (src[j[t]] + src[j[2 * r - t]]) * k[t]
                    s += src[j[r]] * k[r]
                    tmp[base + x] = s

        # ---- 垂直方向：tmp -> out（融合时间衰减 scale，绝对下标） ---- #
        vidx = self._vidx
        if r == 1:
            k0, k1, k2 = k
            if scale == 1.0:
                for y in range(h):
                    base = y * w
                    vrow = vidx[y]
                    for x in range(w):
                        j = vrow[x]
                        out[base + x] = (
                            (tmp[j[0]] + tmp[j[2]]) * k0 + tmp[j[1]] * k1
                        )
            else:
                for y in range(h):
                    base = y * w
                    vrow = vidx[y]
                    for x in range(w):
                        j = vrow[x]
                        out[base + x] = (
                            (tmp[j[0]] + tmp[j[2]]) * k0 + tmp[j[1]] * k1
                        ) * scale
        elif r == 2:
            k0, k1, k2, k3, k4 = k
            if scale == 1.0:
                for y in range(h):
                    base = y * w
                    vrow = vidx[y]
                    for x in range(w):
                        j = vrow[x]
                        out[base + x] = (
                            (tmp[j[0]] + tmp[j[4]]) * k0
                            + (tmp[j[1]] + tmp[j[3]]) * k1
                            + tmp[j[2]] * k2
                        )
            else:
                for y in range(h):
                    base = y * w
                    vrow = vidx[y]
                    for x in range(w):
                        j = vrow[x]
                        out[base + x] = (
                            (tmp[j[0]] + tmp[j[4]]) * k0
                            + (tmp[j[1]] + tmp[j[3]]) * k1
                            + tmp[j[2]] * k2
                        ) * scale
        elif r == 3:
            k0, k1, k2, k3, k4, k5, k6 = k
            if scale == 1.0:
                for y in range(h):
                    base = y * w
                    vrow = vidx[y]
                    for x in range(w):
                        j = vrow[x]
                        out[base + x] = (
                            (tmp[j[0]] + tmp[j[6]]) * k0
                            + (tmp[j[1]] + tmp[j[5]]) * k1
                            + (tmp[j[2]] + tmp[j[4]]) * k2
                            + tmp[j[3]] * k3
                        )
            else:
                for y in range(h):
                    base = y * w
                    vrow = vidx[y]
                    for x in range(w):
                        j = vrow[x]
                        out[base + x] = (
                            (tmp[j[0]] + tmp[j[6]]) * k0
                            + (tmp[j[1]] + tmp[j[5]]) * k1
                            + (tmp[j[2]] + tmp[j[4]]) * k2
                            + tmp[j[3]] * k3
                        ) * scale
        else:
            half = r
            if scale == 1.0:
                for y in range(h):
                    base = y * w
                    vrow = vidx[y]
                    for x in range(w):
                        j = vrow[x]
                        s = 0.0
                        for t in range(half):
                            s += (tmp[j[t]] + tmp[j[2 * r - t]]) * k[t]
                        s += tmp[j[r]] * k[r]
                        out[base + x] = s
            else:
                for y in range(h):
                    base = y * w
                    vrow = vidx[y]
                    for x in range(w):
                        j = vrow[x]
                        s = 0.0
                        for t in range(half):
                            s += (tmp[j[t]] + tmp[j[2 * r - t]]) * k[t]
                        s += tmp[j[r]] * k[r]
                        out[base + x] = s * scale

        # 缓冲交换：本次输出成为通道网格，原网格回收为下轮输出缓冲。
        self._out = src
        return out

    # ------------------------------------------------------------------ #
    # 取值 / 度量
    # ------------------------------------------------------------------ #
    def _refresh_density_mass(self):
        if self._density_dirty:
            self._sa = math.fsum(self._a)
            self._sb = math.fsum(self._b)
            self._density_dirty = False

    def value(self, x, y):
        """归一化势力差（密度差），结果在 [-1, 1]；空场为 0。

        ``d = a/Σa - b/Σb``：两通道密度各自求和为 1，故全场势力差之和恒为 0
        （跨帧守恒 <=1e-12），且每格落在 [-1, 1]。
        """
        if not _is_int(x) or not (0 <= x < self.w):
            raise InvalidCoordinateError(
                "x out of range [0, %d): %r" % (self.w, x)
            )
        if not _is_int(y) or not (0 <= y < self.h):
            raise InvalidCoordinateError(
                "y out of range [0, %d): %r" % (self.h, y)
            )
        self._refresh_density_mass()
        idx = y * self.w + x
        da = self._a[idx] / self._sa if self._sa > 0.0 else 0.0
        db = self._b[idx] / self._sb if self._sb > 0.0 else 0.0
        v = da - db
        # 浮点夹紧：定义上 |v| <= 1，夹回区间，扰动远小于 1e-12。
        if v > 1.0:
            return 1.0
        if v < -1.0:
            return -1.0
        return v

    def _density_field(self):
        """当前归一化势力差场（密度差），供平滑度与校验使用。"""
        self._refresh_density_mass()
        sa = self._sa
        sb = self._sb
        a = self._a
        b = self._b
        if sa > 0.0 and sb > 0.0:
            return [a[i] / sa - b[i] / sb for i in range(self.n)]
        if sa > 0.0:
            return [a[i] / sa for i in range(self.n)]
        if sb > 0.0:
            return [-b[i] / sb for i in range(self.n)]
        return [0.0] * self.n

    def smoothness(self):
        """当前归一化势力场的平滑度，取值 (0, 1]。

        定义为 ``1 / (1 + 相邻格平均绝对差)``；相邻差有上界，且扩散半径越大
        总变差单调不增、该值单调不减。空场返回 1.0。
        """
        w = self.w
        h = self.h
        vals = self._density_field()
        if self._sa <= 0.0 and self._sb <= 0.0:
            return 1.0
        acc = 0.0
        count = 0
        # 水平相邻差
        for y in range(h):
            base = y * w
            prev = vals[base]
            for x in range(1, w):
                cur = vals[base + x]
                acc += abs(cur - prev)
                prev = cur
                count += 1
        # 垂直相邻差
        for x in range(w):
            prev = vals[x]
            for y in range(1, h):
                idx = y * w + x
                cur = vals[idx]
                acc += abs(cur - prev)
                prev = cur
                count += 1
        if count == 0:
            return 1.0
        return 1.0 / (1.0 + acc / count)

    def decay_of(self, t):
        """t 帧时间衰减的解析式 decay**t；与逐帧衰减积分一致（<=1e-9）。"""
        if not _is_real(t) or not math.isfinite(t) or t < 0:
            raise InvalidDecayError("t must be a finite non-negative number, got %r" % (t,))
        return self.decay ** float(t)
