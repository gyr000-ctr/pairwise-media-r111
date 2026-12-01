"""influencemap 核心 API（初始未实现，仅标准库）。"""


class InfluenceMap:
    def __init__(self, w, h, radius, decay):
        """构造"""
        raise NotImplementedError

    def add(self, x, y, team, v):
        """注入"""
        raise NotImplementedError

    def step(self):
        """推进"""
        raise NotImplementedError

    def value(self, x, y):
        """取值"""
        raise NotImplementedError
