"""goap 核心 API（初始未实现，仅标准库）。"""


class Goap:
    def __init__(self,):
        """构造"""
        raise NotImplementedError

    def action(self, name, pre, eff, cost):
        """加动作"""
        raise NotImplementedError

    def plan(self, start, goal):
        """规划"""
        raise NotImplementedError
