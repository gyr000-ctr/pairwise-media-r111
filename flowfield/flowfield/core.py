"""flowfield 核心 API（初始未实现，仅标准库）。"""


class FlowField:
    def __init__(self, w, h, blocked):
        """构造"""
        raise NotImplementedError

    def build(self, goal):
        """建场"""
        raise NotImplementedError

    def flow(self, x, y):
        """流向量"""
        raise NotImplementedError
