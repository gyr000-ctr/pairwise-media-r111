"""questgraph 核心 API（初始未实现，仅标准库）。"""


class QuestGraph:
    def __init__(self,):
        """构造"""
        raise NotImplementedError

    def require(self, a, b):
        """前置"""
        raise NotImplementedError

    def exclude(self, a, b):
        """互斥"""
        raise NotImplementedError

    def layers(self):
        """分层"""
        raise NotImplementedError
