"""behaviortree 核心 API（初始未实现，仅标准库）。"""


class BehaviorTree:
    def __init__(self,):
        """构造"""
        raise NotImplementedError

    def add(self, name, kind, children, fails):
        """加节点"""
        raise NotImplementedError

    def tick(self, name):
        """推进"""
        raise NotImplementedError

    def set(self, key, value):
        """写黑板"""
        raise NotImplementedError
