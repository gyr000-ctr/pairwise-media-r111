# questgraph

## 题面（可直接粘贴）

任务图（并查集 + 拓扑分层 + 互斥约束）。约束：必须用并查集维护任务连通组，连通分量数与暴力 BFS 一致（≤1e-12）；拓扑分层必须给出每任务的最小层号且与最长依赖链一致（≤1e-12）；互斥约束必须用二分图染色检验，不可满足时报出冲突对（可测）；环检测必须报出参与节点；1 万节点不超过 600 ms；非法边（自环）可区分报错。 工作目录为仓库内的 questgraph/。 验收：cd questgraph && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd questgraph && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：游戏开发
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
