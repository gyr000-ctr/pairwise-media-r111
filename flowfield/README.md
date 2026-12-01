# flowfield

## 题面（可直接粘贴）

流场寻路（Dijkstra 积分场 + 方向量化）。约束：必须从目标点反向做 Dijkstra 得到积分场，任意格的最短代价与正向 Dijkstra 一致（≤1e-9）；流向量必须量化到 8 方向且与积分场下降方向一致（逐格可测）；不可达格积分值为 inf 且流向量为 0（≤1e-12）；阻挡格不参与松弛但仍可查询；10 万格不超过 700 ms；非法目标点与非法阻挡可区分报错。 工作目录为仓库内的 flowfield/。 验收：cd flowfield && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd flowfield && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：游戏开发
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
