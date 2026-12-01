# behaviortree

## 题面（可直接粘贴）

行为树（黑板 + 组合节点 + 中断）。约束：必须实现选择/序列/并行/装饰四类组合节点，执行结果与逐节点递归模拟逐项一致（≤1e-12）；Running 状态必须可恢复——同一帧中断后下一帧续跑位置不变（可测）；并行节点必须按失败阈值策略聚合，且失败阈值可达；黑板读写必须产生版本号，版本变化触发中断的条件可测；1 万次 tick 不超过 500 ms；非法节点类型与非法失败阈值可区分报错。 工作目录为仓库内的 behaviortree/。 验收：cd behaviortree && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd behaviortree && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：游戏开发
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
