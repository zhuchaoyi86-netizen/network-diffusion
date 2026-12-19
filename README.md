# 互动网络中的 AI 使用经验扩散

同样的传播与退出概率下，真实问答网络与随机网络能维持多大比例的活跃节点？

在 β = γ = 0.20 时，Stack Overflow 互动网络最大连通分量的末期平均活跃比例为 **41.55%**，同规模、匹配期望平均度的 Erdős–Rényi 随机网络为 **38.46%**，相差 **3.10 个百分点**（按未舍入值计算）。

**起点的影响会持续多久？** 新增的 [实验四](SEEDING.md) 对比三种初始节点选择，完成 1,500 次配对设计下的仿真。β = 0.04 时，选择连接数最高的 40 个节点，100 次中有 3 次扩散消失，随机选择时有 27 次。β = 0.20 时，起点差异主要体现在前期。

![不同起点的扩散结果](reference/seeding/outcomes.png)

## 网络结构对照

![真实网络与随机网络的活跃比例曲线](reference/comparison.png)

## 如何解读

- 原始项目通过 Stack Exchange API 筛选 2023 年 1 月至 2026 年 12 月初的 AI 相关问答。完整互动图有 6,939 个节点、5,451 条边。这里从最大连通分量开始，提供重新编号后的 2,407 个节点和 2,549 条无向边。未附原帖、账号或编号映射。图结构仍可能被关联识别。
- SIS 模型每步同步更新。若有 m 个活跃邻居，非活跃节点转为活跃的概率为 1 − (1 − β)ᵐ，活跃节点以 γ 退出。初始随机激活 40 个节点，记录 200 步，取最后 50 步均值，每组重复 50 次。
- [传播概率扫描](reference/exp1_summary.csv)固定 γ，[退出概率扫描](reference/exp2_summary.csv)固定 β。[网络对照](reference/exp3_summary.csv)每次重新生成 ER 图，允许存在孤立节点。连通性也可能影响差异，无法单独归因于某种结构特征。
- 活跃状态是模型设定。上述结果不能估算真实用户采用率或证明因果关系。

## 复现

在项目根目录使用 Python 3.14，以下命令适用于 macOS 或 Linux。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python scripts/sis.py --single
python scripts/sis.py
python -m scripts.seeding
python -m scripts.verify
```

主种子为 20261203。完整实验生成逐次记录、均值曲线和汇总表，参数保存在 `config/sis_params.json`。最后一步检查三张原实验汇总表、新实验汇总表及 1,500 行逐次结果。通过时输出五行 OK。数值比较允许极小的浮点误差。

重绘新增图表时运行 `python -m pip install -r requirements-plot.txt` 和 `python -m scripts.plot_seeding`。绘图脚本从存档汇总表读取数据。

## 独立练习

[防护策略实验](lab/protection.py)需另装 matplotlib，在 lab 目录自行提供有权使用的 0_new_facebook.txt 双列边表，再运行 python protection.py。保留课程原值 γ = 8.5，默认模式会截断到 1，意味着每步所有旧感染者恢复。请先核实单位。该练习不参与上面的研究结论。
