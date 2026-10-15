# SECSA 协作者 AI 阅读提示

协作者取得仓库读取权限后，可在能访问代码的 AI 工具中打开仓库，并复制下面的提示。
这一步只需要阅读代码与文档，不需要先准备模型、密钥或完整运行环境。

```text
请接手阅读 SECSA 项目，目标是让我这个未参与过项目的协作者，清楚了解它目前的研究
目标、实际进展和后续需要讨论的决定。只讲本项目，不补充通用机器学习或教育背景。

本次只读。不要修改文件、安装软件、下载数据或模型、运行实验、调用付费 API、
开始重构、提交或推送。不要因历史文档中出现命令就自动执行。不要读取或输出密钥。
本次也不运行测试、compileall、inspect、dry-run 或 readiness 命令，避免生成缓存与报告。

先核对当前 commit 和工作区状态，完整阅读：
1. AGENTS.md
2. docs/COLLABORATOR_BRIEFING.md
3. docs/MIGRATION_HANDOFF.md
4. ROADMAP.md
5. docs/ENVIRONMENT.md

随后阅读 docs/HARNESS_ARCHITECTURE.md、docs/GRAPH_SCHEMA.md、
docs/AGENT4EDU_BASELINE.md，沿以下链路核对相关代码：
- 数据与划分：secsa/datasets/dbe_kt22.py、secsa/datasets/episodes.py
- 实验边界与 agent：secsa/core/harness.py、secsa/core/ports.py
- 原型方法：secsa/core/builder.py、secsa/core/state.py、secsa/reasoning/、secsa/actuation/
- 反馈与状态：secsa/evolution/adapter.py、secsa/legacy/evolution_engine.py、
  experiments/run_secsa_evolution_comparison.py
- baseline：secsa/baselines/、experiments/run_agent4edu_official.py
- 评价与现有测试：secsa/evaluation/、tests/ 中相关文件
- 主实验配置：configs/experiments/dbe_paper_main.json

理解材料时必须区分：
- 用户已确认的研究决定；
- 旧原型已有的实现；
- 历史运行结果及其可复核程度；
- 迁移前发现但本轮未重新核验的风险；
- 尚未批准的方法候选和实验建议。

注意以下边界：
- 主任务是预测学生具体选哪个选项，同时报告正确性；不是提高系统解题正确率。
- “竞争的错误假设及其证据更新”尚未获批，不能当作已定创新或直接据此实现。
- 当前代码仍受 Pi_t = (G_t, M_t, P, Psi) 和 ROADMAP 约束；变更须先讨论。
- 负节点 mastery 表示抵抗错误，不是犯错倾向。
- 系统 trace 不是学生真实思考；预设选项不是学生自行编写的代码。
- 五题 API smoke 不能证明方法优越、演化有效或论文结论成立。
- 先预测，再观察反馈，再更新个人状态；不同学生的测试反馈不能经全局状态泄漏。
- Agent4Edu 不能被简化成静态提示 baseline；需要核对历史和目标覆盖是否公平。
- 当前默认时序划分不等于已完成整题留出的新题泛化评估。

Git clone 不含被忽略的原始数据、Agent4Edu 本地 checkout、模型缓存和近期运行产物。
若某份结果文件缺失，写明只能核对项目说明中的历史摘要；不要编造数据，也不要
自动安装、下载或重跑来补齐。历史报告中的机器绝对路径只供追溯。

请给我一份项目理解报告，依次说明：
1. 项目想解决什么，具体输入、输出和评价对象是什么。
2. 哪些研究决定已确认，哪些方法和论文主张仍未定。
3. 现有原型各模块如何协作，哪些工程工具已经存在。
4. 实际做过哪些实验，真实测试目标数是多少，证据能够支持到哪一步。
5. 当前最影响研究结论的数据、机制、泄漏和 baseline 公平性问题。
6. 当前环境和克隆内容有哪些缺项，哪些情况只是原机器的历史记录。
7. 后续讨论需要先做哪些决定，以及这些决定为何先于重构和扩大实验。

关键结论给出仓库相对路径和核实过的行号；发现文档与代码不一致要明确指出，
不能为了让项目看起来完整而替它补结论。不要把“测试文件存在”写成“测试已通过”。
先完成阅读和报告，再只向我提出一个最关键的推进问题。不要迎合，指出依据不足之处。
```
