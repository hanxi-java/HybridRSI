# HybridRSI

## 用 EvoInfer 适应度选择下一代推理实现

从 [可运行计划](examples/evoinfer.json) 开始。将配套 HybridInfer 工作树与本仓库并排放置，在装有 PyTorch 的环境中运行。以下示例使用固定种子的本地解码器和两份公开的合成输入，验证流程。正式验收请另备未向提案方公开的留出集。

```bash
OMP_NUM_THREADS=1 python -m hybridrsi optimize examples/evoinfer.json
python -m hybridrsi history examples/.hybridrsi
# 把新候选追加到 candidates，保留上一轮的获胜任务
OMP_NUM_THREADS=1 python -m hybridrsi optimize examples/evoinfer.json --resume
```

计划中的 `fitness.strategy="evoinfer"` 启用这一流程。每个候选是完整的引擎工作树和运行参数。通过时立即成为下个候选的父版本，失败时保留原父版本。只更新实验谱系中的推荐实现，线上服务和模型权重保持原状。未配置 `fitness` 的计划继续使用原有精确摘要与 TPOT 流程。

### 输入与参考实现

- `fitness.dev`、`fitness.holdout` 是相对计划文件的 JSON 路径。每项给出非空的 `prompt` ID 列表与 `max_tokens >= 2`，两个集合不能重叠。每对请求给提示增加一个随机 token，A、B 使用相同输入。只允许固定长度贪心生成、B1、已确认的零缓存命中。
- `fitness.reference.cwd` 指向冻结的 HybridInfer。示例只比较参数，故可共用只读源码。比较实现变更时分别指定各任务的 `cwd`，固定依赖、设备、精度、权重与拓扑，并在评测期间保持工作树不变。每个计时臂和参考打分使用独立进程。仅在可信环境执行已审核的本地代码，Python 隔离模式不提供系统级沙箱。使用独立权限保护参考、计划、原始轨迹和实验目录，避免将留出集或明细提供给提案方。
- 本地可调 `knobs.prefill_chunk` 与 `packed_decode`。换成昇腾可将示例中 `scenario.device` 改为 `npu:0`，在容器外确认设备空闲并固定可见卡。正式 GLM 实验将 `scenario.model` 改为 `glm54`，`scenario.config` 放入下文生成的完整配置对象，`scenario.device` 与配置一致。任务的 `knobs` 改成 `{"max_num_batched_tokens":4096}` 与 `{"max_num_batched_tokens":8192}`，或在已有 MTP1 设置下比较 `draft_enforce_eager`。为随机前缀与打分器共预留两个上下文位置。参考侧关闭 MTP，用同一检查点和原始 prompt logprobs。需要后端支持该功能。多节点实验需为每次冷启动配套启动对应副节点，本命令只管理控制节点。

### 判据和证据

1. 冻结参考按候选前缀计算每个输出的 `max(logits) - logits[token]`。分别检查父版本与候选。默认 `fitness.gate` 使用 `tau=0.5`、`hard=1.0`，近似平局 `(0,tau]` 占比至多 2%，轻度违规 `(tau,hard]` 至多 0.1%，更大差距一票否决。相同轨迹只回放一次，计数保留全部正式重复。阈值来自 EvoInfer 的原始场景，新模型需用合法变动与已知错误样本复核。
2. 对每个父版本先做 `aa_pairs` 对零实验，默认 14 对，示例用 3 对。随后每对都在同一设备先测当前父版本再测候选。每臂每个输入默认预热 1 次、正式 3 次。用两次单 token 请求夹住正式调用，外部计时取全程减去较短的预填充估计为解码时间。按总输出数 / 总耗时计算端到端吞吐，解码吞吐每请求扣除首 token。交付包另用于复算 TPOT 和 P95。拒绝不完整轨迹、重复计时、超出外部时钟或非正解码时间。
3. 每对增益为候选吞吐 / 本对父版吞吐 − 1。分别按划分与指标估计零实验均值和样本标准差 σ。本实现额外计入固定顺序的偏移，门槛取 `max(min_gain, |零实验均值| + 2σ)`，默认下限 3%。初测至少 3 对。对所有均值同时加减对应的 `σ/√n` 后，若晋级结果会变化，最多追加 `fitness.extra_pairs` 对（默认 2），达到上限用实测均值决策。
4. 任一指标回退超过其门槛则拒绝。两个划分各至少一项主指标严格越过门槛才可能晋级，默认 `primary=["decode","e2e"]`。两个划分都超过 0.5% 但未达门槛的改动标记 `pooled` 供后续组合。另逐输入检查 P95 中位数增长（默认最多 5%，示例为 25%）和可选的 `max_p95_ms`、`max_tpot_ms`。只有 `accepted` 可晋级。

查看每个 `decision-*.json` 的 `parent`、`null_pairs`、`noise`、`measurements`、`correctness`、`slo_failures` 与 `verdict`。编号子目录保存各臂输入、原始交付和参考差距。正常拒绝仍可完成实验，执行错误会返回非零退出码。续跑验证可信计划、源码摘要、输入和协议。运行 `python -m unittest discover -s tests -p "test_evoinfer.py" -v` 验证边界与连续晋级。

依据 [EvoInfer §3.2](https://doi.org/10.5281/zenodo.24654080)、[gate v2](https://github.com/yangforever17/EvoInfer/blob/fd2d612b1a2da66dd58e5ded8396a7453b4c340c/framework/evo/judge_gate.py) 和 [序贯决策](https://github.com/yangforever17/EvoInfer/blob/fd2d612b1a2da66dd58e5ded8396a7453b4c340c/orchestrator.py) 适配，见 [许可](LICENSE-EvoInfer)。

让 Coding Agent 主持优化时，优先使用 [模式 A](MODE_A.md)。运行 `python -m hybridrsi agent --help` 查看监控、补采、提交、复核和停止命令。Agent 需保持会话并持续读取反馈直到终态。

[DeepSeek TP8 反馈实验](RSI.md) 使用 campaign.py 采集设备计时，按热点和历史收益组合已编译的算子变体及流水深度。设置 RSI_AGENT=1 交由 Agent 决策，默认保留自动搜索。下方 optimize 命令用于静态计划。

HybridRSI 是推理引擎的开发与实验框架。从一个可运行的最小引擎起步，用本地进程验证策略更新、状态迁移和回退，再通过配对实验选择下一轮基线。框架使用 Python 3.10+ 标准库，硬件与模型依赖由具体引擎提供。

## 等待设备时继续优化

从 `python -m hybridrsi cycle examples/campaign.json --waiting` 开始。该命令只读本地文件，输出 CPU 工作清单、可比失败场景、各候选的下一步和知识来源。无需启动设备。实际运行时换成自己的实验计划，例如 `python -m hybridrsi cycle work/tiny/optimization.json --waiting`。用 `--history` 指定实验根目录，用 `--upstream` 指向已同步源码。

按[外环操作手册](hybridrsi/skills/outer-loop/SKILL.md)复现失败样例，核验知识适用条件，执行 CPU 测试并记录本轮变更。资源可用后按原有实验计划完成实测。复盘工具不会执行历史命令或替换基线。

## 从空目录跑通

在仓库根目录运行。也可先 `python -m pip install -e .` 并在其他目录调用。工作区目标必须是新路径。

```console
python -m hybridrsi init work/tiny
python -m hybridrsi smoke work/tiny
python -m hybridrsi optimize work/tiny/optimization.json
python -m hybridrsi history work/tiny/.hybridrsi
python -m hybridrsi cycle work/tiny/optimization.json --waiting
python -m hybridrsi optimize work/tiny/optimization.json --resume
```

使用 `timeline` 生成的 HTML、Markdown 和 CSV 会同时展示 TPOT、首 token 后的平均每轮耗时 ITL、逐 token 交付间隔分位数、每包有效输出数以及可选的投机接受率。输入格式与计时边界见[证据手册](hybridrsi/skills/evidence/SKILL.md)。

工作区包含 `adapter.py`、`bench.py`、`service.json`、`policy.py` 和 `optimization.json`。示例用小型整数输出层逐 token 贪心生成，对比稠密与预打包稀疏乘加。`smoke` 实际执行推理、策略更新与撤销、切换进程、回退原代，检查输出、前缀命中和进程身份。这个示例只证明工程流程。

## 导入 HybridInfer

将 [HybridInfer](https://github.com/HiC4Sh1e/HybridInfer) 放在同级目录，按其说明准备 PyTorch。下列操作复制 `hybridinfer/` 中的源文件与配置，并记下每个文件的 SHA-256。它不移动原仓库、不自动下载权重。原仓库变更后可创建新的工作区再次导入。

```console
python -m hybridrsi init work/boot --engine ../HybridInfer
python -m hybridrsi smoke work/boot
python -m hybridrsi optimize work/boot/optimization.json
python -m hybridrsi history work/boot/.hybridrsi
python -m hybridrsi serve --root work/boot
```

默认 CPU 计划执行 128 token 输入、batch 2、96% 目标前缀命中的重复序列。对比普通解码与 --packed。先做 4 对 A/A，再做 2 轮各 4 对独立 A/B。收益区间下界需超过 2% 与 A/A 绝对区间上界中的较大值，每轮及合并结果均需通过。旧计划默认不启用校准，设置 aa_pairs、cycles 开启。preflight 检查 CPU 实际计算，可加 --smi 检查管理接口。`serve` 按行读取本地 JSON。启动时先输出一条状态，随后可粘贴以下请求。

```jsonl
{"op":"infer","request":{"token_ids":[1,2,3],"max_new_tokens":4}}
{"op":"apply","path":"policy.py"}
{"op":"undo"}
{"op":"restart"}
{"op":"infer","request":{"token_ids":[1,2,3],"max_new_tokens":4}}
{"op":"rollback"}
{"op":"status"}
{"op":"exit"}
```

### 适配与恢复边界

`service.json` 指定工厂与配置，例如 `{"factory":"hybridinfer.adapter:create","config":{"device":"cpu"}}`。工厂接收字典，返回具备 `infer(dict)`、`health() -> True` 的对象。可选 `close()` 清理资源。迁移需要成对的 `export_state()` 和 `import_state(state)`。引擎负责 JSON 可序列化、版本与权重兼容检查。

| 操作 | 何时使用 | 结果与限制 |
| --- | --- | --- |
| `apply` / `undo` | 单文件请求策略 | 在同一进程执行 `selftest()` 后切换 `infer(engine, request)`。保留上个策略。任意全局副作用无法撤销。 |
| `restart` | 更换引擎实现或配置 | 拉起新进程，验证健康，在请求边界导出、导入并切换。默认保留旧进程。新进程使用默认策略。 |
| `rollback` | 已切换但需退回 | 默认将最新状态送回旧进程。`transfer:false` 保留切换前旧状态，放弃新代写入。 |

`restart` 可传 `spec`（`root`、`factory`、`config`），也可传 `probe`（`request` 与预期完整 `expected`）。探测在导入旧状态前执行。候选启动、校验或导入失败时保持原代。上一次备用代在准备下一次重启前释放，`keep_previous:false` 切换后释放旧代。`transfer:false` 可启动独立会话。进程超时会被停止，如有存活备用代可显式无迁移回退。

Python 接口支持一个线程准备候选、其他线程继续推理。快照切换会暂停新请求。标准输入命令按顺序执行。使用 `spawn` 时将入口放在 `if __name__ == "__main__":` 下。

```python
from hybridrsi import EngineSpec, Supervisor

if __name__ == "__main__":
    spec = EngineSpec("work/boot", "hybridinfer.adapter:create", {"device": "cpu"})
    with Supervisor(spec, timeout=120) as service:
        print(service.infer({"token_ids": [1, 2, 3], "max_new_tokens": 4}))
        print(service.restart())
        print(service.rollback())
```

仅加载审查过的本地代码和计划。工厂、策略及实验命令会以当前进程权限执行。控制面没有网络监听、身份认证、沙箱或分布式一致性协议。重启需要两份进程驻留和临时快照空间。大模型使用前评估内存、可迁移 KV 页及通信组共存条件。

## 昇腾验证

`python -m hybridrsi doctor` 仅读取 Python 包版本。先完成共享设备预约并确认逻辑设备映射，之后才执行以下命令。`--probe` 会在逻辑 0 号 NPU 上计算并同步。

```console
python -m hybridrsi doctor --probe
python -m hybridrsi optimize examples/hybridinfer-ascend.json
```

[昇腾示例计划](examples/hybridinfer-ascend.json) 直接从同级 HybridInfer 目录分别运行 eager 和图重放，覆盖 6K、16K、64K、128K、256K、512K 与 batch 2、4、8 的 18 组场景。K 取 1024，目标前缀命中 96%，逐 token 同步主机，候选必须观测到图重放。计划要求所有用例通过，并设置了每次运行超时。请按预约窗口调整矩阵、配对次数和超时。要使用已导入的快照，把两个 `cwd` 改成相对计划文件的 `../work/boot`。

该计划评估 HybridInfer 的小型本地模型。完整 TPOT41 模型、真实权重、多卡通信与生产负载需要独立证据。主机调度和分块传输会影响 TPOT，分块均摊值不代表逐 token 尾延迟。

### 复测逐 token 图重放和批次 KV 复用

从仓库根目录调用 [计划生成器](examples/decode_plans.py)。生成过程不使用设备，目标目录须为新路径。生成的 JSON 包含运行机器的本地路径，请留在工作区。可指定 `--length 524288` 单独复现一档长度。默认矩阵为 6 档长度和 1、2、4、8 四档批量。AgentX 路径指向 HybridInfer 提取的统计文件。

```console
python examples/decode_plans.py ../HybridInfer .hybridrsi/repeat --device npu:0
python examples/decode_plans.py ../HybridInfer .hybridrsi/chinese --case chinese
python examples/decode_plans.py ../HybridInfer .hybridrsi/agentx --case agentx --agentx ../upstream/AgentX/cases.json
```

确认已获得设备使用权，审查计划和代码，再按顺序运行。两个阶段分别比较普通执行与图重放、图重放与增加批次 KV 复用的图重放。每个阶段独立测量基线，固定 4 对进程，每进程预热 1 次并计时 3 次。逐次检查输出、命中与计时范围，拒绝没有实际重放的图。若要分卡执行，应为每个设备生成单独的输出目录和计划，按各自的基线比较。

```console
python -m hybridrsi optimize .hybridrsi/repeat/stage-0.json
python -m hybridrsi optimize .hybridrsi/repeat/stage-1.json
```

## 持续优化与验收

`optimization.json` 保存场景、门槛、基线和候选集。`cmd` 为参数列表，替换 `{python}` 和 `{output}`。`cwd` 相对计划目录，`env` 为环境覆盖，`sources` 可覆盖源码指纹的 glob 列表。默认包含普通目录下的 Python、Ascend C、C++ 和头文件。请单独记录权重、驱动、编译参数、固件和拓扑版本。敏感值通过进程环境传递，实验目录会存储完整计划与日志。

1. 为每个候选记录假设及变化。每对使用独立进程，按 AB、BA 交替顺序执行。至少三对，正式结论应按观测方差预设足够的重复次数。
2. 基准写 UTF-8 JSON，根字段含 `model`、`device`、`passed`、`accuracy`、`results`。每项包含 `case`、`length`、`batch_size`、`tokens`、`tpot_ms`、`p95_ms`、`prefix_hit_rate`、`output_digest`、`passed`、`accuracy`。正确率要求 1，计数和时延必须为正。不同计时范围、输入摘要、命中率、提交 token 或输出摘要会阻断推荐。提供的 dtype、种子、拓扑和预热设置也参与一致性检查。
3. 每个用例的收益为 `1 − 候选总 TPOT / 基线总 TPOT`。使用 2,000 次配对自助重采样，95% 区间下界必须高于 `min_gain`。p95 中位数增幅不得超过 `max_p95_growth`。`max_tpot_ms`、`max_p95_ms` 约束每轮绝对值，`min_prefix_hit` 限制实际命中率，`required` 固定完整用例集合。少量配对的区间只适合筛选。
4. 全部用例通过后，按最差场景收益选择推荐。没有合格候选时保留基线。命令失败或证据无效时返回非零状态，纯性能门槛未通过时仍正常归档。查看 `decisions`、`rejections` 和 `reason`。
5. 每次运行在 `.hybridrsi/<场景摘要>/<运行编号>/` 下保存计划、逐次日志、报告和决策。`--out` 可改根目录。`--resume` 仅在当前可信计划中找到同名、命令及源码摘要一致且门槛相同的方案时，沿用上次推荐。协议相同时跳过已测版本，没有新候选返回 no_new_candidate。需要主动复测可省略 --resume。没有自动修改部署。

## 推理报告与综合时间线

使用内置的[八节 Markdown 模板](hybridrsi/templates/timeline.md.tpl)和[离线交互模板](hybridrsi/templates/timeline.html.tpl)生成一份可复查的报告。以下示例假定两个仓库位于同级目录。

```bash
python -m hybridrsi timeline ../HybridInfer/benchmarks/ds41-timeline.jsonl.gz --baseline eager128 --extra ../HybridInfer/benchmarks/ds41-ablation.jsonl.gz --out results/prefill
```

打开 `results/prefill/index.html`，按场景比较方案，或展开全部场景。综合图仅使用正式轮次的算术平均。逐批视图保留独立参考、预热和诊断。配套生成 `report.md`、`mean-timeline.csv`、`matrix.csv` 和 `requests.csv`。纯解码回放另存为 `replays.csv`，补充实验单独输出，文件名以 `extra-` 开头。报告的输出目录应按实验分开。

输入为按时间顺序记录的 JSONL 或 JSONL.GZ。每次调用写一个 `event=timeline`，包含整数 `serial`、`case`、`arm`（也可用 `kind` 或 `variant`）、`phase`、整数 `rep`、`begin`、`end` 和按槽位排列的 `rows`。同一批的时刻使用同一单调时钟，单位 ms。各行含 `slot,length,hit,begin,ready,first,last,tokens,errors,chunks,packets`。后两个数组按时序记录每次完成的时刻和实际 token 数，首 token 单列。推荐提供 `input_digest,output_digest,reference_digest`，检查输入和参考漂移、输出与错误数矛盾。参考实现见 [HybridInfer 的采集器](https://github.com/HiC4Sh1e/HybridInfer/blob/main/hybridinfer/ds41_timeline.py)。

正式轮次使用 `phase=measure`，从 1 连续编号。可用 `timeline_setup.repeats` 和 `timeline_complete.trials` 声明预期轮数和总批次。工具检查顺序、命中、分块与包计数、捕获污染和基线完整性。混合长度按槽位对齐，先减去本轮整批提交时刻，再平均各段时间。保留有偏差的结果并标红。跨方案结论需核对实际验证范围和尾时延，报告自身不执行策略切换。

对记录了 `prefix_install.kv` 和 `pages_end.kv` 的分页实验，报告单列按物理页去重后的显存、别名、前缀安装和场景内新增映射数。若同一场景的 `page_replay` 同时提供连续与分页、原策略与调优四组记录，还会生成独立的 TPOT 对比表，帮助区分分页和解码策略的影响。

## 归因与知识检索

```console
python -m hybridrsi diagnose examples/counters.json
python -m hybridrsi diagnose device.csv --length 6144
python tools/sync_upstreams.py --if-due
python -m hybridrsi knowledge "热重启" --source RSInfer
python -m hybridrsi knowledge "roofline" --source RedRSI-Serve
python -m hybridrsi knowledge "profiler" --source mindie-agent
python -m hybridrsi knowledge "chunked_prefill" --source DeepInfer
python -m hybridrsi knowledge "CANN HCCL" --mindie
```

[计数器示例](examples/counters.json) 使用合成数据，分析名义命中、实际复用、回放、提交吞吐、各卡到达偏斜和理想时延下界。使用相同时钟域、十进制 GB/s 及 TFLOP/s。TPOT41 CSV 读取 `layer=all` 事件，区分索引等待、双组投影与 KV 物化，保留角色和样本量。重叠窗口和跨角色时间不可相加。

[同步工具](tools/sync_upstreams.py) 读取 RSInfer、RedRSI-Serve、mindie-agent 和 [DeepInfer](https://github.com/deepseek-ai/DeepInfer) 四个仓库的默认分支，使用同级 `../upstream`，记录 `sources.json`。仅快进，拒绝覆盖本地修改或切换来源。周期调度器可每三天直接运行脚本。更频繁的检查可加 `--if-due`，来源清单不变且上次成功不足 72 小时则跳过。新增来源无需等满三天。

`knowledge` 默认只读本地目录，通过 `--upstream` 可调整路径。DeepInfer 的索引覆盖分块预填调度、序列进度、配置和缓存。每项保留相对路径、提交、文件摘要和有限片段。`--mindie` 额外向已安装的 MindIE Agent CLI 传递查询以获取知识引用。上游代码仅作参考，同步和检索均不执行上游脚本。

## 可复用流程与测试

- [引擎与昇腾接入](hybridrsi/skills/ascend-build/SKILL.md)
- [热更新、重启与回退](hybridrsi/skills/hot-restart/SKILL.md)
- [实验与 SLO](hybridrsi/skills/continuous-optimization/SKILL.md)
- [设备事件与归因](hybridrsi/skills/evidence/SKILL.md)
- [工程演进与设计来源](EVOLUTION.md)

```console
python -m unittest discover -s tests -v
```

框架单元测试使用 CPU 和临时目录。同步测试另需 Git。

## 大模型常驻回放

八卡权重常驻时，用 `hybridrsi.experiment.evaluate_replays(pairs, gates)` 检查交替回放。每对按基线、候选的顺序传入。报告写入从零开始的 `rep` 和实际运行顺序 `order`，偶数组先运行基线，奇数组先运行候选。每个 case 还要给出输入摘要 `input_digest`、计时范围 `timing_scope` 和已检查的 token 数 `checked_tokens`。至少三对，输入、输出、命中率和计时范围必须一致。

结果 `screen_passed` 只反映当前进程中的重复波动，不能据此推断跨重启收益。该接口不写入冷启动晋级历史。完整例子见 [HybridInfer 的 DeepSeek 八卡验证器](https://github.com/HiC4Sh1e/HybridInfer/blob/main/hybridinfer/ds41_report.py)。

## GLM-5.4 混布 B1 推理与预填充分块对照

一次进程启动一个 HybridInfer 的 `glm54 / vllm_ascend` 引擎。每组先预热一次，随后连续提交三次独立请求，每次等到上一请求结束，同一引擎完成预填充和解码。四组均为普通请求，固定贪心采样、`ignore_eos=true`，禁用跨请求前缀复用。矩阵和生成器见 `hybridrsi/glm54.py` 第 16–52 行。

| 默认用例名 | 输入 token | 输出 token | 总长度 | TPOT 分母 |
| --- | ---: | ---: | ---: | ---: |
| b1-4096-2048 | 4096 | 2048 | 6144 | 2047 |
| b1-16384-1024 | 16384 | 1024 | 17408 | 1023 |
| b1-65536-1024 | 65536 | 1024 | 66560 | 1023 |
| b1-131072-1024 | 131072 | 1024 | 132096 | 1023 |

### 先在 CPU 上准备输入与配置

在新的实验目录执行下列命令。生成输入和配置只依赖 Python 标准库与 HybridRSI。所有输出路径必须尚未存在。

```bash
python -m hybridrsi.glm54 --generate-cases --seed 54 --output cases.json
```

`cases.json` 记录 `synthetic=true`、生成种子、`warmup=1`、`reps=3`，以及四个按表排序的用例。生成器从 [1000, 31999] 顺序采样整数 ID，各用例独立取下一段。执行时核验种子和完整 ID 数组。此输入只用于复现实验，真实文本上的投机接受率及模型质量需另测。

使用实际输入时另存一份用例文件，设置 `synthetic=false`，移除生成种子，逐条将 `prompt` 替换为真实的 token ID 数组或文本。保留每条的 `case`、`input_tokens`、`max_tokens` 以及表中顺序，不设置全局输出长度。文本走后端普通编码，包括分词器可能引入的特殊 token，要求编码后长度精确。数组还要与引擎返回的输入 ID 完全一致。长度不符即中止，程序不截断也不填充。更换输入后须重新生成参考报告。

准备 `base.json`。下例为字段示意，先替换所有占位符，按实际环境核准并行度、EP、权重、精度及缓存类型。用 `model_id` 标记不可变的权重版本或清单摘要，单独留存核验过的权重清单和运行环境版本。程序校验模型标识、引擎参数和运行时配置，未对权重分片逐一计算哈希。未量化时显式填写 `quantization: null`，其他情况填写引擎实际使用的方法。浮点精度应使用引擎规范名称，`dtype` 和 `kv_cache_dtype` 均需明确指定。

```json
{
  "model_id": "REPLACE_IMMUTABLE_CHECKPOINT_ID",
  "device": "REPLACE_HARDWARE_AND_CARD_MAPPING",
  "topology": "REPLACE_REAL_TOPOLOGY",
  "engine_args": {
    "model": "REPLACE_MODEL_PATH",
    "dtype": "bfloat16",
    "quantization": null,
    "kv_cache_dtype": "bfloat16",
    "load_format": "safetensors",
    "seed": 54,
    "tensor_parallel_size": 8,
    "enable_expert_parallel": true
  }
}
```

```bash
python -m hybridrsi.glm54 --generate-configs --config base.json --output scan
```

生成 `scan/4096.json`、`scan/8192.json`、`scan/16384.json`，仅改变 `max_num_batched_tokens`。缺省补齐 `max_model_len=132096`、`max_num_seqs=1`、`enable_prefix_caching=false` 和 `enable_chunked_prefill=true`。更长上下文保留，冲突配置拒绝。禁止另设 `max_num_scheduled_tokens`。生成与校验见 `hybridrsi/glm54.py` 第 55–209 行。对照和候选均须使用真实权重。主模型与草稿的加载方式仅接受 `auto`、`safetensors`、`pt`、`npcache` 和 `sharded_state`，拒绝随机初始化的 `dummy`、未核实的自定义加载器及明显标为模拟权重的模型标识。引擎加载后复核生效的加载方式、实际图模式和 MTP 参数。

默认未指定图或 MTP 时运行主模型 eager。比较草稿图时需固定主模型 `enforce_eager=false`、`compilation_config.cudagraph_mode=FULL_DECODE_ONLY`，在 `speculative_config` 中明确指定 `method=mtp`、`num_speculative_tokens=1` 和布尔值 `enforce_eager`。每次请求都要有真实的提议数、接受数及验证轮数，拒绝合成接受率。若分块实验也使用这套配置，应先写入 `base.json`，三档保持一致。配置检查只能核对引擎声明的执行方式，是否真正回放图仍需另行取证。

### 在已分配的设备上建立参考并配对

安装匹配的 HybridInfer、vLLM、vLLM-Ascend 和 PyTorch。先执行 `python -m hybridrsi doctor`，确认分配后执行 `python -m hybridrsi doctor --probe`。记录实际加载路径、版本、设备与频率策略。以下命令以 4096 为对照，展示参考和一对独立进程的执行方式。

```bash
python -m hybridrsi.glm54 --config scan/4096.json --cases cases.json --output golden.json
python -m hybridrsi.glm54 --config scan/4096.json --cases cases.json --reference golden.json --output pair1-A.json
python -m hybridrsi.glm54 --config scan/8192.json --cases cases.json --reference golden.json --output pair1-B.json
```

首次运行输出 `kind=observation`，仅通过所有检查的稳定观测可用作参考。正式 A 和 B 均用同一份参考，逐次核对输入与输出摘要、长度以及零命中证据。未知命中数、非零命中、失配、计时异常或引擎覆盖关键参数均使本次运行失败。保存失败进程及日志，不删除失败样本后重新统计。成功的验证报告为 `kind=verified`，`accuracy=1` 表示这四个输入上的生成 token 与参考完全一致。分块预算与草稿图开关分别比较，一次只变一个参数。逻辑见 `hybridrsi/glm54.py` 第 246–414 行。

报告采用 v3 计时标识，旧版参考需重新生成。核验时使用当前配置和参考的分块、草稿开关反推原配置并核对 `config_digest`，再校验 `evidence_digest`、逐次交付包、投机计数及由样本重算的五项汇总值。负值、缺项和重算不符都会中止。摘要用于发现文件变化，无法独立证明报告来自某台设备。请将原始报告、日志和摘要另存于受控实验目录。

每个预算候选相对 4096 单独运行至少三对独立进程，依次 AB、BA、AB，保存各自唯一的报告和日志。可使用 `python -m hybridrsi optimize plan.json` 交替启动，计划中 A、B 的 `cmd` 分别对应上述后两条命令，将解释器和输出名替换为 `{python}`、`{output}`，将配置、用例和参考文件列入各自的 `sources`。通用读取和筛选见 `hybridrsi/experiment.py` 第 37–135 行，其判据侧重 TPOT 和 P95。预填充收益还需单独比较各组 TTFT 与末 token 时间。

### 读报告

`hybridrsi/glm54.py` 第 216–309 行根据 `samples[].metrics.packets` 计算每次请求的时间。时间戳从提交开始，单位 ms。TTFT 与 `last_token_ms` 分别取首个和末个非空交付包的时间。若结束通知晚于末个 token，不计入末 token 时间。TPOT 为两者之差除以实际输出数减一。同包内后续 token 的间隔按零计算，每次请求将首 token 后的所有间隔排序，取第 ⌈0.95 × 间隔数⌉ 项。每组 TTFT、TPOT 与末 token 时间分别取中位数，P95 和 P99 分别取该组各请求对应分位数的最大值。原始交付包及可用的投机统计保存在 `samples`，报告不写提示词和生成文本。

`runtime.effective_budget` 记录已核对的调度预算。保留设备侧逐请求实际分块数、每卡峰值内存、缓冲份数、图回放及回退记录。交付包数量无法反推预填充分块数。最长请求按 128 token/页计算，主 KV 组至少需 1032 页，另计窗口、图、投机和工作区。TopK 为 2048 时，每份 int32 索引缓冲按预算乘 2048 再乘 4 字节估算，三档分别约 32、64、128 MiB。以上是容量估算，实际占用需在目标硬件核实。

运行 `python -m unittest discover -s tests -p "test_glm54.py" -v` 检查 CPU 合同。测试使用模拟引擎，调用仓库实际的报告读取与评测函数，见 `tests/test_glm54.py` 第 73–320 行。

### GLM-5.4 四组时延独立复核

对每个候选单独复核，使用同一份 A 配置生成的 `golden.json` 和至少三对独立进程的原始报告。所有报告均须由当前版本生成，包含 `evidence_digest`。按真实执行顺序填写每个 `--pair`，从 AB、BA、AB 开始交替。下例用 4096 对比 8192。

```bash
python -m hybridrsi.glm54_pairs \
  --config-a scan/4096.json --config-b scan/8192.json \
  --reference golden.json --cases cases.json \
  --pair pair1-A.json pair1-B.json \
  --pair pair2-B.json pair2-A.json \
  --pair pair3-A.json pair3-B.json --output latency-8192.json
```

配置只允许改变一项。分块预算从 4096 改为 8192 或 16384。草稿图实验固定目标图 FULL_DECODE_ONLY 和 MTP=1，仅将草稿 `enforce_eager` 从 true 改为 false。纯算子源码变更无法通过配置摘要证明其唯一性，需另核对提交和运行路径。实现见 `hybridrsi/glm54_pairs.py` 第 25–59 行。

工具核对实际运行配置、参考、输入输出摘要、四组长度、逐请求零命中及投机证据，按原始交付包重算时延。程序将同一时刻的交付还原为逐 token 时间，忽略空包并拒绝整份重复计时记录。投机步数不能超过输出长度，投机 token 数必须是整数。每组先逐对计算 B/A，再跨对取中位数。四组末 token 时间比值等权平均后须不高于 0.98，且每组末 token 时间、TTFT、TPOT 和间隔 P95 的比值均不得超过 1.05。报告保留每对比值和失败项。逻辑见 `hybridrsi/glm54_pairs.py` 第 60–160 行。

退出码 0 表示通过时延门槛，1 表示已生成未通过的报告，2 表示参数、证据或文件错误。命令不自动晋级。摘要用于核对文件一致性，报告本身无法证明执行时序、进程独立性或 NPU 实际运行。人工复核时仍需比对启动日志、设备与软件版本、峰值内存、图重放和实际算子路径。运行 `python -m unittest discover -s tests -p "test_glm54_pairs.py" -v` 检查 CPU 模拟用例。

### 单机 Direct TP8 原始请求复核

Direct 单独建立 A 参考。仅适用于 `device="Ascend950DT"`、`topology="single-tp8-ep8-pd-colocated"`、TP8、EP 开、其他并行度和节点数均为 1、B1、`quantization="ascend"`、`enforce_eager=true`、种子 54、关闭投机和缓存复用。支持上表四档精确 ID 输入，真实套件显式设 `synthetic=false` 并删除生成器种子。合成套件单独留存，禁止改标真实。程序能识别默认生成器的原样输入，其他输入仍须核实来源。约束见 `hybridrsi/glm54_direct.py` 第 18–34 行。

在已经分配设备、启用 Direct 主机逐 token 交付和连续 KV 写入检查的常驻进程中调用下例。八个 rank 同步遍历同一套件，只有主 rank 写文件。每次启动使用新的输出路径。先单独启动 A，传入 `reference=None`。其余每个进程均传入该参考的原始 JSONL 文件路径。分块实验中两臂若使用相同的大缓冲区，可把有效预算传给 `requests`。各 rank 实际分配必须满足预算。

```python
from contextlib import nullcontext
from hybridrsi.glm54_direct import Recorder, requests

def record_process(worker, path, cfg, suite, runtime, provenance, switches, reference):
    primary = worker.rank.primary
    sink = Recorder(path, cfg, suite, runtime=runtime, provenance=provenance,
                    switches=switches, reference=reference) if primary else nullcontext()
    with sink as rec:
        budget = cfg["engine_args"]["max_num_batched_tokens"]
        for case, rep, req in requests(suite, prefill_chunk=budget):
            result = worker.infer(req if primary else None)
            if primary:
                rec.add(case, rep, result)
```

记录器见 `hybridrsi/glm54_direct.py` 第 37–91 行。文件头记录 PID、起始时刻、配置和套件摘要、参考文件 SHA-256、运行时信息、来源及开关。每次推理返回后写一行 `kind=request`，包含用例名、重复序号和去掉 `text` 的原始结果。负序号为预热。原始文件含完整输入与输出 ID，应保存在受控目录。结束行记录结束时刻、异常类型与内容摘要。出错时保留全部原始文件和进程日志，禁止删除失败样本重新聚合。

| 参数 | 填写与核验方式 |
| --- | --- |
| `runtime` | 从生效配置提取，字段与 `hybridrsi/glm54.py` 第 160–209 行一致。核验字段见 `hybridrsi/glm54_pairs.py` 第 47–59 行。记录实际执行预算、并行度、精度、图模式和块大小，另存静态分配上限。 |
| `provenance` | `weights_sha256`、`stack_sha256`、`source_sha256` 分别为权重清单、软件与设备环境清单、实际加载源码清单的 64 位小写十六进制摘要。另存原清单。按 rank 顺序填入 `device_ids` 和生效的 `rank_chunks`，计时进程要求 `profiler=false`、`layer_sync=false`、`fallback_count=0`。 |
| `switches` | 两臂使用同一份可切换源码。只比较分块时，两臂开关必须一致，预算由 4096 改为 8192 或 16384。只比较一个布尔开关时，两份配置完全相同，所有进程显式列出相同的开关键，仅该键从 A 的 false 改为 B 的 true。 |

逐请求检查预热和正式输入、完整输出、固定长度结束、无投机、零命中、缓存起点、分块数及解码轮数。返回 `cache_end` 时须等于输入数加输出数减一。以主机开始时刻为零，`metrics.packets` 每项为 `[相对毫秒, 1]`。使用原有计时函数重算并核对交付、分位数和轮次统计，拒绝任何请求重复使用交付轨迹。预热不参与时延汇总。证据及样本核验见 `hybridrsi/glm54_direct.py` 第 101–223 行。

```bash
python -m hybridrsi.glm54_direct --config-a A.json --cases cases.json \
  --reference reference.jsonl --output observation.json
python -m hybridrsi.glm54_direct --config-a A.json --config-b B.json \
  --cases cases.json --reference reference.jsonl \
  --pair 1A.jsonl 1B.jsonl --pair 2B.jsonl 2A.jsonl --pair 3A.jsonl 3B.jsonl \
  --output direct-audit.json
```

第一条只检查参考。第二条按实际顺序复核至少三对，检查 PID、录制区间、参考和唯一变化，沿用上节四组时延门槛。合成套件或未提供 `runtime`、`provenance` 时仅供诊断，即使 `thresholds_met=true` 也强制 `latency_passed=false`。退出码 0 表示参考复核成功或配对通过时延检查，1 表示配对未通过或仅供诊断，2 表示证据、文件或参数错误。该入口始终要求人工复核，不自动晋级。操作者须另查设备日志、实际分支、权重和套件来源、进程启动退出、回退及逐卡峰值。不能从 PID、时间戳或文件摘要独立证明设备执行。代码见 `hybridrsi/glm54_direct.py` 第 226–296 行。运行 `python -m unittest discover -s tests -p "test_glm54_direct.py" -v` 检查 CPU 模拟用例，见 `tests/test_glm54_direct.py` 第 91–247 行。
