# 复现说明与适配边界

## 目标与来源

目标是指定的 [GoAnt arXiv v1](https://arxiv.org/abs/2609.08719v1)，而不是后续修订版。为避免重新分发论文全文，本仓库仅保留引用信息，不附完整论文 HTML/文本。用户自行提供的原始 Parquet 放入被 Git 忽略的 `data/` 目录；本实现直接适配加密永续数据，无需先复现 A 股版本。

## 实现与证据

| 机制 | 本地实现 | 限制/审计 |
|---|---|---|
| PV、L2 和衍生品输入类别 | `configs/crypto_pv.toml`、`crypto.toml`、`crypto_perp_augmented.toml` | 严格 PV 为 6 个 OHLCV 衍生特征；L2 类增加 2 个深度摘要；衍生品终端单独扩展 |
| 因果行情对齐 | `data.py` | 15m 原始 bar、每小时打分/决策；标签 horizon 1h，延迟 15m 后入场；按完整 UTC 时间网格处理缺失，并执行时间隔离 |
| Worker 与共享地图 | `workers.py`、`archive.py` | Explorer/Exploiter/Connector 不直接聊天，只经档案共享候选；记录路由、提案和准入 |
| GoAnt 主图 | `adaptive` | 半径外 descriptor 开辟新 cell；初始数为 0 时首个合格 descriptor 建立首个 cell；中心出生后冻结 |
| 冻结地图对照 | `static`、`static_matched` | 中心和容量不变；越界候选计数但写入最近 cell；审计若节点或中心改变即失败。默认容量从计费的无地图中性 warm-up 描述符按 birth rule 构造；匹配容量组按 paired adaptive 运行最终容量选址 |
| 中性 warm-up | `run_arm` | Static、moving、rechart 使用同一 seed 的 round-robin Worker 提案和 FlatPool；预算计入总 evaluator 调用，并实时逐条写入 `warmup_evaluations.jsonl`；成功 run 在主逐候选日志中也保留 warm-up 记录。默认 warm-up 为总预算 20%（向上取整）；匹配容量组扩充到所需容量，最多保留一个正式搜索调用 |
| 移动中心/新 cell 因子组 | `moving`、`moving_adaptive` | 前者固定容量并移动中心；后者允许新 cell 并移动中心。新 cell 判定基于出生位置，与当前中心成员匹配分开，避免移动压制开新 cell |
| 定期重绘控制 | `rechart` | 和 `static` 使用相同中性 warm-up、初始容量和初始选址；每正式搜索预算的 20%（向上取整）调用，仅用该时点以前的有限开发描述符重新选取固定数目的 farthest-point 中心，按新中心重映射已有精英，同一 cell 冲突保留较高 fitness，并报告精英冲突、中心移动、重绘/跳过次数。论文正文给出 periodic redraw，但并未给出可直接复用的具体周期/优化器；此实现是明确的协议适配而非声称逐字复刻 |
| 无地图基线 | `no_map` | FlatPool 保存去重因子的全局 elite，仍使用相同生成器和路由，不使用 descriptor 几何 |
| 搜索目标和有效产出 | `evaluator.py`、`search.py` | 对所有 arm 使用同一 deflated RankIC/stability 准入，net return 不作为搜索目标；按统一的分数 floor 和 pairwise signal 相关阈值计算 effective yield/quality-weighted yield |
| 锁定 OOS | `search.py` | 开发期筛选去重因子，写入 `locked_development_population.json` 后才读取 OOS；无 OOS 重筛选、重拟合或重排 |

当前协议版本 `crypto-appendix-v5`。每个批次有源码 SHA-256 快照。`warmup_evaluations.jsonl` 是中性 warm-up 的崩溃安全镜像；完整成功 run 的预算主账以 `evaluations.jsonl` 为准（其中 warm-up 行会再次出现），汇总时不要把两个文件相加。搜索和已锁定因子的回放也逐次记入日志。Static/容量匹配静态组的中心不变量硬性验证；非自适应地图用**每次评估当时**的最近中心距离核验平均量化误差，不以最后一张地图追溯性“解释”之前的数据。`rechart` 使用独立重绘审计，而不错误套用静态中心不变量。

## 本轮手续费/资金费率校准（不含滑点）

本轮新增配置 `configs/crypto_fee_funding.toml`，只用于费用口径校准，不覆盖此前 `crypto_pv.toml`、`crypto.toml` 或其结果：

- 手续费：默认采用全成交方（taker）情景 `5 bps/side`，按仓位绝对变化逐次扣除，期末平仓也扣除；这只是研究情景，不代表用户账户的实际 VIP/返佣等级。
- 资金费率：改为 `settlement_event`。持仓窗口只有跨过 UTC 00:00、08:00、16:00（或数据中可识别的 `next_funding_time`）才扣一次逐事件费率，不再把 8 小时费率机械除以 8 后按小时摊销。多空方向按 `-position * funding_rate` 计入；正费率多头付费、空头收取。
- 滑点：本轮明确不计入，`base_half_spread_bps=0`、`impact_scale_bps=0`。因此 `transaction_cost_sum` 在本批等于 `taker_fee_sum`，不会把价差或市场冲击混入手续费结论。
- 审计：本地 15 分钟文件在部分历史区间缺少可验证的事件字段，回放使用可识别的 8 小时 UTC 事件网格，并在 `data_manifest.json` 写入每个品种的事件数和缺失事件数；不可验证的缺失事件会使对应持仓窗口失效，不静默当作零费用。

由于 Binance 费率会随账户等级、返佣和产品变化，最终部署前应将 `taker_fee_bps_per_side` 替换为账户 API 返回的实际费率，并做固定预注册费率网格敏感性分析。资金费率事件的字段语义以交易所历史 funding 事件接口为准；本次本地历史段的完整 point-in-time 可用性仍需继续补齐。
## 加密市场专有假设

1. **执行成本是代理。** 深度文件提供聚合的 bid/ask 数量，不含可靠的可成交最优报价。配置中 4 bps/side 费率、1.5 bps 基础半价差、20 bps 平方根冲击系数、10,000 USD 资金规模都是显式假设/敏感性旋钮，不是历史成交重建。任何相关产出不得冒称实测滑点。
2. **Funding 是近似。** 资金费率只从过去观测向前填充最多 32 个 bar，并按 8 小时费率的小时份额计提；尚未用逐笔结算事件核对。PV/PV+L2 因子语法不暴露衍生品终端，但加密交易回放仍采用这项成本代理。
3. **缺失行情不是可交易。** 信号先按已知 quote-volume 屏蔽，未来价格/资金缺失则硬性拒绝执行；coverage 单独汇报。样本期存在全市场或尾端缺失，不能把空档填成可成交收益。
4. **币篮有存续偏差。** 13 个合约固定币篮便于配对比较，但历史 point-in-time 上市/下架成员资格尚未重建，故有幸存者风险。
5. **因子统计未完全指定。** HAC lag、期望最大 null z 的 deflation、7 日正 IC period 映射是透明实现选择，需预先固定后做敏感性分析，不能称与参考实现逐位一致。
6. **数据源可用时点不完整。** bar 对齐和开发/OOS 分割为因果设计，但交易所历史修订发布时间和所有辅助文件 point-in-time 到达时间尚未证明。

## 未完成项和表述边界

- 论文的 distilled Queen checkpoint/决策语料不可用；UCB 和透明 `heuristic_queen` **都不是原文 Queen**。
- 论文里完整的文献系统基线、GP/RL、其他协调模式、完整 role/Queen 决策审计尚未全部实现；当前重点是共享生成器下的地图机制对照。
- 执行成本、资金费率、币篮和描述符/统计量的适配需要敏感性分析；运行通过并不意味着 alpha 通过准入、OOS 正收益或可实盘。
- 论文所述地图重绘控制的准确周期未在可得正文/附录中精确定义；20% 预算周期和 farthest-point 重拟合是本地预注册适配。正式对照不可事后依据结果调整。
- 任何无效容量/选址实验都要保留 `failure.json` 等记录；不得因其结果不理想而放宽门槛或只报告正收益 seed。

正式比较建议先运行全历史 PV 与 PV+L2 的单 seed、500 次、预算匹配对照并冻结结果；通过数据清单、执行覆盖、对照容量、静态不变量、量化误差和 OOS 顺序检查后，再按同一协议扩展至 seeds 101–105。没有合格因子时，如实报告收益准入和执行覆盖诊断，不用放宽门槛。
