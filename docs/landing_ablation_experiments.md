# 火箭垂直着陆 PPO —— 发现阶段消融实验记录

> 目的：定位并量化"训练成功率曲线的『零成功长平台 + 陡峭跃迁』"这一发现（discovery）瓶颈，
> 分离**观测特征**、**奖励塑形**、**探索（熵系数）**三条改进路径各自的贡献，并厘清"后期确定性
> 评估震荡（argmax 脆弱性）"的真实成因。本文件作为后续模型改善的参考依据。
>
> 记录日期：2026-11-20　实验驱动脚本：`run_comparison.py`　所有实验固定 `seed=0`、`torch.set_num_threads(1)`，可复现。

---

## 1. 任务与统一实验协议

- **任务**：Falcon 火箭垂直着陆（`task='landing'`），`max_steps=800`，二次阻力 `drag_coefficient=0.004`。
- **算法**：PPO + GAE，32 并行环境 × 128 rollout/update，`lr=3e-4`、`ppo_epochs=4`、`minibatch=256`、
  `clip=0.2`、`gamma=0.99`、`gae_lambda=0.95`、`entropy_coef=0.01`（除熵实验外恒定）。
- **成功判据（窄"与门"）**：触地瞬间四维**同时**满足
  `‖v‖ < 15 m/s`、`|x| < 50 m`、`|θ| < 10°`、`|vθ| < 10°/s`；任一不满足即坠毁（`check_landing_success`）。
- **地狱级初值**（`difficulty=1.0`，原始 baseline 初值）：`y≈510 m`、`vy≈−50 m/s`、`θ≈±85°`。
- **统一评估口径**：`evaluate()` 用**确定性 argmax 策略**、在 `difficulty=1.0` 硬初始上评估，记录
  `eval_landing`（着陆率）与 `eval_return`。跨奖励方案**只有 `eval_landing` 可比**（判据不变），
  `eval_return` 因奖励量纲不同不可跨方案比较。

### 三个可开关的改动维度（默认全部关闭 = 原始 baseline 行为）

| 开关（`run_comparison.py`） | 控制的代码 | 作用 |
|---|---|---|
| `--obs-forecast / --no-obs-forecast` | `src/rocket.py` `get_features`、`feature_scale` | 观测加 2 个刹车预测特征 `stop_dist`、`brake_margin`（9→11 维） |
| `--curriculum / --no-curriculum` | `src/rocket.py` `create_random_state`、`src/ppo.py` 调度 | 初值难度 0→1 线性课程 |
| `--landing-reward {legacy,shaped_v1,shaped_v2}` | `src/rocket.py` `shaped_landing_reward`、`landing_proximity` | `shaped_v2` 软化触地悬崖，近成功给分级正分 |
| `--entropy-start / --entropy-end / --entropy-decay-episodes` | `run_comparison.py` 训练循环 → `update_ppo(entropy_coef=…)` | 熵系数线性退火；不指定则恒定 0.01 |

> 关键工程约定：状态维度 9→11 会使历史 9 维 checkpoint 的权重/归一化全部失配，因此所有改动一律
> **默认关闭**、以开关实现，保证"旧行为零破坏 + 回归测试全绿"（`tests/test_core.py` 11/11）。

---

## 2. 核心发现：三条正交路径，各自都能大幅加速发现，但叠加严重不叠加（sub-additive）

以"首次硬评估成功的 episode 数"为主指标（均硬初始、无课程、`seed=0`）：

| 加速手段 | 作用侧 | 机制 | 单独加速（相对 29k baseline） |
|---|---|---|---|
| 观测特征 9→11 | 感知 | 直接告诉策略"当前速度需多早刹车" | ~6×（→5k） |
| 奖励软悬崖 v1→v2 | 激励 | 让"接近成功的坠毁"带正梯度，引导搜索逼近与门 | ~14×（→2k） |
| 熵 0.05→0.01 退火 | 探索 | 早期更高随机性广撒网撞开窄与门 | ~7×（→4k） |

### 2.1 观测特征 × 奖励塑形 的 2×2 矩阵（首次硬成功 episode）

| 观测 ↓ / 奖励 → | shaped_v1（硬悬崖） | shaped_v2（软悬崖） |
|---|---|---|
| **9 维（无刹车特征）** | baseline：**~29,000** | **~2,000** |
| **11 维（有刹车特征）** | ~5,000 | ~6,000 |

**结论：**
1. 奖励塑形与观测特征是解决**同一个**"发现窄与门"瓶颈的两条独立路径，各自单独都能显著加速。
2. 但两者叠加几乎不叠加：`(11, v2)` 反而不比 `(11, v1)` 快——一旦任一因素打开瓶颈，另一因素无事可做。
3. 纠正早期误判：先前在 11 维下得出"软悬崖不加速发现"，那只是**瓶颈已被观测特征打开**的假象；
   在 9 维裸露场景下 v2 有 14× 显著加速。**不可把"软悬崖无效"当作普遍结论。**

### 2.2 熵退火对发现阶段（H1）

- 底座 = 最原始最难的 `9feat + shaped_v1 + 无课程`（瓶颈完全裸露，不受 sub-additive 掩盖）。
- `entropy 0.05→0.01` 线性退火（horizon=30k），对照 = 现有 baseline tensorboard（同配置、恒 0.01）。

| 配置 | 首次硬成功 | 稳定达 100% |
|---|---|---|
| baseline（恒 0.01，50k） | ~29,000 | ~32,000 |
| 0.05→0.01 退火（50k） | **~4,005** | **~6,012** |

**结论**：纯超参改动、不动观测维度与奖励函数的熵退火，单独就把发现期压缩 ~7×。它是与"观测特征""奖励塑形"
正交的第三条发现加速路径，且最易直接叠加到现有 9 维权重方案上。**有用的熵干预方向是"抬高早期"，不是"压低后期"。**

### 2.3 熵退火叠加在 shaped_v2 底座上（sub-additive 的直接验证）

- 底座 = 新默认配置 `9feat + shaped_v2 + 无课程`（瓶颈已被软悬崖打开），`seed=0`、`eval_eps=10`、20k 预算。
- 唯一变量 = 熵：基线恒 0.01（`baseline_9feat_shapedv2`）vs `0.05→0.01` 线性退火、horizon=20k（`exp_9feat_v2_ent_anneal`）。

| 配置 | 首次硬成功（>0%）| 稳定 100% | ep3004 train_success | 后期 <100% 回摆点 |
|---|---|---|---|---|
| 恒 0.01（基线）| ~ep **3,004** | ~ep 7,000 | 39.2% | ep6000=80%、ep11002=90% |
| 0.05→0.01 退火 | ~ep **2,005** | ~ep 6,000 | 65.6% | ep5003=90% |

**结论**：
1. 熵退火在 **shaped_v1 裸底座**上有 ~7×（29k→4k），但在 **shaped_v2 底座**上仅把首次硬成功从 ~3k 提前到 ~2k
   （约 **1.5×**），边际收益急剧缩水——与观测特征×奖励塑形同样的 **sub-additive** 规律：软悬崖已打开"发现窄与门"
   瓶颈，第三条加速路径几乎无事可做。
2. 副作用为零：末期 `eval_return`（同为 v2 量纲，可直比）两者持平 ~26–27；后期抖动都落在 `eval_eps=10` 的量化
   噪声内（每次 1–2/10 局失手），**均未出现 H2 那种 0%↔98% 重震荡**（那需要 11feat+课程底座 + eval_eps=50 才显现）。
3. 实践取向：既然默认已是 shaped_v2，**熵退火不值得设为常开**；它只在退回 shaped_v1/legacy 又需加速发现时才划算。
   这解释了为何 `example_train.py` 的 `entropy_start` 保持默认 `None`（见 §7）。

---

## 3. 遗留问题调查：后期确定性评估震荡（argmax 脆弱性）—— 熵**不是**那个旋钮

### 3.1 现象

`curriculum_feat`（11feat + 课程）run 中，课程拉满 `d=1.0` 后确定性 `eval_landing` 出现 100%→0%→100% 剧烈
震荡（ep 9k–16k），而同期随机策略训练成功率 `train_success` 稳定 ~98%。早期假设归因：`entropy_coef=0.01`
使均值动作脆弱 + `eval_episodes=10` 仅 10% 分辨率的量化噪声。

### 3.2 H2 消融（验证"熵退火能否修复后期脆弱性"）

- 底座统一 = `11feat + 课程(total 8000) + shaped_v1`，`eval_episodes=50`（2% 分辨率，排除量化噪声）。
- 唯一变量：arm A 恒 0.01；arm B 退火 0.01→0（早期近似，只有后期熵归零）。

| | 震荡窗口（d 拉满后） | <80% 的评估点 | 恢复到稳定 | 末期 eval_return |
|---|---|---|---|---|
| **A 恒 0.01** | ep 9k–16k | 8/23（35%） | ~ep 17k | ≈27 |
| **B 退火→0** | ep 8k–19k | **10/23（43%）** | ~ep 20k | ≈27 |

### 3.3 结论（否定 + 归因纠正）

1. **熵退火到 0 不能修复后期脆弱性，反而震荡更多、恢复更晚。**
2. `eval_episodes` 已提到 50（2% 分辨率），仍观察到 0%↔98% 的摆幅 → 这是**真实的策略翻转**，不是量化噪声。
3. **推翻旧假设**"恒 0.01 导致脆弱"：恒 0.01 会震荡、退火到 0 也震荡，熵系数大小不是成因。
4. **真实机制**：窄与门判据下，确定性 argmax 的均值动作停在成功/失败的刀口上，PPO 持续更新让 logits
   在刀口两侧来回微翻 → 评估在 0%↔98% 之间跳；随机策略不受影响（`train_success` 全程 ~98%）证明脆弱性
   只存在于确定性评估侧。
5. `eval_return≈27`（shaped_v1 量纲）与 baseline 收敛值持平，说明**末期策略质量本身没问题**，问题在评估口径。

### 3.4 若要真正修复震荡，应换手段（而非调熵）

1. **评估口径**：用随机策略或带动作噪声的平滑策略做 eval，替代裸 argmax（直接消除刀口翻转）。
2. **减少后期 churn**：后期 LR 衰减；或按硬 `eval_return` 早停 / 持久化 `best.pt`。
3. **判据**：适当加宽成功判据或对触地瞬间做容差，降低与门陡峭度。

### 3.5 已落地的对症处方（best 选取 + 收敛早停）

后续两轮把 3.4 的两条建议真正实现进 `example_train.py`，两任务 30k 实测通过：

- **`best.pt` 双键判据（成功率优先、return 决胜）**：`is_improvement((success, return) 字典序)`。修掉 hover 旧纯 return 判据的平台盲区——legacy 奖励对成功/坠毁局都给满 800 步回报（~367），50k run 实证 best 冻结 ep29004 后成功率跌到 40% 而判据无感。landing 侧成功局终端奖励高 ~200 量级，return 已强编码成功，双键选点与原判据几乎重合。旧 ckpt 无 `best_eval_success` 键时以哨兵 `-1` 回退到 return-only 语义，续训不炸。
  - 配套：hover 成功判据由旧的「末100步≥80% 二值门」改为**连续稳定帧占比 ∈[0,1]**（`_check_success` / `evaluate` 同口径），使 success 指标不再收敛后长期饱和、能提前反映漂移；CSV 第13列 hover 存 float、landing 存 0/1。
- **收敛早停 `train.early_stop`（默认关闭，行为恒等）**：`should_stop` 纯函数在 save 点判定，确定性 eval 连续 `patience` 个点在平台（`success>=success_bar` 且 `return` 距最优 `<reward_eps`）即 break；单次回落清零，故能穿透 landing 发现期 argmax 震荡（patience=8）而非被假 100% 误停，并让 hover 在 ~31k/47k 漂移窗之前即停（patience=4）。best 双键已独立保护产物，早停纯粹省算力（hover 50k 里 ep5k 后 45k 局零信息增益）。任务化默认：hover `patience 4 / min 3000`，landing `patience 8 / min 5000`。属 run-control 旋钮，不写入 `config.yaml`、不影响 ckpt 兼容。漂移信号本身仍留在 `success_curve.png` 供监控，**故意不作停止条件**（漂移触发要等到 31k 才反应，远晚于收敛停）。
- 实测：hover 30k best 冻结 100%/367.231@ep29004、landing 30k best 冻结 100%/27.663@ep27001，推理 `--eval` 均 100%；早停 smoke（放宽判据 success_bar 0.3/patience 3）在 ep3002 于连续 3 个平台点后正确 break，期间 ep1504 一次回落使计数清零验证了抗震荡逻辑。

---

## 4. 实验明细与产物索引

所有产物在 `ckpts/` 下；`eval_hist.csv` 列为 `Episode, EvalReturn, EvalLandingHard, CurriculumD, TrainSuccess`；
消融 checkpoint 顶层键含 `input_dim / obs_forecast / curriculum / curriculum_total / landing_reward / entropy_schedule / model_state_dict`（**无 config.yaml、无 state_scale**）。

| 简称 | 配置 | 产物目录 | 首次硬成功 | 稳定 100% | eval_eps | 备注 |
|---|---|---|---|---|---|---|
| baseline | 9v1 恒熵 | `landing_ppo_quadratic_0.004/20261119224405` | ~29k | ~32k | 10 | 50k，对照基准（tensorboard） |
| curriculum_feat | 11v1+课程 | `landing_ppo_curriculum_feat_20261119232945` | 3002 | 5000 | 10 | 原始震荡来源（9k–16k） |
| feat_only | 11v1 无课程 | `landing_ppo_feat_only_20261119234219` | 5011 | 6006 | 10 | 稳定 100%，无震荡；推理 50 局双种子 100% |
| feat_only + v2 | 11v2 无课程 | `landing_ppo_feat_only_shaped_v2_20261119235927` | 6009 | 7004 | 10 | 软悬崖在特征已开瓶颈后无额外收益 |
| legacy + v2 | 9v2 无课程 | `landing_ppo_legacy_shaped_v2_20261120000827` | 2006 | 9008 | 10 | 软悬崖单独 ~14×；早期 2k–8k 震荡后稳定 |
| entropy H1 | 9v1, 0.05→0.01 | `landing_ppo_legacy_shaped_v1_ent0.05-0.01_20261120002336` | 4005 | 6012 | 10 | 50k，熵退火单独 ~7× |
| entropy H2-A | 11v1+课程, 恒0.01 | `h2_armA_const001` | 3002 | 5000 | 50 | 复现震荡 9k–16k |
| entropy H2-B | 11v1+课程, 0.01→0 | `h2_armB_anneal0` | 4000 | 6015 | 50 | 震荡更宽 8k–19k，未修复 |
| **baseline_9feat_v2** | 9v2 无课程, 恒0.01 | `baseline_9feat_shapedv2` | 3004 | ~7000 | 10 | 新默认配置的**专用基线**（20k）；供 §2.3 熵退火对照 |
| **9v2 + 熵退火** | 9v2 无课程, 0.05→0.01 | `exp_9feat_v2_ent_anneal` | 2005 | ~6000 | 10 | 见 §2.3：叠加在 v2 上仅 ~1.5×，证实 sub-additive |

---

## 5. 方法学注意事项（避免误读结论）

- **跨奖励方案只能比 `eval_landing`，不能比 `eval_return`**：v2 失败平台期 `eval_return` 明显高于 v1
  （−11~−24 vs −48~−61），是奖励量纲差异的假象，非策略更优。
- **sub-additive**：在已解决发现瓶颈的配置上再叠加另一加速手段，几乎看不到增益——测单因素贡献必须用
  **瓶颈裸露的最难底座**（如 9feat+shaped_v1）。
- **单种子、save_interval 决定时间分辨率**：突破时机数字是 1000–2000 episode 粒度上的经验值，非精确点。
- **新维度 ckpt 的向后兼容**：消费侧（`example_inference.py`）须对缺失的 `config.yaml`/`state_scale` 做降级，
  并用 actor 首层权重输入维度作为元数据缺失时的推断回退。

---

## 6. 实践建议汇总

1. **提升样本效率 / 加速发现**：观测特征、奖励软悬崖、高初始熵退火三选一即可（都能数倍加速），
   叠加收益边际递减。其中熵退火是零维度代价的纯超参改动，最易落地到现有 9 维方案。
2. **追求稳定利用**：`feat_only`（11feat+shaped_v1）在硬初始上最早稳定 100%、无后期震荡，是综合最优配方。
3. **后期 argmax 震荡**：不要指望调熵。已落地两道对症措施（见 §3.5）——`best.pt` 改双键（成功率优先、
   return 决胜）冻结真正最优点，产物不再被后期漂移污染；`train.early_stop` 开关（默认关）在平台连续
   `patience` 点后提前停以省算力。仍可选的进一步手段：平滑/带噪策略评估、后期 LR 衰减、加宽判据。

---

## 7. 本次据此更新的项目默认（主训练入口 `example_train.py`）

依据上述结论，将消融得到的推荐配置落地到日常训练入口 `example_train.py`（现为 `--config` YAML 基础 + 覆盖 flag；下表对应配置字段与默认关闭的可选开关）：

| 维度 | 新默认 | 依据 / 说明 |
|---|---|---|
| 初值课程 `curriculum` | **关闭**（保持不暴露，等效旧硬初始） | 用户偏好：更贴近现实世界的混沌初值；且 §2 显示发现瓶颈已由奖励软悬崖打开，无需课程。 |
| 观测特征 `obs_forecast` | **新增开关，默认 `False`** | 提供 9→11 维刹车预测特征的可选项；默认关闭以保旧 9 维权重可加载。网络 `input_dim` 随开关自动取 9/11。 |
| 触地奖励 `landing_reward` | **`shaped_v1` → `shaped_v2`** | §2.1：软悬崖单独 ~14× 加速发现，鼓励探索；配合 `src/ppo.py` 把 timeout 归为终止的白名单同步纳入 `shaped_v2`。 |
| 熵退火 | **保持恒 0.01（`entropy_start=None`）**，退火以默认关闭开关实现 | §2.3 已在 shaped_v2 底座实测 0.05→0.01 退火：仅 ~1.5× 提前发现（sub-additive），故不设常开；开关保留供退回 shaped_v1/legacy 时启用。`entropy_coef` 记入 TensorBoard `training/entropy_coef`。 |
| `best.pt` 选取判据 | **纯 return → 双键（成功率优先、return 决胜）** | §3.5：修 hover 纯 return 平台盲区；旧 ckpt 靠哨兵 `-1` 回退，续训兼容。hover success 判据同步改为连续稳定帧占比。 |
| 收敛早停 `train.early_stop` | **新增开关，默认 `False`** | §3.5：开启后平台连续 `patience` 点即 break（hover 4/landing 8，各有 min_episodes 兜底）。run-control 旋钮，不写 `config.yaml`。best 双键已保护产物，早停纯为省算力。 |

配套：`example_inference.py` 对新 `config.yaml`（含 `obs_forecast`、`landing_reward=shaped_v2`）自动读取，旧 9 维 ckpt 仍走元数据缺失回退；实验对比脚本 `run_comparison.py` 的默认值保持不变以维系已录制配方的可复现性。
