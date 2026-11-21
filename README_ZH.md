# 基于强化学习的火箭回收

作者：[Zhengxia Zou 博士](https://zhengxiazou.github.io/)。

一个轻量的 2D 火箭模拟器，配有用于**悬停（hovering）**和**着陆（landing）**的强化学习智能体，灵感来自 SpaceX 的火箭回收。当前实现使用 PPO，可在本地运行，并带有实时训练曲线和周期性仿真预览。

> **致谢：** 本项目基于 [jiupinjia/rocket-recycling](https://github.com/jiupinjia/rocket-recycling)（作者：[Zhengxia Zou](https://zhengxiazou.github.io/)）改进而来，核心思路、模拟器设计与大部分素材均来源于该仓库。衷心感谢原作者的启发与开源分享。

## 2026 年 9 月更新

- **PPO-Clip + GAE：** 归一化优势、熵正则化、梯度裁剪，以及基于 KL 的提前停止。每条 rollout 最多复用四个优化 epoch。
- **批量训练：** 32 个独立环境各采集 128 步，每轮 rollout 产生 4,096 条 transition。环境步进在单进程内顺序执行；神经网络推理和学习则是批量的。这并不会启动 32 个 worker 进程。
- **物理状态编码：** 使用缩放后的位置/速度输入以及正弦/余弦姿态特征，取代原先的高频位置映射。
- **二次空气阻力：** 加速度为 `a_drag = -k * |v| * v`，其中 `k = 0.004 m^-1`。阻力与运动方向相反，并随速度平方缩放。该系数保留了原始模拟器约 49.5 m/s 的终端下降速度；这是一次仿真标定，而非实测的火箭气动模型。
- **着陆奖励重新设计：** 随高度变化的下降速度引导、横向对齐、姿态/角速度反馈、进度奖励，以及明确的失败/超时惩罚。坠毁不再获得被剩余 episode 时间放大的高额正奖励。
- **日志与续训：** TensorBoard 标量、带滑动平均的周期性 `reward_curve.png` 快照、近期成功率，以及保存环境配置的 checkpoint。进程内预览窗口和实时 matplotlib 曲线目前在 `example_train.py` 中被禁用（相关代码保留但已注释掉）。

由于在二次阻力对比中，原始悬停奖励能更快学会稳定悬停，因此仍作为默认值。更精确的悬停奖励可通过 `hover_reward = "shaped_v1"` 启用；它能改善最终定位精度，但代价是初期学习更慢。

## 最新结果

以下动画和曲线导自于 2026 年 9 月 6 日的本地 PPO checkpoint。它们使用二次阻力：原始的悬停奖励和重新设计的着陆奖励。

| 悬停 | 着陆 |
| :---: | :---: |
| ![PPO 悬停仿真](gallery/hover_ppo.gif) | ![PPO 着陆仿真](gallery/landing_ppo.gif) |
| ![PPO 悬停奖励曲线](gallery/hover_ppo_rewards.jpg) | ![PPO 着陆奖励曲线](gallery/landing_ppo_rewards.jpg) |

Checkpoint 快照：悬停为 **3,384 个已完成 episode / 2,596,864 个环境步**；着陆为 **10,462 个 episode / 3,190,784 步**。蓝色线表示 episode 奖励；橙色线表示 50-episode 滑动平均。每个动画都是一次采样的 rollout（seed 0），而非成功率估计。着陆 rollout 满足模拟器的触地判据；悬停则跑满 800 步的 episode。GIF 以近似仿真的真实时间播放。

### 受控奖励对比

![二次阻力下的成功率](gallery/quadratic_reward_comparison.png)

以上所有曲线都使用相同的二次动力学和 PPO 设置。每种奖励配置都从 seed 0、1、2 从零开始训练，然后在每个 checkpoint 处针对每个 seed 在 64 条采样策略 episode 上评估。阴影区域表示跨训练 seed 的最小–最大值范围。这些受控运行与上面的最新 checkpoint 快照是分开的。

| 任务与训练预算 | 原始奖励 | 重新设计的奖励 |
| :--- | ---: | ---: |
| 着陆，1,048,576 个环境步 | 2.1% 成功 | **63.0% 成功** |
| 着陆，2,097,152 个环境步 | 14.6% 成功 | **91.7% 成功** |
| 悬停，524,288 个环境步 | **100% 稳定悬停** | 0.0% 稳定悬停 |
| 悬停，2,097,152 个环境步 | 99.0% 稳定悬停 | 99.0% 稳定悬停 |

在 2,097,152 步时，可选的悬停奖励将最终窗口内的平均位置误差从约 18.1 m 降低到 1.5 m。默认值则优先考虑更快的初期掌握。

一个独立的评估 seed（在调参期间未使用）表明，在最终 checkpoint 处所选的默认配置给出了 **89.6% 着陆成功率**和 **97.4% 稳定悬停率**（每个任务 192 个 episode）。着陆使用原始触地条件：速度 <15 m/s，水平误差 <50 m，倾斜 <10°，角速度 <10°/s。稳定悬停要求跑满 800 步的 episode，且最后 100 步中至少有 80 步位于距目标 50 m 内、速度低于 5 m/s、且与竖直方向夹角在 10° 以内。

这些是有限样本结果，并非对每次运行的保证。奖励量级在不同奖励定义之间不可比较。训练曲线仍可能波动。批量处理提升的是计算吞吐量；而 PPO 和奖励设计影响的是学习所需的经验量。

## 安装

已在 Python 3.9、PyTorch 2.8、NumPy 1.26.4、Matplotlib 3.9 和 OpenCV 4.11 下测试通过。

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

或者，`python -m pip install -e .` 会从 `pyproject.toml` 安装相同的依赖，并一并安装 `rocket-recycling-ppo` 包。

在 Windows 上，用 `.venv\Scripts\activate` 激活环境。对于 PyCharm，选择该虚拟环境的 Python 解释器。训练和推理窗口需要一个桌面会话。

## 训练

设置通过 argparse 来自 YAML 配置文件（默认 `cfg/landing.yaml`）；任何 CLI 参数都会覆盖文件中的对应值。可直接在 PyCharm 中运行，或：

```sh
python example_train.py                                  # 使用 cfg/landing.yaml
python example_train.py --config cfg/hover.yaml          # 另一个配置文件
python example_train.py --task landing --landing-reward shaped_v1 --entropy-start 0.05
```

`python example_train.py --help` 会列出所有参数（`--task`、`--seed`、`--max-episode`、`--save-interval`、`--eval-episodes`、`--resume/--no-resume`、`--resume-from`、`--max-steps`、`--num-envs`、`--rollout-steps`、`--drag-model`、`--drag-coefficient`、`--landing-reward`、`--hover-reward`、`--obs-forecast/--no-obs-forecast`、`--gamma`、`--gae-lambda`、`--learning-rate`、`--ppo-epochs`、`--minibatch-size`、`--entropy-coef`、`--entropy-start/-end/-decay-episodes`、`--early-stop/--no-early-stop`、`--early-stop-success-bar/-patience/-reward-eps/-min-episodes`）。

关键设置（完整带注释的列表见 `cfg/landing.yaml` 与 `cfg/hover.yaml` 中的注释）：

```yaml
task: landing                # 'hover' 或 'landing'
seed: 0
train:
  max_steps: 800             # 同时用于 step_id 特征缩放
  num_envs: 32
  rollout_steps: 128
  early_stop:                # 可选；默认关闭 -> 一直运行到 max_episode
    enabled: false
environment:
  landing_reward: 'shaped_v2'   # 默认；'shaped_v1' = 硬悬崖，'legacy' = 原始
  obs_forecast: false           # true -> 11 维刹车预测特征（9 -> 11）
  hover_reward: 'legacy'
  drag_model: 'quadratic'
  drag_coefficient: 0.004
hyperparameters:
  entropy_schedule: null        # [0.05, 0.01, 30000] -> 从 0.05 退火到 0.01；null 保持 entropy_coef = 0.01
```

输入的 YAML 会被展平，并以与历史运行完全相同的 schema（`algorithm/task/max_steps/num_envs/rollout_steps/environment/hyperparameters`）保存为运行文件夹内的 `config.yaml`，`example_inference.py` 和续训一致性检查会直接读取它。

常用控制项：

| 设置 | 行为 |
| :--- | :--- |
| `train.max_episode` | 目标总完成 episode 数（含续训进度）；在 rollout 边界处停止。代码内置默认 50001；附带配置取 30000（着陆）/ 15000（悬停）。 |
| `train.save_interval = 1000` | 每 1,000 个已完成 episode：刷写 CSV、运行确定性评估、保存 `latest.pt` / `best.pt`，并重写 `reward_curve.png`。 |
| `train.eval_episodes = 10` | 每次确定性评估的 episode 数（决定 `best.pt` 的选择）。代码内置默认 10，即成功率分辨率仅 0.1；`cfg/landing.yaml` 取 20。 |
| `resume: true` | 若存在匹配的 checkpoint 则续训。 |
| `resume_from` | 要续训的现有运行文件夹；为 `null` 时创建新的带时间戳的文件夹。 |
| `train.early_stop` | 可选的收敛提前停止（默认关闭）。启用后，当确定性评估在收敛平台上连续 `patience` 个保存点保持稳定时（`success >= success_bar` 且 `eval_return` 在历史最优的 `reward_eps` 范围内），循环即中断，且绝不会早于 `min_episodes`。任务相关的默认值：悬停 `patience 4 / min 3000`，着陆 `patience 8 / min 5000`。`cfg/hover.yaml` 已启用该开关（在实测的 50k 评估曲线上回放 `should_stop`，于 ep4002 触发）。 |

**收敛提前停止（`train.early_stop`，默认关闭）。** 在双键 `best.pt` 判据已经将产物冻结在真正最优值的前提下，唯一剩下的早停理由是算力。启用该开关会在评估平台上停止运行——单次下降就会重置倒计时，因此它能挺过着陆发现阶段的 argmax 振荡，而不会因为一次虚假的 100% 而停止；同时，对于悬停任务，它会在后期漂移窗口出现之前就很早停止——这些漂移在 50k 局的运行中约出现在 31k/47k 局处。漂移信号本身仍保留在 `success_curve.png` 中用于监控；它是有意不作为停止触发条件的。当依赖该触发器时，请将 `eval_episodes` 提高到 ≥20，以免把量化噪声误判为平台下降。这是一个运行控制旋钮（和 `max_episode` 一样），因此不会写入保存的 `config.yaml`，也不影响 checkpoint 兼容性。

**推荐默认：9feat + `shaped_v2`。** 依据发现阶段消融实验（`docs/landing_ablation_experiments.md`），默认配置使用 9 维观测特征配合软悬崖 `shaped_v2` 着陆奖励、原始的硬初始状态（无课程学习）以及恒定的熵系数进行训练。有三种独立的加速手段可以缩短发现阶段——刹车预测特征（`obs_forecast: true`）、软悬崖奖励（`landing_reward: 'shaped_v2'`）、熵退火（`entropy_schedule: [0.05, 0.01, 30000]`）——但它们是**次可加的**：任一单独启用基本就能打开狭窄的成功率瓶颈，因此再叠加其他手段收益甚微。所以特征和熵开关默认保持关闭，作为可选实验；一次只切换一个，并在硬初始化的 `eval_landing` 指标上对比（这是唯一可在不同奖励方案之间比较的度量）。

原先的实时可视化开关（`show_curve`、`plot_every`、`render_every`）目前在 `example_train.py` 中已被注释掉；请通过 TensorBoard（`tensorboard --logdir ckpts`）或每个运行文件夹内的 `reward_curve.png` 快照来观察训练进度。

按 **Ctrl+C** 可刷写 episode CSV 并保存 `latest.pt`，最多丢失一个 rollout 批次。评估 episode 只在保存阈值处运行；它们的奖励不会进入训练曲线，并且其随机数状态会在运行后被恢复。

Checkpoint 保存在 `ckpts/<task>_ppo_<drag_model>_<drag_coefficient>/<timestamp>/` 下，例如 `ckpts/landing_ppo_quadratic_0.004/20260921165910/`。其中包含权重、优化器状态、奖励/成功历史，以及物理/奖励设置。进行中的环境轨迹和随机数状态不会被恢复。更改物理或奖励时，请使用新的 `ckpt_folder`；不兼容的 checkpoint 设置会被拒绝。推理额外从 `config.yaml` 读取 `max_steps`，并将 checkpoint 的 `state_scale` 与当前环境进行校验。

## 推理

在 `example_inference.py` 顶部设置 `task`，并在需要时设置 `ckpt_path`：

```sh
python example_inference.py
```

推理会读取保存的环境设置和 `max_steps`，将 checkpoint 的 `state_scale` 与重建的环境进行校验，并展示一次采样的策略 rollout。模型权重由训练生成，未包含在本仓库中。原始 actor-critic 实现的 checkpoint 与当前 PPO 网络不兼容。

## 测试

核心单元测试（GAE 递归、姿态环绕、触地判据、shaped 奖励符号、CSV 加载）无需训练运行或显示器：

```sh
python tests/test_core.py
# 或者，在已安装 pytest 的情况下：
python -m pytest tests
```

## 代码结构

| 文件 | 用途 |
| :--- | :--- |
| `example_train.py` | YAML 配置驱动的训练循环、绘图与 checkpoint 保存。 |
| `example_inference.py` | 加载 PPO checkpoint 并展示一次 rollout。 |
| `src/ppo.py` | 策略/价值网络、多环境采集器、GAE 和 PPO 更新。 |
| `src/rocket.py` | 动力学、动作空间、奖励、终止条件和火箭渲染。 |
| `src/training_visuals.py` | 奖励曲线与独立策略预览辅助函数（当前在训练中被禁用）。 |
| `src/utils.py` | 几何与图像辅助函数。 |
| `tests/test_core.py` | 针对上述组件的单元测试。 |
| `gallery/` | README 图片、当前动画和原始项目视觉素材。 |

本地 checkpoint、缓存和编辑器设置已被 Git 排除。运行本项目不需要任何基准测试或本地部署脚本。

## 模拟器与原始项目

火箭是 2D 平面内的刚体，配有一台推力矢量发动机。九个离散动作组合了三档推力水平（0.2g、1.0g、2.0g）与三种喷管角速度（0、+30°、-30° 每秒）。着陆开始时大致水平（±85°），高度约 510 m，垂直速度为 -50 m/s。仿真假设无风且有效阻力系数恒定；它不建模随高度变化的空气密度、气动力矩或随姿态变化的迎风面积。

![模拟器配置](gallery/config.jpg)

2021 年的原始版本使用线性阻力和 actor-critic 智能体。其原始视频和动画作为历史结果保留在下方，与当前的 PPO 实验相区分。

[![原始一分钟演示](https://img.youtube.com/vi/gsIiniJMr3E/0.jpg)](https://www.youtube.com/watch?v=gsIiniJMr3E)

| 原始悬停 | 原始着陆 |
| :---: | :---: |
| ![原始悬停](gallery/h_20k.gif) | ![原始着陆](gallery/l_11k.gif) |

![原始 SN10 对比](gallery/belly_flop.gif)

原始真实飞行图像来源：[Jack Beyer](https://twitter.com/thejackbeyer/status/1367364251233497095)。

## 参考资料

- [PPO-Clip — OpenAI Spinning Up](https://spinningup.openai.com/en/latest/algorithms/ppo.html)
- [广义优势估计（Generalized Advantage Estimation）](https://arxiv.org/abs/1506.02438)
- [阻力方程 — NASA Glenn 研究中心](https://www1.grc.nasa.gov/beginners-guide-to-aeronautics/drag-equation/)

## 许可证

<a rel="license" href="http://creativecommons.org/licenses/by-nc-sa/4.0/"><img alt="Creative Commons License" style="border-width:0" src="https://i.creativecommons.org/l/by-nc-sa/4.0/88x31.png" /></a><span xmlns:dct="http://purl.org/dc/terms/" property="dct:title">  Rocket-recycling</span> by <a xmlns:cc="http://creativecommons.org/ns#" href="http://www-personal.umich.edu/~zzhengxi/">Zhengxia Zou</a> 采用 <a rel="license" href="http://creativecommons.org/licenses/by-nc-sa/4.0/">知识共享 署名-非商业性使用-相同方式共享 4.0 国际许可协议</a> 授权。



## 引用

```
@misc{zou2021rocket,
  author = {Zhengxia Zou},
  title = {Rocket-recycling with Reinforcement Learning},
  year = {2021},
  publisher = {GitHub},
  journal = {GitHub repository},
  howpublished = {\url{https://github.com/jiupinjia/rocket-recycling}}
}
```
