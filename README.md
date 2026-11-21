# Rocket-recycling with Reinforcement Learning

Developed by [Zhengxia Zou, Ph.D.](https://zhengxiazou.github.io/).

A lightweight 2D rocket simulator with reinforcement-learning agents for **hovering** and **landing**, inspired by SpaceX rocket recovery. The current implementation uses PPO and runs locally with live training curves and periodic simulation previews.

> **Acknowledgments:** This project is derived from and improved upon [jiupinjia/rocket-recycling](https://github.com/jiupinjia/rocket-recycling) by [Zhengxia Zou](https://zhengxiazou.github.io/). The core idea, simulator design and most visual assets originate from that repository. Many thanks to the original author for the inspiration and for sharing the work openly.

## September 2026 update

- **PPO-Clip + GAE:** normalized advantages, entropy regularization, gradient clipping and KL-based early stopping. Each rollout is reused for up to four optimization epochs.
- **Batched training:** 32 independent environments collect 128 steps each, producing 4,096 transitions per rollout. Environment steps run sequentially in one process; neural-network inference and learning are batched. This does not launch 32 worker processes.
- **Physical state encoding:** scaled position/velocity inputs and sine/cosine orientation features replace the original high-frequency positional mapping.
- **Quadratic aerodynamic drag:** acceleration is `a_drag = -k * |v| * v`, with `k = 0.004 m^-1`. Drag opposes motion and scales with speed squared. The coefficient preserves the original simulator's approximately 49.5 m/s terminal descent speed; it is a simulation calibration, not a measured rocket aerodynamic model.
- **Landing reward redesign:** altitude-dependent descent-speed guidance, lateral alignment, attitude/rate feedback, progress rewards, and explicit failure/timeout penalties. Crashes no longer receive large positive rewards amplified by remaining episode time.
- **Logging and resume:** TensorBoard scalars, a periodic `reward_curve.png` snapshot with moving average, recent success rates, and checkpoints that store the environment configuration. The in-process preview windows and live matplotlib curve are currently disabled in `example_train.py` (their code is kept, commented out).

The original hovering reward remains the default because it acquired stable hovering faster in the quadratic-drag comparison. A more precise hovering reward is available as `hover_reward = "shaped_v1"`; it improves final positioning at the cost of slower initial learning.

## Latest results

The following animations and curves were exported from local PPO checkpoints on September 6, 2026. They use quadratic drag: the original hovering reward and the redesigned landing reward.

| Hovering | Landing |
| :---: | :---: |
| ![PPO hovering simulation](gallery/hover_ppo.gif) | ![PPO landing simulation](gallery/landing_ppo.gif) |
| ![PPO hovering reward curve](gallery/hover_ppo_rewards.jpg) | ![PPO landing reward curve](gallery/landing_ppo_rewards.jpg) |

Checkpoint snapshots: hovering at **3,384 completed episodes / 2,596,864 environment steps**; landing at **10,462 episodes / 3,190,784 steps**. Blue lines show episode reward; orange lines show a 50-episode moving average. Each animation is one sampled rollout (seed 0), not a success-rate estimate. The landing rollout meets the simulator's touchdown criteria; hovering runs for the full 800-step episode. The GIFs play at approximately simulated real time.

### Controlled reward comparison

![Success rates under quadratic drag](gallery/quadratic_reward_comparison.png)

All curves above use the same quadratic dynamics and PPO settings. Each reward configuration was trained from scratch with seeds 0, 1 and 2, then evaluated on 64 sampled-policy episodes per seed at each checkpoint. Shading shows the minimum–maximum range across training seeds. These controlled runs are separate from the latest checkpoint snapshots above.

| Task and training budget | Original reward | Redesigned reward |
| :--- | ---: | ---: |
| Landing, 1,048,576 environment steps | 2.1% success | **63.0% success** |
| Landing, 2,097,152 environment steps | 14.6% success | **91.7% success** |
| Hovering, 524,288 environment steps | **100% stable hovering** | 0.0% stable hovering |
| Hovering, 2,097,152 environment steps | 99.0% stable hovering | 99.0% stable hovering |

At 2,097,152 steps, the optional hovering reward reduced mean final-window position error from about 18.1 m to 1.5 m. The default prioritizes faster initial acquisition.

A separate evaluation seed, unused during tuning, gave **89.6% landing success** and **97.4% stable hovering** for the selected defaults at the final checkpoint (192 episodes per task). Landing uses the original touchdown conditions: speed <15 m/s, horizontal error <50 m, tilt <10°, and angular speed <10°/s. Stable hovering requires an 800-step episode with at least 80 of the final 100 steps within 50 m of the target, below 5 m/s, and within 10° of upright.

These are finite-sample results, not guarantees for every run. Reward magnitudes are not comparable across different reward definitions. Training curves may still fluctuate. Batching improves computational throughput; PPO and reward design affect how much experience is needed to learn.

## Installation

Tested with Python 3.9, PyTorch 2.8, NumPy 1.26.4, Matplotlib 3.9 and OpenCV 4.11.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Alternatively, `python -m pip install -e .` installs the same dependencies from `pyproject.toml` together with the `rocket-recycling-ppo` package.

On Windows, activate the environment with `.venv\Scripts\activate`. For PyCharm, select the virtual environment's Python interpreter. Training and inference windows require a desktop session.

## Training

Settings come from a YAML config file (default `cfg/landing.yaml`) via argparse; any CLI flag overrides the value in that file. Run it directly in PyCharm or:

```sh
python example_train.py                                  # uses cfg/landing.yaml
python example_train.py --config cfg/hover.yaml          # another config file
python example_train.py --task landing --landing-reward shaped_v1 --entropy-start 0.05
```

`python example_train.py --help` lists every flag (`--task`, `--seed`, `--max-episode`, `--save-interval`, `--eval-episodes`, `--resume/--no-resume`, `--resume-from`, `--max-steps`, `--num-envs`, `--rollout-steps`, `--drag-model`, `--drag-coefficient`, `--landing-reward`, `--hover-reward`, `--obs-forecast/--no-obs-forecast`, `--gamma`, `--gae-lambda`, `--learning-rate`, `--ppo-epochs`, `--minibatch-size`, `--entropy-coef`, `--entropy-start/-end/-decay-episodes`, `--early-stop/--no-early-stop`, `--early-stop-success-bar/-patience/-reward-eps/-min-episodes`).

Key settings (see the comments in `cfg/landing.yaml` and `cfg/hover.yaml` for the full annotated list):

```yaml
task: landing                # 'hover' or 'landing'
seed: 0
train:
  max_steps: 800             # also feeds step_id feature scaling
  num_envs: 32
  rollout_steps: 128
  early_stop:                # optional; default off -> runs to max_episode
    enabled: false
environment:
  landing_reward: 'shaped_v2'   # default; 'shaped_v1' = hard cliff, 'legacy' = original
  obs_forecast: false           # true -> 11-dim braking-forecast features (9 -> 11)
  hover_reward: 'legacy'
  drag_model: 'quadratic'
  drag_coefficient: 0.004
hyperparameters:
  entropy_schedule: null        # [0.05, 0.01, 30000] -> anneal 0.05->0.01; null keeps entropy_coef = 0.01
```

The input YAML is flattened and saved into the run folder as `config.yaml` with the exact same schema as historical runs (`algorithm/task/max_steps/num_envs/rollout_steps/environment/hyperparameters`), which `example_inference.py` and the resume consistency checks read directly.

Useful controls:

| Setting | Behavior |
| :--- | :--- |
| `train.max_episode` | Target total completed episodes, including resumed progress; stops at a rollout boundary. Code default 50001; shipped configs use 30000 (landing) / 15000 (hover). |
| `train.save_interval = 1000` | Every 1,000 completed episodes: flush CSV, run deterministic evaluation, save `latest.pt` / `best.pt`, and rewrite `reward_curve.png`. |
| `train.eval_episodes = 10` | Episodes per deterministic evaluation (drives `best.pt` selection). Code default 10, i.e. 0.1 success resolution; `cfg/landing.yaml` ships 20. |
| `resume: true` | Resume a matching checkpoint if one exists. |
| `resume_from` | Existing run folder to resume; when `null`, a new timestamped folder is created. |
| `train.early_stop` | Optional convergence early stop (default off). When enabled the loop breaks once the deterministic eval has been on the converged plateau for `patience` consecutive save points (`success >= success_bar` and `eval_return` within `reward_eps` of the running best), never before `min_episodes`. Task-aware defaults: hover `patience 4 / min 3000`, landing `patience 8 / min 5000`. `cfg/hover.yaml` ships it enabled (replayed on the measured 50k eval curve it stops at ep4002). |

**Convergence early stop (`train.early_stop`, default off).** With the dual-key `best.pt` criterion already freezing the artifact at the true optimum, the only remaining reason to halt early is compute. Enabling the switch stops the run on the eval plateau — a single dip resets the countdown, so it rides out the landing discovery-phase argmax oscillation instead of stopping on a false 100%, and it halts hover well before the ~31k/47k drift windows seen in the 50k run. The drift signal itself stays in `success_curve.png` for monitoring; it is deliberately not a stop trigger. This is a run-control knob (like `max_episode`), so it is not written into the saved `config.yaml` and does not affect checkpoint compatibility. Raise `eval_episodes` to ≥20 when relying on the trigger so quantization noise is not mistaken for a plateau dip.

**Recommended default: 9feat + `shaped_v2`.** Following the discovery-phase ablation (`docs/landing_ablation_experiments.md`), the default config trains the 9-feature observation with the soft-cliff `shaped_v2` landing reward, the original hard initial state (no curriculum), and a constant entropy coefficient. Three independent accelerators can shorten the discovery phase — braking-forecast features (`obs_forecast: true`), the soft-cliff reward (`landing_reward: 'shaped_v2'`), and entropy annealing (`entropy_schedule: [0.05, 0.01, 30000]`) — but they are **sub-additive**: any one alone largely opens the narrow success-gate bottleneck, so stacking the others adds little. The feature and entropy switches therefore stay off by default as optional experiments; flip only one at a time and compare on the hard-init `eval_landing` metric (the only measure comparable across reward schemes).

The former live-visualization switches (`show_curve`, `plot_every`, `render_every`) are currently commented out in `example_train.py`; watch training progress through TensorBoard (`tensorboard --logdir ckpts`) or the `reward_curve.png` snapshot inside each run folder.

Press **Ctrl+C** to flush the episode CSV and save `latest.pt`, losing at most one rollout batch. Evaluation episodes run at save thresholds only; their rewards do not enter the training curve, and their random-number state is restored afterward.

Checkpoints are saved under `ckpts/<task>_ppo_<drag_model>_<drag_coefficient>/<timestamp>/`, for example `ckpts/landing_ppo_quadratic_0.004/20260921165910/`. They contain weights, optimizer state, reward/success history, and physics/reward settings. In-progress environment trajectories and random-number state are not restored. When changing physics or rewards, use a new `ckpt_folder`; incompatible checkpoint settings are rejected. Inference additionally reads `max_steps` from `config.yaml` and verifies the checkpoint's `state_scale` against the current environment.

## Inference

Set `task` and, if needed, `ckpt_path` at the top of `example_inference.py`:

```sh
python example_inference.py
```

Inference reads the saved environment settings and `max_steps`, verifies the checkpoint's `state_scale` against the rebuilt environment, and displays a sampled policy rollout. Model weights are generated by training and are not included in this repository. Checkpoints from the original actor-critic implementation are incompatible with the current PPO network.

## Tests

Core unit tests (GAE recursion, attitude wrapping, touchdown criteria, shaped reward signs, CSV loading) need no training run or display:

```sh
python tests/test_core.py
# or, with pytest installed:
python -m pytest tests
```

## Code layout

| File | Purpose |
| :--- | :--- |
| `example_train.py` | YAML-config-driven training loop, plotting and checkpointing. |
| `example_inference.py` | Load a PPO checkpoint and display a rollout. |
| `src/ppo.py` | Policy/value networks, multi-environment collector, GAE and PPO updates. |
| `src/rocket.py` | Dynamics, action space, rewards, termination and rocket rendering. |
| `src/training_visuals.py` | Reward curve and independent policy preview helpers (currently disabled in training). |
| `src/utils.py` | Geometry and image helpers. |
| `tests/test_core.py` | Unit tests for the components above. |
| `gallery/` | README figures, current animations and original project visuals. |

Local checkpoints, caches and editor settings are excluded from Git. No benchmark or local deployment scripts are required to run the project.

## Simulator and original project

The rocket is a rigid body in a 2D plane with a thrust-vectoring engine. The nine discrete actions combine three thrust levels (0.2g, 1.0g, 2.0g) with three nozzle angular velocities (0, +30°, -30° per second). Landing begins approximately horizontal (±85°), around 510 m altitude, with a vertical speed of -50 m/s. The simulation assumes still air and a constant effective drag coefficient; it does not model altitude-dependent density, aerodynamic torque or attitude-dependent frontal area.

![Simulator configuration](gallery/config.jpg)

The original 2021 version used linear drag and an actor-critic agent. Its original video and animations are retained below as historical results, distinct from the current PPO experiments.

[![Original one-minute demo](https://img.youtube.com/vi/gsIiniJMr3E/0.jpg)](https://www.youtube.com/watch?v=gsIiniJMr3E)

| Original hovering | Original landing |
| :---: | :---: |
| ![Original hovering](gallery/h_20k.gif) | ![Original landing](gallery/l_11k.gif) |

![Original SN10 comparison](gallery/belly_flop.gif)

Original real-flight imagery credit: [Jack Beyer](https://twitter.com/thejackbeyer/status/1367364251233497095).

## References

- [PPO-Clip — OpenAI Spinning Up](https://spinningup.openai.com/en/latest/algorithms/ppo.html)
- [Generalized Advantage Estimation](https://arxiv.org/abs/1506.02438)
- [Drag equation — NASA Glenn Research Center](https://www1.grc.nasa.gov/beginners-guide-to-aeronautics/drag-equation/)

## License

<a rel="license" href="http://creativecommons.org/licenses/by-nc-sa/4.0/"><img alt="Creative Commons License" style="border-width:0" src="https://i.creativecommons.org/l/by-nc-sa/4.0/88x31.png" /></a><span xmlns:dct="http://purl.org/dc/terms/" property="dct:title">  Rocket-recycling</span> by <a xmlns:cc="http://creativecommons.org/ns#" href="http://www-personal.umich.edu/~zzhengxi/">Zhengxia Zou</a> is licensed under a <a rel="license" href="http://creativecommons.org/licenses/by-nc-sa/4.0/">Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International License</a>.



## Citation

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
