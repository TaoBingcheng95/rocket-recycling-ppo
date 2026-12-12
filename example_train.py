# python example_train.py --config cfg/landing.yaml
import argparse
import random
import time
from collections import deque
from pathlib import Path
import csv
from datetime import datetime
import argparse

import yaml
import numpy as np
import torch
import matplotlib.pyplot as plt

from torch.utils.tensorboard import SummaryWriter

from src.rocket import Rocket
from src.ppo import PPOActorCritic, PPOCollector, update_ppo

# Episode-level CSV record: Episode/Reward + terminal physical quantities + terminal flags
# Physical quantities are in real units (position m, velocity m/s, angle rad, step count)
# Terminal flags (Crash/Landing) are mutually exclusive (0/1)
# Success is the collector's task-specific criterion evaluated at episode end
# (landing: touchdown checks; hover: >=80% stable frames in the final 100-step window)
CSV_HEADER = ['Episode', 'Reward',
              'X', 'Y', 'Vx', 'Vy', 'Theta', 'Vtheta', 'StepId', 'Phi',
              'Crash', 'Landing', 'Success']


def load_episode_csv(csv_path, task):
    """Load episode records from CSV, skip header, return list of tuples.

    Rows with the explicit Success column are used as-is. Legacy 12-column rows
    (written before the Success column existed) are back-filled with the old
    inference so that resumed runs can still be loaded.
    """
    records = []
    skipped = 0
    if csv_path.exists():
        with open(csv_path, 'r', newline='') as f:
            reader = csv.reader(f)
            for row in reader:
                # Skip empty lines and any header row (old 12-column or new 13-column)
                if not row or row[0] == 'Episode':
                    continue
                try:
                    # Parse: Episode, Reward, X, Y, Vx, Vy, Theta, Vtheta, StepId, Phi,
                    #        Crash, Landing[, Success]
                    values = [
                        int(row[0]), float(row[1]),
                        float(row[2]), float(row[3]), float(row[4]), float(row[5]),
                        float(row[6]), float(row[7]), int(row[8]), float(row[9]),
                        int(row[10]), int(row[11])
                    ]
                except (ValueError, IndexError):
                    # Half-written row (e.g., process killed mid-flush): drop it.
                    skipped += 1
                    continue
                if len(row) > 12:
                    # Success may be a continuous hover fraction (float) or a landing
                    # 0/1; parse as float so a hover fraction is never truncated.
                    values.append(float(row[12]))
                elif task == 'landing':
                    values.append(float(values[11]))
                else:
                    # Legacy hover fallback: timeout without crash (approximation,
                    # the per-frame fraction is unrecoverable from old 12-column rows)
                    values.append(1.0 if (values[10] == 0 and values[11] == 0) else 0.0)
                records.append(tuple(values))
    if skipped:
        print('[warn] %s: skipped %d corrupt row(s) on resume' % (csv_path, skipped))
    records.sort(key=lambda r: r[0])
    return records


def flush_episode_csv(csv_path, records):
    """Append new episode records to CSV (write header if file doesn't exist)."""
    if not records:
        return
    write_header = not csv_path.exists()
    with open(csv_path, 'a', newline='') as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(CSV_HEADER)
        writer.writerows(records)


def save_config(config, config_path):
    """Save training configuration to YAML file."""
    with open(config_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)


def load_config(config_path):
    """Load training configuration from YAML file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def build_ckpt(net, env, episode, update_id, steps, best_eval_return=float('-inf'),
               best_eval_success=-1.0):
    """Build checkpoint: weights + optimizer + scheduler + training state + state_scale."""
    ckpt_dict = {
        'episode_id': episode,
        'updates': update_id,
        'steps': steps,
        # 'model_state_dict' replaces the legacy actor-critic-era name 'model_G_state_dict';
        # loaders still accept the old key for checkpoints written before the rename.
        'model_state_dict': net.state_dict(),
        'optimizer': net.optimizer.state_dict(),
        # state_scale for normalization compatibility check on resume/inference
        'state_scale': env.state_scale.tolist(),
        'best_eval_return': best_eval_return,
        # 双键 best 判据的成功率分量；旧 ckpt 无此键，resume 回退 -1 见 is_improvement
        'best_eval_success': best_eval_success,
    }
    if net.scheduler is not None:
        ckpt_dict['scheduler'] = net.scheduler.state_dict()
    return ckpt_dict


def is_improvement(success, ret, best_success, best_return):
    """best.pt 选择判据：成功率优先、return 决胜（字典序比较 (success, return)）。

    纯 return 判据在 hover 上失效：legacy 奖励对成功/失败局都给满 800 步的
    平台回报（~367），best 会冻结在第一个碰巧刷高 return 的评估点而对后期
    成功率回摆无感知。landing 侧成功局终端奖励比失败局高 ~200 量级，return
    已强编码成功信息，双键判据的实践选点与原判据几乎重合。
    best_success=-1 是旧 ckpt（无 best_eval_success 键）的回退哨兵：首轮评估
    必然 success >= 0 > -1 而直接覆盖旧 best 分数，等价于原 return-only 语义。
    """
    return (success, ret) > (best_success, best_return)


# Convergence-based early stop (default OFF -> behaviour is bit-identical to
# before). When enabled, the while-loop breaks once the deterministic eval has
# sat on the converged plateau for `patience` consecutive save points. This
# rides out the landing discovery-phase argmax oscillation (a single dip
# restarts the countdown) and stops hover well before the ~31k/47k drift
# windows seen in the 50k run. Values are task-aware defaults, overridable per
# run via the train.early_stop YAML subsection or the --early-stop* CLI flags.
_EARLY_STOP_DEFAULTS = {
    'hover':   dict(enabled=False, success_bar=1.0, patience=4,
                    reward_eps=0.5, min_episodes=3000),
    'landing': dict(enabled=False, success_bar=1.0, patience=8,
                    reward_eps=0.5, min_episodes=5000),
}


def should_stop(completed, eval_success, eval_return, best_return,
                conv_streak, success_bar, patience, reward_eps, min_episodes):
    """One save/eval-point step of the convergence early-stop counter.

    A point counts as converged when the deterministic eval success is at or
    above ``success_bar`` AND the eval return sits within ``reward_eps`` of the
    running best (the reward plateau). ``conv_streak`` increments on a converged
    point and resets to 0 otherwise, so any dip restarts the countdown and a
    premature stop during oscillation is avoided. Training stops once the streak
    reaches ``patience`` and at least ``min_episodes`` have completed. A pure
    function so it is unit-testable without running training.
    Returns (stop: bool, new_streak: int).
    """
    converged_point = (eval_success >= success_bar
                       and eval_return >= best_return - reward_eps)
    conv_streak = conv_streak + 1 if converged_point else 0
    stop = completed >= min_episodes and conv_streak >= patience
    return stop, conv_streak


def resolve_early_stop(raw, task):
    """Merge task-aware defaults <- train.early_stop (or top-level early_stop) YAML.

    CLI overrides are written into raw by apply_cli_overrides before this runs,
    so a single read covers file + flag sources. Types are cast and validated so
    a malformed subsection fails loudly at config build instead of silently
    disabling the switch.
    """
    merged = dict(_EARLY_STOP_DEFAULTS[task])
    section = (raw.get('train') or {}).get('early_stop') or raw.get('early_stop')
    if isinstance(section, dict):
        merged.update(section)
    merged['enabled'] = bool(merged['enabled'])
    merged['success_bar'] = float(merged['success_bar'])
    merged['patience'] = int(merged['patience'])
    merged['reward_eps'] = float(merged['reward_eps'])
    merged['min_episodes'] = int(merged['min_episodes'])
    if merged['patience'] <= 0:
        raise ValueError('early_stop.patience must be > 0, got %r' % (merged['patience'],))
    if not 0.0 <= merged['success_bar'] <= 1.0:
        raise ValueError('early_stop.success_bar must be in [0, 1], got %r'
                         % (merged['success_bar'],))
    if merged['reward_eps'] < 0:
        raise ValueError('early_stop.reward_eps must be >= 0, got %r' % (merged['reward_eps'],))
    return merged


def load_model_state_dict(checkpoint):
    """Extract weights from a checkpoint, accepting the legacy key name."""
    state_dict = checkpoint.get('model_state_dict', checkpoint.get('model_G_state_dict'))
    if state_dict is None:
        raise KeyError('Checkpoint contains no model weights (model_state_dict)')
    return state_dict


def plot_reward_curve(rewards, out_path):
    """绘制训练回报曲线（raw + 50 点滑动平均）"""
    plt.figure()
    plt.plot(rewards, alpha=0.4, label="raw")
    if len(rewards) >= 50:
        ma = np.convolve(rewards, np.ones(50)/50, mode='valid')
        plt.plot(range(49, len(rewards)), ma, label="moving avg")
    plt.legend()
    plt.xlabel("Episode")
    plt.ylabel("Total Reward")
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()


def plot_success_curve(successes, out_path, run_id=None, window=500, task='landing'):
    """绘制任务达成度曲线（逐局值 + window 局滑动平均），与 reward_curve 同为周期产物。

    纵轴是任务达成度而非回报：判据由 collector._check_success 按 task 决定，
    不随 landing_reward 变，故跨奖励方案对比时这是唯一可比的口径；reward_curve 的
    回报量纲在 shaped_v1/v2 间不可直接比较（详见 docs/landing_ablation_experiments.md）。
    - landing：逐局 0/1（触地四维与门），滑动平均即着陆成功率；浅蓝阴影标出首次
      成功之后的工作区间，对应发现悬崖被偶然打开的位置。
    - hover：逐局为末 100 步稳定帧占比（连续量 ∈[0,1]），滑动平均反映悬停质量的
      渐变；不再画首成功阴影（连续指标从早期就非零，阴影无判别力）。
    """
    n = len(successes)
    if n == 0:
        return
    eps = np.arange(n)
    succ = np.asarray(successes, dtype=float)
    is_hover = (task == 'hover')
    plt.figure(figsize=(11, 6))
    per_label = 'per-episode stability fraction' if is_hover else 'per-episode (0/1)'
    win_label = ('%d-episode mean stability fraction' % window if is_hover
                 else '%d-episode window success rate' % window)
    plt.plot(eps, succ, color='lightblue', lw=0.8, alpha=0.7, label=per_label)
    if n >= window:
        ma = np.convolve(succ, np.ones(window) / window, mode='valid')
        plt.plot(eps[window - 1:], ma, color='tab:orange', lw=2, label=win_label)
    # 首次成功点到末尾涂阴影：之前全程贴 0，陡升即窄与门被偶然打开（仅 landing 有意义）
    if not is_hover and succ.any():
        hit = int(np.argmax(succ > 0))
        if hit < n - 1:
            plt.axvspan(hit, eps[-1], color='lightblue', alpha=0.3, zorder=0)
    title = '%s success rate vs EpisodeId' % ('Hover' if is_hover else 'Landing')
    if run_id:
        title += '  (run %s)' % run_id
    plt.title(title)
    plt.xlabel('EpisodeId')
    plt.ylabel('Stability fraction (last-100 frames)' if is_hover else 'Success rate')
    plt.ylim(-0.03, 1.05)
    plt.grid(alpha=0.3)
    plt.legend(loc='lower right')
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()


@torch.no_grad()
def evaluate(net, env, n_episodes, max_steps):
    """deterministic 评估，返回 (平均回报, 任务成功率)，作为 best.pt 的选择依据

    成功率按 task 分流，与 collector._check_success 同口径：
    - landing：触地瞬间四维与门（env.already_landing），二值 0/1；
    - hover：末 100 步稳定帧占比（连续量 ∈[0,1]），不再用旧的 ≥80% 二值门，
      以免收敛后长期饱和、无法提前反映漂移。
      训练侧滑窗由 PPOCollector 维护，单 env 评估路径需在此自行复现，
      否则 hover 会误用 already_landing 而恒为 0%。

    为何不用训练回报：训练局动作来自随机策略采样，且 32 个并行环境的回报
    受初始状态分布影响，用它挑 best 会挑到「运气好的一批」而非更好的策略；
    argmax 确定性策略的评估回报方差更低，选择信号更稳定。

    评估会消耗 env.reset() 的随机数，故进入前快照、退出时复原三套 RNG，
    保证评估不会挤掉后续训练局的初始状态（deterministic 分支不采样，
    因此不涉及 device 端 RNG，只需管 CPU）。
    """
    py_rng, np_rng, torch_rng = random.getstate(), np.random.get_state(), torch.get_rng_state()
    try:
        returns, successes = [], []
        for _ in range(n_episodes):
            state = env.reset()
            total = 0.0
            window = deque(maxlen=100)
            for _ in range(max_steps):
                action, *_ = net.get_action(state, deterministic=True)
                state, reward, done = env.step(action)
                total += reward
                if env.task == 'hover':
                    window.append(env.is_stable_hover(env.state))
                if done:
                    break
            returns.append(total)
            if env.task == 'hover':
                # continuous fraction of stable frames in the last-100 window,
                # same form as collector._check_success (unsaturated, drift-sensitive)
                successes.append(sum(window) / len(window) if len(window) else 0.0)
            else:
                successes.append(1.0 if env.already_landing else 0.0)
        return float(np.mean(returns)), float(np.mean(successes))
    finally:
        random.setstate(py_rng)
        np.random.set_state(np_rng)
        torch.set_rng_state(torch_rng)


def entropy_coef_at(episodes, entropy_coef, entropy_start, entropy_end, decay_episodes):
    """Linear entropy annealing driven by absolute completed episodes.

    Returns the constant ``entropy_coef`` when ``entropy_start`` is None (default,
    legacy behaviour). Otherwise ramps linearly ``entropy_start -> entropy_end`` over
    the first ``decay_episodes`` completed episodes, then holds at ``entropy_end``.
    A pure function of the absolute episode index, so a resumed run continues the
    curve correctly instead of restarting the ramp. entropy_coef is a per-call
    update_ppo argument, so no change to ppo.py is required.
    """
    if entropy_start is None:
        return entropy_coef
    frac = min(1.0, episodes / max(1, decay_episodes))
    return entropy_start + (entropy_end - entropy_start) * frac


DEFAULT_CONFIG_PATH = Path('cfg') / 'landing.yaml'

# Run-control knobs that live in the input YAML but not in the saved run
# config.yaml (they don't affect checkpoint compatibility); with their defaults
# matching the pre-YAML inline settings, so behaviour is unchanged.
_DEFAULT_CONTROL = dict(seed=0, max_episode=50001, save_interval=1000,
                        eval_episodes=10, resume=True, resume_from=None)


def build_arg_parser():
    """argparse entry: a base YAML config plus optional per-parameter overrides.

    Every flag defaults to None (or BooleanOptionalAction None) so it only takes
    effect when explicitly passed; provided flags override the value loaded from
    --config before validation/building. This keeps the file-driven workflow while
    allowing one-off experiments straight from the command line.
    """
    ap = argparse.ArgumentParser(
        description='PPO rocket landing/hover training. Settings come from a YAML '
                    f'config (--config, default {DEFAULT_CONFIG_PATH.as_posix()}); '
                    'any flag below overrides the value in that file.',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument('--config', type=str, default=str(DEFAULT_CONFIG_PATH),
                    help='base YAML config file')
    # run-control (read from the top level by build_run_config)
    ap.add_argument('--task', choices=['hover', 'landing'])
    ap.add_argument('--seed', type=int)
    ap.add_argument('--max-episode', type=int, help='total completed episodes incl. resumed progress')
    ap.add_argument('--save-interval', type=int, help='episodes between save/eval/plot')
    ap.add_argument('--eval-episodes', type=int, help='episodes per deterministic evaluation')
    ap.add_argument('--resume', action=argparse.BooleanOptionalAction, default=None,
                    help='resume from latest.pt in the run folder (--no-resume to restart)')
    ap.add_argument('--resume-from', type=str,
                    help='existing run folder to resume; omit for a new timestamped folder')
    # train section
    ap.add_argument('--max-steps', type=int, help='max steps per episode (feeds step_id scaling)')
    ap.add_argument('--num-envs', type=int)
    ap.add_argument('--rollout-steps', type=int)
    # environment
    ap.add_argument('--drag-model', choices=['linear', 'quadratic'])
    ap.add_argument('--drag-coefficient', type=float)
    ap.add_argument('--landing-reward', choices=['legacy', 'shaped_v1', 'shaped_v2'])
    ap.add_argument('--hover-reward', choices=['legacy', 'shaped_v1'])
    ap.add_argument('--obs-forecast', action=argparse.BooleanOptionalAction, default=None,
                    help='append 2 braking-forecast features (9 -> 11 dim)')
    # hyperparameters
    ap.add_argument('--gamma', type=float)
    ap.add_argument('--gae-lambda', type=float)
    ap.add_argument('--learning-rate', type=float)
    ap.add_argument('--ppo-epochs', type=int)
    ap.add_argument('--minibatch-size', type=int)
    ap.add_argument('--entropy-coef', type=float)
    # entropy annealing: pass --entropy-start to build [start, end, decay]
    ap.add_argument('--entropy-start', type=float,
                    help='enable linear entropy anneal from this value (omit = constant)')
    ap.add_argument('--entropy-end', type=float,
                    help='entropy floor to anneal toward (default: entropy_coef)')
    ap.add_argument('--entropy-decay-episodes', type=int,
                    help='episodes over which to ramp start -> end (default: 30000)')
    # convergence-based early stop (default off -> behaviour unchanged). Provided
    # flags override the train.early_stop YAML subsection / task-aware defaults.
    ap.add_argument('--early-stop', action=argparse.BooleanOptionalAction, default=None,
                    help='break training once eval has been on the converged plateau '
                         'for early-stop-patience consecutive save points')
    ap.add_argument('--early-stop-success-bar', type=float, dest='early_stop_success_bar',
                    help='eval success needed for a converged point (default hover/landing 1.0)')
    ap.add_argument('--early-stop-patience', type=int, dest='early_stop_patience',
                    help='consecutive converged save points before stopping (hover 4 / landing 8)')
    ap.add_argument('--early-stop-reward-eps', type=float, dest='early_stop_reward_eps',
                    help='eval_return within this of best counts as on the plateau (default 0.5)')
    ap.add_argument('--early-stop-min-episodes', type=int, dest='early_stop_min_episodes',
                    help='never stop before this many completed episodes (hover 3000 / landing 5000)')
    return ap


def apply_cli_overrides(raw, args):
    """Write provided CLI flags into the raw nested YAML dict (correct sections),
    so build_run_config validates and flattens the merged result uniformly.
    A flag left at None is ignored, letting the config file value win.

    Note: build_run_config reads run-control knobs from the `train` section before
    the top level, so overrides are written into `train` to guarantee they win
    regardless of where the YAML placed the original value. `task` is top-level only.
    """
    train = raw.setdefault('train', {})
    # task is read from the top level by build_run_config
    if args.task is not None:
        raw['task'] = args.task
    # run-control (seed / max_episode / save_interval / eval_episodes / resume*)
    for key, val in {
        'seed': args.seed, 'max_episode': args.max_episode,
        'save_interval': args.save_interval, 'eval_episodes': args.eval_episodes,
        'resume': args.resume, 'resume_from': args.resume_from,
    }.items():
        if val is not None:
            train[key] = val
    # train section
    for key, val in {'max_steps': args.max_steps, 'num_envs': args.num_envs,
                     'rollout_steps': args.rollout_steps}.items():
        if val is not None:
            train[key] = val
    # environment section
    env = raw.setdefault('environment', {})
    for key, val in {'drag_model': args.drag_model,
                     'drag_coefficient': args.drag_coefficient,
                     'landing_reward': args.landing_reward,
                     'hover_reward': args.hover_reward,
                     'obs_forecast': args.obs_forecast}.items():
        if val is not None:
            env[key] = val
    # hyperparameters section
    hp = raw.setdefault('hyperparameters', {})
    for key, val in {'gamma': args.gamma, 'gae_lambda': args.gae_lambda,
                     'learning_rate': args.learning_rate, 'ppo_epochs': args.ppo_epochs,
                     'minibatch_size': args.minibatch_size,
                     'entropy_coef': args.entropy_coef}.items():
        if val is not None:
            hp[key] = val
    # entropy schedule: --entropy-start switches annealing on and builds [start, end, horizon]
    if args.entropy_start is not None:
        end = args.entropy_end if args.entropy_end is not None else hp.get('entropy_coef', 0.01)
        decay = args.entropy_decay_episodes if args.entropy_decay_episodes is not None else 30000
        hp['entropy_schedule'] = [args.entropy_start, end, decay]
    # early-stop subsection: only touch train.early_stop when a flag is passed,
    # so an untouched run keeps the task-aware defaults (enabled=False).
    early_stop_flags = {
        'enabled': args.early_stop,
        'success_bar': args.early_stop_success_bar,
        'patience': args.early_stop_patience,
        'reward_eps': args.early_stop_reward_eps,
        'min_episodes': args.early_stop_min_episodes,
    }
    provided = {k: v for k, v in early_stop_flags.items() if v is not None}
    if provided:
        train.setdefault('early_stop', {}).update(provided)
    return raw


def load_raw_config(path):
    """Read the YAML file into a dict (empty file -> {} so all defaults apply)."""
    with open(path, 'r', encoding='utf-8') as f:
        raw = yaml.safe_load(f)
    return raw if isinstance(raw, dict) else {}


def build_run_config(raw):
    """Normalize a loaded YAML dict into the run config + run-control settings.

    The output dict keeps the exact schema historically saved as the run's
    config.yaml (top-level algorithm/task/max_steps/num_envs/rollout_steps/
    environment/hyperparameters), because example_inference.py and the resume
    consistency checks read those keys directly — the grouped YAML layout is
    merely the input side and is flattened here before saving.
    """
    if not isinstance(raw, dict):
        raise ValueError('Empty or malformed config file (parsed as %r)' % (raw,))
    control = {}
    train_sec_raw = raw.get('train') or {}
    for key, default in _DEFAULT_CONTROL.items():
        # run-control knobs accept the grouped (train.save_interval, ...) or the
        # top-level (save_interval, ...) spelling; the YAML schema groups them
        value = train_sec_raw.get(key, raw.get(key, default))
        if isinstance(default, bool):
            value = bool(value)
        elif isinstance(default, int):
            # (isinstance(True, int) is True in Python, so bools go first)
            value = int(value)
        control[key] = value
    control['resume_from'] = (None if control['resume_from'] in (None, 'null', '~')
                              else str(control['resume_from']))
    if control['seed'] < 0:
        raise ValueError('seed must be >= 0, got %r' % (control['seed'],))
    if control['max_episode'] <= 0:
        raise ValueError('max_episode must be > 0, got %r' % (control['max_episode'],))
    if control['save_interval'] <= 0:
        raise ValueError('save_interval must be > 0, got %r' % (control['save_interval'],))

    task = raw.get('task', 'landing')
    if task not in ('hover', 'landing'):
        raise ValueError("task must be 'hover' or 'landing', got %r" % (task,))
    # early stop is a run-control knob (no checkpoint-schema impact), so it lives
    # in control, not the saved config.yaml, like max_episode / save_interval.
    control['early_stop'] = resolve_early_stop(raw, task)
    train_sec = raw.get('train') or {}
    env_sec = raw.get('environment') or {}
    hp = raw.get('hyperparameters') or {}

    landing_reward = str(env_sec.get('landing_reward', 'shaped_v2'))
    if landing_reward not in ('legacy', 'shaped_v1', 'shaped_v2'):
        raise ValueError('Unknown landing_reward: %r' % (landing_reward,))
    hover_reward = str(env_sec.get('hover_reward', 'legacy'))
    if hover_reward not in ('legacy', 'shaped_v1'):
        raise ValueError('Unknown hover_reward: %r' % (hover_reward,))
    drag_model = str(env_sec.get('drag_model', 'quadratic'))
    if drag_model not in ('linear', 'quadratic'):
        raise ValueError('Unknown drag_model: %r' % (drag_model,))
    obs_forecast = bool(env_sec.get('obs_forecast', False))

    entropy_coef = float(hp.get('entropy_coef', 0.01))
    # entropy_schedule doubles as the anneal on/off switch: null -> constant
    # entropy_coef (legacy behaviour); [start, end, decay_episodes] -> linear
    # ramp start -> end over the first decay_episodes, then hold.
    schedule = hp.get('entropy_schedule', None)
    if schedule is None:
        entropy_start = None
        entropy_end = entropy_coef
        entropy_decay_episodes = 1  # unused when the schedule is off
    else:
        if not isinstance(schedule, (list, tuple)) or len(schedule) != 3:
            raise ValueError('entropy_schedule must be null or '
                             '[start, end, decay_episodes], got %r' % (schedule,))
        entropy_start, entropy_end, entropy_decay_episodes = (float(schedule[0]),
                                                              float(schedule[1]),
                                                              int(schedule[2]))
        if entropy_start < 0 or entropy_end < 0 or entropy_decay_episodes <= 0:
            raise ValueError('Invalid entropy_schedule %r' % (schedule,))

    environment = {'drag_model': drag_model,
                   'drag_coefficient': float(env_sec.get('drag_coefficient', 0.004)),
                   'landing_reward': landing_reward,
                   'hover_reward': hover_reward,
                   'obs_forecast': obs_forecast}
    config = {
        'algorithm': 'ppo',
        'task': task,
        'max_steps': int(train_sec.get('max_steps', 800)),
        'num_envs': int(train_sec.get('num_envs', 32)),
        'rollout_steps': int(train_sec.get('rollout_steps', 128)),
        'environment': environment,
        'hyperparameters': {
            'seed': control['seed'],
            'gamma': float(hp.get('gamma', 0.99)),
            'gae_lambda': float(hp.get('gae_lambda', 0.95)),
            'learning_rate': float(hp.get('learning_rate', 3.0e-4)),
            'ppo_epochs': int(hp.get('ppo_epochs', 4)),
            'minibatch_size': int(hp.get('minibatch_size', 256)),
            'entropy_coef': entropy_coef,
            # Saved shape unchanged: None when annealing is off, else [start, end, horizon]
            # (horizon cast to int so the round-trip matches int-typed legacy configs)
            'entropy_schedule': ([entropy_start, entropy_end, int(entropy_decay_episodes)]
                                 if entropy_start is not None else None),
        }
    }
    return config, control, environment, obs_forecast



if __name__ == '__main__':

    # Settings come from a YAML config (--config, default cfg/landing.yaml); any
    # CLI flag overrides the file, e.g.:
    #   python example_train.py --config cfg/hover.yaml --max-episode 20000
    #   python example_train.py --landing-reward shaped_v1 --entropy-start 0.05
    args = build_arg_parser().parse_args()
    input_config_path = Path(args.config)
    raw = load_raw_config(input_config_path)
    apply_cli_overrides(raw, args)
    config, control, environment, obs_forecast = build_run_config(raw)
    config_hp = config['hyperparameters']
    seed = control['seed']
    task = config['task']
    max_m_episode = control['max_episode']
    max_steps = config['max_steps']
    num_envs = config['num_envs']
    rollout_steps = config['rollout_steps']
    landing_reward = environment['landing_reward']
    hover_reward = environment['hover_reward']
    drag_model = environment['drag_model']
    drag_coefficient = environment['drag_coefficient']
    gamma = config_hp['gamma']
    gae_lambda = config_hp['gae_lambda']
    learning_rate = config_hp['learning_rate']
    ppo_epochs = config_hp['ppo_epochs']
    minibatch_size = config_hp['minibatch_size']
    entropy_coef = config_hp['entropy_coef']
    # Entropy annealing: entropy_schedule is null (constant entropy_coef above,
    # behaviour unchanged) or [start, end, decay_episodes] for a linear ramp
    # start -> end over the first decay_episodes, then hold. Sub-additive with
    # the shaped_v2 default: measured ~1.5x earlier first-success on the v2 base
    # vs ~7x on the bare shaped_v1 base. Anneal DOWN TO 0.01, not 0 -- the H2
    # ablation shows pressing late entropy to 0 does NOT fix argmax churn.
    entropy_schedule = config_hp['entropy_schedule']
    if entropy_schedule is None:
        entropy_start, entropy_end, entropy_decay_episodes = None, entropy_coef, 1
    else:
        entropy_start, entropy_end, entropy_decay_episodes = entropy_schedule

    # show_curve = True
    # plot_every = 10       # refresh the reward curve every 10 updates
    # render_every = 1000   # preview one episode every 1000 completed training episodes; 0 disables
    # 打印实际生效的关键配置：字符串路由的奖励/特征开关写错值时会静默走默认分支，
    # 这里留一行日志便于 smoke 阶段核对配置真正落到了哪个分支。
    print('[config] %s | task=%s | landing_reward=%s | obs_forecast=%s | entropy=%s'
          % (input_config_path, task, landing_reward, obs_forecast,
             ('const %.3g' % entropy_coef) if entropy_start is None else
             ('anneal %.3g -> %.3g over %d ep'
              % (entropy_start, entropy_end, entropy_decay_episodes))))

    save_interval = control['save_interval']  # save checkpoint, evaluate, and plot every N completed episodes
    eval_episodes = control['eval_episodes']  # number of episodes for deterministic evaluation
    resume = control['resume']
    # Set to an existing checkpoint folder path to resume from a specific run;
    # when None, a new timestamped folder is created and resume only works within the same run.
    resume_from = control['resume_from']  # e.g. 'ckpts/landing_ppo_quadratic_0.004/20260921120000'
    early_stop = control['early_stop']  # convergence-based early stop (default off)
    print('[early-stop] %s' % ('off (default, runs to max_episode)'
          if not early_stop['enabled'] else
          ('on: success>=%.2f & return within %.3g of best, %d consecutive, min %d ep'
           % (early_stop['success_bar'], early_stop['reward_eps'],
              early_stop['patience'], early_stop['min_episodes']))), flush=True)

    torch.set_num_threads(1)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    # ===========================================================================
    # Recommended default = 9feat + shaped_v2 + hard init (no curriculum) +
    # constant entropy 0.01.  Three independent discovery accelerators exist
    # (docs/landing_ablation_experiments.md): braking-forecast features (~6x),
    # soft-cliff reward v2 (~14x), entropy anneal (~7x on the bare v1 base). They
    # are SUB-ADDITIVE -- any one alone opens the narrow success gate, so stacking
    # the rest buys little. With shaped_v2 ON by default, the 11feat and entropy
    # switches are optional experiments, kept OFF.
    # ===========================================================================

    if resume and resume_from is not None:
        ckpt_folder = Path(resume_from)
    else:
        dt = datetime.now().strftime("%Y%m%d%H%M%S")
        ckpt_folder = Path('ckpts') / f'{task}_ppo_{drag_model}_{drag_coefficient}' / dt
    ckpt_folder.mkdir(parents=True, exist_ok=True)
    
    rewards_csv = ckpt_folder / "rewards.csv"
    config_path = ckpt_folder / 'config.yaml'
    # 加载 latest_model，否则重新开始训练（暂不考虑加载best_model）
    best_path = ckpt_folder / "best.pt"
    latest_path = ckpt_folder / "latest.pt"
    resume_path = latest_path if latest_path.exists() else None
    
    # TensorBoard writer for logging training metrics
    writer = SummaryWriter(log_dir=ckpt_folder / 'runs')

    last_episode_id = -1
    update_id = 0
    total_steps = 0
    reward_episode_start = 0
    pending_episode_records = []  # Records waiting to be flushed to CSV
    REWARDS = []
    SUCCESSES = []

    device = torch.device("cpu")
    # Network input width tracks the observation layout: 11 with braking-forecast
    # features, else the legacy 9. Must match Rocket.state_dims for both the
    # training collector and the deterministic eval_env.
    input_dim = 11 if obs_forecast else 9
    net = PPOActorCritic(task=task, learning_rate=learning_rate, input_dim=input_dim)
    net.to(device)

    if resume and latest_path.exists():
        # Validate training config from YAML
        cfg = load_config(config_path)
        if cfg['algorithm'] != 'ppo':
            raise ValueError('Expected a PPO checkpoint')
        if cfg['task'] != task:
            raise ValueError('Checkpoint task does not match task')
        if cfg['environment'] != environment:
            raise ValueError('Checkpoint environment differs; use a new checkpoint folder')
        # max_steps feeds the step_id feature scaling: a mismatch silently corrupts inputs
        if int(cfg['max_steps']) != max_steps:
            raise ValueError('Checkpoint max_steps (%s) does not match current max_steps (%d)'
                             % (cfg['max_steps'], max_steps))
        # Other hyperparameters may be intentionally adjusted on resume: warn, do not abort.
        # (learning_rate is always re-applied from this script below.)
        current_hp = {'gamma': gamma, 'gae_lambda': gae_lambda, 'ppo_epochs': ppo_epochs,
                      'minibatch_size': minibatch_size, 'entropy_coef': entropy_coef,
                      'entropy_schedule': config_hp['entropy_schedule'],
                      'num_envs': num_envs, 'rollout_steps': rollout_steps}
        saved_hp = dict(cfg.get('hyperparameters', {}))
        saved_hp.update({k: cfg[k] for k in ('num_envs', 'rollout_steps') if k in cfg})
        for key, value in current_hp.items():
            if key in saved_hp and saved_hp[key] != value:
                print('[warn] hyperparameter changed since checkpoint: %s %s -> %s'
                      % (key, saved_hp[key], value))
        # Load model checkpoint (weights_only: checkpoints hold only tensors and
        # primitive values, so pickle code execution is never needed)
        checkpoint = torch.load(latest_path, map_location='cpu', weights_only=True)
        net.load_state_dict(load_model_state_dict(checkpoint), strict=True)
        last_episode_id = checkpoint['episode_id']
        # Load episode records from CSV
        if rewards_csv.exists():
            episode_records = load_episode_csv(rewards_csv, task)
            REWARDS = [r[1] for r in episode_records]
            # Success comes from the explicit CSV column (index 12), written by the
            # collector's online criterion, so the definition matches live training
            # for both tasks; legacy rows are back-filled in load_episode_csv.
            # Keep the raw numeric (landing 0/1, hover continuous fraction) so the
            # resumed success_curve reproduces the same unsaturated hover signal.
            SUCCESSES = [float(r[12]) for r in episode_records]
            reward_episode_start = episode_records[0][0] if episode_records else 0
        net.optimizer.load_state_dict(checkpoint['optimizer'])
        update_id = checkpoint.get('updates', 0)
        total_steps = checkpoint.get('steps', 0)
        for group in net.optimizer.param_groups:
            group['lr'] = learning_rate
        best_eval_return = checkpoint.get('best_eval_return', float('-inf'))
        # 旧 ckpt 无此键：-1 哨兵使首轮评估必判 improved，回退为原 return-only 语义
        best_eval_success = checkpoint.get('best_eval_success', -1.0)
        print('loaded:', latest_path, 'completed episodes:', last_episode_id + 1)
    else:
        # New training: save config to YAML
        save_config(config, config_path)
        best_eval_return = float('-inf')
        best_eval_success = -1.0

    # Headless training environments; evaluation uses a separate environment.
    collector = PPOCollector(task, num_envs, max_steps, **environment)
    # 创建独立评估环境，并保持训练的初始状态随机序列不变
    py_rng = random.getstate()
    try:
        eval_env = Rocket(
            max_steps=max_steps,
            task=task,
            **environment,
        )
    finally:
        random.setstate(py_rng)
    episode_base = last_episode_id + 1
    steps_base = total_steps
    completed_episodes = episode_base
    # plot = RewardPlot(task, show=show_curve)
    # plot.update(REWARDS, reward_episode_start)
    # best_eval_return is restored from checkpoint on resume, or stays -inf for new training
    # Use >= threshold (not % modulo) because completed_episodes jumps by batch size,
    # e.g. 85 -> 117, which would skip exact multiples and never trigger a save.
    next_save = (completed_episodes // save_interval + 1) * save_interval
    # Consecutive converged save points (reset on any dip / on resume, which
    # simply re-confirms the plateau before stopping again).
    conv_streak = 0
    started = time.perf_counter()

    try:
        while completed_episodes < max_m_episode:
            # Collect on-policy data, then reuse it with clipped PPO updates.
            batch = collector.collect(net, rollout_steps, gamma, gae_lambda)
            # entropy_coef follows the (opt-in) linear schedule; equals the constant
            # entropy_coef when annealing is off.
            current_entropy = entropy_coef_at(completed_episodes, entropy_coef,
                                              entropy_start, entropy_end, entropy_decay_episodes)
            actor_loss, critic_loss = update_ppo(net, batch, epochs=ppo_epochs,
                                                minibatch_size=minibatch_size, entropy_coef=current_entropy)
            # 在模型中启用学习率调度器
            # 暂不启用
            # net.scheduler.step()
            
            rewards = batch[-1]
            successes = collector.finished_successes
            episode_info = collector.finished_episode_info
            
            # Update global counters
            old_completed = completed_episodes
            completed_episodes = episode_base + collector.completed
            update_id += 1
            
            # Create episode records for CSV with full terminal state info
            # Format: (episode_id, reward, X, Y, Vx, Vy, Theta, Vtheta, StepId, Phi, Crash, Landing, Success)
            new_episode_ids = range(old_completed, completed_episodes)
            for ep_id, reward, success, info in zip(new_episode_ids, rewards,
                                                    successes, episode_info):
                s = info['state']
                # hover success is a continuous fraction in [0,1]; landing is 0/1.
                # Cast per task so the hover fraction is not truncated to an int.
                success_val = float(success) if task == 'hover' else int(success)
                pending_episode_records.append((
                    ep_id, reward,
                    s['x'], s['y'], s['vx'], s['vy'],
                    s['theta'], s['vtheta'], s['step_id'], s['phi'],
                    int(info['crash']), int(info['landing']), success_val
                ))
            
            # Keep in-memory lists for plotting/logging
            REWARDS.extend(rewards)
            SUCCESSES.extend(successes)

            # --- TensorBoard logging ---
            if rewards:
                steps_per_sec = collector.steps / (time.perf_counter() - started)
                current_lr = net.optimizer.param_groups[0]['lr']
                # Unified x-axis: all scalars use completed episodes, matching
                # eval/* and train/reward_ma50 so curves can be overlaid directly.
                writer.add_scalar('loss/actor', actor_loss, completed_episodes)
                writer.add_scalar('loss/critic', critic_loss, completed_episodes)
                writer.add_scalar('reward/mean', np.mean(rewards), completed_episodes)
                writer.add_scalar('reward/success_rate',
                                  np.mean(SUCCESSES[-100:]) if SUCCESSES else 0, completed_episodes)
                writer.add_scalar('training/learning_rate', current_lr, completed_episodes)
                writer.add_scalar('training/entropy_coef', current_entropy, completed_episodes)
                writer.add_scalar('training/steps_per_sec', steps_per_sec, completed_episodes)
                if len(REWARDS) >= 50:
                    writer.add_scalar("train/reward_ma50", float(np.mean(REWARDS[-50:])), global_step=completed_episodes)

            # --- Periodic save, evaluation & visualization ---
            if completed_episodes >= next_save:

                # Flush episode records to CSV
                flush_episode_csv(rewards_csv, pending_episode_records)
                pending_episode_records.clear()

                # Deterministic evaluation for best-model tracking
                eval_return, eval_success = evaluate(net, eval_env, eval_episodes, max_steps)

                writer.add_scalar("eval/return", eval_return, global_step=completed_episodes)
                # 任务无关的统一 tag：landing=触地率，hover=稳定窗口成功率
                writer.add_scalar("eval/success_rate", eval_success, global_step=completed_episodes)
                improved = is_improvement(eval_success, eval_return,
                                          best_eval_success, best_eval_return)
                if improved:
                    best_eval_return = eval_return
                    best_eval_success = eval_success

                # 评估后生成同一份快照，确保 latest 包含更新后的最佳分数。
                ckpt = build_ckpt(net, collector.envs[0], completed_episodes - 1,
                                  update_id, steps_base + collector.steps,
                                  best_eval_return, best_eval_success)
                if improved:
                    torch.save(ckpt, best_path)
                torch.save(ckpt, latest_path)

                out_path = ckpt_folder / "reward_curve.png"
                plot_reward_curve(REWARDS, out_path)

                # 成功率曲线：任务达成度口径，跨奖励方案唯一可比，与 reward_curve 同步刷新
                plot_success_curve(SUCCESSES, ckpt_folder / "success_curve.png",
                                   run_id=ckpt_folder.name, task=task)

                # 指标名随 task 自适应：landing 是触地率，hover 是稳定窗口成功率
                success_label = 'eval_landing' if task == 'landing' else 'eval_hover'
                # best 以双键 (success, return) 展示，便于核对新判据的选点；
                # best_eval_success=-1 为旧 ckpt 回退哨兵（尚无成功分量）
                best_str = ('%.1f%%/%.3f' % (100 * best_eval_success, best_eval_return)
                            if best_eval_success >= 0 else '-/%.3f' % best_eval_return)
                print('episode %d | eval_return %.3f | %s %.1f%% | best %s'
                      % (completed_episodes, eval_return, success_label,
                         100 * eval_success, best_str),
                      flush=True)

                # Convergence early stop (default off). best_eval_return is the
                # running max incl. this point, so the plateau test is
                # "eval_return within reward_eps of the best seen so far".
                if early_stop['enabled']:
                    stop, conv_streak = should_stop(
                        completed_episodes, eval_success, eval_return,
                        best_eval_return, conv_streak, early_stop['success_bar'],
                        early_stop['patience'], early_stop['reward_eps'],
                        early_stop['min_episodes'])
                    if stop:
                        print('[early-stop] converged: %s %.1f%% & eval_return %.3f '
                              'on plateau for %d save points; stopping at episode %d '
                              '(best %s)'
                              % (success_label, 100 * eval_success, eval_return,
                                 conv_streak, completed_episodes, best_str),
                              flush=True)
                        break

                # Advance to next save threshold
                next_save = (completed_episodes // save_interval + 1) * save_interval

    except KeyboardInterrupt:
        print(f"\n[中断] 收到 Ctrl-C，训练停在 episode {completed_episodes}，正在落盘…")
    finally:
        # Flush any remaining episode records and save final checkpoint so that
        # at most one batch of data is lost on interrupt (not all progress since last save).
        if pending_episode_records:
            flush_episode_csv(rewards_csv, pending_episode_records)
            pending_episode_records.clear()
        ckpt = build_ckpt(net, collector.envs[0], completed_episodes - 1,
                          update_id, steps_base + collector.steps,
                          best_eval_return, best_eval_success)
        torch.save(ckpt, latest_path)
        print(f"[落盘] 已保存 latest checkpoint（episode {completed_episodes}）")
        # Close writer (flushes internally) to ensure event files are complete
        writer.close()
