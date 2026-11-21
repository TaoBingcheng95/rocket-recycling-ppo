"""Ablation experiment: braking-forecast features (obs_forecast) and initial-state
curriculum, each independently toggleable, vs. the legacy baseline run.

Everything new is gated by flags whose defaults preserve the original behaviour, so
this script is the only place that opts in. It:
  1. trains a fresh PPO agent with the selected --obs-forecast / --curriculum combo
     (seed 0),
  2. periodically evaluates on the ORIGINAL hard init (difficulty=1) so the metric is
     directly comparable to the baseline,
  3. loads the baseline hard-eval landing curve and plots both together.

Usage (conda torchenv):
    python run_comparison.py --no-curriculum            # feature-only ablation
    python run_comparison.py                 # full experiment (feat + curriculum)
    python run_comparison.py --no-curriculum --landing-reward shaped_v2 --control ckpts/landing_ppo_feat_only_20261119234219  # reward ablation
    python run_comparison.py --no-obs-forecast --no-curriculum --entropy-start 0.05 --entropy-end 0.01 --max-episodes 50000  # entropy-annealing discovery ablation vs baseline
    python run_comparison.py --max-episodes 300 --curriculum-total 300 --save-interval 100  # smoke
"""
import argparse
import csv
import os
import random
import time
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use('Agg')  # headless; must precede pyplot and example_train imports

import numpy as np
import torch

from src.rocket import Rocket
from src.ppo import PPOActorCritic, PPOCollector, update_ppo
from example_train import evaluate

ROOT = Path(__file__).resolve().parent
BASELINE = ROOT / 'ckpts' / 'landing_ppo_quadratic_0.004' / '20261119224405'

# Fixed training hyperparameters (identical to the baseline run for a fair comparison)
TASK = 'landing'
MAX_STEPS = 800
NUM_ENVS = 32
ROLLOUT_STEPS = 128
GAMMA, GAE_LAMBDA = 0.99, 0.95
LR, PPO_EPOCHS, MINIBATCH, ENTROPY = 3e-4, 4, 256, 0.01
ENV_KW = dict(hover_reward='legacy',
              drag_model='quadratic', drag_coefficient=0.004)


def train(seed, max_episodes, curriculum_total, save_interval, eval_episodes, out_dir,
          obs_forecast=True, curriculum=True, landing_reward='shaped_v1',
          entropy_start=None, entropy_end=ENTROPY, entropy_decay_episodes=None):
    torch.set_num_threads(1)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    # Entropy schedule: constant ENTROPY when entropy_start is None (default, keeps
    # legacy behaviour); otherwise linear anneal entropy_start -> entropy_end over
    # the first entropy_decay_episodes episodes (default: whole run), then hold.
    horizon = entropy_decay_episodes or max_episodes

    def entropy_coef_at(episodes):
        if entropy_start is None:
            return ENTROPY
        frac = min(1.0, episodes / max(1, horizon))
        return entropy_start + (entropy_end - entropy_start) * frac

    env_kw = dict(ENV_KW, landing_reward=landing_reward)
    input_dim = 11 if obs_forecast else 9  # +2 braking-forecast features when on
    net = PPOActorCritic(task=TASK, learning_rate=LR, input_dim=input_dim)

    collector = PPOCollector(TASK, NUM_ENVS, MAX_STEPS,
                             obs_forecast=obs_forecast, curriculum=curriculum,
                             curriculum_total=curriculum_total, **env_kw)

    # Evaluation env: forecast features match the net; difficulty is pinned to 1.0
    # so it always uses the ORIGINAL hard init (the legacy init is reproduced
    # exactly whether the curriculum switch is on or off).
    eval_env = Rocket(max_steps=MAX_STEPS, task=TASK,
                      obs_forecast=obs_forecast, curriculum=curriculum, **env_kw)
    eval_env.difficulty = 1.0

    out_dir.mkdir(parents=True, exist_ok=True)
    hist = []          # (episodes, eval_return, eval_landing, curriculum_d, train_success)
    all_success = []   # per-episode training success (eased init)
    completed = 0
    next_save = save_interval
    started = time.perf_counter()

    while completed < max_episodes:
        batch = collector.collect(net, ROLLOUT_STEPS, GAMMA, GAE_LAMBDA)
        ec = entropy_coef_at(collector.completed)
        update_ppo(net, batch, epochs=PPO_EPOCHS, minibatch_size=MINIBATCH,
                   entropy_coef=ec)
        all_success.extend(collector.finished_successes)
        completed = collector.completed

        if completed >= next_save:
            d = min(1.0, collector.completed / max(1, curriculum_total)) if curriculum else 1.0
            er, el = evaluate(net, eval_env, eval_episodes, MAX_STEPS)
            train_succ = float(np.mean(all_success[-500:])) if all_success else 0.0
            hist.append((completed, er, el, d, train_succ))
            elapsed = time.perf_counter() - started
            print('ep %6d | entropy_coef %.4f | curriculum_d %.2f | eval_return %7.2f | '
                  'HARD eval_landing %5.1f%% | train_success %5.1f%% | %.0fs'
                  % (completed, ec, d, er, 100 * el, 100 * train_succ, elapsed), flush=True)
            next_save = (completed // save_interval + 1) * save_interval

    torch.save({'episode_id': completed - 1,
                'input_dim': input_dim,
                'obs_forecast': obs_forecast, 'curriculum': curriculum,
                'curriculum_total': curriculum_total if curriculum else None,
                'landing_reward': landing_reward,
                'entropy_schedule': (None if entropy_start is None else
                                     [entropy_start, entropy_end, horizon]),
                'model_state_dict': net.state_dict()},
               out_dir / 'latest.pt')
    with open(out_dir / 'eval_hist.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['Episode', 'EvalReturn', 'EvalLandingHard',
                    'CurriculumD', 'TrainSuccess'])
        w.writerows(hist)
    return hist


def load_baseline_curve():
    """Prefer tensorboard eval/landing_rate (hard 10-episode eval, same method as
    the new run); fall back to a 500-episode window over rewards.csv Success
    (baseline has no curriculum, so its training Success is already hard-init)."""
    runs = BASELINE / 'runs'
    try:
        from tensorboard.backend.event_processing import event_accumulator
        ea = event_accumulator.EventAccumulator(str(runs),
                                                size_guidance={event_accumulator.SCALARS: 0})
        ea.Reload()
        if 'eval/landing_rate' in ea.Tags().get('scalars', []):
            pts = [(s.step, float(s.value)) for s in ea.Scalars('eval/landing_rate')]
            print('[baseline] loaded %d points from tensorboard eval/landing_rate' % len(pts))
            return pts, 'tensorboard eval/landing_rate'
    except Exception as e:  # tensorboard missing or parse error -> CSV fallback
        print('[baseline] tensorboard unavailable (%s); using rewards.csv window' % e)
    eps, succ = [], []
    with open(BASELINE / 'rewards.csv', newline='') as f:
        reader = csv.reader(f)
        header = next(reader)
        i_ep, i_s = header.index('Episode'), header.index('Success')
        for row in reader:
            if not row or row[0] == 'Episode':
                continue
            eps.append(int(row[i_ep]))
            succ.append(int(row[i_s]))
    succ = np.asarray(succ)
    win = 500
    ma = np.convolve(succ, np.ones(win) / win, mode='valid')
    pts = list(zip(eps[win - 1::win], ma[::win]))
    return pts, 'rewards.csv %d-ep window Success' % win


def config_label(obs_forecast, curriculum, landing_reward='shaped_v1', entropy_tag=None):
    if obs_forecast and curriculum:
        base = '11-feat + curriculum'
    elif obs_forecast:
        base = '11-feat only (no curriculum)'
    elif curriculum:
        base = 'curriculum only (9-feat)'
    else:
        base = 'legacy (9-feat, no curriculum)'
    label = '%s, %s' % (base, landing_reward)
    if entropy_tag:
        label += ', %s' % entropy_tag
    return label


def load_control_curve(control_dir):
    """Read a prior run's eval_hist.csv (Episode, EvalLandingHard) for overlay."""
    pts = []
    with open(Path(control_dir) / 'eval_hist.csv', newline='') as f:
        reader = csv.DictReader(f)
        for row in reader:
            pts.append((int(row['Episode']), float(row['EvalLandingHard'])))
    return pts


def plot(hist, base_pts, base_src, out_dir, label, control_pts=None, control_label=None):
    import matplotlib.pyplot as plt
    new = [(h[0], h[2]) for h in hist]  # episodes, hard eval landing
    plt.figure(figsize=(11, 6))
    plt.plot([p[0] for p in base_pts], [p[1] for p in base_pts],
             color='tab:red', lw=2, label='Baseline (9-feat, no curriculum)')
    if control_pts:
        plt.plot([p[0] for p in control_pts], [p[1] for p in control_pts],
                 color='tab:blue', lw=2, ls='--', marker='s', ms=3,
                 label=control_label or 'control')
    plt.plot([p[0] for p in new], [p[1] for p in new],
             color='tab:green', lw=2, marker='o', ms=3,
             label='New (%s)' % label)
    # mark first hard-success crossing for each curve
    curves = [(base_pts, 'tab:red'), (new, 'tab:green')]
    if control_pts:
        curves.append((control_pts, 'tab:blue'))
    for pts, col in curves:
        hit = next((ep for ep, v in pts if v > 0), None)
        if hit is not None:
            plt.axvline(hit, color=col, ls=':', lw=1, alpha=0.7)
            plt.annotate('first hard-success\nep %d' % hit, (hit, 0.02),
                         rotation=90, fontsize=8, color=col,
                         xytext=(hit + 300, 0.05))
    plt.xlabel('EpisodeId')
    plt.ylabel('Landing success rate on ORIGINAL hard init')
    plt.title('New (%s) vs baseline\n'
              '(baseline metric: %s)' % (label, base_src))
    plt.ylim(-0.03, 1.05)
    plt.grid(alpha=0.3)
    plt.legend(loc='lower right')
    plt.tight_layout()
    out = out_dir / 'compare_success.png'
    plt.savefig(out, dpi=130)
    plt.close()
    print('saved comparison PNG:', out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--max-episodes', type=int, default=16000)
    ap.add_argument('--curriculum-total', type=int, default=8000)
    ap.add_argument('--save-interval', type=int, default=500)
    ap.add_argument('--eval-episodes', type=int, default=10)
    ap.add_argument('--obs-forecast', action=argparse.BooleanOptionalAction, default=True,
                    help='append 2 braking-forecast features (9 -> 11 dim); '
                         '--no-obs-forecast for the feature-off ablation')
    ap.add_argument('--curriculum', action=argparse.BooleanOptionalAction, default=True,
                    help='anneal initial-state difficulty during training; '
                         '--no-curriculum trains on the original hard init only')
    ap.add_argument('--landing-reward', choices=['legacy', 'shaped_v1', 'shaped_v2'],
                    default='shaped_v1',
                    help='shaped_v2 softens the touchdown cliff with graded near-success '
                         'credit; shaped_v1 (default) keeps the hard AND-gate penalty')
    ap.add_argument('--control', type=str, default=None,
                    help='run dir whose eval_hist.csv to overlay for a reward ablation')
    ap.add_argument('--entropy-start', type=float, default=None,
                    help='initial entropy_coef for linear annealing; omit to keep the '
                         'constant ENTROPY (0.01) baseline behaviour')
    ap.add_argument('--entropy-end', type=float, default=ENTROPY,
                    help='entropy_coef floor to anneal toward (default 0.01)')
    ap.add_argument('--entropy-decay-episodes', type=int, default=None,
                    help='episodes over which to anneal (default: whole run)')
    ap.add_argument('--out', type=str, default=None)
    args = ap.parse_args()

    # Compact tag for the entropy schedule (dir name + plot label)
    if args.entropy_start is None:
        entropy_tag = None
        entropy_dir_tag = ''
    else:
        horizon = args.entropy_decay_episodes or args.max_episodes
        entropy_tag = ('ent %.3g->%.3g over %dk'
                       % (args.entropy_start, args.entropy_end, horizon // 1000))
        entropy_dir_tag = '_ent%g-%g' % (args.entropy_start, args.entropy_end)

    stamp = datetime.now().strftime('%Y%m%d%H%M%S')
    if args.out:
        out_dir = Path(args.out)
    else:
        if args.obs_forecast and args.curriculum:
            cfg = 'curriculum_feat'
        elif args.obs_forecast:
            cfg = 'feat_only'
        elif args.curriculum:
            cfg = 'curriculum_only'
        else:
            cfg = 'legacy'
        out_dir = ROOT / 'ckpts' / ('landing_ppo_%s_%s%s_%s'
                                    % (cfg, args.landing_reward, entropy_dir_tag, stamp))

    label = config_label(args.obs_forecast, args.curriculum, args.landing_reward,
                         entropy_tag=entropy_tag)
    print('=== training NEW config (obs_forecast=%s, curriculum=%s, landing_reward=%s, '
          'entropy=%s) ===' % (args.obs_forecast, args.curriculum, args.landing_reward,
                               entropy_tag or 'const %.3g' % ENTROPY))
    hist = train(args.seed, args.max_episodes, args.curriculum_total,
                 args.save_interval, args.eval_episodes, out_dir,
                 obs_forecast=args.obs_forecast, curriculum=args.curriculum,
                 landing_reward=args.landing_reward,
                 entropy_start=args.entropy_start, entropy_end=args.entropy_end,
                 entropy_decay_episodes=args.entropy_decay_episodes)
    print('=== loading baseline curve ===')
    base_pts, base_src = load_baseline_curve()
    control_pts = load_control_curve(args.control) if args.control else None
    control_label = ('control (%s)' % Path(args.control).name) if args.control else None
    plot(hist, base_pts, base_src, out_dir, label,
         control_pts=control_pts, control_label=control_label)
    print('DONE. output dir:', out_dir)


if __name__ == '__main__':
    main()
