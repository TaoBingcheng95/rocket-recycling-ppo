"""
python example_inference.py --ckpt ckpts/landing_ppo_quadratic_0.004/20261121115717
"""
from pathlib import Path
import argparse
import os
import random
import numpy as np
import torch
import yaml
import cv2

from src.ppo import PPOActorCritic
from src.rocket import Rocket
from example_train import evaluate, load_model_state_dict

# Defaults matching run_comparison.py for checkpoints saved without config.yaml
# (feat-only ablation: shaped_v1 reward, quadratic drag, hard init, no curriculum)
DEFAULT_ENV_KW = dict(landing_reward='shaped_v1', hover_reward='legacy',
                      drag_model='quadratic', drag_coefficient=0.004)
DEFAULT_MAX_STEPS = 800


def resolve_obs_forecast(checkpoint):
    """Prefer the explicit obs_forecast metadata; fall back to the input_dim key;
    legacy checkpoints (no metadata) had neither and are 9-dim by definition."""
    if 'obs_forecast' in checkpoint:
        obs_forecast = bool(checkpoint['obs_forecast'])
        input_dim = checkpoint.get('input_dim', 11 if obs_forecast else 9)
        if int(input_dim) != (11 if obs_forecast else 9):
            raise ValueError(f'Metadata inconsistency: input_dim={input_dim} '
                             f'but obs_forecast={obs_forecast}')
    else:
        first_w = load_model_state_dict(checkpoint)['actor.layers.0.weight']
        input_dim = int(first_w.shape[1])
        if input_dim not in (9, 11):
            raise ValueError(f'Unexpected actor input dim {input_dim}')
        obs_forecast = input_dim == 11
    return obs_forecast, input_dim



if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', type=str,
                    default='ckpts/landing_ppo_feat_only_20261119234219')
    ap.add_argument('--use-best', action='store_true',
                    help='load best.pt instead of latest.pt')
    ap.add_argument('--eval', type=int, default=0, metavar='N',
                    help='run N headless deterministic episodes and report the '
                         'landing rate instead of a single rendered episode')
    ap.add_argument('--seed', type=int, default=0, help='RNG seed for --eval inits')
    ap.add_argument('--task', type=str, choices=['hover', 'landing'], default=None,
                    help='task to run; defaults to the checkpoint config.yaml task. '
                         'Only needed for checkpoints saved without config.yaml.')
    ap.add_argument('--wait-time', type=int, default=25, metavar='MS',
                    help='cv2.waitKey ms per rendered step (two frames/step ~ real time)')
    args = ap.parse_args()

    # task is taken from the checkpoint's config.yaml (authoritative); --task only
    # overrides it for checkpoints that carry no config (run_comparison ablations).
    task = args.task
    wait_time = args.wait_time  # two rendered frames per step: approximately real time
    use_best = args.use_best  # True: load best.pt; False: load latest.pt

    # Point to the checkpoint folder (contains config.yaml + latest.pt / best.pt)
    ckpt_folder = Path(args.ckpt)

    os.chdir(Path(__file__).resolve().parent)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    # Load model checkpoint (.pt contains only tensors + training state;
    # weights_only=True forbids arbitrary pickle execution)
    ckpt_name = 'best.pt' if use_best else 'latest.pt'
    ckpt_path = ckpt_folder / ckpt_name
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=True)

    # env config: prefer the training config.yaml; run_comparison checkpoints carry
    # no config, so fall back to the known ablation defaults
    config_path = ckpt_folder / 'config.yaml'
    if config_path.exists():
        with open(config_path, 'r') as f:
            cfg = yaml.safe_load(f)
        if cfg['algorithm'] != 'ppo':
            raise ValueError('Expected a PPO checkpoint')
        ckpt_task = cfg['task']
        if task is not None and task != ckpt_task:
            raise ValueError(f'--task {task} does not match checkpoint task ({ckpt_task})')
        task = ckpt_task
        # 训练时的 episode 长度参与特征归一化（step_id / max_steps），必须沿用 checkpoint 记录值
        max_steps = int(cfg['max_steps'])
        env_kw = cfg['environment']
    else:
        if task is None:
            # run_comparison ablation checkpoints are all landing tasks
            task = 'landing'
            print('[info] no config.yaml; assuming task=landing (override with --task)')
        print(f'[warn] {config_path} not found; using default env config {DEFAULT_ENV_KW} '
              f'(max_steps={DEFAULT_MAX_STEPS})')
        max_steps = DEFAULT_MAX_STEPS
        env_kw = DEFAULT_ENV_KW

    # Observation width driven by the checkpoint metadata (legacy ckpt -> 9-dim)
    obs_forecast, input_dim = resolve_obs_forecast(checkpoint)
    print(f'checkpoint metadata: obs_forecast={obs_forecast}, input_dim={input_dim}, '
          f'curriculum={checkpoint.get("curriculum", "?")} -> Rocket(state_dims={input_dim})')

    # config.yaml may already carry obs_forecast inside environment (runs saved via
    # example_train.py); it must agree with the width actually present in the weights.
    # Fold it into env_kw so Rocket() receives obs_forecast exactly once.
    if 'obs_forecast' in env_kw and bool(env_kw['obs_forecast']) != obs_forecast:
        raise ValueError(f'config.yaml obs_forecast={env_kw["obs_forecast"]} conflicts with '
                         f'checkpoint weights (obs_forecast={obs_forecast}, input_dim={input_dim})')
    env_kw = dict(env_kw, obs_forecast=obs_forecast)
    env = Rocket(task=task, max_steps=max_steps, **env_kw)
    if env.state_dims != input_dim:
        raise ValueError(f'Env state_dims ({env.state_dims}) does not match checkpoint '
                         f'input_dim ({input_dim}); check obs_forecast / env config')

    # Verify the env's normalization scales match the ones used during training
    # (run_comparison checkpoints store weights only, so skip when absent)
    saved_scale = checkpoint.get('state_scale')
    if saved_scale is not None:
        saved_scale = np.asarray(saved_scale, dtype=np.float64)
        current_scale = np.asarray(env.state_scale, dtype=np.float64)
        if saved_scale.shape != current_scale.shape or not np.allclose(saved_scale, current_scale):
            raise ValueError('Checkpoint state_scale does not match current environment; '
                             'physics settings or max_steps differ from training run')
    else:
        print('[info] checkpoint has no state_scale; skipping scale verification')

    net = PPOActorCritic(task=task, input_dim=input_dim).to(device)
    # Accept both the current 'model_state_dict' key and the legacy 'model_G_state_dict'
    net.load_state_dict(load_model_state_dict(checkpoint))
    net.eval()

    print(f'Loaded {ckpt_name} (episode {checkpoint.get("episode_id", "?")}) '
          f'from {ckpt_folder} | max_steps={max_steps}')

    if args.eval > 0:
        # Headless batch: deterministic (argmax) policy on the ORIGINAL hard init.
        # curriculum metadata is False/absent -> Rocket keeps difficulty pinned to
        # 1.0, matching the run_comparison evaluation protocol.
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        er, el = evaluate(net, env, args.eval, max_steps)
        # evaluate() 的第二项按 task 分流：
        # - landing：触地成功率（二值均值），要求全部局触地即 >=1.0 才通过；
        # - hover：末 100 步稳定帧占比（连续量 ∈[0,1]）的均值，沿用旧 ≥80% 判据
        #   的等效门槛 0.8 作为通过线（连续指标不再非 0 即 1）。
        if task == 'landing':
            print(f'HEADLESS EVAL x{args.eval} (deterministic, hard init): '
                  f'landing_rate={100 * el:.1f}%, mean_return={er:.2f}')
            passed = el >= 1.0
        else:
            print(f'HEADLESS EVAL x{args.eval} (deterministic, hard init): '
                  f'hover_stability={100 * el:.1f}% (pass>=80%), mean_return={er:.2f}')
            passed = el >= 0.8
        raise SystemExit(0 if passed else 1)

    try:
        state = env.reset()
        with torch.no_grad():
            for step_id in range(max_steps):
                action, _, _ = net.get_action(state, deterministic=True)
                state, reward, done = env.step(action)
                env.render(window_name='Rocket recycling - inference', wait_time=wait_time)
                if done:
                    break
        
        print(f"最终奖励: {reward:.2f}")
        print(f"最终状态:")
        # latest_state = env.state_buffer[-1] 
        latest_state = env.latest_state
        x = latest_state['x']
        y = latest_state['y']
        vx = latest_state['vx']
        vy = latest_state['vy']
        theta = latest_state['theta']
        vtheta = latest_state['vtheta']
        phi = latest_state['phi']
        f = latest_state['f']
        step_id = latest_state['step_id']
        theta_deg = np.rad2deg(theta)
        vtheta_deg = np.rad2deg(vtheta)
        phi_deg = np.rad2deg(phi)
        print(f"x, y: {x:.2f} m, {y:.2f} m")
        print(f"vx, vy: {vx:.2f} m/s, {vy:.2f} m/s")
        print(f"theta, vtheta: {theta_deg:.2f} °, {vtheta_deg:.2f} °/s")
        print(f"推力加速度(推进力/火箭质量) : {f:.2f} m/s2")
        print(f"推力矢量角度: {phi_deg:.2f} °")
        print(f"推理步数: {step_id:.0f} / {max_steps} steps")

        cv2.waitKey(1000)
    finally:
        cv2.destroyAllWindows()
