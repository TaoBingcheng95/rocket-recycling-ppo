import random
import time
from pathlib import Path
import csv
from datetime import datetime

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
CSV_HEADER = ['Episode', 'Reward',
              'X', 'Y', 'Vx', 'Vy', 'Theta', 'Vtheta', 'StepId', 'Phi',
              'Crash', 'Landing']


def load_episode_csv(csv_path):
    """Load episode records from CSV, skip header, return list of tuples."""
    records = []
    if csv_path.exists():
        with open(csv_path, 'r', newline='') as f:
            reader = csv.reader(f)
            for row in reader:
                if row == CSV_HEADER or not row:
                    continue
                # Parse: Episode, Reward, X, Y, Vx, Vy, Theta, Vtheta, StepId, Phi, Crash, Landing
                records.append((
                    int(row[0]), float(row[1]),
                    float(row[2]), float(row[3]), float(row[4]), float(row[5]),
                    float(row[6]), float(row[7]), int(row[8]), float(row[9]),
                    int(row[10]), int(row[11])
                ))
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


def build_ckpt(net, env, episode, update_id, steps, best_eval_return=float('-inf')):
    """Build checkpoint: weights + optimizer + scheduler + training state + state_scale."""
    ckpt_dict = {
        'episode_id': episode,
        'updates': update_id,
        'steps': steps,
        'model_G_state_dict': net.state_dict(),
        'optimizer': net.optimizer.state_dict(),
        # state_scale for normalization compatibility check on resume/inference
        'state_scale': env.state_scale.tolist(),
        'best_eval_return': best_eval_return,
    }
    if net.scheduler is not None:
        ckpt_dict['scheduler'] = net.scheduler.state_dict()
    return ckpt_dict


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


@torch.no_grad()
def evaluate(net, env, n_episodes, max_steps):
    """deterministic 评估，返回 (平均回报, 着陆率)，作为 best.pt 的选择依据

    为何不用训练回报：训练局的回报含探索噪声（get_action 为 ε-greedy，
    1% 均匀随机 + 策略采样混合），用它挑 best 会挑到「运气好的一局」而非最好的策略。

    评估会消耗 env.reset() 的随机数，故进入前快照、退出时复原三套 RNG，
    保证评估不会挤掉后续训练局的初始状态（deterministic 分支不采样，
    因此不涉及 device 端 RNG，只需管 CPU）。
    """
    py_rng, np_rng, torch_rng = random.getstate(), np.random.get_state(), torch.get_rng_state()
    try:
        returns, landings = [], []
        for _ in range(n_episodes):
            state = env.reset()
            total = 0.0
            for _ in range(max_steps):
                action, *_ = net.get_action(state, deterministic=True)
                state, reward, done = env.step(action)
                total += reward
                if done:
                    break
            returns.append(total)
            landings.append(1.0 if env.already_landing else 0.0)
        return float(np.mean(returns)), float(np.mean(landings))
    finally:
        random.setstate(py_rng)
        np.random.set_state(np_rng)
        torch.set_rng_state(torch_rng)



if __name__ == '__main__':

    # Edit these settings directly, then Run in PyCharm.
    seed = 0  # reproducible fresh training

    torch.set_num_threads(1)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    task = 'landing'  # 'hover' or 'landing'
    max_m_episode = 500001  # total completed episodes, including resumed progress
    max_steps = 800
    num_envs = 32
    rollout_steps = 128
    landing_reward = "shaped_v1"  # "legacy" for the original reward
    hover_reward = "legacy"  # fastest acquisition in 3-seed tests; shaped_v1 favors precision
    drag_model = "quadratic"
    drag_coefficient = 0.004  # m^-1; terminal speed ~49.5 m/s
    gamma = 0.99
    gae_lambda = 0.95
    learning_rate = 3e-4
    ppo_epochs = 4
    minibatch_size = 256
    entropy_coef = 0.01

    # show_curve = True
    # plot_every = 10       # refresh the reward curve every 10 updates
    # render_every = 1000   # preview one episode every 1000 completed training episodes; 0 disables
    save_interval = 1000  # save checkpoint, evaluate, and plot every 1000 completed episodes
    eval_episodes = 10    # number of episodes for deterministic evaluation
    resume = True
    # Set to an existing checkpoint folder path (str or Path) to resume from a specific run;
    # when None, a new timestamped folder is created and resume only works within the same run.
    resume_from = None    # e.g. 'landing_ppo_quadratic_v1_ckpt/20260921120000'

    if resume and resume_from is not None:
        ckpt_folder = Path(resume_from)
    else:
        dt = datetime.now().strftime("%Y%m%d%H%M%S")
        # ckpt_folder = Path(task + '_ppo_quadratic_v1_ckpt') / dt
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

    environment = {'drag_model': drag_model, 
                   'drag_coefficient': drag_coefficient,
                   'landing_reward': landing_reward, 
                   'hover_reward': hover_reward}
    config = {
        'algorithm': 'ppo',
        'task': task,
        'max_steps': max_steps,
        'num_envs': num_envs,
        'rollout_steps': rollout_steps,
        'environment': environment,
        'hyperparameters': {
            'seed': seed,
            'gamma': gamma,
            'gae_lambda': gae_lambda,
            'learning_rate': learning_rate,
            'ppo_epochs': ppo_epochs,
            'minibatch_size': minibatch_size,
            'entropy_coef': entropy_coef,
        }
    }

    last_episode_id = -1
    update_id = 0
    total_steps = 0
    reward_episode_start = 0
    pending_episode_records = []  # Records waiting to be flushed to CSV
    REWARDS = []
    SUCCESSES = []

    device = torch.device("cpu")
    net = PPOActorCritic(task=task, learning_rate=learning_rate)
    net.to(device)

    # source = ckpt_path
    if resume and latest_path.exists():
        # Validate training config from YAML
        cfg = load_config(config_path)
        if cfg['algorithm'] != 'ppo':
            raise ValueError('Expected a PPO checkpoint')
        if cfg['task'] != task:
            raise ValueError('Checkpoint task does not match task')
        if cfg['environment'] != environment:
            raise ValueError('Checkpoint environment differs; use a new checkpoint folder')
        # Load model checkpoint
        checkpoint = torch.load(latest_path, map_location='cpu', weights_only=False)
        net.load_state_dict(checkpoint['model_G_state_dict'], strict=True)
        last_episode_id = checkpoint['episode_id']
        # Load episode records from CSV
        if rewards_csv.exists():
            episode_records = load_episode_csv(rewards_csv)
            REWARDS = [r[1] for r in episode_records]
            # Derive success from terminal flags: Landing column (index 11) for landing,
            # or timeout without crash (indices 10,11 both 0) for hover
            if task == 'landing':
                SUCCESSES = [bool(r[11]) for r in episode_records]
            else:
                SUCCESSES = [bool(r[10] == 0 and r[11] == 0) for r in episode_records]
            reward_episode_start = episode_records[0][0] if episode_records else 0
        net.optimizer.load_state_dict(checkpoint['optimizer'])
        update_id = checkpoint.get('updates', 0)
        total_steps = checkpoint.get('steps', 0)
        for group in net.optimizer.param_groups:
            group['lr'] = learning_rate
        best_eval_return = checkpoint.get('best_eval_return', float('-inf'))
        print('loaded:', latest_path, 'completed episodes:', last_episode_id + 1)
    else:
        # New training: save config to YAML
        save_config(config, config_path)
        best_eval_return = float('-inf')

    # Headless training environments; preview uses a separate environment.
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
    next_render = completed_episodes + 1  # first preview soon after starting/resuming
    # Use >= threshold (not % modulo) because completed_episodes jumps by batch size,
    # e.g. 85 -> 117, which would skip exact multiples and never trigger a save.
    next_save = (completed_episodes // save_interval + 1) * save_interval
    started = time.perf_counter()

    try:
        while completed_episodes < max_m_episode:
            # Collect on-policy data, then reuse it with clipped PPO updates.
            batch = collector.collect(net, rollout_steps, gamma, gae_lambda)
            actor_loss, critic_loss = update_ppo(net, batch, epochs=ppo_epochs,
                                                minibatch_size=minibatch_size, entropy_coef=entropy_coef)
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
            # Format: (episode_id, reward, X, Y, Vx, Vy, Theta, Vtheta, StepId, Phi, Crash, Landing)
            new_episode_ids = range(old_completed, completed_episodes)
            for ep_id, reward, info in zip(new_episode_ids, rewards, episode_info):
                s = info['state']
                pending_episode_records.append((
                    ep_id, reward,
                    s['x'], s['y'], s['vx'], s['vy'],
                    s['theta'], s['vtheta'], s['step_id'], s['phi'],
                    int(info['crash']), int(info['landing'])
                ))
            
            # Keep in-memory lists for plotting/logging
            REWARDS.extend(rewards)
            SUCCESSES.extend(successes)

            # --- TensorBoard logging ---
            if rewards:
                steps_per_sec = collector.steps / (time.perf_counter() - started)
                current_lr = net.optimizer.param_groups[0]['lr']
                writer.add_scalar('loss/actor', actor_loss, update_id)
                writer.add_scalar('loss/critic', critic_loss, update_id)
                writer.add_scalar('reward/mean', np.mean(rewards), update_id)
                writer.add_scalar('reward/success_rate', 
                                  np.mean(SUCCESSES[-100:]) if SUCCESSES else 0, update_id)
                writer.add_scalar('training/learning_rate', current_lr, update_id)
                writer.add_scalar('training/steps_per_sec', steps_per_sec, update_id)
                writer.add_scalar('training/episodes', completed_episodes, update_id)
                if len(REWARDS) >= 50:
                    writer.add_scalar("train/reward_ma50", float(np.mean(REWARDS[-50:])), global_step=completed_episodes)

            # --- Periodic save, evaluation & visualization ---
            if completed_episodes >= next_save:

                # Flush episode records to CSV
                flush_episode_csv(rewards_csv, pending_episode_records)
                pending_episode_records.clear()

                # Deterministic evaluation for best-model tracking
                eval_return, eval_land = evaluate(net, eval_env, eval_episodes, max_steps)

                writer.add_scalar("eval/return", eval_return, global_step=completed_episodes)
                writer.add_scalar("eval/landing_rate", eval_land, global_step=completed_episodes)
                improved = eval_return > best_eval_return
                if improved:
                    best_eval_return = eval_return

                # 评估后生成同一份快照，确保 latest 包含更新后的最佳分数。
                ckpt = build_ckpt(net, collector.envs[0], completed_episodes - 1,
                                  update_id, steps_base + collector.steps,
                                  best_eval_return)
                if improved:
                    torch.save(ckpt, best_path)
                torch.save(ckpt, latest_path)

                out_path = ckpt_folder / "reward_curve.png"
                plot_reward_curve(REWARDS, out_path)

                print('episode %d | eval_return %.3f | eval_landing %.1f%% | best %.3f'
                      % (completed_episodes, eval_return, 100 * eval_land, best_eval_return),
                      flush=True)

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
                          best_eval_return)
        torch.save(ckpt, latest_path)
        print(f"[落盘] 已保存 latest checkpoint（episode {completed_episodes}）")
        # Close writer (flushes internally) to ensure event files are complete
        writer.close()
