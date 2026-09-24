from pathlib import Path
import os
import numpy as np
import yaml
import cv2
import torch

from src.ppo import PPOActorCritic
from src.rocket import Rocket


if __name__ == '__main__':

    task = 'landing'  # 'hover' or 'landing'; must match the training task
    max_steps = 800
    wait_time = 25  # two rendered frames per step: approximately real time
    use_best = True  # True: load best.pt; False: load latest.pt

    # Point to the checkpoint folder (contains config.yaml + latest.pt / best.pt)
    ckpt_folder = Path('ckpts/landing_ppo_quadratic_0.004/20260921165910')

    os.chdir(Path(__file__).resolve().parent)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    # Load training config from YAML
    config_path = ckpt_folder / 'config.yaml'
    with open(config_path, 'r') as f:
        cfg = yaml.safe_load(f)
    if cfg['algorithm'] != 'ppo':
        raise ValueError('Expected a PPO checkpoint')
    if cfg['task'] != task:
        raise ValueError(f'Checkpoint task ({cfg["task"]}) does not match inference task ({task})')

    # Load model checkpoint (.pt contains only tensors + training state)
    ckpt_name = 'best.pt' if use_best else 'latest.pt'
    ckpt_path = ckpt_folder / ckpt_name
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)

    env = Rocket(task=task, max_steps=max_steps, **cfg['environment'])
    net = PPOActorCritic(task=task).to(device)
    net.load_state_dict(checkpoint['model_G_state_dict'])
    net.eval()

    print(f'Loaded {ckpt_name} (episode {checkpoint.get("episode_id", "?")}) '
          f'from {ckpt_folder}')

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
