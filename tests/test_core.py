"""Core unit tests: GAE recursion, attitude wrapping, touchdown criteria,
shaped reward signs, feature scaling, CSV loading and checkpoint key migration.

Run directly (no display or training needed):
    python tests/test_core.py
or with pytest installed:
    python -m pytest tests
"""
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from src.ppo import PPOActorCritic, calculate_gae, update_ppo
from src.rocket import Rocket
import example_train as et

GAMMA, LAMBDA = 0.99, 0.95


def _close(a, b, tol=1e-5):
    return abs(a - b) < tol


def _make_batch_tensors(rewards, values, terminated, truncated, timeout_values, last):
    return calculate_gae(torch.tensor(rewards, dtype=torch.float32),
                         torch.tensor(values, dtype=torch.float32),
                         torch.tensor(terminated, dtype=torch.bool),
                         torch.tensor(truncated, dtype=torch.bool),
                         torch.tensor(timeout_values, dtype=torch.float32),
                         torch.tensor(last, dtype=torch.float32),
                         GAMMA, LAMBDA)


def test_gae_plain_continuation():
    """No episode boundary: hand-checked GAE recursion A_t = d_t + gl*A_{t+1}."""
    rewards = [[1.], [2.], [3.]]
    values = [[10.], [11.], [12.]]
    terminated = [[False], [False], [False]]
    truncated = [[False], [False], [False]]
    timeout_values = [[0.], [0.], [0.]]
    last = [13.]

    adv, returns = _make_batch_tensors(rewards, values, terminated,
                                       truncated, timeout_values, last)
    d2 = 3. + GAMMA * 13. - 12.
    d1 = 2. + GAMMA * 12. - 11.
    d0 = 1. + GAMMA * 11. - 10.
    a2 = d2
    a1 = d1 + GAMMA * LAMBDA * a2
    a0 = d0 + GAMMA * LAMBDA * a1
    assert _close(adv[2, 0].item(), a2)
    assert _close(adv[1, 0].item(), a1)
    assert _close(adv[0, 0].item(), a0)
    assert _close(returns[0, 0].item(), a0 + 10.)  # returns = adv + values


def test_gae_terminated_mid_rollout():
    """Termination zeroes the bootstrap value and resets the running advantage."""
    rewards = [[1.], [2.], [3.]]
    values = [[10.], [11.], [12.]]
    terminated = [[False], [True], [False]]
    truncated = [[False], [False], [False]]
    timeout_values = [[0.], [0.], [0.]]
    last = [13.]

    adv, _ = _make_batch_tensors(rewards, values, terminated,
                                 truncated, timeout_values, last)
    d2 = 3. + GAMMA * 13. - 12.
    d1 = 2. + GAMMA * 0. - 11.          # terminal: no future value
    d0 = 1. + GAMMA * 11. - 10.
    assert _close(adv[1, 0].item(), d1)  # running reset at boundary
    assert _close(adv[0, 0].item(), d0 + GAMMA * LAMBDA * d1)


def test_gae_truncated_uses_timeout_bootstrap():
    """Timeout bootstraps V(s_terminal) from timeout_values, not from zeros."""
    rewards = [[1.], [2.], [3.]]
    values = [[10.], [11.], [12.]]
    terminated = [[False], [False], [False]]
    truncated = [[False], [True], [False]]
    timeout_values = [[0.], [7.5], [0.]]
    last = [13.]

    adv, _ = _make_batch_tensors(rewards, values, terminated,
                                 truncated, timeout_values, last)
    d2 = 3. + GAMMA * 13. - 12.
    d1 = 2. + GAMMA * 7.5 - 11.         # truncated: bootstrap timeout state
    d0 = 1. + GAMMA * 11. - 10.
    assert _close(adv[1, 0].item(), d1)
    assert _close(adv[0, 0].item(), d0 + GAMMA * LAMBDA * d1)


def test_theta_wrapped_after_multi_loop_spin():
    torch.manual_seed(0)
    env = Rocket(max_steps=800, task='landing')
    env.state['theta'] = np.deg2rad(179.)
    env.state['vtheta'] = np.deg2rad(300.)  # force multiple rotations
    for _ in range(50):
        env.step(int(np.random.randint(env.action_dims)))
        assert -np.pi - 1e-6 <= env.state['theta'] <= np.pi + 1e-6


def test_landing_touchdown_criteria():
    env = Rocket(max_steps=800, task='landing')

    def state_at(vy, x=0., theta=0.):
        return {'x': x, 'y': env.H / 2., 'vx': 0., 'vy': vy,
                'theta': theta, 'vtheta': 0.}

    assert env.check_landing_success(state_at(-10.))       # soft, centered, upright
    assert not env.check_landing_success(state_at(-20.))    # too fast
    assert env.check_crash(state_at(-20.))                  # fast touchdown crashes
    assert env.check_crash(state_at(-10., x=60.))           # far off target
    assert env.check_crash(state_at(-10., theta=np.deg2rad(30.)))  # too tilted
    assert not env.check_crash(state_at(-10.))


def test_shaped_landing_reward_signs():
    env = Rocket(max_steps=800, task='landing', landing_reward='shaped_v1')
    env.previous_state = env.state
    env.step_id = 10

    env.already_landing, env.already_crash = False, True
    assert env.shaped_landing_reward(env.state) <= -1.  # crash always negative

    env.already_landing, env.already_crash = True, False
    assert env.shaped_landing_reward(env.state) > 20.   # +30 success bonus dominates


def test_shaped_v2_soft_cliff_orders_near_success():
    # shaped_v2 gives graded positive credit to near-miss touchdowns that v1
    # collapses onto the flat <= -1 crash cliff, without exceeding true success.
    v1 = Rocket(max_steps=800, task='landing', landing_reward='shaped_v1')
    v2 = Rocket(max_steps=800, task='landing', landing_reward='shaped_v2')
    for env in (v1, v2):
        env.step_id = 10

    def touchdown(vy, x=0., theta=0., vtheta=0.):
        return {'x': x, 'y': v1.H / 2., 'vx': 0., 'vy': vy,
                'theta': theta, 'vtheta': vtheta}

    near_miss = touchdown(vy=-20.)                 # too fast, otherwise centred
    worse = touchdown(vy=-45.)                     # much too fast

    for env in (v1, v2):
        env.previous_state = near_miss
        env.already_landing, env.already_crash = False, True
    r1_v1 = v1.shaped_landing_reward(near_miss)
    r1_v2 = v2.shaped_landing_reward(near_miss)
    assert r1_v1 <= -1.                            # v1 unchanged: hard cliff
    assert r1_v2 > 0.                              # v2: partial near-success credit

    env = v2
    env.already_landing, env.already_crash = False, True
    env.previous_state = worse
    r_worse = env.shaped_landing_reward(worse)
    env.previous_state = near_miss
    r_near = env.shaped_landing_reward(near_miss)
    assert r_worse < r_near                        # closer to success scores higher

    # true success still beats every soft-crredit near-miss
    success = touchdown(vy=-10.)                   # v<15, centred, upright
    env.already_landing, env.already_crash = True, False
    env.previous_state = success
    r_success = env.shaped_landing_reward(success)
    assert r_success > r_near > r_worse
    # proximity is bounded in [0, 1] and ~1 at a clean touchdown
    assert 0. <= v2.landing_proximity(near_miss) <= 1.
    assert v2.landing_proximity(success) > 0.99


def test_get_features_encoding():
    env = Rocket(max_steps=800, task='hover')
    theta = 0.5
    state = {'x': 10., 'y': 100., 'vx': 1., 'vy': 2., 'theta': theta,
             'vtheta': 0.1, 'step_id': 400, 'phi': 0.05}
    f = env.get_features(state)
    assert f.shape == (9,)
    assert _close(f[4], np.sin(theta) / env.feature_scale[4])
    assert _close(f[5], np.cos(theta) / env.feature_scale[5])
    assert _close(f[7], 400 / env.feature_scale[7])


def test_load_episode_csv_tolerates_corrupt_rows():
    tmp = Path(__file__).parent / '_test_rewards.csv'
    with open(tmp, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(et.CSV_HEADER)
        w.writerow([0, 1.0, 1, 2, 3, 4, 5, 6, 7, 8, 0, 1, 1])
        w.writerow([1, 2.5, 3])                       # half-written row
        w.writerow(['x'] * 13)                        # non-numeric row
        w.writerow([2, 4.0, 1, 2, 3, 4, 5, 6, 7, 8, 0, 0, 0])
    records = et.load_episode_csv(tmp, 'landing')
    tmp.unlink()
    assert [r[0] for r in records] == [0, 2]
    assert records[0][12] == 1 and records[1][12] == 0


def test_ckpt_key_migration_roundtrip():
    net = PPOActorCritic(task='landing')
    env = Rocket(max_steps=800, task='landing')
    ckpt = et.build_ckpt(net, env, episode=5, update_id=2, steps=100)
    assert 'model_state_dict' in ckpt and 'model_G_state_dict' not in ckpt
    # New key is preferred, legacy key still accepted
    loaded = et.load_model_state_dict(ckpt)
    assert torch.equal(loaded['actor.layers.0.weight'],
                       net.actor.layers[0].weight.detach().cpu())
    legacy = {'model_G_state_dict': ckpt['model_state_dict']}
    assert et.load_model_state_dict(legacy) is ckpt['model_state_dict']
    try:
        et.load_model_state_dict({})
        raise AssertionError('empty checkpoint should raise KeyError')
    except KeyError:
        pass


def test_update_ppo_survives_non_finite_batch():
    torch.manual_seed(0)
    net = PPOActorCritic(task='landing')
    n = 32
    states = torch.randn(n, 9)
    actions = torch.randint(0, 9, (n,))
    with torch.no_grad():
        probs, _ = net(states)
        from torch.distributions import Categorical
        old_lp = Categorical(probs=probs).log_prob(actions)
    before = net.critic.layers[0].weight.detach().clone()

    nan_batch = (states, actions, old_lp, torch.zeros(n),
                 torch.full((n,), float('nan')), [])
    update_ppo(net, nan_batch, epochs=1, minibatch_size=16)
    after = net.critic.layers[0].weight.detach()
    assert torch.isfinite(after).all() and torch.equal(before, after)

    clean_batch = (states, actions, old_lp, torch.zeros(n),
                   torch.ones(n), [])
    update_ppo(net, clean_batch, epochs=1, minibatch_size=16)
    assert not torch.equal(net.critic.layers[0].weight.detach(), before)


def test_best_selection_lexicographic():
    """双键判据：成功率优先、return 决胜；-1 哨兵回退旧 return-only 语义。"""
    # 成功率更高即 improved，即使 return 更低（hover 平台盲区场景）
    assert et.is_improvement(1.0, 366.0, 0.9, 367.0)
    # 成功率持平才比 return
    assert et.is_improvement(1.0, 367.5, 1.0, 367.0)
    assert not et.is_improvement(1.0, 366.5, 1.0, 367.0)
    # 成功率更低不改进，即使 return 更高（软悬崖近失败刷分场景）
    assert not et.is_improvement(0.8, 30.0, 1.0, 25.0)
    # 旧 ckpt 回退哨兵 best_success=-1：首轮评估必覆盖旧 return 分数
    assert et.is_improvement(0.0, 1.0, -1.0, 100.0)


def test_hover_success_is_continuous_fraction():
    """hover 成功判据返回末100步稳定帧的连续占比，而非旧的 >=80% 二值门。"""
    from collections import deque
    from src.ppo import PPOCollector
    collector = PPOCollector('hover', num_envs=1, max_steps=800)
    env = collector.envs[0]
    # 80/100 稳定 -> 0.8（旧门会判二值 1，掩盖了只有 80% 的事实）
    collector.hover_windows[0] = deque([True] * 80 + [False] * 20, maxlen=100)
    frac = collector._check_success(env, 0)
    assert isinstance(frac, float) and abs(frac - 0.8) < 1e-9
    # 95/100 -> 0.95：连续可分辨，不再长期饱和于 1.0
    collector.hover_windows[0] = deque([True] * 95 + [False] * 5, maxlen=100)
    assert abs(collector._check_success(env, 0) - 0.95) < 1e-9
    # 空窗口（开局即坠毁）-> 0.0，不除零
    collector.hover_windows[0] = deque(maxlen=100)
    assert collector._check_success(env, 0) == 0.0
    # landing 分支保持二值 bool 语义不变
    collector_l = PPOCollector('landing', num_envs=1, max_steps=800)
    collector_l.envs[0].already_landing = True
    assert collector_l._check_success(collector_l.envs[0], 0) is True


def test_early_stop_convergence_counter():
    """早停计数：连续平台点达 patience 才停；单次回落清零；min_episodes 兜底。"""
    # hover：success>=1.0 且 return 在最优 0.5 内视作平台点，连到 patience=4 停
    streak = 0
    for i in range(1, 4):
        stop, streak = et.should_stop(3000 * i, 1.0, 366.0, 366.0, streak,
                                      success_bar=1.0, patience=4,
                                      reward_eps=0.5, min_episodes=3000)
        assert not stop and streak == i
    stop, streak = et.should_stop(12000, 1.0, 366.0, 366.0, streak,
                                  1.0, 4, 0.5, 3000)
    assert stop and streak == 4

    # landing 发现期假 100%：震荡一次（success 掉到 bar 以下）即清零重数
    streak = 0
    for _ in range(7):                       # 连到 7，尚差 1 点（patience=8）
        _, streak = et.should_stop(60000, 1.0, 25.0, 25.0, streak,
                                   1.0, 8, 0.5, 5000)
    assert streak == 7
    _, streak = et.should_stop(61000, 0.0, 25.0, 25.0, streak, 1.0, 8, 0.5, 5000)
    assert streak == 0                        # 回落清零，避免震荡期误停

    # return 掉出平台（超出 reward_eps）同样判非收敛并清零
    streak = 3
    _, streak = et.should_stop(62000, 1.0, 20.0, 25.0, streak, 1.0, 8, 0.5, 5000)
    assert streak == 0

    # 已达 patience 但 completed < min_episodes：仍不停（早期防误停兜底）
    stop, streak = et.should_stop(1000, 1.0, 366.0, 366.0, 3, 1.0, 4, 0.5, 3000)
    assert (not stop) and streak == 4         # streak 到 4 但 min_episodes 未到 -> 不停
    # 同样第 4 个平台点，completed 越过 min_episodes 即停
    stop, _ = et.should_stop(3000, 1.0, 366.0, 366.0, 3, 1.0, 4, 0.5, 3000)
    assert stop



def test_early_stop_resolve_config():
    """resolve_early_stop：默认关闭 + task 差异化 patience/min，子节可覆盖并校验。"""
    d = et.resolve_early_stop({}, 'hover')
    assert d['enabled'] is False and d['patience'] == 4 and d['min_episodes'] == 3000
    dl = et.resolve_early_stop({}, 'landing')
    assert dl['enabled'] is False and dl['patience'] == 8 and dl['min_episodes'] == 5000
    # train.early_stop 子节覆盖（模拟 apply_cli_overrides 写入后的 raw）
    raw = {'train': {'early_stop': {'enabled': True, 'patience': 2}}}
    r = et.resolve_early_stop(raw, 'landing')
    assert r['enabled'] is True and r['patience'] == 2
    # 未覆盖项沿用 task 默认
    assert r['min_episodes'] == 5000 and r['success_bar'] == 1.0
    # 非法值在配置构建期即报错，而非静默关闭开关
    for bad in ({'train': {'early_stop': {'patience': 0}}},
                {'train': {'early_stop': {'success_bar': 1.5}}}):
        try:
            et.resolve_early_stop(bad, 'hover')
            assert False, 'expected ValueError'
        except ValueError:
            pass


if __name__ == '__main__':
    tests = [(name, fn) for name, fn in sorted(globals().items())
             if name.startswith('test_') and callable(fn)]
    for name, fn in tests:
        fn()
        print('PASS', name)
    print(f'\n{len(tests)} tests passed')
