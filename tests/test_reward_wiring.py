"""Training must score its steps with the `reward:` block of its own config.

Both trainers used to read that block from `configs/training.yaml` whatever
`--config` said, so `reward.mode: potential` in another file trained with
`events` and nothing showed it. These run the real command lines for one tiny
rollout and look at the settings that scored it.
"""
from __future__ import annotations

import pytest

from src.agent import distill, train
from src.agent.network import make_network
from src.agent.rewards import MODE_POTENTIAL, RewardConfig
from src.agent.selfplay import save_checkpoint
from src.simulator import subproc_vec_env

# One rollout of eight steps, then an exploiter for another eight. The dense
# weight is down to zero when the first eight are done.
CONFIG = """
ppo: {n_envs: 1, n_steps: 8, batch_size: 8, n_epochs: 1, gamma: 0.9}
network: {tier: human, conv_channels: [8], cnn_out: 32, fusion_mlp: 64}
league: {exploiter: {enabled: true, every_steps: 8, train_steps: 8}}
reward: {mode: potential, potential_scale: 0.25, anneal_over_steps: 8}
"""
# The discount is not in the `reward:` block, so it has to be the PPO one.
REWARD = RewardConfig(mode=MODE_POTENTIAL, potential_scale=0.25,
                      anneal_over_steps=8, gamma=0.9)


@pytest.fixture()
def run(tmp_path, monkeypatch):
    """Runs a trainer's command line on CONFIG, in a folder of its own."""
    config = tmp_path / "config.yaml"
    config.write_text(CONFIG)
    monkeypatch.chdir(tmp_path)  # runs/ and checkpoints/ go to the cwd

    def run(main, *args):
        monkeypatch.setattr("sys.argv", [
            "x", "--config", str(config), "--run", "t", "--stage", "one_lane",
            "--steps", "8", *args])
        main()

    return run


@pytest.fixture()
def scored(monkeypatch):
    """The (settings, dense weight) pairs that scored a step in this process."""
    seen = set()
    score = train.ShapedRewardFn.__call__

    def spy(self, *args):
        seen.add((self.shaper.config, self.weight))
        return score(self, *args)

    monkeypatch.setattr(train.ShapedRewardFn, "__call__", spy)
    return seen


def test_train_uses_its_configs_reward(run, scored, capsys):
    run(train.main)
    # The main agent's rollout, then the exploiter's.
    assert scored == {(REWARD, 1.0), (REWARD, 0.0)}
    assert "reward mode: potential" in capsys.readouterr().out


def test_a_resumed_run_starts_at_the_weight_of_its_step(run, scored):
    """Not at `anneal_start`: that would switch dense shaping back on for the
    first rollout of a policy that is past it."""
    run(train.main, "--global-step-start", "8")
    assert scored == {(REWARD, 0.0)}


@pytest.mark.slow
def test_workers_use_the_configs_reward_and_follow_its_schedule(run, monkeypatch):
    """Workers score with their own copy of the reward function, so both the
    settings and every new weight have to be sent to them."""
    hosts = []

    class Host(subproc_vec_env.SubprocVecEnv):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            hosts.append(self)

    monkeypatch.setattr(subproc_vec_env, "SubprocVecEnv", Host)
    run(train.main, "--n-workers", "1")
    [host] = hosts
    try:
        remote = host.remotes[0]
        remote.send(("call", ("__getattribute__", ("reward_fn",), {})))
        [reward_fn] = remote.recv()
    finally:
        host.close()
    assert reward_fn.shaper.config == REWARD
    assert reward_fn.weight == 0.0


def test_distill_uses_its_configs_reward(run, scored, cards, tmp_path, capsys):
    small = {"tier": "full", "conv_channels": (8,), "cnn_out": 32, "fusion_mlp": 64}
    save_checkpoint(make_network(len(cards), small), list(cards), tmp_path / "teacher.pt")
    run(distill.main, "--teacher", "teacher.pt")
    assert scored == {(REWARD, 1.0)}
    assert "reward mode: potential" in capsys.readouterr().out
