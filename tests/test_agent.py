"""RL semantics: credit assignment, replacement-safe buffers, and evaluation."""
from __future__ import annotations

import csv
import json

import numpy as np
import pytest
import torch

pytest.importorskip("gymnasium")

from bench.run_agent import main, rollout
from memory import build_memory
from rl.agent import EpisodicAgent, StateEncoder, discounted_returns


def agent(kind="fp32", capacity=10):
    return EpisodicAgent([build_memory(kind, "cpu") for _ in range(2)],
                         StateEncoder([1, 1, 1, 1], seed=3), capacity=capacity)


def test_returns_assign_future_rewards_to_the_action_taken():
    np.testing.assert_allclose(discounted_returns([1, 2, 4], 0.5), [3, 4, 4])
    model = agent()
    model.learn_episode(np.zeros((3, 4)), [0, 1, 0], [1, 2, 4])
    np.testing.assert_allclose(model.returns[0], [1 + .99 * 2 + .99**2 * 4, 4])
    np.testing.assert_allclose(model.returns[1], [2 + .99 * 4])


def test_encoder_reproducibility_locality_and_magnitude():
    a, b = StateEncoder([1] * 4, seed=7), StateEncoder([1] * 4, seed=7)
    states = np.array([[0, 0, 0, 0], [0.01, 0, 0, 0], [1, 0, 0, 0]], np.float32)
    keys = a(states)
    assert keys.shape == (3, 128)
    torch.testing.assert_close(keys.norm(dim=1), torch.ones(3))
    torch.testing.assert_close(keys, b(states))
    assert torch.dot(keys[0], keys[1]) > torch.dot(keys[0], keys[2])
    assert not torch.allclose(a([1, 0, 0, 0]), a([2, 0, 0, 0]))


@pytest.mark.parametrize("kind", ["fp32", "fp16", "int8"])
def test_action_values_use_each_actions_own_neighbors(kind):
    model = agent(kind)
    observation = np.zeros(4, np.float32)
    model.restore([(observation[None], np.array([3], np.float32)),
                   (observation[None], np.array([9], np.float32))])
    torch.testing.assert_close(model.action_values(observation), torch.tensor([[3., 9.]]))
    assert model.act(observation) == 1


def test_episode_rebuild_keeps_history_caps_size_and_evaluation_is_frozen():
    model = agent(capacity=3)
    model.learn_episode(np.zeros((2, 4)), [0, 1], [1, 2])
    model.learn_episode(np.ones((4, 4)), [0, 0, 0, 1], [3, 4, 5, 6])
    assert list(map(len, model.memories)) == [3, 2]
    np.testing.assert_array_equal(model.observations[0], np.ones((3, 4)))
    assert model.returns[1][-1] == 6
    snapshot = model.snapshot()
    restored = agent("int8", capacity=3)
    restored.restore(snapshot)
    for _ in range(3):
        restored.act(np.zeros(4))
    for (obs, values), (old_obs, old_values) in zip(restored.snapshot(), snapshot):
        np.testing.assert_array_equal(obs, old_obs)
        np.testing.assert_array_equal(values, old_values)


@pytest.mark.parametrize("terminated,truncated", [(True, False), (False, True)])
def test_rollout_stops_at_either_episode_boundary(terminated, truncated):
    class Environment:
        def reset(self, seed):
            return np.zeros(4), {}

        def step(self, action):
            return np.ones(4), 1.0, terminated, truncated, {}

    obs, actions, rewards = rollout(Environment(), agent(), 0, 0)
    assert len(obs) == len(actions) == len(rewards) == 1


def test_cpu_end_to_end_labels_fallbacks_and_pairs_evaluation_seeds(tmp_path):
    assert main(["--episodes", "3", "--eval-episodes", "2", "--seeds", "0",
                 "--timing-iters", "2", "--warmup", "1", "--device", "cpu",
                 "--out-dir", str(tmp_path)]) == 0
    with (tmp_path / "rl_metrics.csv").open() as handle:
        metrics = list(csv.DictReader(handle))
    assert len(metrics) == 4
    assert metrics[-1]["variant"] == "int8_cuda"
    assert metrics[-1]["actual_variant"] == "int8"
    assert metrics[-1]["fallback"] == "True"
    assert all(float(row["steps_per_s"]) > 0 for row in metrics)
    assert float(metrics[0]["memory_mb"]) > 3 * float(metrics[2]["memory_mb"])
    with (tmp_path / "rl_rewards.csv").open() as handle:
        rewards = list(csv.DictReader(handle))
    eval_rows = [row for row in rewards if row["phase"] == "eval"]
    assert len(eval_rows) == 8
    assert {row["epsilon"] for row in eval_rows} == {"0.0"}
    assert [row["reward"] for row in eval_rows[4:6]] == [row["reward"] for row in eval_rows[6:8]]
    assert len({row["env_seed"] for row in eval_rows}) == 2
    assert json.loads((tmp_path / "rl_config.json").read_text())["source"]["source_sha256"]
    with pytest.raises(FileExistsError):
        main(["--out-dir", str(tmp_path)])


def test_strict_cuda_fails_before_training_on_cpu(tmp_path):
    with pytest.raises(RuntimeError, match="non-CUDA"):
        main(["--device", "cpu", "--strict-cuda", "--memory", "int8_cuda",
              "--out-dir", str(tmp_path / "strict")])
    assert not (tmp_path / "strict").exists()


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA GPU")
def test_cuda_agent_values_match_int8_reference():
    from memory import MemoryINT8, MemoryINT8CUDA

    rng = np.random.default_rng(4)
    snapshot = [(rng.normal(size=(200, 4)).astype(np.float32),
                 rng.uniform(0, 100, size=200).astype(np.float32)) for _ in range(2)]
    reference = EpisodicAgent([MemoryINT8("cuda") for _ in range(2)],
                              StateEncoder([1] * 4, seed=3, device="cuda"))
    custom = EpisodicAgent([MemoryINT8CUDA("cuda") for _ in range(2)],
                           StateEncoder([1] * 4, seed=3, device="cuda"))
    reference.restore(snapshot)
    custom.restore(snapshot)
    for observation in rng.normal(size=(8, 4)).astype(np.float32):
        torch.testing.assert_close(custom.action_values(observation),
                                   reference.action_values(observation), rtol=1e-4, atol=1e-3)
