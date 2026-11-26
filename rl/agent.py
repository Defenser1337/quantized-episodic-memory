"""Action-specific Monte Carlo memories (a lightweight NEC-style agent)."""
from __future__ import annotations

import numpy as np
import torch


class StateEncoder:
    """Fixed random Fourier features: dot products approximate an RBF kernel.

    Unlike normalizing a linear projection, this preserves state magnitude.
    Paired sine/cosine features have unit norm without per-query normalization.
    """

    def __init__(self, scales, dim=128, bandwidth=0.5, seed=0, device="cpu"):
        if dim < 2 or dim % 2 or bandwidth <= 0:
            raise ValueError("dim must be positive and even; bandwidth must be positive")
        scales = np.asarray(scales, dtype=np.float32)
        if scales.ndim != 1 or not np.all(np.isfinite(scales) & (scales > 0)):
            raise ValueError("observation scales must be finite positive numbers")
        self.device = torch.device(device)
        self.dim = dim
        rng = np.random.default_rng(seed)
        self.scales = torch.as_tensor(scales, device=self.device)
        self.projection = torch.as_tensor(
            rng.normal(size=(len(scales), dim // 2)).astype(np.float32) / bandwidth,
            device=self.device,
        )

    @torch.inference_mode()
    def __call__(self, observations):
        x = torch.as_tensor(np.asarray(observations), dtype=torch.float32, device=self.device)
        x = x.reshape(-1, len(self.scales))
        angles = (x / self.scales) @ self.projection
        return torch.cat((angles.cos(), angles.sin()), dim=1) / (self.dim // 2) ** 0.5


def discounted_returns(rewards, gamma):
    """Finite-horizon returns; both termination and time-limit end the return."""
    returns = np.empty(len(rewards), dtype=np.float32)
    value = 0.0
    for i in range(len(rewards) - 1, -1, -1):
        value = float(rewards[i]) + gamma * value
        returns[i] = value
    return returns


class EpisodicAgent:
    """One scalar-return memory per action; unknown actions are never zero-filled.

    CPU buffers retain at most ``capacity`` recent transitions *per action*.
    Memories are replaced from the cumulative buffers only after an episode.
    No full FP32 key cache is retained on the GPU alongside INT8 storage.
    """

    def __init__(self, memories, encoder, *, k=10, temperature=0.02,
                 capacity=10_000, gamma=0.99, seed=0):
        if not memories or k <= 0 or temperature <= 0 or capacity <= 0 or not 0 <= gamma <= 1:
            raise ValueError("invalid episodic agent parameters")
        self.memories = memories
        self.encoder = encoder
        self.k = k
        self.temperature = temperature
        self.capacity = capacity
        self.gamma = gamma
        self.rng = np.random.default_rng(seed)
        obs_dim = len(encoder.scales)
        self.observations = [np.empty((0, obs_dim), np.float32) for _ in memories]
        self.returns = [np.empty(0, np.float32) for _ in memories]

    @torch.inference_mode()
    def action_values(self, observation):
        query = self.encoder(observation)
        estimates = []
        for memory in self.memories:
            if not len(memory):
                raise RuntimeError("action_values requires experience for every action")
            values, scores, _ = memory.query(query, self.k)
            weights = torch.softmax(scores / self.temperature, dim=1)
            estimates.append((weights * values).sum(dim=1))
        return torch.stack(estimates, dim=1)

    def act(self, observation, epsilon=0.0):
        if not 0 <= epsilon <= 1:
            raise ValueError("epsilon must be in [0, 1]")
        missing = [i for i, memory in enumerate(self.memories) if not len(memory)]
        if missing:
            return int(self.rng.choice(missing))
        if self.rng.random() < epsilon:
            return int(self.rng.integers(len(self.memories)))
        # The one device-to-host sync needed by the Gymnasium action boundary.
        return int(self.action_values(observation).argmax(dim=1).item())

    def learn_episode(self, observations, actions, rewards):
        if not (len(observations) == len(actions) == len(rewards)):
            raise ValueError("episode observations, actions and rewards must match")
        if not len(rewards):
            return
        observations = np.asarray(observations, dtype=np.float32)
        actions = np.asarray(actions)
        returns = discounted_returns(rewards, self.gamma)
        for action in range(len(self.memories)):
            mask = actions == action
            self.observations[action] = np.concatenate(
                (self.observations[action], observations[mask]))[-self.capacity:]
            self.returns[action] = np.concatenate(
                (self.returns[action], returns[mask]))[-self.capacity:]
        self.rebuild()

    def rebuild(self):
        for memory, observations, values in zip(self.memories, self.observations, self.returns):
            if len(values):
                memory.add(self.encoder(observations), torch.as_tensor(values, device=self.encoder.device))
            else:
                memory.clear()

    def snapshot(self):
        return [(obs.copy(), values.copy()) for obs, values in zip(self.observations, self.returns)]

    def restore(self, snapshot):
        if len(snapshot) != len(self.memories):
            raise ValueError("snapshot action count differs")
        self.observations = [obs[-self.capacity:].copy() for obs, _ in snapshot]
        self.returns = [values[-self.capacity:].copy() for _, values in snapshot]
        self.rebuild()

    def footprint_bytes(self):
        return sum(memory.footprint_bytes() for memory in self.memories)
