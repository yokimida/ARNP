"""Small rate-based networks with explicit transient and persistent state.

The plastic network is an experimental vector model, not a biophysical neuron
simulation. ``h``, ``memory``, ``adaptation`` and eligibility traces are episode
state; fast and consolidated weight changes are registered persistent buffers.
Only ``adapt`` and ``consolidate`` may change those buffers. Ordinary forward
passes are side-effect free with respect to learned connections.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    kind: str = "plastic"
    input_dim: int = 12
    hidden_size: int = 64
    learning_rate: float = 0.03
    plastic_lr: float = 0.12
    consolidation_rate: float = 0.5
    recurrence: bool = True
    inhibition: bool = True
    modulation: bool = True
    consolidation: bool = True
    seed: int = 7
    recurrent_plasticity: bool = True

    def __post_init__(self) -> None:
        if self.kind not in {"plastic", "frozen", "gru", "sgd", "head_sgd"}:
            raise ValueError(f"Unknown model kind: {self.kind}")
        if self.hidden_size < 4 or self.input_dim < 1:
            raise ValueError("hidden_size must be >= 4 and input_dim >= 1")
        if self.learning_rate < 0 or self.plastic_lr < 0:
            raise ValueError("Learning rates must be non-negative")
        if not 0 <= self.consolidation_rate <= 1:
            raise ValueError("consolidation_rate must be in [0, 1]")


def detach_state(state: dict[str, Tensor]) -> dict[str, Tensor]:
    """Detach an episode state before a conventional optimizer changes weights."""
    return {name: value.detach() for name, value in state.items()}


class NeuroplasticNetwork(nn.Module):
    """Dale-constrained reservoir with slow memory and two weight timescales.

    Readout plasticity is a supervised, error-modulated local delta rule. The
    recurrent update uses centered pre/post eligibility traces and a scalar
    confidence signal derived from feedback. Both therefore require labelled
    support examples; labels are never a prediction input. Recurrent plasticity
    is deliberately weak, because its contribution has to be tested by ablation.
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        h = config.hidden_size
        self.input_projection = nn.Linear(config.input_dim, h)
        self.recurrent_raw = nn.Parameter(torch.empty(h, h))
        self.readout = nn.Linear(h, 2)
        nn.init.normal_(self.input_projection.weight, std=0.8 / math.sqrt(config.input_dim))
        nn.init.uniform_(self.input_projection.bias, -0.25, 0.25)
        nn.init.normal_(self.recurrent_raw, mean=-2.3, std=0.35)
        nn.init.normal_(self.readout.weight, std=0.03 / math.sqrt(h))
        nn.init.zeros_(self.readout.bias)

        n_inhibitory = max(1, round(h * 0.2)) if config.inhibition else 0
        source_sign = torch.ones(h)
        if n_inhibitory:
            source_sign[-n_inhibitory:] = -1
        source_gain = torch.ones(h)
        connection_mask = torch.ones(h, h)
        if n_inhibitory:
            source_gain[-n_inhibitory:] = (h - n_inhibitory) / n_inhibitory
            # Each inhibitory source projects to one of two interleaved target
            # groups. This is a fixed, experimentally removable selectivity mask.
            for source in range(h - n_inhibitory, h):
                connection_mask[:, source] = (torch.arange(h) % 2 == source % 2).float()
            source_gain[-n_inhibitory:] *= 2.0
        self.register_buffer("source_sign", source_sign)
        self.register_buffer("source_gain", source_gain)
        self.register_buffer("connection_mask", connection_mask)
        # Leaky activations, slow memory and homeostatic adaptation are distinct.
        self.register_buffer("activation_alpha", torch.linspace(0.25, 0.9, h))
        self.register_buffer("memory_alpha", torch.linspace(0.015, 0.12, h))
        self.register_buffer("adaptation_alpha", torch.linspace(0.025, 0.10, h))
        self.register_buffer("recurrent_fast", torch.zeros(h, h))
        self.register_buffer("recurrent_consolidated", torch.zeros(h, h))
        self.register_buffer("readout_fast", torch.zeros(2, h))
        self.register_buffer("readout_consolidated", torch.zeros(2, h))
        self.register_buffer("bias_fast", torch.zeros(2))
        self.register_buffer("bias_consolidated", torch.zeros(2))
        self.register_buffer("plastic_updates", torch.zeros((), dtype=torch.long))
        self.register_buffer("consolidation_steps", torch.zeros((), dtype=torch.long))

    @property
    def device(self) -> torch.device:
        return self.recurrent_raw.device

    def initial_state(self, batch_size: int = 1) -> dict[str, Tensor]:
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        z = torch.zeros(batch_size, self.config.hidden_size, device=self.device)
        return {name: z.clone() for name in (
            "h", "memory", "adaptation", "eligibility_pre", "eligibility_post"
        )}

    def stable_recurrent(self) -> Tensor:
        # Column j is the outgoing sign of source unit j (PyTorch linear layout).
        scale = math.sqrt(self.config.hidden_size)
        return (F.softplus(self.recurrent_raw) * self.source_gain * self.source_sign
                * self.connection_mask / scale)

    def effective_recurrent(self) -> Tensor:
        if not self.config.recurrence:
            return self.stable_recurrent() * 0.0
        total = self.stable_recurrent() + self.recurrent_consolidated + self.recurrent_fast
        return (torch.clamp(total * self.source_sign, min=0.0, max=2.0)
                * self.source_sign * self.connection_mask)

    def forward(self, x: Tensor, state: dict[str, Tensor]) -> tuple[Tensor, dict[str, Tensor]]:
        if x.ndim != 2 or x.shape[1] != self.config.input_dim:
            raise ValueError(f"Expected [batch, {self.config.input_dim}] inputs")
        if state["h"].shape != (x.shape[0], self.config.hidden_size):
            raise ValueError("State batch size does not match input batch size")
        previous = state["h"] if self.config.recurrence else torch.zeros_like(state["h"])
        recurrent = F.linear(previous, self.effective_recurrent())
        drive = self.input_projection(x) + recurrent
        if self.config.recurrence:
            drive = drive + 0.15 * state["memory"]
            drive = drive - 0.15 * state["adaptation"] * previous
        # Nonnegative bounded rate features ensure inhibitory sources cannot
        # reverse their functional sign through negative activations.
        h = previous + self.activation_alpha * (F.relu(torch.tanh(drive)) - previous)
        old_memory = state["memory"] if self.config.recurrence else torch.zeros_like(previous)
        old_adaptation = state["adaptation"] if self.config.recurrence else torch.zeros_like(previous)
        old_pre = state["eligibility_pre"] if self.config.recurrence else torch.zeros_like(previous)
        old_post = state["eligibility_post"] if self.config.recurrence else torch.zeros_like(previous)
        memory = old_memory + self.memory_alpha * (h - old_memory)
        adaptation = old_adaptation + self.adaptation_alpha * (h - old_adaptation)
        next_state = {
            "h": h,
            "memory": memory,
            "adaptation": adaptation,
            "eligibility_pre": 0.85 * old_pre + 0.15 * previous,
            "eligibility_post": 0.85 * old_post + 0.15 * h,
        }
        weights = self.readout.weight + self.readout_fast + self.readout_consolidated
        bias = self.readout.bias + self.bias_fast + self.bias_consolidated
        return F.linear(h, weights, bias), next_state

    @torch.no_grad()
    def adapt(self, x: Tensor, y: Tensor, state: dict[str, Tensor], modulator: float = 1.0) -> dict[str, float]:
        """Apply feedback to a support example, given its PRE-forward state.

        ``state`` is not mutated. If modulation is ablated, the external gate is
        replaced by one; this intentionally exposes learning to feedback that
        would otherwise have been gated off. ``frozen`` never changes buffers.
        """
        logits, observed = self(x, detach_state(state))
        loss = F.cross_entropy(logits, y)
        accuracy = (logits.argmax(-1) == y).float().mean()
        gate = float(modulator) if self.config.modulation else 1.0
        if not math.isfinite(gate):
            raise ValueError("modulator must be finite")
        gate = max(-1.0, min(1.0, gate))
        metrics = {"loss": float(loss), "accuracy": float(accuracy),
                   "update_norm": 0.0, "modulator": gate}
        if self.config.kind == "frozen" or gate == 0 or self.config.plastic_lr == 0:
            return metrics
        error = F.one_hot(y, 2).to(logits.dtype) - logits.softmax(-1)
        delta = self.config.plastic_lr * gate * error.T @ observed["h"] / x.shape[0]
        bias_delta = self.config.plastic_lr * gate * error.mean(0)
        self.readout_fast.add_(delta)
        self.bias_fast.add_(bias_delta)
        rec_norm = 0.0
        if self.config.recurrence and self.config.recurrent_plasticity:
            pre = observed["eligibility_pre"]
            post = observed["eligibility_post"]
            pre = pre - pre.mean(-1, keepdim=True)
            post = post - post.mean(-1, keepdim=True)
            confidence = (logits.softmax(-1).gather(1, y[:, None]).mean() - 0.5
                          if self.config.modulation else logits.new_tensor(1.0))
            rec_delta = (self.config.plastic_lr * 0.01 * gate * confidence
                         * (post.T @ pre) / x.shape[0])
            before = self.effective_recurrent()
            total = before + rec_delta
            projected = (torch.clamp(total * self.source_sign, min=0.0, max=2.0)
                         * self.source_sign * self.connection_mask)
            actual_delta = projected - before
            self.recurrent_fast.add_(actual_delta)
            rec_norm = float(actual_delta.square().sum())
        self.plastic_updates.add_(1)
        metrics["update_norm"] = math.sqrt(float(delta.square().sum()) + float(bias_delta.square().sum()) + rec_norm)
        return metrics

    @torch.no_grad()
    def consolidate(self) -> dict[str, float]:
        """Move a configured fraction of fast changes into durable buffers.

        The total effective connection is preserved. This arithmetic transfer is
        a testable persistence mechanism, not a claim about sleep or biology.
        """
        rate = self.config.consolidation_rate if self.config.consolidation else 0.0
        if self.config.kind == "frozen":
            rate = 0.0
        moved = 0.0
        for fast_name, slow_name in (("recurrent_fast", "recurrent_consolidated"),
                                    ("readout_fast", "readout_consolidated"),
                                    ("bias_fast", "bias_consolidated")):
            fast, slow = getattr(self, fast_name), getattr(self, slow_name)
            delta = fast * rate
            slow.add_(delta)
            fast.sub_(delta)
            moved += float(delta.square().sum())
        if rate:
            self.consolidation_steps.add_(1)
        return {"consolidated_norm": math.sqrt(moved), "consolidation_rate": rate}

    @torch.no_grad()
    def reset_fast(self) -> None:
        """Discard un-consolidated connections; independent of resetting activity."""
        self.recurrent_fast.zero_()
        self.readout_fast.zero_()
        self.bias_fast.zero_()

    @torch.no_grad()
    def snapshot(self) -> dict[str, Any]:
        arrays = {
            "recurrent": self.effective_recurrent(),
            "recurrent_stable": self.stable_recurrent(),
            "recurrent_fast": self.recurrent_fast,
            "recurrent_consolidated": self.recurrent_consolidated,
            "readout": self.readout.weight + self.readout_fast + self.readout_consolidated,
            "readout_stable": self.readout.weight,
            "readout_fast": self.readout_fast,
            "readout_consolidated": self.readout_consolidated,
            "bias_fast": self.bias_fast,
            "bias_consolidated": self.bias_consolidated,
            "source_sign": self.source_sign,
            "connection_mask": self.connection_mask,
        }
        return {**{key: value.detach().cpu().numpy().copy() for key, value in arrays.items()},
                "plastic_updates": int(self.plastic_updates),
                "consolidation_steps": int(self.consolidation_steps),
                "config": asdict(self.config)}


class ConventionalRecurrentNetwork(nn.Module):
    """GRU baseline; kind='sgd' also permits online gradient updates.

    The 'gru' baseline uses only offline optimizer training and recurrent state at
    evaluation. The 'sgd' baseline receives the same labelled support examples as
    the plastic model, but changes ordinary parameters by supervised SGD.
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.cell = nn.GRUCell(config.input_dim, config.hidden_size)
        self.readout = nn.Linear(config.hidden_size, 2)
        self.register_buffer("online_updates", torch.zeros((), dtype=torch.long))

    @property
    def device(self) -> torch.device:
        return self.readout.weight.device

    def initial_state(self, batch_size: int = 1) -> dict[str, Tensor]:
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        return {"h": torch.zeros(batch_size, self.config.hidden_size, device=self.device)}

    def forward(self, x: Tensor, state: dict[str, Tensor]) -> tuple[Tensor, dict[str, Tensor]]:
        previous = state["h"] if self.config.recurrence else torch.zeros_like(state["h"])
        h = self.cell(x, previous)
        return self.readout(h), {"h": h}

    def adapt(self, x: Tensor, y: Tensor, state: dict[str, Tensor], modulator: float = 1.0) -> dict[str, float]:
        gate = float(modulator) if self.config.modulation else 1.0
        if not math.isfinite(gate):
            raise ValueError("modulator must be finite")
        gate = max(-1.0, min(1.0, gate))
        # enable_grad is required even if the caller is evaluating under no_grad.
        with torch.enable_grad():
            logits, _ = self(x, detach_state(state))
            loss = F.cross_entropy(logits, y)
            accuracy = (logits.argmax(-1) == y).float().mean()
            update_norm = 0.0
            if self.config.kind == "sgd" and gate != 0:
                parameters = tuple(self.parameters())
                gradients = torch.autograd.grad(loss, parameters)
                with torch.no_grad():
                    scale = self.config.learning_rate * gate
                    for parameter, gradient in zip(parameters, gradients):
                        parameter.add_(gradient, alpha=-scale)
                        update_norm += float((gradient * scale).square().sum())
                    self.online_updates.add_(1)
        return {"loss": float(loss.detach()), "accuracy": float(accuracy.detach()),
                "update_norm": math.sqrt(update_norm), "modulator": gate}

    def consolidate(self) -> dict[str, float]:
        return {"consolidated_norm": 0.0, "consolidation_rate": 0.0}

    def reset_fast(self) -> None:
        # Conventional online parameters are persistent; there is no fast buffer.
        return None

    @torch.no_grad()
    def snapshot(self) -> dict[str, Any]:
        z = np.zeros((2, self.config.hidden_size), dtype=np.float32)
        return {"recurrent": self.cell.weight_hh.detach().cpu().numpy().copy(),
                "recurrent_fast": np.zeros_like(self.cell.weight_hh.detach().cpu().numpy()),
                "readout": self.readout.weight.detach().cpu().numpy().copy(),
                "readout_fast": z, "readout_consolidated": z.copy(),
                "online_updates": int(self.online_updates), "config": asdict(self.config)}


def build_model(config: ModelConfig, device: str | torch.device = "cpu") -> nn.Module:
    """Build deterministically without perturbing the caller's CPU RNG state."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(config.seed)
        model = (NeuroplasticNetwork(config) if config.kind in {"plastic", "frozen", "head_sgd"}
                 else ConventionalRecurrentNetwork(config))
    return model.to(device)
