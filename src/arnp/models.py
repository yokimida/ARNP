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


MUP_REF_HIDDEN = 64.0
MUP_REF_INPUT_DIM = 12.0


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
    recurrent_rule: str = "hebbian"
    recurrent_lr: float | None = None
    input_plasticity: bool = False
    input_lr: float | None = None
    pre_ema_decay: float = 0.05
    owm_gamma: float = 0.0
    owm_in_gamma: float | None = None
    width_scaling: str = "legacy"
    ei_balanced_timescales: bool = False
    allocate_owm: bool | None = None
    dale_clamp: bool = True
    dendritic_gating: bool = False
    dendritic_gate_rank: int = 16
    online_credit: str = "1step"
    gate_plasticity: bool = False
    gate_lr: float | None = None

    def __post_init__(self) -> None:
        if self.kind not in {"plastic", "frozen", "gru", "sgd", "head_sgd"}:
            raise ValueError(f"Unknown model kind: {self.kind}")
        if self.hidden_size < 4 or self.input_dim < 1:
            raise ValueError("hidden_size must be >= 4 and input_dim >= 1")
        if self.learning_rate < 0 or self.plastic_lr < 0:
            raise ValueError("Learning rates must be non-negative")
        if not 0 <= self.consolidation_rate <= 1:
            raise ValueError("consolidation_rate must be in [0, 1]")
        if self.recurrent_rule not in {"hebbian", "error_3factor"}:
            raise ValueError(f"Unknown recurrent_rule: {self.recurrent_rule}")
        if self.recurrent_lr is not None and self.recurrent_lr < 0:
            raise ValueError("recurrent_lr must be non-negative")
        if self.input_lr is not None and self.input_lr < 0:
            raise ValueError("input_lr must be non-negative")
        if not 0 < self.pre_ema_decay <= 1:
            raise ValueError("pre_ema_decay must be in (0, 1]")
        if self.owm_gamma < 0:
            raise ValueError("owm_gamma must be non-negative")
        if self.owm_in_gamma is not None and self.owm_in_gamma < 0:
            raise ValueError("owm_in_gamma must be non-negative")
        if self.width_scaling not in {"legacy", "mup"}:
            raise ValueError(f"Unknown width_scaling: {self.width_scaling}")
        if self.owm_gamma > 0 and self.allocate_owm is False:
            raise ValueError("allocate_owm cannot be False when owm_gamma > 0")
        if self.dendritic_gate_rank < 1:
            raise ValueError("dendritic_gate_rank must be >= 1")
        if self.online_credit not in {"1step", "eprop"}:
            raise ValueError(f"Unknown online_credit: {self.online_credit}")
        if self.gate_lr is not None and self.gate_lr < 0:
            raise ValueError("gate_lr must be non-negative")
        if self.gate_plasticity and not self.dendritic_gating:
            raise ValueError("gate_plasticity requires dendritic_gating=True")


def detach_state(state: dict[str, Tensor]) -> dict[str, Tensor]:
    """Detach an episode state before a conventional optimizer changes weights."""
    return {name: value.detach() for name, value in state.items()}


class NeuroplasticNetwork(nn.Module):
    """Dale-constrained reservoir with slow memory and two weight timescales.

    Readout plasticity is a supervised, error-modulated local delta rule.
    Recurrent plasticity supports two modes:
    - ``hebbian`` (Phase 1 baseline): centered pre/post eligibility traces
      modulated by a scalar confidence signal derived from feedback.
    - ``error_3factor`` (Phase 2): 1-step symmetric readout projection
      ``(W_out_eff^T @ e) * alpha * phi'(drive_T)`` combined with presynaptic
      activity centered via a bias-corrected per-neuron EMA (no multi-step BPTT
      and no batch-mean collapse at B=1).

    When ``owm_gamma > 0``, ``consolidate()`` also updates normalized
    per-task mean covariance buffers and orthogonal projectors P = (I + gamma S)^-1
    over augmented readout features ``[h_T, 1]`` (protecting both readout weight
    and bias) and raw recurrent presynaptic states ``h_{T-1}``.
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
        readout_std = (
            0.03 * math.sqrt(MUP_REF_HIDDEN) / h
            if config.width_scaling == "mup"
            else 0.03 / math.sqrt(h)
        )
        nn.init.normal_(self.readout.weight, std=readout_std)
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
        if config.ei_balanced_timescales and n_inhibitory > 0:
            n_exc = h - n_inhibitory
            act_alpha = torch.cat((torch.linspace(0.25, 0.9, n_exc), torch.linspace(0.25, 0.9, n_inhibitory)))
            mem_alpha = torch.cat((torch.linspace(0.015, 0.12, n_exc), torch.linspace(0.015, 0.12, n_inhibitory)))
            adp_alpha = torch.cat((torch.linspace(0.025, 0.10, n_exc), torch.linspace(0.025, 0.10, n_inhibitory)))
        else:
            act_alpha = torch.linspace(0.25, 0.9, h)
            mem_alpha = torch.linspace(0.015, 0.12, h)
            adp_alpha = torch.linspace(0.025, 0.10, h)
        self.register_buffer("activation_alpha", act_alpha)
        self.register_buffer("memory_alpha", mem_alpha)
        self.register_buffer("adaptation_alpha", adp_alpha)
        self.register_buffer("recurrent_fast", torch.zeros(h, h))
        self.register_buffer("recurrent_consolidated", torch.zeros(h, h))
        self.register_buffer("readout_fast", torch.zeros(2, h))
        self.register_buffer("readout_consolidated", torch.zeros(2, h))
        self.register_buffer("bias_fast", torch.zeros(2))
        self.register_buffer("bias_consolidated", torch.zeros(2))
        self.register_buffer("input_fast", torch.zeros(h, config.input_dim))
        self.register_buffer("input_consolidated", torch.zeros(h, config.input_dim))
        self.register_buffer("input_bias_fast", torch.zeros(h))
        self.register_buffer("input_bias_consolidated", torch.zeros(h))
        self.register_buffer("plastic_updates", torch.zeros((), dtype=torch.long))
        self.register_buffer("consolidation_steps", torch.zeros((), dtype=torch.long))
        # Per-neuron EMA of presynaptic activity h_{T-1} for B=1-safe centering in 2A.
        self.register_buffer("pre_ema", torch.zeros(h))
        self.register_buffer("pre_ema_steps", torch.zeros((), dtype=torch.long))
        # Normalized mean-covariance OWM consolidation buffers (augmented [h_T, 1]
        # for readout weight+bias, raw h_{T-1} for recurrent, augmented [x, 1] for input).
        # In legacy mode, always allocated for bit-for-bit state_dict compatibility;
        # in mup mode, allocated on demand when owm_gamma > 0 (or explicitly requested).
        if config.allocate_owm is not None:
            self.owm_allocated = bool(config.allocate_owm)
        elif config.width_scaling == "mup":
            self.owm_allocated = bool(config.owm_gamma > 0)
        else:
            self.owm_allocated = True
        if self.owm_allocated:
            self.register_buffer("owm_out_cov_accum", torch.zeros(h + 1, h + 1))
            self.register_buffer("owm_out_cov_count", torch.zeros(()))
            self.register_buffer("owm_out_cov_cons", torch.zeros(h + 1, h + 1))
            self.register_buffer("owm_out_projector", torch.eye(h + 1))
            self.register_buffer("owm_rec_cov_accum", torch.zeros(h, h))
            self.register_buffer("owm_rec_cov_count", torch.zeros(()))
            self.register_buffer("owm_rec_cov_cons", torch.zeros(h, h))
            self.register_buffer("owm_rec_projector", torch.eye(h))
            self.register_buffer("owm_in_cov_accum", torch.zeros(config.input_dim + 1, config.input_dim + 1))
            self.register_buffer("owm_in_cov_count", torch.zeros(()))
            self.register_buffer("owm_in_cov_cons", torch.zeros(config.input_dim + 1, config.input_dim + 1))
            self.register_buffer("owm_in_projector", torch.eye(config.input_dim + 1))
        # Optional Phase 4 bio-inspired low-rank apical dendritic gating compartment.
        # Allocated strictly when dendritic_gating=True so Fases 1-3 remain bit-for-bit identical.
        if config.dendritic_gating:
            rank = config.dendritic_gate_rank
            self.gate_in = nn.Linear(config.input_dim, h)
            self.gate_rec_down = nn.Linear(h, rank, bias=False)
            self.gate_rec_up = nn.Linear(rank, h, bias=False)
            nn.init.normal_(self.gate_in.weight, std=0.25 / math.sqrt(config.input_dim))
            alpha_clamped = act_alpha.clamp(1e-4, 1.0 - 1e-4)
            with torch.no_grad():
                self.gate_in.bias.copy_(torch.log(alpha_clamped / (1.0 - alpha_clamped)))
            down_std = (
                0.1 * math.sqrt(MUP_REF_HIDDEN) / h
                if config.width_scaling == "mup"
                else 0.1 / math.sqrt(h)
            )
            nn.init.normal_(self.gate_rec_down.weight, std=down_std)
            nn.init.normal_(self.gate_rec_up.weight, std=0.25 / math.sqrt(rank))
            self.register_buffer("gate_in_fast", torch.zeros(h, config.input_dim))
            self.register_buffer("gate_in_consolidated", torch.zeros(h, config.input_dim))
            self.register_buffer("gate_bias_fast", torch.zeros(h))
            self.register_buffer("gate_bias_consolidated", torch.zeros(h))

    @property
    def _hidden_scale(self) -> float:
        return (self.config.hidden_size / MUP_REF_HIDDEN) if self.config.width_scaling == "mup" else 1.0

    @property
    def _input_scale(self) -> float:
        return (self.config.input_dim / MUP_REF_INPUT_DIM) if self.config.width_scaling == "mup" else 1.0

    @property
    def _max_recurrent_weight(self) -> float:
        return 2.0 / self._hidden_scale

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
        # Under mup scaling, dividing by H / sqrt(64) keeps the structured Dale
        # parity eigenvalue lambda_alt = -0.8 * mu_s * sqrt(64) ~ -0.65 O(1) across H.
        scale = (
            self.config.hidden_size / math.sqrt(MUP_REF_HIDDEN)
            if self.config.width_scaling == "mup"
            else math.sqrt(self.config.hidden_size)
        )
        return (F.softplus(self.recurrent_raw) * self.source_gain * self.source_sign
                * self.connection_mask / scale)

    def effective_recurrent(self) -> Tensor:
        if not self.config.recurrence:
            return self.stable_recurrent() * 0.0
        total = self.stable_recurrent() + self.recurrent_consolidated + self.recurrent_fast
        if not self.config.dale_clamp:
            return total * self.connection_mask
        return (torch.clamp(total * self.source_sign, min=0.0, max=self._max_recurrent_weight)
                * self.source_sign * self.connection_mask)

    @torch.no_grad()
    def recurrent_clamp_fractions(self) -> dict[str, float]:
        """Fraction of active synapses hitting the lower sign barrier (<=0) or upper clamp."""
        active = self.connection_mask > 0.5
        n_active = max(float(active.sum().item()), 1.0)
        eff = self.effective_recurrent()
        signed = (eff * self.source_sign)[active]
        max_w = self._max_recurrent_weight
        return {
            "hit_zero_fraction": float((signed <= 1e-8).sum().item()) / n_active,
            "hit_upper_fraction": float((signed >= max_w - 1e-6).sum().item()) / n_active,
        }

    def _effective_gate(self, x: Tensor, previous: Tensor) -> tuple[Tensor, Tensor]:
        gate_w = self.gate_in.weight + self.gate_in_fast + self.gate_in_consolidated
        gate_b = self.gate_in.bias + self.gate_bias_fast + self.gate_bias_consolidated
        u_gate = F.linear(x, gate_w, gate_b)
        if self.config.recurrence:
            u_gate = u_gate + self.gate_rec_up(self.gate_rec_down(previous))
        return torch.sigmoid(u_gate), u_gate

    def _forward_step_detail(
        self, x: Tensor, state: dict[str, Tensor]
    ) -> tuple[Tensor, dict[str, Tensor], Tensor, Tensor, Tensor]:
        if x.ndim != 2 or x.shape[1] != self.config.input_dim:
            raise ValueError(f"Expected [batch, {self.config.input_dim}] inputs")
        if state["h"].shape != (x.shape[0], self.config.hidden_size):
            raise ValueError("State batch size does not match input batch size")
        previous = state["h"] if self.config.recurrence else torch.zeros_like(state["h"])
        recurrent = F.linear(previous, self.effective_recurrent())
        in_weight = self.input_projection.weight + self.input_fast + self.input_consolidated
        in_bias = self.input_projection.bias + self.input_bias_fast + self.input_bias_consolidated
        drive = F.linear(x, in_weight, in_bias) + recurrent
        if self.config.recurrence:
            drive = drive + 0.15 * state["memory"]
            drive = drive - 0.15 * state["adaptation"] * previous
        # Nonnegative bounded rate features ensure inhibitory sources cannot
        # reverse their functional sign through negative activations.
        candidate = F.relu(torch.tanh(drive))
        if self.config.dendritic_gating:
            eff_alpha, _ = self._effective_gate(x, previous)
        else:
            eff_alpha = self.activation_alpha
        h = previous + eff_alpha * (candidate - previous)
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
        return F.linear(h, weights, bias), next_state, drive, eff_alpha, candidate

    def _forward_with_drive(self, x: Tensor, state: dict[str, Tensor]) -> tuple[Tensor, dict[str, Tensor], Tensor]:
        logits, next_state, drive, _, _ = self._forward_step_detail(x, state)
        return logits, next_state, drive

    def forward(self, x: Tensor, state: dict[str, Tensor]) -> tuple[Tensor, dict[str, Tensor]]:
        logits, next_state, _ = self._forward_with_drive(x, state)
        return logits, next_state

    @staticmethod
    def _augment_bias(h: Tensor) -> Tensor:
        ones = torch.ones((h.shape[0], 1), dtype=h.dtype, device=h.device)
        return torch.cat((h, ones), dim=1)

    @staticmethod
    def _psd_projector(cov: Tensor, gamma: float) -> Tensor:
        if gamma <= 0:
            return torch.eye(cov.shape[0], dtype=cov.dtype, device=cov.device)
        # CPU float64 Cholesky inverse of SPD matrix (I + gamma * S_cons): exact
        # (~1e-14 vs eigh), ~8-10x faster and <50% peak workspace RAM at large H.
        # Falls back to clamped eigh only if cov is numerically non-PSD.
        sym = 0.5 * (cov + cov.T).detach().cpu().to(torch.float64)
        mat = sym.mul(float(gamma))
        mat.diagonal().add_(1.0)
        chol, info = torch.linalg.cholesky_ex(mat)
        del mat
        if int(info.item()) == 0:
            proj = torch.cholesky_inverse(chol)
            del chol
            proj = 0.5 * (proj + proj.T)
            return proj.to(dtype=cov.dtype, device=cov.device)
        del chol
        eigvals, eigvecs = torch.linalg.eigh(sym)
        inv_diag = 1.0 / (1.0 + float(gamma) * eigvals.clamp(min=0.0))
        proj = (eigvecs * inv_diag.unsqueeze(0)) @ eigvecs.T
        proj = 0.5 * (proj + proj.T)
        return proj.to(dtype=cov.dtype, device=cov.device)

    @torch.no_grad()
    def _refresh_owm_projectors(self) -> None:
        if not self.owm_allocated:
            return
        in_gamma = self.config.owm_gamma if self.config.owm_in_gamma is None else self.config.owm_in_gamma
        self.owm_out_projector.copy_(self._psd_projector(self.owm_out_cov_cons, self.config.owm_gamma))
        self.owm_rec_projector.copy_(self._psd_projector(self.owm_rec_cov_cons, self.config.owm_gamma))
        self.owm_in_projector.copy_(self._psd_projector(self.owm_in_cov_cons, in_gamma))

    @torch.no_grad()
    def observe_owm(
        self,
        h_out: Tensor | None = None,
        h_pre: Tensor | None = None,
        x_in: Tensor | None = None,
    ) -> None:
        """Accumulate uncentered presynaptic second moments for OWM consolidation.

        Readout statistics augment ``h_out`` with a constant 1 coordinate so
        ``readout.bias`` is protected jointly with ``readout.weight``; input
        statistics augment ``x_in`` (2D [B, D] or 3D [B, T, D]) with a constant 1.
        Under ``width_scaling='mup'``, hidden vectors are normalized by
        ``1/sqrt(H/64)`` and inputs by ``1/sqrt(D/12)`` so OWM eigenvalues and
        weight-vs-bias balance stay O(1) invariant across H and D.
        """
        if self.config.kind == "frozen" or not self.owm_allocated:
            return
        inv_sqrt_sh = 1.0 / math.sqrt(self._hidden_scale)
        inv_sqrt_sd = 1.0 / math.sqrt(self._input_scale)
        if h_out is not None:
            h_scaled = h_out.detach() * inv_sqrt_sh
            aug = self._augment_bias(h_scaled)
            self.owm_out_cov_accum.add_(aug.T @ aug)
            self.owm_out_cov_count.add_(float(h_out.shape[0]))
        if h_pre is not None and self.config.recurrence:
            h_flat = h_pre.detach().reshape(-1, self.config.hidden_size) * inv_sqrt_sh
            self.owm_rec_cov_accum.add_(h_flat.T @ h_flat)
            self.owm_rec_cov_count.add_(float(h_flat.shape[0]))
        if x_in is not None:
            x_flat = x_in.detach().reshape(-1, self.config.input_dim) * inv_sqrt_sd
            x_aug = self._augment_bias(x_flat)
            self.owm_in_cov_accum.add_(x_aug.T @ x_aug)
            self.owm_in_cov_count.add_(float(x_flat.shape[0]))

    @torch.no_grad()
    def project_readout_update(self, weight_delta: Tensor, bias_delta: Tensor) -> tuple[Tensor, Tensor]:
        """Project a readout (weight, bias) update through augmented P_out (and mup basis)."""
        inv_sqrt_sh = 1.0 / math.sqrt(self._hidden_scale)
        if self.config.owm_gamma <= 0 or not self.owm_allocated:
            if inv_sqrt_sh == 1.0:
                return weight_delta, bias_delta
            return weight_delta / self._hidden_scale, bias_delta
        aug = torch.cat((weight_delta * inv_sqrt_sh, bias_delta.unsqueeze(1)), dim=1)
        projected = aug @ self.owm_out_projector
        return projected[:, :-1] * inv_sqrt_sh, projected[:, -1]

    @torch.no_grad()
    def _apply_online_feedback(
        self,
        *,
        x_final: Tensor,
        y: Tensor,
        pre_state: dict[str, Tensor],
        logits: Tensor,
        observed: dict[str, Tensor],
        drive: Tensor,
        eff_alpha: Tensor,
        candidate: Tensor,
        readout_weights_before: Tensor,
        modulator: float = 1.0,
        e_in: Tensor | None = None,
        e_gate_in: Tensor | None = None,
        owm_h_pre: Tensor | None = None,
        owm_x_in: Tensor | None = None,
    ) -> dict[str, float]:
        loss = F.cross_entropy(logits, y)
        accuracy = (logits.argmax(-1) == y).float().mean()
        gate = float(modulator) if self.config.modulation else 1.0
        if not math.isfinite(gate):
            raise ValueError("modulator must be finite")
        gate = max(-1.0, min(1.0, gate))
        metrics = {"loss": float(loss), "accuracy": float(accuracy),
                   "update_norm": 0.0, "modulator": gate}
        rec_lr = ((self.config.plastic_lr * 0.01 if self.config.recurrent_rule == "hebbian"
                   else self.config.plastic_lr)
                  if self.config.recurrent_lr is None else self.config.recurrent_lr)
        in_lr = ((self.config.plastic_lr if self.config.input_plasticity else 0.0)
                 if self.config.input_lr is None else self.config.input_lr)
        gate_lr = ((in_lr if (self.config.dendritic_gating and self.config.gate_plasticity) else 0.0)
                   if self.config.gate_lr is None else self.config.gate_lr)
        if self.config.kind == "frozen" or gate == 0 or (
            self.config.plastic_lr == 0
            and (not self.config.recurrent_plasticity or rec_lr == 0)
            and (not self.config.input_plasticity or in_lr == 0)
            and (not (self.config.dendritic_gating and self.config.gate_plasticity) or gate_lr == 0)
        ):
            return metrics
        error = F.one_hot(y, 2).to(logits.dtype) - logits.softmax(-1)
        h_out = observed["h"]
        h_pre = pre_state["h"].detach() if self.config.recurrence else torch.zeros_like(h_out)
        s_h = self._hidden_scale
        inv_sqrt_sh = 1.0 / math.sqrt(s_h)
        inv_sqrt_sd = 1.0 / math.sqrt(self._input_scale)
        if self.config.owm_gamma > 0 and self.owm_allocated:
            aug_in = self._augment_bias(h_out * inv_sqrt_sh)
            aug_proj = aug_in @ self.owm_out_projector
            aug_delta = self.config.plastic_lr * gate * (error.T @ aug_proj) / x_final.shape[0]
            delta = aug_delta[:, :-1] * inv_sqrt_sh
            bias_delta = aug_delta[:, -1]
        else:
            delta = (self.config.plastic_lr / s_h) * gate * (error.T @ h_out) / x_final.shape[0]
            bias_delta = self.config.plastic_lr * gate * error.mean(0)
        self.readout_fast.add_(delta)
        self.bias_fast.add_(bias_delta)

        # Shared 1-step symmetric readout learning signal L_T = W_out_eff^T @ e (no BPTT).
        need_learning_signal = (
            (self.config.recurrence and self.config.recurrent_plasticity and rec_lr > 0
             and self.config.recurrent_rule == "error_3factor")
            or (self.config.input_plasticity and in_lr > 0)
            or (self.config.dendritic_gating and self.config.gate_plasticity and gate_lr > 0)
        )
        learning_signal = None
        delta_post = None
        if need_learning_signal:
            learning_signal = error @ readout_weights_before
            phi_prime = (drive > 0).to(logits.dtype) * (1.0 - torch.tanh(drive).square())
            delta_post = learning_signal * eff_alpha * phi_prime

        rec_norm = 0.0
        if self.config.recurrence and self.config.recurrent_plasticity and rec_lr > 0:
            if self.config.recurrent_rule == "error_3factor":
                # 1-step symmetric readout projection (W_out_eff^T @ e), no multi-step BPTT.
                beta = self.config.pre_ema_decay
                steps = int(self.pre_ema_steps.item())
                if steps > 0:
                    prior_mean = self.pre_ema / (1.0 - (1.0 - beta) ** steps)
                else:
                    prior_mean = torch.zeros_like(self.pre_ema)
                pre_centered = h_pre - prior_mean
                self.pre_ema.mul_(1.0 - beta).add_(h_pre.mean(dim=0), alpha=beta)
                self.pre_ema_steps.add_(1)
                pre_proj = (
                    pre_centered @ self.owm_rec_projector
                    if (self.config.owm_gamma > 0 and self.owm_allocated)
                    else pre_centered
                )
                assert delta_post is not None
                rec_delta = rec_lr * gate * (delta_post.T @ pre_proj) / x_final.shape[0]
            else:
                pre = observed["eligibility_pre"]
                post = observed["eligibility_post"]
                pre = pre - pre.mean(-1, keepdim=True)
                post = post - post.mean(-1, keepdim=True)
                confidence = (logits.softmax(-1).gather(1, y[:, None]).mean() - 0.5
                              if self.config.modulation else logits.new_tensor(1.0))
                rec_delta = (rec_lr / s_h) * gate * confidence * (post.T @ pre) / x_final.shape[0]
            if self.config.dale_clamp:
                before = self.effective_recurrent()
                total = before + rec_delta
                projected = (torch.clamp(total * self.source_sign, min=0.0, max=self._max_recurrent_weight)
                             * self.source_sign * self.connection_mask)
                actual_delta = projected - before
            else:
                actual_delta = rec_delta * self.connection_mask
            self.recurrent_fast.add_(actual_delta)
            rec_norm = float(actual_delta.square().sum())

        in_norm = 0.0
        if self.config.input_plasticity and in_lr > 0:
            if e_in is not None:
                assert learning_signal is not None
                raw_in_aug = (e_in * learning_signal.unsqueeze(-1)).sum(dim=0) / x_final.shape[0]
                proj_in_aug = (
                    raw_in_aug @ self.owm_in_projector
                    if (self.config.owm_gamma > 0 and self.owm_allocated)
                    else raw_in_aug
                )
                in_aug_delta = (in_lr * s_h) * gate * proj_in_aug
            else:
                assert delta_post is not None
                x_aug = self._augment_bias(x_final * inv_sqrt_sd)
                x_proj = (
                    x_aug @ self.owm_in_projector
                    if (self.config.owm_gamma > 0 and self.owm_allocated)
                    else x_aug
                )
                in_aug_delta = (in_lr * s_h) * gate * (delta_post.T @ x_proj) / x_final.shape[0]
            in_w_delta = in_aug_delta[:, :-1] * inv_sqrt_sd
            in_b_delta = in_aug_delta[:, -1]
            self.input_fast.add_(in_w_delta)
            self.input_bias_fast.add_(in_b_delta)
            in_norm = float(in_w_delta.square().sum()) + float(in_b_delta.square().sum())

        gate_norm = 0.0
        if self.config.dendritic_gating and self.config.gate_plasticity and gate_lr > 0:
            assert learning_signal is not None
            if e_gate_in is not None:
                raw_gate_aug = (e_gate_in * learning_signal.unsqueeze(-1)).sum(dim=0) / x_final.shape[0]
                proj_gate_aug = (
                    raw_gate_aug @ self.owm_in_projector
                    if (self.config.owm_gamma > 0 and self.owm_allocated)
                    else raw_gate_aug
                )
                gate_aug_delta = (gate_lr * s_h) * gate * proj_gate_aug
            else:
                delta_gate = learning_signal * (candidate - h_pre) * eff_alpha * (1.0 - eff_alpha)
                x_aug = self._augment_bias(x_final * inv_sqrt_sd)
                x_proj = (
                    x_aug @ self.owm_in_projector
                    if (self.config.owm_gamma > 0 and self.owm_allocated)
                    else x_aug
                )
                gate_aug_delta = (gate_lr * s_h) * gate * (delta_gate.T @ x_proj) / x_final.shape[0]
            gate_w_delta = gate_aug_delta[:, :-1] * inv_sqrt_sd
            gate_b_delta = gate_aug_delta[:, -1]
            self.gate_in_fast.add_(gate_w_delta)
            self.gate_bias_fast.add_(gate_b_delta)
            gate_norm = float(gate_w_delta.square().sum()) + float(gate_b_delta.square().sum())

        if self.config.owm_gamma > 0 and self.owm_allocated:
            record_in = self.config.input_plasticity or (self.config.dendritic_gating and self.config.gate_plasticity)
            self.observe_owm(
                h_out,
                (owm_h_pre if owm_h_pre is not None else h_pre) if self.config.recurrence else None,
                x_in=(owm_x_in if owm_x_in is not None else x_final) if record_in else None,
            )
        self.plastic_updates.add_(1)
        metrics["update_norm"] = math.sqrt(
            float(delta.square().sum()) + float(bias_delta.square().sum()) + rec_norm + in_norm + gate_norm
        )
        return metrics

    @torch.no_grad()
    def adapt(self, x: Tensor, y: Tensor, state: dict[str, Tensor], modulator: float = 1.0) -> dict[str, float]:
        """Apply feedback to a support example, given its PRE-forward state.

        ``state`` is not mutated. If modulation is ablated, the external gate is
        replaced by one; this intentionally exposes learning to feedback that
        would otherwise have been gated off. ``frozen`` never changes buffers.

        When ``recurrent_rule == 'error_3factor'``, recurrent credit assignment
        uses a 1-step symmetric readout projection ``W_out_eff^T @ e`` without
        multi-step BPTT, paired with per-neuron bias-corrected EMA centering of
        ``h_{T-1}``. When ``owm_gamma > 0``, readout updates are projected over
        augmented ``[h_T, 1]`` via ``P_out`` and recurrent updates via ``P_rec``.
        """
        readout_weights_before = (self.readout.weight + self.readout_fast + self.readout_consolidated).detach().clone()
        logits, observed, drive, eff_alpha, candidate = self._forward_step_detail(x, detach_state(state))
        return self._apply_online_feedback(
            x_final=x, y=y, pre_state=state, logits=logits, observed=observed,
            drive=drive, eff_alpha=eff_alpha, candidate=candidate,
            readout_weights_before=readout_weights_before, modulator=modulator,
        )

    @torch.no_grad()
    def adapt_sequence(
        self, sequence: Tensor, y: Tensor, modulator: float = 1.0
    ) -> tuple[Tensor, list[np.ndarray], dict[str, float]]:
        """Run a full episode [B, T, D] forward (zero BPTT) and apply online feedback at t=T.

        When ``online_credit == 'eprop'``, maintains strictly forward-only, neuron-local
        diagonal eligibility traces ``e_in`` (and ``e_gate_in`` if ``gate_plasticity=True``)
        of shape ``[B, H, D+1]`` carried across distractors by the dendritic retention
        factor ``(1 - g_t)``. Also passes all active presynaptic states ``{h_0, ..., h_{T-2}}``
        and all input frames ``{x_0, ..., x_{T-1}}`` to OWM covariance observation.
        """
        if sequence.ndim != 3 or sequence.shape[2] != self.config.input_dim:
            raise ValueError(f"Expected [batch, steps, {self.config.input_dim}] sequence")
        batch_size, steps, _ = sequence.shape
        readout_weights_before = (self.readout.weight + self.readout_fast + self.readout_consolidated).detach().clone()
        state = self.initial_state(batch_size)
        use_eprop = self.config.online_credit == "eprop"
        inv_sqrt_sd = 1.0 / math.sqrt(self._input_scale)
        e_in = (
            torch.zeros(batch_size, self.config.hidden_size, self.config.input_dim + 1,
                        dtype=sequence.dtype, device=sequence.device)
            if (use_eprop and self.config.input_plasticity)
            else None
        )
        e_gate_in = (
            torch.zeros(batch_size, self.config.hidden_size, self.config.input_dim + 1,
                        dtype=sequence.dtype, device=sequence.device)
            if (use_eprop and self.config.dendritic_gating and self.config.gate_plasticity)
            else None
        )
        activities: list[np.ndarray] = []
        h_pre_steps: list[Tensor] = []
        pre_state = state
        frame = sequence[:, 0]
        logits = sequence.new_zeros((batch_size, 2))
        drive = sequence.new_zeros((batch_size, self.config.hidden_size))
        eff_alpha = sequence.new_zeros((batch_size, self.config.hidden_size))
        candidate = sequence.new_zeros((batch_size, self.config.hidden_size))

        for tick in range(steps):
            frame = sequence[:, tick]
            pre_state = state
            if tick > 0:
                h_pre_steps.append(pre_state["h"].detach())
            logits, state, drive, eff_alpha, candidate = self._forward_step_detail(frame, pre_state)
            activities.append(state["h"].detach().mean(0).cpu().numpy())
            if e_in is not None or e_gate_in is not None:
                x_aug = self._augment_bias(frame * inv_sqrt_sd)
                retain = (1.0 - eff_alpha).unsqueeze(-1) if self.config.recurrence else None
                if e_in is not None:
                    phi_prime = (drive > 0).to(sequence.dtype) * (1.0 - torch.tanh(drive).square())
                    local_in = (eff_alpha * phi_prime).unsqueeze(-1) * x_aug.unsqueeze(1)
                    if retain is not None:
                        e_in.mul_(retain).add_(local_in)
                    else:
                        e_in.copy_(local_in)
                if e_gate_in is not None:
                    prev_h = pre_state["h"] if self.config.recurrence else torch.zeros_like(candidate)
                    local_gate = ((candidate - prev_h) * eff_alpha * (1.0 - eff_alpha)).unsqueeze(-1) * x_aug.unsqueeze(1)
                    if retain is not None:
                        e_gate_in.mul_(retain).add_(local_gate)
                    else:
                        e_gate_in.copy_(local_gate)

        owm_h_pre = torch.stack(h_pre_steps, dim=1) if h_pre_steps else pre_state["h"].detach()
        metrics = self._apply_online_feedback(
            x_final=frame, y=y, pre_state=pre_state, logits=logits, observed=state,
            drive=drive, eff_alpha=eff_alpha, candidate=candidate,
            readout_weights_before=readout_weights_before, modulator=modulator,
            e_in=e_in, e_gate_in=e_gate_in, owm_h_pre=owm_h_pre, owm_x_in=sequence,
        )
        return logits, activities, metrics

    @torch.no_grad()
    def consolidate(self) -> dict[str, float]:
        """Move a configured fraction of fast changes into durable buffers.

        The total effective connection is preserved. When ``owm_gamma > 0`` (or
        after ``observe_owm`` calls), also consolidates normalized per-task mean
        covariances ``S_cons += rate * (S_accum / count)`` and refreshes the OWM
        orthogonal projectors ``P_out`` (augmented ``[h_T, 1]``), ``P_rec``, and
        ``P_in`` (augmented ``[x, 1]``).
        """
        rate = self.config.consolidation_rate if self.config.consolidation else 0.0
        if self.config.kind == "frozen":
            rate = 0.0
        moved = 0.0
        pairs = [
            ("recurrent_fast", "recurrent_consolidated"),
            ("readout_fast", "readout_consolidated"),
            ("bias_fast", "bias_consolidated"),
            ("input_fast", "input_consolidated"),
            ("input_bias_fast", "input_bias_consolidated"),
        ]
        if self.config.dendritic_gating:
            pairs.extend([
                ("gate_in_fast", "gate_in_consolidated"),
                ("gate_bias_fast", "gate_bias_consolidated"),
            ])
        for fast_name, slow_name in pairs:
            fast, slow = getattr(self, fast_name), getattr(self, slow_name)
            delta = fast * rate
            slow.add_(delta)
            fast.sub_(delta)
            moved += float(delta.square().sum())
        if rate > 0:
            if self.owm_allocated:
                for accum_name, count_name, cons_name in (
                    ("owm_out_cov_accum", "owm_out_cov_count", "owm_out_cov_cons"),
                    ("owm_rec_cov_accum", "owm_rec_cov_count", "owm_rec_cov_cons"),
                    ("owm_in_cov_accum", "owm_in_cov_count", "owm_in_cov_cons"),
                ):
                    accum = getattr(self, accum_name)
                    count = getattr(self, count_name)
                    cons = getattr(self, cons_name)
                    if float(count.item()) > 0.0:
                        mean_cov = accum / count
                        cons.add_(mean_cov, alpha=rate)
                        if rate >= 1.0:
                            accum.zero_()
                            count.zero_()
                        else:
                            accum.mul_(1.0 - rate)
                            count.mul_(1.0 - rate)
                self._refresh_owm_projectors()
            self.consolidation_steps.add_(1)
        return {"consolidated_norm": math.sqrt(moved), "consolidation_rate": rate}

    @torch.no_grad()
    def reset_fast(self) -> None:
        """Discard un-consolidated connections; independent of resetting activity."""
        self.recurrent_fast.zero_()
        self.readout_fast.zero_()
        self.bias_fast.zero_()
        self.input_fast.zero_()
        self.input_bias_fast.zero_()
        if self.config.dendritic_gating:
            self.gate_in_fast.zero_()
            self.gate_bias_fast.zero_()
        if self.owm_allocated:
            self.owm_out_cov_accum.zero_()
            self.owm_out_cov_count.zero_()
            self.owm_rec_cov_accum.zero_()
            self.owm_rec_cov_count.zero_()
            self.owm_in_cov_accum.zero_()
            self.owm_in_cov_count.zero_()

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
            "input_fast": self.input_fast,
            "input_consolidated": self.input_consolidated,
            "input_bias_fast": self.input_bias_fast,
            "input_bias_consolidated": self.input_bias_consolidated,
            "source_sign": self.source_sign,
            "connection_mask": self.connection_mask,
        }
        if self.config.dendritic_gating:
            arrays.update({
                "gate_in_fast": self.gate_in_fast,
                "gate_in_consolidated": self.gate_in_consolidated,
                "gate_bias_fast": self.gate_bias_fast,
                "gate_bias_consolidated": self.gate_bias_consolidated,
            })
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
        if config.width_scaling == "mup":
            # Keep input drive O(1) across H and D, recurrent weights 1/sqrt(H),
            # and readout weights O(1/H) matching reference H0=64, D0=12.
            ih_bound = math.sqrt(MUP_REF_INPUT_DIM / (MUP_REF_HIDDEN * config.input_dim))
            nn.init.uniform_(self.cell.weight_ih, -ih_bound, ih_bound)
            ro_bound = math.sqrt(MUP_REF_HIDDEN) / config.hidden_size
            nn.init.uniform_(self.readout.weight, -ro_bound, ro_bound)
            nn.init.zeros_(self.readout.bias)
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
                named_params = tuple(self.named_parameters())
                parameters = tuple(p for _, p in named_params)
                gradients = torch.autograd.grad(loss, parameters)
                param_scales = mup_sgd_param_scales(self)
                with torch.no_grad():
                    base_scale = self.config.learning_rate * gate
                    for (name, parameter), gradient in zip(named_params, gradients):
                        step_scale = base_scale * param_scales[name]
                        parameter.add_(gradient, alpha=-step_scale)
                        update_norm += float((gradient * step_scale).square().sum())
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


def mup_adam_param_groups(model: nn.Module, lr: float) -> list[dict[str, Any]]:
    """Build Adam parameter groups respecting mup width scaling (legacy: single group)."""
    cfg = getattr(model, "config", None)
    if cfg is None or getattr(cfg, "width_scaling", "legacy") != "mup":
        return [{"params": list(model.parameters()), "lr": lr}]
    s_h = cfg.hidden_size / MUP_REF_HIDDEN
    if isinstance(model, NeuroplasticNetwork):
        scaled_names = {"readout.weight"}
        if model.config.dendritic_gating:
            scaled_names.add("gate_rec_down.weight")
        scaled = [p for n, p in model.named_parameters() if n in scaled_names]
        base = [p for n, p in model.named_parameters() if n not in scaled_names]
        return [{"params": base, "lr": lr}, {"params": scaled, "lr": lr / s_h}]
    scaled = [p for n, p in model.named_parameters() if n in {"cell.weight_hh", "readout.weight"}]
    base = [p for n, p in model.named_parameters() if n not in {"cell.weight_hh", "readout.weight"}]
    return [{"params": base, "lr": lr}, {"params": scaled, "lr": lr / s_h}]


def mup_adamw_param_groups(model: nn.Module, lr: float, gate_weight_decay: float = 0.0) -> list[dict[str, Any]]:
    """Build AdamW parameter groups with mup lr scaling and optional weight decay on gate_in.weight."""
    cfg = getattr(model, "config", None)
    if cfg is None or getattr(cfg, "width_scaling", "legacy") != "mup":
        return [{"params": list(model.parameters()), "lr": lr, "weight_decay": 0.0}]
    s_h = cfg.hidden_size / MUP_REF_HIDDEN
    if isinstance(model, NeuroplasticNetwork):
        scaled_names = {"readout.weight"}
        if model.config.dendritic_gating:
            scaled_names.add("gate_rec_down.weight")
        base_p, scaled_p, gate_p = [], [], []
        for n, p in model.named_parameters():
            if model.config.dendritic_gating and gate_weight_decay > 0 and n == "gate_in.weight":
                gate_p.append(p)
            elif n in scaled_names:
                scaled_p.append(p)
            else:
                base_p.append(p)
        groups: list[dict[str, Any]] = [
            {"params": base_p, "lr": lr, "weight_decay": 0.0},
            {"params": scaled_p, "lr": lr / s_h, "weight_decay": 0.0},
        ]
        if gate_p:
            groups.append({"params": gate_p, "lr": lr, "weight_decay": float(gate_weight_decay)})
        return groups
    groups = mup_adam_param_groups(model, lr)
    for g in groups:
        g["weight_decay"] = 0.0
    return groups


def mup_sgd_param_scales(model: nn.Module) -> dict[str, float]:
    """Per-parameter online SGD multipliers for width-invariant mup GRU updates."""
    cfg = getattr(model, "config", None)
    if cfg is None or getattr(cfg, "width_scaling", "legacy") != "mup":
        return {name: 1.0 for name, _ in model.named_parameters()}
    s_h = cfg.hidden_size / MUP_REF_HIDDEN
    s_d = cfg.input_dim / MUP_REF_INPUT_DIM
    scales: dict[str, float] = {}
    for name, _ in model.named_parameters():
        if name == "readout.weight":
            scales[name] = 1.0 / s_h
        elif name == "cell.weight_ih":
            scales[name] = s_h / s_d
        elif name in {"cell.bias_ih", "cell.bias_hh"}:
            scales[name] = s_h
        else:
            scales[name] = 1.0
    return scales


def build_model(config: ModelConfig, device: str | torch.device = "cpu") -> nn.Module:
    """Build deterministically without perturbing the caller's CPU RNG state."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(config.seed)
        model = (NeuroplasticNetwork(config) if config.kind in {"plastic", "frozen", "head_sgd"}
                 else ConventionalRecurrentNetwork(config))
    return model.to(device)
