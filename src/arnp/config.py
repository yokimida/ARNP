"""Configuración serializable y límites conservadores para equipos de 8 GB."""
from dataclasses import asdict, dataclass

from .tasks import ALL_RULES, is_phase3_rule, is_temporal_rule, rule_family


@dataclass
class ExperimentConfig:
    model: str = "plastic"
    hidden_size: int = 64
    seed: int = 7
    device: str = "auto"
    train_steps: int = 80
    batch_size: int = 32
    support_examples: int = 48
    query_examples: int = 128
    checkpoint_every: int = 10
    rule: str = "bit0"
    target_rule: str = "bit1"
    learning_rate: float = 0.003
    plastic_lr: float = 0.12
    consolidation_rate: float = 0.5
    delay: int = 0
    recurrence: bool = True
    inhibition: bool = True
    modulation: bool = True
    consolidation: bool = True
    protocol_version: int = 1
    recurrent_plasticity: bool = True
    online_learning_rate: float = 0.12
    study_role: str = "manual"
    recurrent_rule: str = "hebbian"
    recurrent_lr: float | None = None
    input_plasticity: bool = False
    input_lr: float | None = None
    pre_ema_decay: float = 0.05
    owm_gamma: float = 0.0
    owm_in_gamma: float | None = None
    online_batch_size: int = 1
    normalize_input_columns: bool = False
    colnorm_mode: str = "legacy"
    gate_weight_decay: float = 0.0
    replay_buffer_size: int = 0
    width_scaling: str = "legacy"
    ei_balanced_timescales: bool = False
    dale_clamp: bool = True
    chain_rules: str = ""
    dendritic_gating: bool = False
    dendritic_gate_rank: int = 16
    online_credit: str = "1step"
    gate_plasticity: bool = False
    gate_lr: float | None = None

    def validate(self):
        if self.model not in {"plastic", "frozen", "gru", "sgd", "head_sgd"}:
            raise ValueError("Modelo desconocido")
        if self.device not in {"auto", "cpu", "cuda"}:
            raise ValueError("Dispositivo inválido")
        max_hidden = 2048 if self.protocol_version >= 4 else 256
        for name, low, high in [("hidden_size", 16, max_hidden), ("train_steps", 1, 2000),
                                ("batch_size", 1, 128), ("support_examples", 1, 512),
                                ("online_batch_size", 1, 128),
                                ("query_examples", 8, 1024), ("checkpoint_every", 1, 200),
                                ("delay", 0, 24), ("replay_buffer_size", 0, 8192)]:
            if not low <= getattr(self, name) <= high:
                raise ValueError(f"{name} debe estar entre {low} y {high}")
        if self.rule not in ALL_RULES or self.target_rule not in ALL_RULES:
            raise ValueError("Regla no admitida")
        if rule_family(self.rule) != rule_family(self.target_rule):
            raise ValueError("rule y target_rule deben pertenecer a la misma familia")
        if not 0 < self.learning_rate <= 0.1 or not 0 <= self.plastic_lr <= 4:
            raise ValueError("Tasa de aprendizaje inválida")
        if not 0 <= self.consolidation_rate <= 1:
            raise ValueError("Consolidación debe estar entre 0 y 1")
        if self.protocol_version not in {1, 2, 3, 4, 5} or not 0 <= self.online_learning_rate <= 4:
            raise ValueError("Protocolo o tasa online inválidos")
        if self.protocol_version == 1 and self.model == "head_sgd":
            raise ValueError("head_sgd requiere protocolo 2, 3, 4 o 5")
        if self.recurrent_rule not in {"hebbian", "error_3factor"}:
            raise ValueError("recurrent_rule inválida")
        if self.recurrent_lr is not None and not 0 <= self.recurrent_lr <= 20:
            raise ValueError("recurrent_lr inválida")
        if self.input_lr is not None and not 0 <= self.input_lr <= 20:
            raise ValueError("input_lr inválida")
        if self.gate_lr is not None and not 0 <= self.gate_lr <= 20:
            raise ValueError("gate_lr inválida")
        if not 0 < self.pre_ema_decay <= 1:
            raise ValueError("pre_ema_decay debe estar en (0, 1]")
        if not 0 <= self.owm_gamma <= 10000:
            raise ValueError("owm_gamma inválida")
        if self.owm_in_gamma is not None and not 0 <= self.owm_in_gamma <= 10000:
            raise ValueError("owm_in_gamma inválida")
        if self.colnorm_mode not in {"legacy", "input_only"}:
            raise ValueError("colnorm_mode inválida")
        if not 0 <= self.gate_weight_decay <= 10:
            raise ValueError("gate_weight_decay inválida")
        if self.width_scaling not in {"legacy", "mup"}:
            raise ValueError("width_scaling inválida")
        if self.dendritic_gate_rank < 1 or self.dendritic_gate_rank > 256:
            raise ValueError("dendritic_gate_rank debe estar entre 1 y 256")
        if self.online_credit not in {"1step", "eprop"}:
            raise ValueError("online_credit inválida")
        if self.gate_plasticity and not self.dendritic_gating:
            raise ValueError("gate_plasticity requiere dendritic_gating=True")
        if self.protocol_version < 3 and (
            is_temporal_rule(self.rule)
            or self.recurrent_rule != "hebbian"
            or self.input_plasticity
            or self.owm_gamma > 0
            or self.online_batch_size != 1
            or self.normalize_input_columns
            or self.replay_buffer_size > 0
        ):
            raise ValueError("Reglas temporales, error_3factor, input_plasticity, OWM, mini-lotes y replay requieren protocolo 3 o 4")
        if self.chain_rules:
            parts = [r.strip() for r in self.chain_rules.split(",") if r.strip()]
            if len(parts) < 2 or any(r not in ALL_RULES for r in parts):
                raise ValueError("chain_rules debe listar al menos 2 reglas válidas separadas por coma")
            if any(rule_family(r) != rule_family(self.rule) for r in parts):
                raise ValueError("Todas las reglas de chain_rules deben pertenecer a la misma familia que rule")
        if self.protocol_version < 4 and (
            is_phase3_rule(self.rule)
            or self.width_scaling != "legacy"
            or self.ei_balanced_timescales
            or not self.dale_clamp
            or bool(self.chain_rules)
        ):
            raise ValueError("Reglas de Fase 3, width_scaling='mup', ei_balanced_timescales, dale_clamp=False y chain_rules requieren protocolo 4 o 5")
        if self.protocol_version < 5 and (
            self.dendritic_gating
            or self.dendritic_gate_rank != 16
            or self.online_credit != "1step"
            or self.gate_plasticity
            or self.gate_lr is not None
            or self.owm_in_gamma is not None
            or self.gate_weight_decay > 0
            or self.colnorm_mode != "legacy"
        ):
            raise ValueError("Opciones de Fase 4 (dendritic_gating, eprop, owm_in_gamma, gate_weight_decay, colnorm_mode) requieren protocolo 5")
        return self

    def to_dict(self):
        return asdict(self)
