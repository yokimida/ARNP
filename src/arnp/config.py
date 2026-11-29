"""Configuración serializable y límites conservadores para equipos de 8 GB."""
from dataclasses import asdict, dataclass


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

    def validate(self):
        if self.model not in {"plastic", "frozen", "gru", "sgd", "head_sgd"}:
            raise ValueError("Modelo desconocido")
        if self.device not in {"auto", "cpu", "cuda"}:
            raise ValueError("Dispositivo inválido")
        for name, low, high in [("hidden_size", 16, 256), ("train_steps", 1, 2000),
                                ("batch_size", 1, 128), ("support_examples", 1, 256),
                                ("query_examples", 8, 1024), ("checkpoint_every", 1, 200),
                                ("delay", 0, 24)]:
            if not low <= getattr(self, name) <= high:
                raise ValueError(f"{name} debe estar entre {low} y {high}")
        if self.rule not in {"bit0", "bit1", "xor", "and"} or self.target_rule not in {"bit0", "bit1", "xor", "and"}:
            raise ValueError("Regla no admitida")
        if not 0 < self.learning_rate <= 0.1 or not 0 <= self.plastic_lr <= 2:
            raise ValueError("Tasa de aprendizaje inválida")
        if not 0 <= self.consolidation_rate <= 1:
            raise ValueError("Consolidación debe estar entre 0 y 1")
        if self.protocol_version not in {1, 2} or not 0 <= self.online_learning_rate <= 2:
            raise ValueError("Protocolo o tasa online inválidos")
        if self.protocol_version == 1 and self.model == "head_sgd":
            raise ValueError("head_sgd requiere protocolo 2")
        return self

    def to_dict(self):
        return asdict(self)
