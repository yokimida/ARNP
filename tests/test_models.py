import copy

import pytest
import torch

from arnp.models import ModelConfig, build_model
from arnp.tasks import TaskSpec, sample_batch


def test_forward_changes_only_transient_state():
    model = build_model(ModelConfig(hidden_size=16))
    before = copy.deepcopy(model.state_dict())
    x, _ = sample_batch(TaskSpec(), 8)
    initial = model.initial_state(8)
    logits, state = model(x, initial)
    assert logits.shape == (8, 2)
    assert state["h"].abs().sum() > 0
    assert torch.all(state["h"] >= 0)
    assert torch.all(state["h"] <= 1)
    assert initial["h"].count_nonzero() == 0
    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())


def test_modulation_gate_and_frozen_variant_prevent_updates():
    x, y = sample_batch(TaskSpec(), 16)
    model = build_model(ModelConfig(hidden_size=16))
    model.adapt(x, y, model.initial_state(16), modulator=0)
    assert model.readout_fast.count_nonzero() == 0
    model.adapt(x, y, model.initial_state(16), modulator=1)
    assert model.readout_fast.norm() > 0
    frozen = build_model(ModelConfig(kind="frozen", hidden_size=16))
    frozen.adapt(x, y, frozen.initial_state(16))
    assert frozen.readout_fast.count_nonzero() == 0
    ungated = build_model(ModelConfig(hidden_size=16, modulation=False))
    ungated.adapt(x, y, ungated.initial_state(16), modulator=0)
    assert ungated.readout_fast.norm() > 0


def test_sign_constraints_survive_updates_and_consolidation():
    model = build_model(ModelConfig(hidden_size=16, plastic_lr=1.0))
    x, y = sample_batch(TaskSpec(), 16)
    state = model.initial_state(16)
    for _ in range(5):
        model.adapt(x, y, state)
        _, state = model(x, state)
        state = {k: v.detach() for k, v in state.items()}
    model.consolidate()
    effective = model.effective_recurrent()
    assert torch.all(effective * model.source_sign >= 0)
    assert (model.source_sign < 0).any()
    assert model.recurrent_fast.norm() > 0
    assert (model.connection_mask == 0).any()
    assert torch.all(effective[model.connection_mask == 0] == 0)


def test_no_recurrence_ablation_has_no_temporal_state_dependence():
    model = build_model(ModelConfig(hidden_size=16, recurrence=False))
    x, _ = sample_batch(TaskSpec(), 8)
    initial = model.initial_state(8)
    random_state = {key: torch.rand_like(value) for key, value in initial.items()}
    fresh_logits, fresh_state = model(x, initial)
    prior_logits, prior_state = model(x, random_state)
    assert torch.equal(fresh_logits, prior_logits)
    assert all(torch.equal(fresh_state[key], prior_state[key]) for key in fresh_state)


def test_consolidation_preserves_prediction_then_survives_fast_reset():
    model = build_model(ModelConfig(hidden_size=16, consolidation_rate=1.0))
    x, y = sample_batch(TaskSpec(), 32)
    model.adapt(x, y, model.initial_state(32))
    before, _ = model(x, model.initial_state(32))
    model.consolidate()
    model.reset_fast()
    after, _ = model(x, model.initial_state(32))
    assert torch.allclose(before, after, atol=1e-6)
    assert model.readout_fast.count_nonzero() == 0
    assert model.readout_consolidated.norm() > 0
    # Creating a new episode resets activity, never persistent connections.
    _ = model.initial_state(32)
    assert model.readout_consolidated.norm() > 0


def test_full_state_dict_restores_plastic_connections():
    config = ModelConfig(hidden_size=16)
    original = build_model(config)
    x, y = sample_batch(TaskSpec(), 16)
    original.adapt(x, y, original.initial_state(16))
    original.consolidate()
    restored = build_model(config)
    restored.load_state_dict(copy.deepcopy(original.state_dict()))
    assert torch.equal(original.readout_fast, restored.readout_fast)
    assert torch.equal(original.readout_consolidated, restored.readout_consolidated)
    a, _ = original(x, original.initial_state(16))
    b, _ = restored(x, restored.initial_state(16))
    assert torch.equal(a, b)


def test_support_feedback_improves_unseen_rule_examples():
    model = build_model(ModelConfig(hidden_size=32, plastic_lr=0.4))
    test_x, test_y = sample_batch(TaskSpec(), 256, "test")
    with torch.no_grad():
        logits, _ = model(test_x, model.initial_state(256))
        initial_loss = torch.nn.functional.cross_entropy(logits, test_y)
    for step in range(30):
        x, y = sample_batch(TaskSpec(), 32, "support", step * 32)
        model.adapt(x, y, model.initial_state(32))
    with torch.no_grad():
        logits, _ = model(test_x, model.initial_state(256))
        final_loss = torch.nn.functional.cross_entropy(logits, test_y)
    assert final_loss < initial_loss - 0.15
    assert (logits.argmax(-1) == test_y).float().mean() > 0.85


@pytest.mark.parametrize("kind", ["gru", "sgd"])
def test_baseline_online_update_policy(kind):
    model = build_model(ModelConfig(kind=kind, hidden_size=16))
    before = model.readout.weight.detach().clone()
    x, y = sample_batch(TaskSpec(), 16)
    model.adapt(x, y, model.initial_state(16))
    assert torch.equal(before, model.readout.weight) == (kind == "gru")


def test_offline_gradient_training_supported():
    model = build_model(ModelConfig(hidden_size=16))
    x, y = sample_batch(TaskSpec(), 16)
    logits, _ = model(x, model.initial_state(16))
    torch.nn.functional.cross_entropy(logits, y).backward()
    assert model.input_projection.weight.grad is not None
    assert model.recurrent_raw.grad is not None
