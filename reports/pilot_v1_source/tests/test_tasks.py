import pytest
import torch

from arnp.tasks import RULES, TaskSpec, example_ids, sample_batch, sequence_batch


def test_reproducibility_and_slice_consistency():
    spec = TaskSpec(seed=17)
    x, y = sample_batch(spec, 64)
    sliced_x, sliced_y = sample_batch(spec, 16, offset=32)
    assert torch.equal(x[32:48], sliced_x)
    assert torch.equal(y[32:48], sliced_y)
    other, _ = sample_batch(TaskSpec(seed=18), 64)
    assert not torch.equal(x, other)


def test_support_and_query_have_disjoint_identity_coordinates():
    spec = TaskSpec()
    support, _ = sample_batch(spec, 256, "support")
    query, _ = sample_batch(spec, 256, "query")
    assert set(support[:, 11].tolist()).isdisjoint(query[:, 11].tolist())
    assert set(example_ids(spec, 256, "support")).isdisjoint(example_ids(spec, 256, "query"))


def test_split_streams_are_not_shifted_reuses_of_noise():
    spec = TaskSpec()
    train, _ = sample_batch(spec, 512, "train")
    heldout, _ = sample_batch(spec, 512, "test")
    # With continuous nuisance coordinates, independent streams should share no
    # exact 7-coordinate row even after scanning offsets used in the old bug.
    train_rows = {tuple(row) for row in train[:, 4:11].tolist()}
    test_rows = {tuple(row) for row in heldout[:, 4:11].tolist()}
    assert train_rows.isdisjoint(test_rows)


def test_transfer_context_is_an_observable_disjoint_covariate_shift():
    source, _ = sample_batch(TaskSpec(context="source"), 512, "test")
    transfer, _ = sample_batch(TaskSpec(context="transfer"), 512, "test")
    assert torch.all(source[:, 4:11] >= -0.25)
    assert torch.all(source[:, 4:11] <= 0.25)
    assert torch.all(transfer[:, 4:11] >= 0.5)
    assert torch.all(transfer[:, 4:11] <= 1.0)
    # Labels retain their original semantics despite the nuisance shift.
    assert set(source[:, :4].unique().tolist()) == {-1.0, 1.0}
    assert set(transfer[:, :4].unique().tolist()) == {-1.0, 1.0}


@pytest.mark.parametrize("rule", RULES)
def test_labels_depend_only_on_canonical_bits(rule):
    for context in ("source", "transfer"):
        x, y = sample_batch(TaskSpec(rule=rule, context=context), 128, "test")
        a, b = x[:, 0] > 0, x[:, 1] > 0
        expected = {"bit0": a, "bit1": b, "xor": a ^ b, "and": a & b}[rule]
        assert torch.equal(y, expected.long())


def test_delayed_sequence_contains_only_cue_then_blanks_then_query():
    sequence, labels = sequence_batch(TaskSpec(delay=4), 8)
    assert sequence.shape == (8, 6, 12)
    assert labels.shape == (8,)
    assert sequence[:, 1:-1].count_nonzero() == 0
    assert torch.all(sequence[:, -1, :10] == 0)
    assert torch.all(sequence[:, -1, 10] == -1)


def test_invalid_task_rejected():
    with pytest.raises(ValueError):
        TaskSpec(rule="missing")
    with pytest.raises(ValueError):
        sample_batch(TaskSpec(), 1, "unknown")
