"""The RTE component's entailment token ids follow the module to the device it runs on.

Under Lightning, ``setup()`` runs before the strategy moves the module to its accelerator, so the ids are resolved on the
CPU, and they live on the config rather than as a buffer, so the move leaves them behind. These checks resolve the ids on
the CPU, then move the module (to the ``meta`` device, which needs no accelerator) and require each use to land with it.
"""

from types import SimpleNamespace

import torch

from tests.support.rte_local import RTEBoolqModuleMixin

MOVED = torch.device("meta")


class _Module(RTEBoolqModuleMixin):
    """The mixin's entailment methods on a module set up on the CPU, as Lightning's ``setup()`` leaves it."""

    def __init__(self):
        self.it_cfg = SimpleNamespace(
            entailment_mapping_indices=torch.tensor([3, 8]),
            num_labels=2,
            generative_step_cfg=SimpleNamespace(enabled=False),
        )
        self.device = torch.device("cpu")
        self.output_device = None


def test_labels_follow_the_module():
    m = _Module()
    m.device = MOVED
    ids, labels = m.labels_to_ids([1, 0])
    assert ids.device == MOVED and labels.device == MOVED
    assert m.it_cfg.entailment_mapping_indices.device == MOVED


def test_logits_are_selected_on_the_module_device():
    m = _Module()
    m.device = MOVED
    out = m.standardize_logits(torch.zeros(2, 5, 10))
    assert out.device == MOVED and out.shape == (2, 1, 2)
    assert m.it_cfg.entailment_mapping_indices.device == MOVED


def test_values_are_unchanged_where_nothing_moved():
    m = _Module()
    logits = torch.arange(2 * 3 * 10, dtype=torch.float32).reshape(2, 3, 10)
    assert torch.equal(m.standardize_logits(logits), logits[:, -1:, [3, 8]])
    ids, labels = m.labels_to_ids(torch.tensor([1, 0]))
    assert ids.tolist() == [8, 3] and labels.tolist() == [1, 0]
    assert m.it_cfg.entailment_mapping_indices.device == torch.device("cpu")
