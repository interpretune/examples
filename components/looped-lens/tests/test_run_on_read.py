"""CPU tests for ``run_on_read`` on a tiny, randomly initialized Inkling 2 Mini architecture.

The op edits the state leaving one visit at a read position, runs the frozen model on, and reads the next-token
distribution there. These tests hold it to an independent reference written the way the standalone trainers apply
their edits (forward hooks on every decoder layer, counting visits in the order the layers run, the edit applied in
float32 to the read position), for both forms: ``mid_loop`` (edited in place) and ``skip_to_post_loop`` (the edited
state written into the state entering the post-loop layers). A zero edit must reproduce the model's own distribution;
a nonzero one must move it, so the comparison is shown able to fail.
"""

from __future__ import annotations

import importlib.util
import pathlib
import sys

import pytest
import torch
from torch import nn

inkling = pytest.importorskip("transformers.models.inkling2_loop.modeling_inkling2_loop")

# absolute(), not resolve(): in a pulled snapshot this file is a symlink into the blob store
COMPONENT = pathlib.Path(__file__).absolute().parents[1]
VOCAB, HIDDEN, RANK = 64, 64, 4
ARCH = "Inkling2LoopForCausalLM"
#: The tiny model runs layers 0 and 1, then layers 2 and 3 three times, then layers 4 and 5: ten visits, 0 to 9.
DOC = {
    "schema_version": 7,
    "architecture": ARCH,
    "components": {"blocks.{i}": {"module": "model.layers.{i}", "kind": "block"}},
    "execution": {
        "depth": 6,
        "loops": [{"start": 2, "stop": 4, "passes": 3}],
        "sites": {"state.active": {"module": "model.layers.{i}", "output": [], "layers": "0:6"}},
    },
}
#: A visit of every kind, with its number: before the loop, a loop layer's first and last pass, and after it.
VISITS = {
    "prelude": ("point:state.active & layers:1", 1),
    "pass 1": ("point:state.active & layers:3 & passes:1", 3),
    "pass 2": ("point:state.active & layers:2 & passes:2", 4),
    "coda entry": ("point:state.active & layers:3 & passes:3", 7),
    "coda": ("point:state.active & layers:4", 8),
}
CODA_ENTRY = 7
PROMPTS = ([5, 9, 13, 2, 40, 7, 11, 3, 8, 21], [17, 4, 4, 30, 2, 6, 12, 60, 1])
OFFSETS = [-1, -3]
# float32, same ops in the same order as the reference: the readouts must be identical, not merely close


def _ops():
    for name in ("looped_lens_runtime", "looped_lens_ops"):
        if name not in sys.modules:
            spec = importlib.util.spec_from_file_location(name, COMPONENT / f"{name}.py")
            assert spec is not None and spec.loader is not None
            mod = importlib.util.module_from_spec(spec)
            sys.modules[name] = mod
            spec.loader.exec_module(mod)
    return sys.modules["looped_lens_ops"]


def _inkling() -> nn.Module:
    from transformers import Inkling2LoopTextConfig

    cfg = Inkling2LoopTextConfig(
        vocab_size=VOCAB,
        unpadded_vocab_size=VOCAB,
        hidden_size=HIDDEN,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        swa_num_attention_heads=4,
        swa_num_key_value_heads=2,
        swa_head_dim=16,
        sliding_window_size=8,
        d_rel=4,
        rel_extent=16,
        layer_types=["hybrid_sliding", "hybrid_sliding", "hybrid_sliding", "hybrid", "hybrid_sliding", "hybrid"],
        max_position_embeddings=128,
        moe_intermediate_size=32,
        n_routed_experts=4,
        num_experts_per_tok=2,
        n_layers_per_attn_res_block=2,
        loop_layer_index_start=2,
        loop_layer_index_end=4,
        loop_num_passes=3,
        loop_gate_rank=8,
    )
    cfg._attn_implementation = "eager"
    cfg.architectures = [ARCH]
    torch.manual_seed(0)
    model = inkling.Inkling2LoopForCausalLM(cfg).float().eval()
    with torch.no_grad():  # zero-initialized queries, convolutions and gates would make the softmaxes uniform
        for name, param in model.named_parameters():
            if param.numel() and float(param.abs().max()) == 0.0 and "e_score_correction_bias" not in name:
                param.normal_(0.0, 0.5)
    for param in model.parameters():
        param.requires_grad_(False)
    return model


class Root(nn.Module):
    """An interpretune-like root holding the HF model as ``model``, where the intervention seam finds it."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model


@pytest.fixture(scope="module")
def inkling_map():
    from venngram.maps import from_document, register, unregister

    register(from_document(DOC))
    try:
        yield
    finally:
        unregister(ARCH)


@pytest.fixture(scope="module")
def root(inkling_map):
    return Root(_inkling())


@pytest.fixture(scope="module")
def edit_file(tmp_path_factory):
    """A trainer's edit file: ``A.<v>``, ``B.<v>`` and ``b.<v>`` for every visit, large enough to move the readout."""
    from safetensors.torch import save_file

    gen = torch.Generator().manual_seed(11)
    parts = {}
    for v in range(10):
        parts[f"A.{v}"] = torch.randn(HIDDEN, RANK, generator=gen)
        parts[f"B.{v}"] = torch.randn(RANK, HIDDEN, generator=gen)
        parts[f"b.{v}"] = torch.randn(HIDDEN, generator=gen) * 4.0
    path = tmp_path_factory.mktemp("edits") / "runon.safetensors"
    save_file(parts, str(path))
    return path, parts


def _batch() -> dict:
    n = max(len(p) for p in PROMPTS)
    ids = torch.zeros(len(PROMPTS), n, dtype=torch.long)
    mask = torch.zeros_like(ids)
    for b, p in enumerate(PROMPTS):
        ids[b, : len(p)] = torch.tensor(p)
        mask[b, : len(p)] = 1
    return {"input_ids": ids, "attention_mask": mask}


def _run(root: Root, **kwargs):
    from interpretune.analysis.ops.base import AnalysisBatch

    kwargs.setdefault("run_on_positions", OFFSETS)
    return _ops().run_on_read_impl(root, AnalysisBatch(), _batch(), 0, **kwargs)


def _reference(model: nn.Module, ids: list[int], pos: int, visit: int, parts: dict | None, form: str) -> torch.Tensor:
    """The read position's logits as the trainers compute them: hooks on every decoder layer count visits; a
    ``skip`` edit at or before the coda's entry writes the edited visit state (from a clean forward) into the coda
    entry's output, any other edit rewrites its own visit's output, both at the read position, in float32."""

    def fn(h: torch.Tensor) -> torch.Tensor:
        if parts is None:
            return h
        return h + (h @ parts[f"A.{visit}"]) @ parts[f"B.{visit}"] + parts[f"b.{visit}"]

    x = torch.tensor([ids])
    state: dict = {"visit": 0, "out": {}}

    def capture(mod, args, out):
        o = out if torch.is_tensor(out) else out[0]
        state["out"][state["visit"]] = o[0, pos].detach().clone()
        state["visit"] += 1

    handles = [layer.register_forward_hook(capture) for layer in model.model.layers]
    try:
        with torch.no_grad():
            model(input_ids=x, use_cache=False)
    finally:
        for h in handles:
            h.remove()
    patch = form == "skip" and visit <= CODA_ENTRY
    state["visit"] = 0

    def edit_hook(mod, args, out):
        v = state["visit"]
        state["visit"] += 1
        target = CODA_ENTRY if patch else visit
        if v != target:
            return None
        o = (out if torch.is_tensor(out) else out[0]).clone()
        src = state["out"][visit] if patch else o[0, pos]
        o[0, pos] = fn(src.float()).to(o.dtype)
        return o if torch.is_tensor(out) else (o, *out[1:])

    handles = [layer.register_forward_hook(edit_hook) for layer in model.model.layers]
    try:
        with torch.no_grad():
            return model(input_ids=x, use_cache=False).logits[0, pos].float()
    finally:
        for h in handles:
            h.remove()


def _compare(out, root: Root, visit: int, parts: dict | None, form: str) -> float:
    worst = 0.0
    for b, (ids, off) in enumerate(zip(PROMPTS, OFFSETS)):
        pos = len(ids) + off
        assert int(out.run_on_positions[b]) == pos
        ref = _reference(root.model, ids, pos, visit, parts, form)
        top = ref.topk(out.run_on_top_ids.shape[1])
        assert torch.equal(out.run_on_top_ids[b], top.indices), f"prompt {b}: top ids differ from the reference"
        worst = max(worst, float((out.run_on_top_logits[b] - top.values).abs().max()))
    return worst


class TestVisitNumbers:
    def test_the_inkling_numbering(self):
        ops = _ops()
        layout = (6, 18, 3, 24)
        assert ops.visit_number(15, 3, layout) == 39
        assert ops.visit_number(19, None, layout) == 43
        assert ops.visit_number(17, 3, layout) == 41
        assert ops.visit_number(0, None, layout) == 0
        with pytest.raises(ValueError, match="names one"):
            ops.visit_number(15, None, layout)

    @pytest.mark.parametrize("name", list(VISITS))
    def test_a_site_resolves_to_its_visit(self, root, name):
        address, visit = VISITS[name]
        _, got = _ops()._resolve_visit(root.model, address, None)
        assert got == visit


class TestZeroEdit:
    @pytest.mark.parametrize("name", list(VISITS))
    def test_a_zero_edit_reads_the_models_own_distribution(self, root, name):
        out = _run(root, run_on_site=VISITS[name][0])
        assert torch.equal(out.run_on_top_ids, out.run_on_clean_top_ids)
        assert torch.equal(out.run_on_top_logits, out.run_on_clean_top_logits)
        for b, (ids, off) in enumerate(zip(PROMPTS, OFFSETS)):
            own = root.model(input_ids=torch.tensor([ids]), use_cache=False).logits[0, len(ids) + off].float()
            assert torch.equal(out.run_on_clean_top_logits[b], own.topk(out.run_on_top_ids.shape[1]).values)

    def test_a_zero_skip_edit_at_the_coda_entry_is_the_models_own(self, root):
        out = _run(root, run_on_site=VISITS["coda entry"][0], run_on_form="skip_to_post_loop")
        assert torch.equal(out.run_on_top_logits, out.run_on_clean_top_logits)

    def test_a_zero_skip_edit_before_the_coda_entry_skips_the_rest_of_the_loop(self, root):
        # the coda lens: the visit's own state enters the post-loop layers, which is not the model's final state
        out = _run(root, run_on_site=VISITS["pass 1"][0], run_on_form="skip_to_post_loop")
        assert _compare(out, root, 3, None, "skip") == 0.0
        assert not torch.equal(out.run_on_top_logits, out.run_on_clean_top_logits)


class TestStoredEdit:
    @pytest.mark.parametrize("name", list(VISITS))
    def test_mid_loop_reproduces_the_trainers_readout(self, root, edit_file, name):
        path, parts = edit_file
        address, visit = VISITS[name]
        out = _run(root, run_on_site=address, run_on_edit=str(path))
        assert int(out.run_on_visit) == visit and out.run_on_form == "mid_loop"
        assert _compare(out, root, visit, parts, "inplace") == 0.0
        # positive control: the edit moves the readout, so the exact comparison above could fail. Not by much at an
        # early pass of this tiny model (about 4e-5 at layer 3's first pass): its later passes mostly overwrite it.
        assert not torch.equal(out.run_on_top_logits, out.run_on_clean_top_logits)

    @pytest.mark.parametrize("name", list(VISITS))
    def test_skip_reproduces_the_trainers_readout(self, root, edit_file, name):
        path, parts = edit_file
        address, visit = VISITS[name]
        out = _run(root, run_on_site=address, run_on_edit=str(path), run_on_form="skip_to_post_loop")
        assert _compare(out, root, visit, parts, "skip") == 0.0
        assert not torch.equal(out.run_on_top_logits, out.run_on_clean_top_logits)

    def test_the_reference_tells_the_forms_apart(self, root, edit_file):
        # a mid-loop readout compared against the skip reference must fail, or the two tests above prove nothing
        path, parts = edit_file
        out = _run(root, run_on_site=VISITS["pass 1"][0], run_on_edit=str(path))
        pos = len(PROMPTS[0]) + OFFSETS[0]
        skip = _reference(root.model, PROMPTS[0], pos, 3, parts, "skip")
        assert float((out.run_on_top_logits[0] - skip.topk(out.run_on_top_ids.shape[1]).values).abs().max()) > 1e-2

    def test_the_edit_is_detached_afterwards(self, root, edit_file):
        _run(root, run_on_site=VISITS["pass 2"][0], run_on_edit=str(edit_file[0]), run_on_form="skip_to_post_loop")
        assert len(root.interventions) == 0
        ids = PROMPTS[0]
        before = _reference(root.model, ids, len(ids) - 1, 4, None, "inplace")
        after = root.model(input_ids=torch.tensor([ids]), use_cache=False).logits[0, len(ids) - 1].float()
        assert torch.equal(before, after)

    def test_bf16_applies_the_edit_in_float32(self, inkling_map, edit_file):
        # The trainers edit a bf16 state in float32 and cast back. The same edit computed in bf16 moves these readouts
        # by about 1e-3 (measured on this model), so identical logits show the float32 path.
        path, parts = edit_file
        model = _inkling().to(torch.bfloat16)
        keep = model._keep_in_fp32_modules_strict  # what loading the bf16 checkpoint keeps in float32
        for name, tensor in [*model.named_parameters(), *model.named_buffers()]:
            if any(k in name for k in keep):
                tensor.data = tensor.data.float()
        out = _run(Root(model), run_on_site=VISITS["pass 2"][0], run_on_edit=str(path))
        for b, (ids, off) in enumerate(zip(PROMPTS, OFFSETS)):
            ref = _reference(model, ids, len(ids) + off, 4, parts, "inplace")
            assert torch.equal(out.run_on_top_logits[b], ref.topk(out.run_on_top_ids.shape[1]).values)


class TestRefusals:
    def test_an_unknown_form(self, root):
        with pytest.raises(ValueError, match="run_on_form 'coda'"):
            _run(root, run_on_site=VISITS["pass 1"][0], run_on_form="coda")

    def test_an_edit_file_without_the_visit(self, root, tmp_path):
        from safetensors.torch import save_file

        path = tmp_path / "one.safetensors"
        save_file({"A.3": torch.zeros(HIDDEN, RANK), "B.3": torch.zeros(RANK, HIDDEN)}, str(path))
        with pytest.raises(ValueError, match=r"no edit for visit 4 .* trained visits \[3\]"):
            _run(root, run_on_site=VISITS["pass 2"][0], run_on_edit=str(path))

    def test_an_edit_of_another_width(self, root, tmp_path):
        from safetensors.torch import save_file

        path = tmp_path / "wide.safetensors"
        save_file({"A.4": torch.zeros(HIDDEN + 1, RANK), "B.4": torch.zeros(RANK, HIDDEN + 1)}, str(path))
        with pytest.raises(ValueError, match="are not"):
            _run(root, run_on_site=VISITS["pass 2"][0], run_on_edit=str(path))

    def test_an_address_naming_several_visits(self, root):
        with pytest.raises(Exception, match="(?i)pass|visits"):
            _run(root, run_on_site="point:state.active & layers:2")

    def test_a_read_position_outside_the_prompt(self, root):
        with pytest.raises(ValueError, match="count back from a prompt's last token"):
            _run(root, run_on_site=VISITS["pass 1"][0], run_on_positions=[0, -1])

    def test_a_missing_site(self, root):
        with pytest.raises(ValueError, match="needs `run_on_site`"):
            _run(root)

    def test_a_model_with_no_local_weights(self, inkling_map):
        model = _inkling().to("meta")
        with pytest.raises(ValueError, match="no remote path"):
            _run(Root(model), run_on_site=VISITS["pass 1"][0])

    def test_an_architecture_with_no_map(self, root):
        from venngram.maps import unregister

        unregister(ARCH)
        try:
            with pytest.raises(ValueError, match="pass `run_on_map`"):
                _run(root, run_on_site=VISITS["pass 1"][0])
        finally:
            from venngram.maps import from_document, register

            register(from_document(DOC))

    def test_a_map_for_another_architecture(self, root, tmp_path):
        import yaml
        from venngram.maps import unregister

        other = dict(DOC, architecture="SomeOtherForCausalLM")
        path = tmp_path / "other.yaml"
        path.write_text(yaml.safe_dump(other))
        unregister(ARCH)
        try:
            with pytest.raises(ValueError, match="describes SomeOtherForCausalLM"):
                _run(root, run_on_site=VISITS["pass 1"][0], run_on_map=str(path))
        finally:
            from venngram.maps import from_document, register

            register(from_document(DOC))

    def test_a_map_file_registers_the_architecture(self, root, tmp_path):
        import yaml
        from venngram.maps import unregister

        path = tmp_path / "tiny.yaml"
        path.write_text(yaml.safe_dump(DOC))
        unregister(ARCH)
        out = _run(root, run_on_site=VISITS["pass 1"][0], run_on_map=str(path))
        assert torch.equal(out.run_on_top_logits, out.run_on_clean_top_logits)


def test_dispatcher_discovers_run_on_read(tmp_path):
    from interpretune.analysis.ops.dispatcher import AnalysisOpDispatcher

    dispatcher = AnalysisOpDispatcher(yaml_paths=[COMPONENT], enable_hub_ops=False)
    dispatcher._cache_manager.cache_dir = tmp_path
    dispatcher.load_definitions()
    assert "run_on_read" in dispatcher._op_definitions
