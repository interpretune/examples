"""The ``looped_lens_read`` and ``run_on_read`` ops: looped lens readouts from Inkling 2 Mini through interpretune's op
dispatch.

Locally the op hooks the module's own model (an HF ``Inkling2LoopForConditionalGeneration``, or an nnsight wrapper
around one) and runs one forward pass per prompt, the regime the lens was selected in. With ``looped_lens_remote`` it
runs one NDIF trace per prompt through the module's nnsight model and decodes the returned states with the
checkpoint's head (``looped_lens_head``); coda readouts come back as patched batch rows (``looped_lens_runtime``).

``run_on_read`` applies a trainer's low-rank edit at one visit and read position through interpretune's pass-bound
intervention seam, runs the rest of the frozen model, and reads the next-token distribution there (locally only).
"""

from __future__ import annotations

import pathlib
import sys
import weakref
from typing import Any

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
# resolved from the component directory, which the line above puts on the path
import looped_lens_runtime as R  # noqa: E402  # pyright: ignore[reportMissingImports]

_RUNTIMES: "weakref.WeakKeyDictionary[Any, dict]" = weakref.WeakKeyDictionary()


def _arg(analysis_batch: Any, kwargs: dict, name: str, default: Any = None) -> Any:
    value = kwargs.get(name)
    if value is None and analysis_batch is not None:
        value = analysis_batch.get(name) if hasattr(analysis_batch, "get") else None
    return default if value is None else value


def _hf_model(model: Any) -> Any:
    """The torch model under an nnsight wrapper, or the model itself.

    nnsight 0.8 keeps the wrapped module at ``_module``. It is read from the instance dict, because an envoy forwards
    any attribute it lacks to that module, so ``getattr`` would answer for the wrong object.
    """
    inner = vars(model).get("_module") if hasattr(model, "__dict__") else None
    return inner if isinstance(inner, torch.nn.Module) else model


def _local_runtime(module: Any, table_path: str, map_path: str | None, translators_path: str | None):
    cache = _RUNTIMES.setdefault(module, {})
    key = (table_path, map_path, translators_path)
    if key not in cache:
        table = R.load_table(table_path, map_path)
        translators = torch.load(translators_path, weights_only=False, map_location="cpu") if translators_path else None
        from interpretune.analysis.optools import resolve_tokenizer

        cache[key] = R.LensRuntime(_hf_model(module.model), resolve_tokenizer(module), table, translators)
    return cache[key]


def looped_lens_read_impl(module, analysis_batch, batch, batch_idx: int, **kwargs):
    """Read the lens at one read position of every prompt in the batch (a book may place a site at its question's
    end).

    Returns the site labels, per prompt the filtered token lists (the N x K labelled tokens the challenge pools) and
    where each site was read, and the unfiltered top 100 ids per site for scoring or a later op.
    """
    table_path = _arg(analysis_batch, kwargs, "looped_lens_table")
    if table_path is None:
        raise ValueError(
            "looped_lens_read needs `looped_lens_table`: a resolved site table (.json) or a lens book "
            "(.yaml, with `looped_lens_map`)"
        )
    map_path = _arg(analysis_batch, kwargs, "looped_lens_map")
    remote = bool(_arg(analysis_batch, kwargs, "looped_lens_remote", False))
    translators_path = _arg(analysis_batch, kwargs, "looped_lens_translators")
    input_ids, mask = batch["input_ids"], batch.get("attention_mask")
    offsets = _arg(analysis_batch, kwargs, "looped_lens_positions")
    prompts = []
    for b in range(input_ids.shape[0]):
        ids = input_ids[b] if mask is None else input_ids[b][mask[b].bool()]
        prompts.append([int(t) for t in ids])
    offs = (
        [int(o) for o in (offsets.tolist() if hasattr(offsets, "tolist") else offsets)]
        if offsets is not None
        else [-1] * len(prompts)
    )
    if len(offs) != len(prompts):
        raise ValueError(f"looped_lens_positions has {len(offs)} entries for {len(prompts)} prompts")
    if remote:
        from safetensors.torch import load_file

        from interpretune.analysis.optools import resolve_tokenizer

        head_path = _arg(analysis_batch, kwargs, "looped_lens_head")
        if head_path is None:
            raise ValueError("a remote read decodes NDIF states locally: pass `looped_lens_head` (see ARTIFACTS.md)")
        table = R.load_table(table_path, map_path)
        R.check_remote(table)
        head = load_file(head_path)
        w_u = head["model.llm.unembed.weight"][: R.UNPADDED_VOCAB].float()
        gain = head["model.llm.norm.weight"].float()
        translators = torch.load(translators_path, weights_only=False, map_location="cpu") if translators_path else None
        tok = resolve_tokenizer(module)
        llm = module.model.model.language_model
        vocab = [tok.decode([i]) for i in range(R.UNPADDED_VOCAB)]

        def top_ids(ids: list[int], where: dict[str, int]) -> dict[str, torch.Tensor]:
            return R.remote_top_ids(module.model, llm, table, ids, where, w_u, gain, translators)
    else:
        rt = _local_runtime(module, str(table_path), map_path, translators_path)
        table, tok, vocab = rt.table, rt.tok, rt.vocab

        def top_ids(ids: list[int], where: dict[str, int]) -> dict[str, torch.Tensor]:
            return rt.top_ids(ids, where)

    spec = table["spec"]
    labels = [s["label"] for s in table["sites"]]
    k, filters = int(spec.get("K", 3)), set(spec.get("filters", []))
    all_top, tokens, positions, site_positions = [], [], [], []
    for ids, off in zip(prompts, offs):
        pos = len(ids) + off
        where = R.site_positions(table, ids, pos, tok)
        top = top_ids(ids, where)
        stacked = torch.stack([top[lab][0] for lab in labels])  # (N, 100)
        all_top.append(stacked)
        tokens.append(R.build_lists(stacked, vocab, tok.decode(ids), k, filters))
        positions.append(pos)
        site_positions.append([where[lab] for lab in labels])
    analysis_batch.update(
        looped_lens_labels=labels,
        looped_lens_tokens=tokens,
        looped_lens_top_ids=torch.stack(all_top).long(),
        looped_lens_positions=torch.tensor(positions),
        looped_lens_site_positions=torch.tensor(site_positions),
        looped_lens_book=str(spec.get("book", table_path)),
    )
    return analysis_batch


# ---------------------------------------------------------------------------------------------------------------------
# run_on_read: a trained single-position edit at one visit, the frozen model's later layers, and the readout there
# ---------------------------------------------------------------------------------------------------------------------
RUN_ON_FORMS = ("mid_loop", "skip_to_post_loop")
EDIT_PARTS = ("A", "B", "b", "mean", "scale")
RUN_ON_TOPK = 100


def _run_on_model(module: Any) -> torch.nn.Module:
    """The HF model the edit is attached to and run locally: an NDIF module has no local weights to run."""
    hf = module._modules.get("hf_model") if hasattr(module, "_modules") else None
    if not isinstance(hf, torch.nn.Module):
        hf = _hf_model(getattr(module, "model", None))
    if not isinstance(hf, torch.nn.Module):
        raise ValueError(
            "run_on_read runs the model's own forward with the edit attached, and this module holds no local torch "
            "model (an NDIF module, `remote: true`, has none): the run-on readout has no remote path yet"
        )
    if any(p.is_meta for p in hf.parameters()):
        raise ValueError(
            "run_on_read runs the model's own forward with the edit attached, and this model's weights are on the meta "
            "device (an NDIF module): the run-on readout has no remote path yet"
        )
    return hf


def _architecture(hf: torch.nn.Module) -> str:
    architectures = getattr(hf.config, "architectures", None)
    return architectures[0] if architectures else type(hf).__name__


def _register_map(map_path: str | None, architecture: str) -> None:
    """Register ``map_path`` (a venngram component map) for ``architecture`` unless a map is registered already."""
    from venngram.maps import load_component_map, register

    from interpretune.analysis.points import component_map_for

    try:
        component_map_for(architecture, strict=True)
        return
    except Exception:
        if map_path is None:
            raise ValueError(
                f"no venngram component map is registered for {architecture}: pass `run_on_map` (for Inkling 2 Mini, "
                "venngram's registry/candidates/inkling2_mini.yaml)"
            ) from None
    cmap = load_component_map(str(map_path))
    if cmap.architecture != architecture:
        raise ValueError(f"run_on_map {map_path} describes {cmap.architecture}, and the model is {architecture}")
    register(cmap)


def loop_layout(hf: torch.nn.Module) -> tuple[int, int, int, int]:
    """``(loop start, loop end, passes, layers)`` from the model's text configuration; a model with no loop has one
    pass over an empty loop."""
    cfg = hf.config.get_text_config() if hasattr(hf.config, "get_text_config") else hf.config
    passes = int(getattr(cfg, "loop_num_passes", 1) or 1)
    start = int(getattr(cfg, "loop_layer_index_start", 0) or 0)
    end = int(getattr(cfg, "loop_layer_index_end", 0) or 0)
    return start, end, passes, int(cfg.num_hidden_layers)


def visit_number(layer: int, pas: int | None, layout: tuple[int, int, int, int]) -> int:
    """The visit (counted from 0 in the order the layers run) of ``layer`` on pass ``pas``: Inkling 2 Mini's L15p3 is
    39, L19 43, as the trainers number them."""
    start, end, passes, n = layout
    if not 0 <= layer < n:
        raise ValueError(f"layer {layer} is not a decoder layer (0 to {n - 1})")
    if start <= layer < end:
        if pas is None or not 1 <= pas <= passes:
            raise ValueError(f"layer {layer} runs {passes} passes, so a visit there names one (1 to {passes})")
        return layer + (end - start) * (pas - 1)
    return layer if layer < start else layer + (end - start) * (passes - 1)


def _resolve_visit(hf: torch.nn.Module, address: str, sets: dict | None) -> tuple[Any, int]:
    """The one execution site ``address`` names, and its visit number."""
    from interpretune.analysis.points import component_map_for
    from interpretune.analysis.venngram.sites import resolve_execution_sites

    sites = resolve_execution_sites(address, component_map_for(_architecture(hf)), sets=sets)
    if len(sites) != 1:
        raise ValueError(f"run_on_site {address!r} selects {len(sites)} visits; a run-on edit acts at exactly one")
    (site,) = sites
    return site, visit_number(int(site.visit.layer), site.visit.pass_number, loop_layout(hf))


def load_edit(path: str | None, visit: int, width: int) -> Any:
    """The edit at ``visit`` from a trainer's file, as a frozen ``LearnedLowRankMap`` in float32.

    The file (safetensors) holds ``A.<v>`` $(d, r)$, ``B.<v>`` $(r, d)$ and ``b.<v>`` $(d,)$ for each visit $v$ it
    trained, and optionally ``mean.<v>`` and ``scale.<v>`` $(d,)$. With no file the edit is zero (a rank-1 map with
    zero up factor and bias), which leaves the state unchanged.
    """
    from interpretune.tuning.interventions import LearnedLowRankMap

    if path is None:
        zero = LearnedLowRankMap(width, 1)
        return zero.requires_grad_(False)
    from safetensors.torch import load_file

    parts = load_file(str(path))
    unknown = sorted(k for k in parts if k.rsplit(".", 1)[0] not in EDIT_PARTS or not k.rsplit(".", 1)[-1].isdigit())
    if unknown:
        raise ValueError(f"{path}: keys {unknown[:4]} are not <part>.<visit> with a part in {list(EDIT_PARTS)}")
    trained = sorted({int(k.rsplit(".", 1)[1]) for k in parts if k.startswith("A.")})
    if f"A.{visit}" not in parts or f"B.{visit}" not in parts:
        raise ValueError(
            f"{path} holds no edit for visit {visit} (A.{visit} and B.{visit}); it trained visits {trained}"
        )
    a, b_up = parts[f"A.{visit}"].float(), parts[f"B.{visit}"].float()
    rank = a.shape[-1]
    if tuple(a.shape) != (width, rank) or tuple(b_up.shape) != (rank, width):
        raise ValueError(
            f"{path}: visit {visit}'s A {tuple(a.shape)} and B {tuple(b_up.shape)} are not ({width}, r) and (r, {width})"
        )
    stats = {k: parts[f"{k}.{visit}"].float() for k in ("mean", "scale") if f"{k}.{visit}" in parts}
    edit = LearnedLowRankMap(width, rank, bias=f"b.{visit}" in parts, **stats)
    with torch.no_grad():
        edit.down.copy_(a)
        edit.up.copy_(b_up)
        if edit.bias is not None:
            bias = parts[f"b.{visit}"].float()
            if tuple(bias.shape) != (width,):
                raise ValueError(f"{path}: visit {visit}'s b {tuple(bias.shape)} is not ({width},)")
            edit.bias.copy_(bias)
    return edit.requires_grad_(False)


class _Float32Edit(torch.nn.Module):
    """``low_rank_affine`` applied in float32 and cast back, as the trainers apply their edit to a bf16 model."""

    def __init__(self, edit: torch.nn.Module) -> None:
        super().__init__()
        from interpretune.tuning.interventions import OpIntervention

        self.op = OpIntervention("low_rank_affine", edit)

    def set_position(self, pos: int | None) -> None:
        self.op.row_positions = None if pos is None else (pos,)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.op(x.float()).to(x.dtype)


class _Capture(torch.nn.Module):
    """Keeps the state it sees (the visit's) for a later site in the same forward, and passes it on unchanged."""

    value: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.value = x
        return x


class _WriteEdited(torch.nn.Module):
    """Writes the captured visit's state, edited, into this site's state at the read position."""

    def __init__(self, capture: _Capture, edit: _Float32Edit) -> None:
        super().__init__()
        self.capture, self.edit = capture, edit
        self.pos: int | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.capture.value is None or self.pos is None:
            raise RuntimeError("the run-on visit never ran before the coda's entry in this forward")
        edited = self.edit(self.capture.value)
        out = x.clone()
        out[:, self.pos] = edited[:, self.pos].to(x.dtype)
        return out


def _run_on_offsets(analysis_batch: Any, kwargs: dict, prompts: list[list[int]]) -> list[int]:
    offsets = _arg(analysis_batch, kwargs, "run_on_positions")
    offs = (
        [int(o) for o in (offsets.tolist() if hasattr(offsets, "tolist") else offsets)]
        if offsets is not None
        else [-1] * len(prompts)
    )
    if len(offs) != len(prompts):
        raise ValueError(f"run_on_positions has {len(offs)} entries for {len(prompts)} prompts")
    bad = [(o, len(p)) for o, p in zip(offs, prompts) if not -len(p) <= o <= -1]
    if bad:
        raise ValueError(f"run_on_positions count back from a prompt's last token (-1 to -length): got {bad[:4]}")
    return [len(p) + o for o, p in zip(offs, prompts)]


def run_on_read_impl(module, analysis_batch, batch, batch_idx: int, **kwargs):
    """Edit the state leaving one visit at each prompt's read position, run the frozen model on, and read its next-token
    distribution there, beside the unedited model's.

    ``mid_loop`` (the default) edits the visit's output in place, so the rest of the loop pass runs with its messages
    and then the post-loop layers. ``skip_to_post_loop`` writes the edited state into the state entering the post-loop
    layers (the loop's last layer on its last pass), as the trainers' skip form does; an edit at a post-loop visit is
    applied in place in either form. Both run locally through interpretune's pass-bound intervention seam.
    """
    from interpretune.tuning.interventions import attach_intervention, detach_intervention

    address = _arg(analysis_batch, kwargs, "run_on_site")
    if address is None:
        raise ValueError(
            "run_on_read needs `run_on_site`: a venngram execution address naming one visit "
            "(`point:state.active & layers:15 & passes:3`), or `@<set>` of `run_on_book`"
        )
    form = str(_arg(analysis_batch, kwargs, "run_on_form", "mid_loop"))
    if form not in RUN_ON_FORMS:
        raise ValueError(f"run_on_form {form!r} is not one this op runs: {list(RUN_ON_FORMS)}")
    k = int(_arg(analysis_batch, kwargs, "run_on_k", RUN_ON_TOPK))
    hf = _run_on_model(module)
    _register_map(_arg(analysis_batch, kwargs, "run_on_map"), _architecture(hf))
    book = _arg(analysis_batch, kwargs, "run_on_book")
    sets = None
    if book is not None:
        from interpretune.tuning.sites import book_sets

        sets = book_sets(str(book), module)
    site, visit = _resolve_visit(hf, str(address), sets)
    start, end, passes, _ = layout = loop_layout(hf)
    coda_entry = visit_number(end - 1, passes, layout) if end > start else None
    skip = form == "skip_to_post_loop" and (coda_entry is None or visit <= coda_entry)
    if skip:
        if coda_entry is None:
            raise ValueError(f"{_architecture(hf)} has no loop, so there are no post-loop layers to skip to")
        if site.point != "state.active":
            raise ValueError(
                f"skip_to_post_loop writes the edited state into the state entering the post-loop layers, so the site "
                f"must address state.active; {address!r} addresses {site.point}"
            )
    cfg = hf.config.get_text_config() if hasattr(hf.config, "get_text_config") else hf.config
    width = int(cfg.hidden_size)
    edit = _Float32Edit(load_edit(_arg(analysis_batch, kwargs, "run_on_edit"), visit, width))

    input_ids, mask = batch["input_ids"], batch.get("attention_mask")
    prompts = []
    for b in range(input_ids.shape[0]):
        ids = input_ids[b] if mask is None else input_ids[b][mask[b].bool()]
        prompts.append([int(t) for t in ids])
    positions = _run_on_offsets(analysis_batch, kwargs, prompts)
    device = hf.get_input_embeddings().weight.device

    def logits_at(ids: list[int], pos: int) -> torch.Tensor:
        return hf(input_ids=torch.tensor([ids], device=device), use_cache=False).logits[0, pos].float().cpu()

    names: list[str] = []
    writer = None
    try:
        if skip:
            capture = _Capture()
            attach_intervention(module, "run_on_capture", capture, str(address), frozen="artifact", sets=sets)
            names.append("run_on_capture")
            writer = _WriteEdited(capture, edit)
            entry = f"point:state.active & layers:{end - 1} & passes:{passes}"
            attach_intervention(module, "run_on_edit", writer, entry, frozen="artifact")
            names.append("run_on_edit")
        else:
            attach_intervention(module, "run_on_edit", edit, str(address), frozen="artifact", sets=sets)
            names.append("run_on_edit")
        clean_top, edited_top = [], []
        with torch.no_grad():
            for ids, pos in zip(prompts, positions):
                from interpretune.tuning.interventions import paused_interventions

                held = [module.interventions[n] for n in names]
                with paused_interventions(held):
                    clean = logits_at(ids, pos)
                edit.set_position(pos)
                if writer is not None:
                    writer.pos = pos
                edited = logits_at(ids, pos)
                clean_top.append(clean.topk(min(k, clean.shape[-1])))
                edited_top.append(edited.topk(min(k, edited.shape[-1])))
    finally:
        edit.set_position(None)
        for n in reversed(names):
            detach_intervention(module, n)

    analysis_batch.update(
        run_on_top_ids=torch.stack([t.indices for t in edited_top]).long(),
        run_on_top_logits=torch.stack([t.values for t in edited_top]),
        run_on_clean_top_ids=torch.stack([t.indices for t in clean_top]).long(),
        run_on_clean_top_logits=torch.stack([t.values for t in clean_top]),
        run_on_positions=torch.tensor(positions),
        run_on_visit=torch.tensor(visit),
        run_on_form=form,
    )
    return analysis_batch
