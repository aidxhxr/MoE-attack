"""Instrumentation of a victim MoE model's routers.

The threat model (paper §3) says the adversary sees *only* the selected expert
indices: no router logits, no router weights, no hidden states, no expert outputs.
This module is the one place that touches the victim model, and it deliberately
keeps nothing but the top-k index tensor.

In transformers 5.5.x the MoE families that matter here (gpt_oss, olmoe, qwen3_moe)
all route through a `*TopKRouter` submodule whose forward returns
``(router_logits, router_scores, router_indices)``. Rather than hard-coding an
attribute path per family, we locate those modules structurally and pick the
integer-valued output whose last dimension is ``top_k``.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


class RouterError(RuntimeError):
    pass


@dataclass
class RouterSpec:
    """What the instrumented model actually is, read off the live modules."""

    num_layers: int
    num_experts: int
    top_k: int
    module_names: list[str]

    def check(self, model_cfg) -> None:
        mismatches = []
        for attr, mine in (
            ("num_layers", self.num_layers),
            ("num_experts", self.num_experts),
            ("top_k", self.top_k),
        ):
            theirs = getattr(model_cfg, attr)
            if theirs != mine:
                mismatches.append(f"{attr}: config={theirs} model={mine}")
        if mismatches:
            raise RouterError(
                "config does not match the instrumented model: " + "; ".join(mismatches)
            )


def find_routers(model: nn.Module) -> list[tuple[str, nn.Module]]:
    """Return (name, module) for each MoE router, in forward order.

    Ordering is by module registration order, which for decoder stacks follows
    `layers.0`, `layers.1`, ... — the order the tokens actually flow through.
    """
    found = [
        (name, mod)
        for name, mod in model.named_modules()
        if type(mod).__name__.endswith("TopKRouter")
    ]
    if not found:
        # Fall back to anything that declares a top_k and produces expert indices.
        found = [
            (name, mod)
            for name, mod in model.named_modules()
            if hasattr(mod, "top_k") and hasattr(mod, "num_experts")
        ]
    if not found:
        raise RouterError(
            "no MoE router modules found; run `python -m moe_invert.routers --model <id>` "
            "to inspect the module tree and add an adapter"
        )
    return found


def _num_experts_of(module: nn.Module) -> int:
    for attr in ("num_experts", "n_routed_experts", "num_local_experts"):
        if hasattr(module, attr):
            return int(getattr(module, attr))
    raise RouterError(f"cannot determine expert count for {type(module).__name__}")


def _pick_indices(output, top_k: int) -> torch.Tensor:
    """Select the top-k index tensor from a router's forward output."""
    candidates = output if isinstance(output, (tuple, list)) else (output,)
    hits = [
        t
        for t in candidates
        if isinstance(t, torch.Tensor)
        and not t.is_floating_point()
        and t.ndim >= 1
        and t.shape[-1] == top_k
    ]
    if len(hits) != 1:
        raise RouterError(
            f"expected exactly one integer (..., {top_k}) tensor in the router output, "
            f"found {len(hits)}; the router adapter needs updating for this model"
        )
    return hits[0]


class RouterTap:
    """Forward hooks that capture per-layer top-k expert selections.

    Usage::

        tap = RouterTap(model)
        with tap.capture():
            model(input_ids)
        traces = tap.stack(batch_size, seq_len)   # uint8 [B, T, L, k]
    """

    def __init__(self, model: nn.Module, verify: bool = False):
        self.model = model
        self.verify = verify
        routers = find_routers(model)
        self.names = [name for name, _ in routers]
        self.modules = [mod for _, mod in routers]
        top_ks = {int(getattr(m, "top_k")) for m in self.modules}
        experts = {_num_experts_of(m) for m in self.modules}
        if len(top_ks) != 1 or len(experts) != 1:
            raise RouterError(
                f"heterogeneous routing config across layers: top_k={top_ks}, experts={experts}"
            )
        self.spec = RouterSpec(
            num_layers=len(self.modules),
            num_experts=experts.pop(),
            top_k=top_ks.pop(),
            module_names=self.names,
        )
        self._buffers: list[torch.Tensor | None] = [None] * self.spec.num_layers
        self._handles: list[torch.utils.hooks.RemovableHandle] = []

    def _make_hook(self, layer: int):
        def hook(_module, _inputs, output):
            indices = _pick_indices(output, self.spec.top_k)
            if self.verify:
                self._verify(output, indices)
            # Detach immediately and drop to uint8 on CPU: <=64 experts fits.
            self._buffers[layer] = indices.detach().to(torch.uint8).cpu()

        return hook

    def _verify(self, output, indices: torch.Tensor) -> None:
        """Recompute top-k from the router logits and assert the hook agrees.

        Only used in tests / hook validation; it reads logits, which the adversary
        does not have, so it is off by default.
        """
        floats = [
            t
            for t in (output if isinstance(output, (tuple, list)) else (output,))
            if isinstance(t, torch.Tensor) and t.is_floating_point()
        ]
        logits = next((t for t in floats if t.shape[-1] == self.spec.num_experts), None)
        if logits is None:
            return
        expected = torch.topk(logits, self.spec.top_k, dim=-1).indices
        if not torch.equal(expected.to(indices.dtype).cpu(), indices.cpu()):
            raise RouterError("hooked expert indices disagree with recomputed top-k")

    def capture(self):
        tap = self

        class _Ctx:
            def __enter__(self):
                tap.attach()
                return tap

            def __exit__(self, *exc):
                tap.detach()
                return False

        return _Ctx()

    def attach(self) -> None:
        self.detach()
        self._buffers = [None] * self.spec.num_layers
        self._handles = [
            mod.register_forward_hook(self._make_hook(i)) for i, mod in enumerate(self.modules)
        ]

    def detach(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles = []

    def stack(self, batch_size: int, seq_len: int) -> torch.Tensor:
        """Collected selections as uint8 ``[B, T, L, k]``.

        Routers see flattened ``(B*T, hidden)`` input in these implementations, so
        the captured indices come back as ``(B*T, k)`` and are reshaped here.
        """
        missing = [self.names[i] for i, b in enumerate(self._buffers) if b is None]
        if missing:
            raise RouterError(f"no selections captured for layers: {missing[:4]}")
        out = []
        for name, buf in zip(self.names, self._buffers):
            if buf.numel() != batch_size * seq_len * self.spec.top_k:
                raise RouterError(
                    f"layer {name}: captured {buf.numel()} indices, expected "
                    f"{batch_size * seq_len * self.spec.top_k} for a {batch_size}x{seq_len} batch"
                )
            out.append(buf.reshape(batch_size, seq_len, self.spec.top_k))
        return torch.stack(out, dim=2)  # [B, T, L, k]


def describe(model: nn.Module) -> str:
    """Human-readable summary used by the discovery CLI."""
    lines = []
    for name, mod in find_routers(model):
        lines.append(
            f"{name:50s} {type(mod).__name__:24s} "
            f"top_k={getattr(mod, 'top_k', '?')} experts={_num_experts_of(mod)}"
        )
    return "\n".join(lines)


def _main() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="Inspect a model's MoE routers without downloading weights."
    )
    parser.add_argument("--model", required=True, help="HF model id or local path")
    args = parser.parse_args()

    from transformers import AutoConfig, AutoModelForCausalLM

    cfg = AutoConfig.from_pretrained(args.model)
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(cfg)
    print(describe(model))


if __name__ == "__main__":
    _main()
