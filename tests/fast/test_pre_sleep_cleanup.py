"""Comprehensive unit & regression tests for miles.backends.megatron_utils.pre_sleep_cleanup."""

from __future__ import annotations

import collections
import functools
import gc
import logging
import sys
import types
import weakref

import pytest
import torch

from miles.backends.megatron_utils import pre_sleep_cleanup as psc


def _clear_all_flags(monkeypatch):
    for grp in (
        psc.ENV_PRE_SLEEP_CLEANUP,
        psc.ENV_CKPT_BWD_GRAD_CLEAR,
        psc.ENV_OFFLOAD_EXIT_CLEAR,
        psc.ENV_GRADFN_SCAN,
        psc.ENV_GRADFN_UNLINK,
    ):
        for k in grp:
            monkeypatch.delenv(k, raising=False)


@pytest.mark.parametrize("val", [None, "", "0", "false", "no", "off", "ture", "invalid"])
def test_default_off_and_strict_truthy_parsing(monkeypatch, val):
    _clear_all_flags(monkeypatch)
    if val is not None:
        monkeypatch.setenv("MILES_PRE_SLEEP_CLEANUP", val)
    assert psc._env_opt_in(psc.ENV_PRE_SLEEP_CLEANUP) is False

    gc_called = False
    orig_get_objects = gc.get_objects

    def spy_get_objects():
        nonlocal gc_called
        gc_called = True
        return orig_get_objects()

    monkeypatch.setattr(gc, "get_objects", spy_get_objects)
    actor = types.SimpleNamespace(role="actor", model=None, _last_rollout_id=0)
    assert psc.install_megatron_grad_release_hooks() == {"checkpoint_backward": False, "offload_exit": False}
    assert psc.run_pre_sleep_cleanup(actor) == {"enabled": False}
    assert gc_called is False


def test_subflag_gating_no_patch_and_no_gc_scan_when_disabled(monkeypatch):
    _clear_all_flags(monkeypatch)
    monkeypatch.setenv("MILES_PRE_SLEEP_CLEANUP", "1")
    monkeypatch.setenv("MILES_PRE_SLEEP_CKPT_GRAD_CLEAR", "0")
    monkeypatch.setenv("MILES_PRE_SLEEP_OFFLOAD_EXIT_CLEAR", "0")

    # Neither Megatron module should be wrapped when subflags are 0
    assert psc.install_megatron_grad_release_hooks() == {"checkpoint_backward": False, "offload_exit": False}

    # run_pre_sleep_cleanup must NOT call gc.get_objects() when GRADFN_SCAN and GRADFN_UNLINK are unset
    gc_called = False

    def fail_if_gc():
        nonlocal gc_called
        gc_called = True
        raise AssertionError("gc.get_objects() must not be called when scan/unlink are OFF")

    monkeypatch.setattr(gc, "get_objects", fail_if_gc)
    actor = types.SimpleNamespace(role="actor", model=None, _last_rollout_id=0)
    r0 = psc.run_pre_sleep_cleanup(actor)
    r1 = psc.run_pre_sleep_cleanup(actor)
    assert r0["enabled"] is True and r0["gradfn_scan"] is None
    assert r1["enabled"] is True and r1["gradfn_scan"] is None
    assert gc_called is False


def test_retained_graph_and_double_backward_safe_under_default_cleanup(monkeypatch):
    """Regression for P0-2: default MILES_PRE_SLEEP_CLEANUP=1 must NEVER drop retained graphs or double backward."""
    _clear_all_flags(monkeypatch)
    monkeypatch.setenv("MILES_PRE_SLEEP_CLEANUP", "1")
    actor = types.SimpleNamespace(role="actor", model=None, _last_rollout_id=0)
    psc.run_pre_sleep_cleanup(actor)  # establish baseline

    # 1. Retained graph + grad hook test (Q38-RV-CX2 repro: x.grad must stay 7, hook count must stay 2)
    x = torch.tensor([1.0], requires_grad=True)
    box = [3.0 * x]
    hook_hits = []
    box[0].register_hook(lambda g: hook_hits.append(float(g.item())))
    (box[0] + 4.0 * x).backward(retain_graph=True)
    psc.run_pre_sleep_cleanup(actor)  # step >= 1 sleep
    x.grad = None
    (box[0] + 4.0 * x).backward()
    assert float(x.grad.item()) == pytest.approx(7.0)
    assert len(hook_hits) == 2

    # 2. Double backward (`create_graph=True`) must remain intact across sleep
    z = torch.tensor([2.0], requires_grad=True)
    first_deriv = torch.autograd.grad((z**3).sum(), z, create_graph=True)[0]
    holder = {"d1": first_deriv}
    psc.run_pre_sleep_cleanup(actor)
    second_deriv = torch.autograd.grad(holder["d1"].sum(), z)[0]
    assert float(second_deriv.item()) == pytest.approx(12.0)


def test_gradfn_scan_readonly_leaves_graph_intact(monkeypatch):
    _clear_all_flags(monkeypatch)
    monkeypatch.setenv("MILES_PRE_SLEEP_CLEANUP", "1")
    monkeypatch.setenv("MILES_PRE_SLEEP_GRADFN_SCAN", "1")
    actor = types.SimpleNamespace(role="actor", model=None, _last_rollout_id=0)
    psc.run_pre_sleep_cleanup(actor)  # baseline

    x = torch.tensor([1.0], requires_grad=True)
    box = [3.0 * x]
    rep = psc.run_pre_sleep_cleanup(actor)
    assert rep["gradfn_scan"] is not None
    assert rep["gradfn_scan"]["unlink_enabled"] is False
    assert rep["gradfn_scan"]["found"] >= 1
    assert rep["gradfn_scan"]["refs_detached"] == 0
    assert box[0].grad_fn is not None


def test_checkpoint_backward_caller_isolation_and_exception_cleanup(monkeypatch):
    """Regression for P1-2: clear ONLY CheckpointFunction.backward's own detached_inputs, never hook leaves."""
    _clear_all_flags(monkeypatch)
    monkeypatch.setenv("MILES_PRE_SLEEP_CKPT_GRAD_CLEAR", "1")
    ckpt_leaves: list[torch.Tensor] = []
    hook_leaves: list[torch.Tensor] = []

    def fake_detach_variable(inputs):
        return tuple(t.detach().requires_grad_(True) for t in inputs)

    class FakeCheckpointFunction:
        @staticmethod
        def backward(ctx, grad_out):
            detached = fake_mod.detach_variable(ctx["inputs"])
            ckpt_leaves.extend(detached)
            if ctx.get("raise_err"):
                raise RuntimeError("injected backward failure")
            # Simulate a backward hook calling detach_variable on an auxiliary leaf tensor
            def user_backward_hook(_grad):
                with torch.enable_grad():
                    aux = fake_mod.detach_variable((torch.tensor([2.0]),))
                    hook_leaves.extend(aux)
                    (aux[0] * 13.0).backward()

            detached[0].register_hook(user_backward_hook)
            y = detached[0] * 3.0 + detached[1] * 5.0
            y.backward(grad_out)
            grads = tuple(inp.grad for inp in detached)
            return (None, None) + grads

    fake_mod = types.SimpleNamespace(
        CheckpointFunction=FakeCheckpointFunction,
        detach_variable=fake_detach_variable,
    )
    assert psc.wrap_checkpoint_function_backward(fake_mod) is True
    assert psc.wrap_checkpoint_function_backward(fake_mod) is False

    a = torch.randn(4, requires_grad=True)
    b = torch.randn(4, requires_grad=True)
    res = fake_mod.CheckpointFunction.backward({"inputs": (a, b)}, torch.ones(4))
    assert res[0] is None and res[1] is None
    assert torch.allclose(res[2], torch.full((4,), 3.0))
    assert torch.allclose(res[3], torch.full((4,), 5.0))
    assert len(ckpt_leaves) == 2 and all(t.grad is None for t in ckpt_leaves)
    # Auxiliary leaf created inside user_backward_hook MUST keep grad == 13.0!
    assert len(hook_leaves) == 1 and float(hook_leaves[0].grad.item()) == pytest.approx(13.0)

    # Exception path must still clear frame stack cleanly
    with pytest.raises(RuntimeError, match="injected backward failure"):
        fake_mod.CheckpointFunction.backward({"inputs": (a, b), "raise_err": True}, torch.ones(4))
    assert psc._get_active_detached_frames() == []


def test_fine_grained_offload_exit_clears_tensor_when_opted_in(monkeypatch):
    _clear_all_flags(monkeypatch)
    monkeypatch.setenv("MILES_PRE_SLEEP_OFFLOAD_EXIT_CLEAR", "1")

    class FakeOffloadInterface:
        def __init__(self, tensor, offload=False):
            self.tensor = tensor
            self.offload = offload

        def __enter__(self):
            return self.tensor

        def __exit__(self, exc_type, exc_val, exc_tb):
            return False

    fake_mod = types.SimpleNamespace(FineGrainedActivationOffloadingInterface=FakeOffloadInterface)
    assert psc.wrap_fine_grained_offload_exit(fake_mod) is True
    assert psc.wrap_fine_grained_offload_exit(fake_mod) is False

    t1 = torch.randn(4, requires_grad=True) * 2.0
    ctx1 = fake_mod.FineGrainedActivationOffloadingInterface(t1, offload=False)
    with ctx1 as val:
        assert val is t1
    assert ctx1.tensor is None

    t2 = torch.randn(4, requires_grad=True) * 2.0
    ctx2 = fake_mod.FineGrainedActivationOffloadingInterface(t2, offload=False)
    with pytest.raises(RuntimeError):
        with ctx2:
            raise RuntimeError("boom")
    assert ctx2.tensor is None


def test_opt_in_gradfn_unlink_detaches_all_containers_and_releases_weakref():
    class InlineHolder:
        def __init__(self, t):
            self.t = t

    class SlottedHolder:
        __slots__ = ("t",)

        def __init__(self, t):
            self.t = t

    Pair = collections.namedtuple("Pair", ["x", "tag"])

    x = torch.randn(4, requires_grad=True)
    # Weakref target anchored via autograd graph (saved inside a custom autograd.Function)
    class SaveAnchor(torch.autograd.Function):
        @staticmethod
        def forward(ctx, inp, anchor_obj):
            ctx.anchor = anchor_obj
            return inp * 2.0

        @staticmethod
        def backward(ctx, g):
            return g * 2.0, None

    class AnchorObj:
        pass

    anchor = AnchorObj()
    anchor_wref = weakref.ref(anchor)

    t_dict = SaveAnchor.apply(x, anchor)
    del anchor
    t_list = x * 3.0
    t_deque = x * 4.0
    t_inline = x * 5.0
    t_slot = x * 6.0
    t_tup = x * 7.0
    t_nt = x * 8.0
    t_cell = x * 9.0
    param = torch.nn.Parameter(torch.randn(4))

    d = {"k": t_dict, "tup": (t_tup, 1), "nt": Pair(t_nt, "ok")}
    lst = [t_list]
    dq = collections.deque([t_deque])
    inline_h = InlineHolder(t_inline)
    slot_h = SlottedHolder(t_slot)
    fn = (lambda val: (lambda: val))(t_cell)

    targets = [t_dict, t_list, t_deque, t_inline, t_slot, t_tup, t_nt, t_cell, param]
    del t_dict, t_list, t_deque, t_inline, t_slot, t_tup, t_nt, t_cell

    rep = psc.scan_and_unlink_grad_fn_tensors(unlink=True, _objects_override=targets, _require_cuda=False)
    targets.clear()
    gc.collect()

    assert rep["found"] == 8
    assert rep["refs_detached"] >= 8
    assert anchor_wref() is None  # Proves autograd graph & ctx.anchor were actually GC'd!
    assert d["k"].grad_fn is None and torch.allclose(d["k"], x.detach() * 2.0)
    assert lst[0].grad_fn is None and torch.allclose(lst[0], x.detach() * 3.0)
    assert dq[0].grad_fn is None and torch.allclose(dq[0], x.detach() * 4.0)
    assert inline_h.t.grad_fn is None and torch.allclose(inline_h.t, x.detach() * 5.0)
    assert slot_h.t.grad_fn is None and torch.allclose(slot_h.t, x.detach() * 6.0)
    assert isinstance(d["tup"], tuple) and d["tup"][0].grad_fn is None and d["tup"][1] == 1
    assert isinstance(d["nt"], Pair) and d["nt"].x.grad_fn is None and d["nt"].tag == "ok"
    assert fn().grad_fn is None and torch.allclose(fn(), x.detach() * 9.0)
    assert isinstance(param, torch.nn.Parameter) and param.requires_grad


def test_cleanup_runtime_caches_resets_lru_and_v41_runtime(monkeypatch):
    @functools.lru_cache(maxsize=1)
    def fake_all_gather(k):
        return k * 2

    fake_all_gather(10)
    assert fake_all_gather.cache_info().currsize == 1
    monkeypatch.setitem(sys.modules, psc.CP_UTILS_MODULE, types.SimpleNamespace(all_gather_cp=fake_all_gather))

    class FakeRuntime:
        def __init__(self):
            self.latent = {20: "x"}
            self.candidates = "big"
            self.reset_calls = 0

        def reset(self):
            self.latent.clear()
            self.candidates = None
            self.reset_calls += 1

    rt = FakeRuntime()
    model = [types.SimpleNamespace(module=types.SimpleNamespace(config=types.SimpleNamespace(v41_runtime=rt)))]
    stats = psc.cleanup_runtime_caches(model)
    assert stats["all_gather_cp_cleared"] is True
    assert fake_all_gather.cache_info().currsize == 0
    assert stats["v41_runtimes_reset"] == 1
    assert rt.reset_calls == 1 and rt.candidates is None and not rt.latent


def test_wrap_diagnostics_warn_on_missing_symbols_and_zero_capture(monkeypatch, caplog):
    """Regression for P1-1: surface loud warnings on symbol mismatch or 0-capture wrapper drift."""
    _clear_all_flags(monkeypatch)
    monkeypatch.setenv("MILES_PRE_SLEEP_CKPT_GRAD_CLEAR", "1")
    caplog.set_level(logging.WARNING, logger=psc.logger.name)

    assert psc.wrap_checkpoint_function_backward(None) is False
    assert psc.wrap_checkpoint_function_backward(types.SimpleNamespace()) is False
    assert psc.wrap_fine_grained_offload_exit(None) is False
    assert psc.wrap_fine_grained_offload_exit(types.SimpleNamespace()) is False
    assert len(caplog.records) == 4

    caplog.clear()

    def fake_detach_variable(inputs):
        return tuple(t.detach().requires_grad_(True) for t in inputs)

    def _forwarded_helper(mod, inputs):
        # Simulates upstream decorator/helper indirection so frame(1).f_code != target_bwd_code
        return mod.detach_variable(inputs)

    class DecoratedCheckpointFunction:
        @staticmethod
        def backward(ctx, grad_out):
            detached = _forwarded_helper(fake_mod, ctx["inputs"])
            return (None, None) + tuple(torch.ones_like(t) for t in detached)

    fake_mod = types.SimpleNamespace(
        CheckpointFunction=DecoratedCheckpointFunction,
        detach_variable=fake_detach_variable,
    )
    assert psc.wrap_checkpoint_function_backward(fake_mod) is True
    assert psc.wrap_checkpoint_function_backward(fake_mod) is False  # idempotent: must stay quiet
    assert len(caplog.records) == 0

    a = torch.randn(4, requires_grad=True)
    fake_mod.CheckpointFunction.backward({"inputs": (a,)}, torch.ones(4))
    assert len(caplog.records) == 1
    assert "captured 0 detach_variable calls" in caplog.records[0].getMessage()
    # One-time warning: second call must not spam
    fake_mod.CheckpointFunction.backward({"inputs": (a,)}, torch.ones(4))
    assert len(caplog.records) == 1


def test_checkpoint_backward_exception_traceback_does_not_pin_detached_leaf(monkeypatch):
    """Regression for P2-1: retained exception traceback must not pin temporary detached leaf."""
    _clear_all_flags(monkeypatch)
    monkeypatch.setenv("MILES_PRE_SLEEP_CKPT_GRAD_CLEAR", "1")
    wref_box: list[weakref.ref] = []

    def fake_detach_variable(inputs):
        return tuple(t.detach().requires_grad_(True) for t in inputs)

    class FailingCheckpointFunction:
        @staticmethod
        def backward(ctx, grad_out):
            detached = fake_mod.detach_variable(ctx["inputs"])
            wref_box.append(weakref.ref(detached[0]))
            del detached  # drop orig_backward local so only _wrapped_backward could pin it
            raise RuntimeError("boom after detach")

    fake_mod = types.SimpleNamespace(
        CheckpointFunction=FailingCheckpointFunction,
        detach_variable=fake_detach_variable,
    )
    assert psc.wrap_checkpoint_function_backward(fake_mod) is True

    a = torch.randn(4, requires_grad=True)
    retained_exc = None
    try:
        fake_mod.CheckpointFunction.backward({"inputs": (a,)}, torch.ones(4))
    except RuntimeError as exc:
        retained_exc = exc  # intentionally keep exception & __traceback__ alive!

    assert retained_exc is not None
    gc.collect()
    assert len(wref_box) == 1
    assert wref_box[0]() is None  # proves _wrapped_backward finally cleared frame & locals
    assert retained_exc is not None
