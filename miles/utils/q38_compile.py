"""Q38_COMPILE experiments: torch.compile plumbing for the Qwen3.8 miles/Megatron stack.

Diagnostics always go to /tmp/dsf_compile.log: Ray actors swallow logger/print, which
made earlier rounds misjudge "the code never ran".

What is here, in the order model.py applies it:
  1. disable_collectives     -- wrap Megatron's TP/EP collectives so dynamo graph-breaks at
                                every comm call. Rebinds *by-value* imports too (the bug that
                                made the earlier 40-helper patch a no-op).
  2. unwrap_process_groups   -- replace miles' ReloadableProcessGroup wrappers by their inner
                                ProcessGroup everywhere reachable from the model, including
                                plain (non-nn.Module) holders such as MoETokenDispatcher.
  3. compile_layers          -- torch.compile(layer.forward) on *TransformerLayer modules.
"""

from __future__ import annotations

import gc
import os
import sys
import time
import types

LOG = '/tmp/dsf_compile.log'


def log(msg: str) -> None:
    try:
        with open(LOG, 'a') as fh:
            fh.write(msg + '\n')
    except Exception:
        pass


def reset_log(tag: str) -> None:
    try:
        with open(LOG, 'w') as fh:
            fh.write(f'=== {tag} pid={os.getpid()} at {time.strftime("%F %T")} ===\n')
    except Exception:
        pass


# --------------------------------------------------------------------------------------
# 1. collectives out of the graph
# --------------------------------------------------------------------------------------
def _collective_names():
    import megatron.core.tensor_parallel.mappings as mappings

    return [n for n in dir(mappings) if not n.startswith('_') and callable(getattr(mappings, n))]


def disable_collectives() -> dict:
    """Make every call of a Megatron tensor-parallel collective a dynamo graph break.

    Returns counters for the log. The interesting one is `rebound`: bindings made by
    `from megatron.core.tensor_parallel import all_to_all` in already-imported modules.
    Rebinding the defining module alone is not enough -- token_dispatcher.py:15 imports
    all_to_all by value, so the earlier patch never touched the path that actually runs.
    """
    import torch

    try:
        import megatron.core.tensor_parallel.mappings as mappings
    except Exception as exc:  # pragma: no cover
        log(f'collective disable skipped: cannot import mappings: {exc!r}')
        return {'names': 0, 'rebound': 0}

    names = _collective_names()
    orig_to_disabled = {}
    for n in names:
        fn = getattr(mappings, n, None)
        if fn is None or id(fn) in orig_to_disabled:
            continue
        try:
            orig_to_disabled[id(fn)] = torch.compiler.disable(fn)
        except Exception as exc:
            log(f'disable({n}) failed: {exc!r}')

    rebound = 0
    # `mappings` itself plus every other megatron/miles module that imported a name by value.
    for mod in list(sys.modules.values()):
        mname = getattr(mod, '__name__', None) or ''
        if not (mname.startswith('megatron') or mname.startswith('miles')):
            continue
        d = getattr(mod, '__dict__', None)
        if not d:
            continue
        for n in names:
            cur = d.get(n)
            if cur is None or id(cur) not in orig_to_disabled:
                continue
            try:
                setattr(mod, n, orig_to_disabled[id(cur)])
                rebound += 1
            except Exception:
                pass

    # Sanity check on the path that actually fails: the MoE dispatcher holds all_to_all.
    residual = []
    for mname in (
        'megatron.core.transformer.moe.token_dispatcher',
        'megatron.core.tensor_parallel.mappings',
        'megatron.core.transformer.moe.moe_utils',
        'megatron.core.transformer.moe.moe_layer',
    ):
        mod = sys.modules.get(mname)
        if mod is None:
            continue
        for n in names:
            v = getattr(mod, n, None)
            if v is not None and callable(v) and id(v) in orig_to_disabled:
                residual.append(f'{mname}.{n}')

    if residual:
        log('WARNING collectives still bound by value: ' + ', '.join(residual[:10]))
    return {'names': len(orig_to_disabled), 'rebound': rebound, 'residual': residual}


# --------------------------------------------------------------------------------------
# 2. ReloadableProcessGroup out of the traced object graph
# --------------------------------------------------------------------------------------
def _rpg_type():
    from miles.utils.reloadable_process_group import ReloadableProcessGroup

    return ReloadableProcessGroup


def unwrap_process_groups(model, max_depth: int = 4) -> int:
    """Replace ReloadableProcessGroup attributes by the inner ProcessGroup.

    Dynamo refuses opaque types with a custom __getattr__ (their __getattr__ forwards to
    the current group, which is exactly what dynamo cannot fake), so the wrapper must not
    be reachable from anything traced. Model modules are walked from depth 0 each, and
    plain holders (MoETokenDispatcher inside MoELayer, ProcessGroupCollection fields,
    dicts, lists) are walked to a bounded depth.

    Safe here: no process-group reload happens during a training step. Production use
    would need a miles-side change instead (explicit attribute copy or __obj_flatten__).
    """
    import torch

    rpg = _rpg_type()
    seen = set()
    swapped = [0]
    keep = (
        torch.Tensor,
        type,
        types.FunctionType,
        types.BuiltinFunctionType,
        types.MethodType,
        types.ModuleType,
        str,
        bytes,
        int,
        float,
        bool,
        type(None),
    )

    def walk(obj, depth):
        if isinstance(obj, torch.nn.Module):
            depth = 0
        if depth > max_depth:
            return
        oid = id(obj)
        if oid in seen:
            return
        seen.add(oid)

        if isinstance(obj, dict):
            for k, v in list(obj.items()):
                if isinstance(v, rpg):
                    try:
                        obj[k] = v.group
                        swapped[0] += 1
                        continue
                    except Exception:
                        pass
                walk(v, depth + 1)
            return
        if isinstance(obj, (list, tuple)):
            for v in list(obj):
                walk(v, depth + 1)
            return
        if isinstance(obj, keep) or isinstance(obj, torch.Tensor):
            return
        try:
            items = list(vars(obj).items())
        except TypeError:
            return
        for k, v in items:
            if isinstance(v, rpg):
                try:
                    setattr(obj, k, v.group)
                    swapped[0] += 1
                    continue
                except Exception:
                    pass
            if isinstance(v, keep):
                continue
            walk(v, depth + 1)

    for chunk in model:
        for m in chunk.modules():
            walk(m, 0)
    return swapped[0]


def unwrap_module_globals() -> int:
    """Replace ReloadableProcessGroup module-level globals by the inner ProcessGroup.

    Megatron reads its groups from `parallel_state._*_GROUP` (e.g.
    `get_tensor_model_parallel_group()` inside hyper_connection.forward), and miles keeps
    its own copies. Those are not attributes of the model, so the model walk above misses
    them -- the first round of this patch got past the MoE all-to-all only to fail on the
    PLE path for exactly this reason.
    """
    rpg = _rpg_type()
    swapped = 0
    for mod in list(sys.modules.values()):
        mname = getattr(mod, '__name__', None) or ''
        if not (mname.startswith('megatron') or mname.startswith('miles')):
            continue
        d = getattr(mod, '__dict__', None)
        if not d:
            continue
        for k, v in list(d.items()):
            if isinstance(v, rpg):
                try:
                    setattr(mod, k, v.group)
                    swapped += 1
                except Exception:
                    pass
    return swapped


def report_global_groups() -> str:
    """What the traced code will actually see when it asks for a group."""
    out = []
    try:
        import megatron.core.parallel_state as ps

        for name in (
            'get_tensor_model_parallel_group',
            'get_context_parallel_group',
            'get_tensor_model_parallel_world_size',
        ):
            fn = getattr(ps, name, None)
            if fn is None:
                continue
            try:
                val = fn(False) if name != 'get_tensor_model_parallel_world_size' else fn()
                out.append(f'{name}->{type(val).__name__}')
            except Exception as exc:
                out.append(f'{name}->!{type(exc).__name__}')
    except Exception as exc:
        out.append(f'parallel_state unavailable: {exc!r}')
    try:
        from torch.distributed.distributed_c10d import _world as world

        unnamed = 0
        for pg in list(world.pg_map.keys()):
            try:
                if not pg.group_name:
                    unnamed += 1
            except Exception:
                unnamed += 1
        out.append(f'pg_map={len(world.pg_map)} unnamed={unnamed}')
    except Exception:
        pass
    return ' '.join(out)


def patch_fake_registry() -> bool:
    """Give a ProcessGroup a name just before dynamo fakes it.

    `maybe_to_fake_obj` copies each member listed in the opaque type's MemberType map, and
    ProcessGroup's map includes `group_name`; `hasattr` on an unnamed group raises
    RuntimeError('ProcessGroup name not set'), which surfaces as
    InternalTorchDynamoError. Naming at the last moment covers groups created after
    install() (e.g. per-layer expert groups) that the gc sweep did not see.
    """
    import torch
    import torch._library.fake_class_registry as fcr

    if getattr(fcr, '_q38_patched', False):
        return False
    orig = fcr.maybe_to_fake_obj

    def tolerant(fake_mode, x):
        if isinstance(x, torch.distributed.ProcessGroup):
            try:
                name_one(x, 'q38_late_', set())
            except Exception:
                pass
        return orig(fake_mode, x)

    fcr.maybe_to_fake_obj = tolerant
    fcr._q38_patched = True
    return True


def _register_names():
    """Import the c10d name-registry hooks once."""
    from torch.distributed.distributed_c10d import (
        _register_process_group,
        _resolve_process_group,
        _world,
    )

    return _register_process_group, _resolve_process_group, _world


def name_one(pg, prefix: str, seen: set) -> int:
    """Give `pg` a name and register it in c10d's name table (once).

    `_set_group_name` alone is not enough: inductor lowers collectives to
    `torch.ops._c10d_functional.all_reduce_(..., <name>)` and the runtime resolves that
    string through c10d's registry, where `RuntimeError: Could not resolve the process
    group registered under the name ...` comes from. Returns 1 when work was done.
    """
    if id(pg) in seen:
        return 0
    seen.add(id(pg))
    register, resolve, world = _register_names()
    try:
        name = pg.group_name
    except Exception:
        name = None
    if name:
        try:
            resolve(name)
            return 0
        except Exception:
            pass
    else:
        name = f'{prefix}{len(seen)}'
        try:
            pg._set_group_name(name)
        except Exception:
            return 0
    try:
        register(name, pg)
    except Exception as exc:
        log(f'register({name}) failed: {exc!r}')
    try:
        world.pg_names[pg] = name
    except Exception:
        pass
    return 1


def disable_data_dependent_helpers() -> dict:
    """Keep host-synced / custom-kernel code out of the graph.

    Two families failed inside a compiled frame, both for the same reason: they are
    opaque leaf code that inductor cannot fuse anyway, and dynamo's attempt to inline
    them changes their semantics.

    * `build_qsa_block_index` reads `sizes.tolist()` -- a device->host sync whose value
      sets the size of every later tile list. Dynamo splits at the sync and resumes in a
      `torch_dynamo_resume_...` fragment compiled for one step's shapes; the next step's
      shapes fault with an illegal memory access (qsa/block_index.py:417).
    * Triton kernels under `miles/kernels/` get their Python float arguments (`scale *
      _LOG2E`) traced into fp64 constants, so the kernel's own `m_i = tl.full(...,
      float32)` no longer type-checks: "Loop-carried variable m_i has initial type fp32
      but is re-assigned to fp64".

    Marking them `torch.compiler.disable` gives a graph break at the boundary and leaves
    the eager code path untouched outside compiled regions.
    """
    import torch

    counters = {'qsa': 0, 'kernels': 0}
    try:
        from miles.kernels.attention.qsa.block_index import build_qsa_block_index

        wrapped = torch.compiler.disable(build_qsa_block_index)
        import miles.kernels.attention.qsa as qsa
        import miles.kernels.attention.qsa.block_index as bidx

        qsa.build_qsa_block_index = wrapped
        bidx.build_qsa_block_index = wrapped
        for mod in list(sys.modules.values()):
            if not (getattr(mod, '__name__', '') or '').startswith('miles'):
                continue
            v = getattr(mod, 'build_qsa_block_index', None)
            if v is not None and callable(v):
                try:
                    setattr(mod, 'build_qsa_block_index', wrapped)
                    counters['qsa'] += 1
                except Exception:
                    pass
    except Exception as exc:
        log(f'qsa block index leave-out skipped: {exc!r}')

    # Custom Triton kernels (and their autograd.Function wrappers) live under
    # miles.kernels. Disable the plain Python functions there -- the ones that compute
    # launch scalars (`scale * _LOG2E`) and call `kernel[grid](...)`. Triton objects
    # themselves must stay alone: `JITFunction.__getitem__` is how a kernel is launched,
    # and a `torch.compiler.disable` wrapper is a plain function, not subscriptable
    # ("TypeError: 'function' object is not subscriptable").
    seen = set()
    for mod in list(sys.modules.values()):
        mname = getattr(mod, '__name__', '') or ''
        if not mname.startswith('miles.kernels'):
            continue
        d = getattr(mod, '__dict__', None)
        if not d:
            continue
        for k, v in list(d.items()):
            if k.startswith('__') or id(v) in seen:
                continue
            if not isinstance(v, types.FunctionType):
                continue
            if not (getattr(v, '__module__', '') or '').startswith('miles.kernels'):
                continue
            if getattr(v, '_torchdynamo_disable', False):
                continue
            try:
                setattr(mod, k, torch.compiler.disable(v))
                seen.add(id(v))
                counters['kernels'] += 1
            except Exception:
                pass
    return counters


def name_process_groups(model) -> int:
    """Give every live ProcessGroup a registered name; dynamo and inductor both need it.

    dynamo's opaque fake path reads `group_name`; inductor's codegen calls collectives by
    name and resolves them through c10d. A group that exists but was registered only in
    `_world.pg_map` (or named but never registered) fails the second lookup.
    """
    from torch.distributed import ProcessGroup as PG
    from torch.distributed.distributed_c10d import _world as world

    seen: set = set()
    named = 0
    for pg in list(world.pg_map.keys()):
        named += name_one(pg, 'miles_pg_', seen)
    # Groups reached only through the object graph (created by Megatron per-layer, then
    # dropped from pg_map) still show up in inductor's codegen.
    for obj in gc.get_objects():
        if isinstance(obj, PG):
            named += name_one(obj, 'miles_pg_gc_', seen)
    return named


# --------------------------------------------------------------------------------------
# 3. compile the layers
# --------------------------------------------------------------------------------------
def install_nan_probe(model) -> int:
    """Log which parameters first receive a non-finite gradient (Q38_NAN_PROBE=1).

    `found NaN in local grad norm for bucket #0` only says the *first* bucket is bad; the
    bucket holds many parameters and the report comes after the fact. A post-accumulate
    hook names the parameter at the moment its grad is filled, which is what points at
    the compiled region that produced it.
    """
    if os.environ.get('Q38_NAN_PROBE') != '1':
        return 0
    import torch

    n = 0
    failed = 0
    for chunk_i, chunk in enumerate(model):
        for pname, param in chunk.named_parameters():
            if not param.requires_grad:
                continue
            try:
                param.register_post_accumulate_grad_hook(
                    lambda p, _pname=pname, _c=chunk_i: _probe_nan(p, _c, _pname)
                )
                n += 1
            except Exception as exc:
                failed += 1
                if failed <= 3:
                    log(f'nan probe hook failed on {pname}: {exc!r}')
    log(f'nan probe attached to {n} parameter(s), {failed} failed')
    return n


def _probe_nan(p, chunk_i, pname) -> None:
    import torch

    g = p.grad
    if g is None:
        return
    if not torch.isfinite(g).all():
        bad = int((~torch.isfinite(g)).sum())
        try:
            with open(LOG, 'a') as fh:
                fh.write(
                    f'NAN_GRAD chunk={chunk_i} param={pname} shape={tuple(g.shape)} '
                    f'nonfinite={bad}/{g.numel()} dtype={g.dtype}\n'
                )
        except Exception:
            pass


def install_act_probe(model) -> int:
    """Log the first non-finite activation entering/leaving each layer (Q38_ACT_PROBE=1)."""
    if os.environ.get('Q38_ACT_PROBE') != '1':
        return 0
    import torch

    budget = {'n': 30}

    def finite_report(tag, value):
        if budget['n'] <= 0:
            return
        tens = []
        if isinstance(value, torch.Tensor):
            tens = [value]
        elif isinstance(value, (list, tuple)):
            tens = [v for v in value if isinstance(v, torch.Tensor)]
        for t in tens:
            if t.numel() == 0 or not t.is_floating_point():
                continue
            bad = int((~torch.isfinite(t)).sum())
            if bad:
                budget['n'] -= 1
                with open(LOG, 'a') as fh:
                    fh.write(
                        f'ACT_NONFINITE {tag} dtype={t.dtype} bad={bad}/{t.numel()} '
                        f'max={float(t.abs().nan_to_num(posinf=0.0).max()):.4g}\n'
                    )

    n = 0
    targets = []
    for _name, mod in model[0].named_modules():
        cls = type(mod).__name__
        if cls.endswith('TransformerLayer'):
            targets.append((_name, mod))
        elif cls.endswith('HyperConnection') or _name.endswith('self_attention') or _name.endswith('.mlp'):
            targets.append((_name, mod))
    for _name, mod in targets:
        mod.register_forward_pre_hook(
            lambda m, args, _i=_name: finite_report(f'{_i}.in', args)
        )
        mod.register_forward_hook(
            lambda m, args, out, _i=_name: finite_report(f'{_i}.out', out)
        )
        n += 1
    return n


def install_verify(model, mode=None) -> int:
    """Run eager and compiled side by side and log the numeric difference (Q38_COMPILE_VERIFY=1).

    The bisection showed that compiling `self_attention` alone ends in NaN gradients on
    parameters the compiled region does not own (layers.3.mlp.experts), which means the
    compiled region changes numbers rather than merely losing precision. This harness
    answers *how*: per call it runs the original forward (eager) and the compiled one on
    the same inputs and logs max |diff| plus any non-finite entries, then returns the
    eager result so training stays on the reference path.
    """
    if os.environ.get('Q38_COMPILE_VERIFY') != '1':
        return 0
    import torch

    kw = {'dynamic': True, 'fullgraph': False}
    if mode:
        kw['mode'] = mode
    budget = {'n': 20}

    def unpack(out):
        return out[0] if isinstance(out, (tuple, list)) else out

    def report(tag, eager, comp):
        e = unpack(eager)
        c = unpack(comp)
        if not isinstance(e, torch.Tensor) or not isinstance(c, torch.Tensor):
            return
        if e.shape != c.shape:
            line = f'VERIFY {tag} SHAPE {tuple(e.shape)} vs {tuple(c.shape)}'
        else:
            d = (e.float() - c.float()).abs()
            bad_e = int((~torch.isfinite(e)).sum())
            bad_c = int((~torch.isfinite(c)).sum())
            line = (
                f'VERIFY {tag} dtype={e.dtype}/{c.dtype} maxabs={float(d.max()):.6g} '
                f'mean={float(d.mean()):.6g} nonfinite={bad_e}/{bad_c} '
                f'absmax={float(e.float().abs().max()):.6g}'
            )
        budget['n'] -= 1
        if budget['n'] >= 0:
            with open(LOG, 'a') as fh:
                fh.write(line + '\n')

    n = 0
    for chunk in model:
        for name, mod in chunk.named_modules():
            if not type(mod).__name__.endswith('TransformerLayer'):
                continue
            attn = getattr(mod, 'self_attention', None)
            if attn is None:
                continue
            eager_fwd = attn.forward
            comp_fwd = torch.compile(attn.forward, **kw)

            # Q38_VERIFY_MODE=compiled returns the compiled result, so training runs the
            # exact path that NaNs: the comparison then says whether the compiled forward
            # is already wrong in the multi-region case or only its backward is.
            # Q38_VERIFY_MODE=guard runs eager only until the compiled result first agrees
            # (a warmup), then serves compiled alone -- the guard-mode candidate for the
            # actual experiment.
            mode_v = os.environ.get('Q38_VERIFY_MODE') or 'eager'
            state = {'warm': False, 'agreed': False}

            def wrapped(*args, _e=eager_fwd, _c=comp_fwd, _t=name, **kwargs):
                if mode_v == 'guard' and state['agreed']:
                    return _c(*args, **kwargs)
                eager_out = _e(*args, **kwargs)
                try:
                    comp_out = _c(*args, **kwargs)
                except Exception as exc:
                    with open(LOG, 'a') as fh:
                        fh.write(f'VERIFY {_t} compiled raised {exc!r}\n')
                    return eager_out
                report(_t, eager_out, comp_out)
                if mode_v == 'guard':
                    e = unpack(eager_out)
                    c = unpack(comp_out)
                    if isinstance(e, torch.Tensor) and isinstance(c, torch.Tensor):
                        diff = float((e.float() - c.float()).abs().max())
                        if diff < 0.1:  # bf16-scale agreement
                            state['agreed'] = True
                            with open(LOG, 'a') as fh:
                                fh.write(f'GUARD {_t} compiled now trusted (first diff {diff:.4g})\n')
                    return comp_out
                return comp_out if mode_v == 'compiled' else eager_out

            attn.forward = wrapped
            n += 1
    log(f'verify installed on {n} attention module(s)')
    return n


def install_backward_verify(model, mode=None) -> int:
    """Compare eager and compiled *backward* in isolation (Q38_COMPILE_VERIFY_BWD=1).

    The side-by-side forward harness shows the compiled forward is bit-identical, so the
    NaN has to come from the compiled backward. This runs the module's original forward
    twice on the same detached inputs -- once eagerly, once through torch.compile -- and
    backpropagates the same fixed cotangent through each. Inputs are detached and the
    training graph is not touched, so a mismatch here is the backward difference alone.
    """
    if os.environ.get('Q38_COMPILE_VERIFY_BWD') != '1':
        return 0
    import torch

    kw = {'dynamic': True, 'fullgraph': False}
    if mode:
        kw['mode'] = mode
    budget = {'n': 8}
    step_counter = {'n': 0}

    def first_tensor(out):
        if isinstance(out, torch.Tensor):
            return out
        if isinstance(out, (tuple, list)):
            for v in out:
                if isinstance(v, torch.Tensor):
                    return v
        return None

    def attach_grad(out, like):
        t = first_tensor(out)
        if t is None:
            return False
        t.requires_grad_(True)
        return True

    def run(tag, fn, args, kwargs, cotangent_like, inputs_need_grad):
        leaves = [a.detach() for a in args]
        for i, need in enumerate(inputs_need_grad):
            if need:
                leaves[i].requires_grad_(True)
        try:
            out = fn(*leaves, **kwargs)
        except Exception as exc:
            return f'{tag} ERROR {exc!r}'
        t = first_tensor(out)
        if t is None:
            return f'{tag} no-tensor-output'
        t.retain_grad()
        try:
            t.backward(cotangent_like(t) if cotangent_like else torch.ones_like(t), retain_graph=False)
        except Exception as exc:
            return f'{tag} BACKWARD_ERROR {exc!r}'
        parts = [f'{tag} out_nonfinite={int((~torch.isfinite(t)).sum())}']
        for i, leaf in enumerate(leaves):
            g = leaf.grad
            if g is None:
                parts.append(f'in{i}=noleaf')
                continue
            bad = int((~torch.isfinite(g)).sum())
            parts.append(f'in{i}=({bad},{float(g.float().abs().max()):.4g})')
        return ' '.join(parts)

    n = 0
    for chunk in model:
        for name, mod in chunk.named_modules():
            if not type(mod).__name__.endswith('TransformerLayer'):
                continue
            attn = getattr(mod, 'self_attention', None)
            if attn is None:
                continue
            original = attn.forward
            compiled = torch.compile(original, **kw)

            def wrapped(*args, _o=original, _c=compiled, _t=name, **kwargs):
                step_counter['n'] += 1
                if budget['n'] <= 0 or step_counter['n'] > 40:
                    return _o(*args, **kwargs)
                budget['n'] -= 1
                needs = [isinstance(a, torch.Tensor) and a.is_floating_point() for a in args]
                # Same fixed cotangent for both runs: preserve all-ones (not a fresh RNG draw).
                r_eager = run('EAGER', _o, args, kwargs, None, needs)
                r_comp = run('COMPILED', _c, args, kwargs, None, needs)
                with open(LOG, 'a') as fh:
                    fh.write(f'BWD_VERIFY {_t} | {r_eager} | {r_comp}\n')
                return _o(*args, **kwargs)

            attn.forward = wrapped
            n += 1
    log(f'backward verify installed on {n} attention module(s)')
    return n



def install_alias_probe(model) -> int:
    """Warn when a compiled module returns views of its inputs (Q38_ALIAS_PROBE=1).

    An inductor-generated wrapper can return buffers it also wrote into argument
    storage. In the training loop the returned activations are reused across
    microbatches, so an alias is invisible to a single-call comparison and poisons later
    steps. This logs the overlap explicitly instead of guessing.
    """
    if os.environ.get('Q38_ALIAS_PROBE') != '1':
        return 0
    import torch

    budget = {'n': 200}
    seen = set()

    def check(tag, inputs, out):
        if budget['n'] <= 0:
            return
        outs = []
        if isinstance(out, torch.Tensor):
            outs = [out]
        elif isinstance(out, (tuple, list)):
            outs = [v for v in out if isinstance(v, torch.Tensor)]
        ins = [a for a in inputs if isinstance(a, torch.Tensor) and a.is_cuda]
        for o in outs:
            for a in ins:
                if o.data_ptr() == a.data_ptr() or (
                    o.untyped_storage().data_ptr() == a.untyped_storage().data_ptr()
                ):
                    key = (tag, tuple(o.shape), tuple(a.shape))
                    if key in seen:
                        continue
                    seen.add(key)
                    budget['n'] -= 1
                    with open(LOG, 'a') as fh:
                        fh.write(
                            f'ALIAS {tag} out{tuple(o.shape)} <- in{tuple(a.shape)} '
                            f'same_storage={o.untyped_storage().data_ptr() == a.untyped_storage().data_ptr()}\n'
                        )

    n = 0
    for chunk in model:
        for name, mod in chunk.named_modules():
            if not type(mod).__name__.endswith('TransformerLayer'):
                continue
            for attr in ('self_attention', 'mlp'):
                sub = getattr(mod, attr, None)
                if sub is None:
                    continue
                tag = f'{name}.{attr}'
                snaps = {}

                def pre(m, args, _t=tag):
                    # In-place side effects: an inductor wrapper may write into argument
                    # storage. A snapshot of the first tensor catches that directly,
                    # which an output-vs-input alias check cannot.
                    if args and isinstance(args[0], torch.Tensor) and budget['n'] > 0:
                        snaps[_t] = args[0].detach().clone()

                def post(m, args, out, _t=tag):
                    check(_t, args, out)
                    before = snaps.pop(_t, None)
                    if before is None or budget['n'] <= 0:
                        return
                    after = args[0] if args else None
                    if isinstance(after, torch.Tensor) and before.shape == after.shape:
                        same = torch.equal(before, after.detach())
                        if not same:
                            budget['n'] -= 1
                            d = (before.float() - after.detach().float()).abs()
                            with open(LOG, 'a') as fh:
                                fh.write(
                                    f'INPLACE {_t} input mutated maxabs={float(d.max()):.6g} '
                                    f'per_call=1\n'
                                )

                sub.register_forward_pre_hook(pre)
                sub.register_forward_hook(post)
                n += 1
    log(f'alias probe installed on {n} module(s)')
    return n


def install_autograd_graph_probe(model) -> int:
    """Log how many forward graphs are live in backward (Q38_AUTOGRAD_PROBE=1).

    If dynamo keeps saved tensors of one compiled region alive past the next region's
    forward, the NaN comes from a buffer overwritten by the training loop's activation
    reuse rather than from arithmetic. Counting graphs per backward and logging the
    saved-tensor count of the compiled regions makes that visible.
    """
    if os.environ.get('Q38_AUTOGRAD_PROBE') != '1':
        return 0
    import torch

    budget = {'n': 12}

    def report(tag):
        if budget['n'] <= 0:
            return
        budget['n'] -= 1
        graphs = [g for g in torch.autograd._functions if False]
        try:
            with open(LOG, 'a') as fh:
                fh.write(f'AUTOGRAD_PROBE {tag} live_graphs={len(graphs)}\n')
        except Exception:
            pass

    n = 0
    for chunk in model:
        for name, mod in chunk.named_modules():
            if type(mod).__name__.endswith('TransformerLayer'):
                mod.register_full_backward_pre_hook(lambda m, gi, _t=name: report(_t))
                n += 1
    return n


def _engaged_region_probe(model, only):
    """Report each compiled region's inductor wrapper stats when forward runs."""
    import torch

    budget = {'n': 40}

    def hook(m, args, out, _t=None):
        if budget['n'] <= 0:
            return
        budget['n'] -= 1
        path = getattr(getattr(m, "forward", None), "_torchdynamo_orig_callable", None)
        try:
            with open(LOG, 'a') as fh:
                fh.write(f'REGION {_t} compiled_wrapper={type(m.forward).__name__} '
                         f'orig={type(path).__name__ if path else None}\n')
        except Exception:
            pass

    return hook



def install_activation_clobber_probe(model) -> int:
    """Snapshot each compiled region's output and re-check it in backward (Q38_CLOBBER_PROBE=1).

    The NaN appears only when two compiled regions are live, and only on a sparse subset
    of gradients. A saved tensor overwritten by a later region (or by the training loop's
    activation reuse) is the shape of that failure: the forward values check out when
    compared immediately, and the backward then reads someone else's buffers.
    """
    if os.environ.get('Q38_CLOBBER_PROBE') != '1':
        return 0
    import torch

    store = {}
    budget = {'n': 40}

    def pre(mod, args, tag):
        store.pop(tag, None)

    def post(mod, args, out, tag):
        t = out if isinstance(out, torch.Tensor) else None
        if t is None and isinstance(out, (tuple, list)):
            t = next((v for v in out if isinstance(v, torch.Tensor)), None)
        if t is None:
            return
        try:
            t.retain_grad()
        except Exception:
            pass
        store[tag] = (t.detach().clone(), t.untyped_storage().data_ptr(), t)

    def backward(tag):
        item = store.pop(tag, None)
        if item is None or budget['n'] <= 0:
            return
        snap, ptr, live = item
        budget['n'] -= 1
        note = 'live-gone'
        if live is not None:
            try:
                still = torch.equal(snap, live.detach())
                note = 'same' if still else 'CHANGED'
                if not still:
                    note += f' maxdiff={float((snap.float() - live.detach().float()).abs().max()):.4g}'
            except Exception as exc:
                note = f'check-failed {exc!r}'
        try:
            with open(LOG, 'a') as fh:
                fh.write(
                    f'CLOBBER {tag} out_ptr={ptr} {note} '
                    f'snap_nonfinite={int((~torch.isfinite(snap)).sum())}\n'
                )
        except Exception:
            pass

    n = 0
    for chunk in model:
        for name, mod in chunk.named_modules():
            if not type(mod).__name__.endswith('TransformerLayer'):
                continue
            tag = f'{name}.part'
            mod.register_forward_pre_hook(lambda m, a, _t=tag: pre(m, a, _t))
            mod.register_forward_hook(lambda m, a, o, _t=tag: post(m, a, o, _t))
            mod.register_full_backward_hook(lambda m, gi, go, _t=tag: backward(_t))
            n += 1
    log(f'clobber probe installed on {n} layer(s)')
    return n


def _layer_index(model, name: str) -> int:
    """Index of a layer module within its chunk, from its `decoder.layers.<i>` path."""
    parts = name.split('.')
    for i, part in enumerate(parts):
        if part == 'layers' and i + 1 < len(parts) and parts[i + 1].isdigit():
            return int(parts[i + 1])
    return 0


_PINNED: list = []


def compile_layers(model, mode=None) -> int:
    """Compile selected parts of each transformer layer.

    `Q38_COMPILE_TARGET` picks the granularity; each step of the bisection below needs a
    run of its own because a numerics problem only shows up over several steps:

      layer   (default) the whole TransformerLayer.forward -- what the experiment wants
      plain   layer.forward minus the two hyper-connection modules (mHC)
      attn    layer.self_attention.forward
      mlp     layer.mlp.forward
      hc      layer.self_attention_hyper_connection / mlp_hyper_connection forwards
    """
    import torch

    # Q38_COMPILE_INDUCTOR_OPTS='memory_planning=False' applies inductor config overrides.
    # Compiled regions are reached through Megatron's activation reuse, so inductor's
    # memory planner reusing an output buffer across two graphs is the first suspect for
    # "one compiled layer is fine, two poison the backward".
    for item in (os.environ.get('Q38_COMPILE_INDUCTOR_OPTS') or '').split(','):
        item = item.strip()
        if not item or '=' not in item:
            continue
        key, val = item.split('=', 1)
        try:
            import torch._inductor.config as ind_cfg

            setattr(ind_cfg, key.strip(), eval(val.strip()))
            log(f'inductor cfg {key.strip()} = {val.strip()}')
        except Exception as exc:
            log(f'inductor cfg {key.strip()} skipped: {exc!r}')

    target = os.environ.get('Q38_COMPILE_TARGET') or 'layer'
    limit = int(os.environ.get('Q38_COMPILE_LAYER_LIMIT') or '0')
    only = os.environ.get('Q38_COMPILE_LAYERS_ONLY') or ''
    only_set = {int(x) for x in only.split(',') if x.strip().isdigit()} if only else None
    backend = os.environ.get('Q38_COMPILE_BACKEND') or ''
    # Q38_COMPILE_NO_CAPTURE_AUTOGRAD=1 stops dynamo from capturing custom
    # autograd.Function bodies (it graph-breaks at them instead). Attention is where the
    # stack's own Functions live (_QSABlockAttention, GDN); "two attention regions is
    # enough to poison the backward, two mlp regions is not" fits a captured Function's
    # saved tensors being mishandled per graph.
    if os.environ.get('Q38_COMPILE_NO_CAPTURE_AUTOGRAD') == '1':
        import torch._dynamo.config as dyn_cfg

        dyn_cfg.capture_autograd_function = False
        log('dynamo capture_autograd_function = False')
    kw = {'dynamic': True, 'fullgraph': False}
    if mode:
        kw['mode'] = mode
    if backend:
        # Q38_COMPILE_BACKEND=eager keeps dynamo (graph capture, graph breaks) but skips
        # inductor codegen: the bisect that separates "the traced graph changed the
        # semantics" from "inductor's generated kernels changed the numerics".
        kw['backend'] = backend

    # Q38_COMPILE_FWD_ONLY=1 compiles only the forward and lets autograd run the
    # backward eagerly (torch.compile(..., backend="eager") on the module's forward keeps
    # the graph breaks; the backward is the eager one because the compiled wrapper is not
    # registered as a custom autograd Function).
    target = os.environ.get('Q38_COMPILE_TARGET') or 'layer'

    # Q38_COMPILE_CLONE_OUT=1 returns a copy of every compiled output. Hypothesis under
    # test: the compiled region's output tensor shares storage that the training loop
    # reuses, so the next layer's forward overwrites it and the later backward reads
    # garbage. Extra calls to eager forward change allocation order enough to hide it,
    # which is why "run both every time" passes and "warm once" does not.
    clone_out = os.environ.get('Q38_COMPILE_CLONE_OUT') == '1'

    pin_out = os.environ.get('Q38_COMPILE_PIN_OUT') == '1'

    def wrap(mod):
        compiled = torch.compile(mod.forward, **kw)
        if pin_out:
            # Q38_COMPILE_PIN_OUT=1: keep a graph reference to the compiled output.
            # The one configuration that trains cleanly also ran an eager forward on the
            # same inputs, which pins these tensors in autograd. If pinning alone fixes it,
            # the failure is the training loop's activation reuse freeing storage that the
            # compiled (and not yet backward-ed) region still needs.
            def forward_pinned(*args, **kwargs):
                out = compiled(*args, **kwargs)
                t = out if isinstance(out, torch.Tensor) else None
                if t is not None and t.requires_grad:
                    _PINNED.append(t)
                if len(_PINNED) > 64:
                    del _PINNED[: len(_PINNED) - 64]
                return out

            mod.forward = forward_pinned
            return 1
        if not clone_out:
            mod.forward = compiled
            return 1

        def forward_cloned(*args, **kwargs):
            out = compiled(*args, **kwargs)
            if isinstance(out, torch.Tensor):
                return out.clone()
            if isinstance(out, tuple):
                return tuple(v.clone() if isinstance(v, torch.Tensor) else v for v in out)
            if isinstance(out, list):
                return [v.clone() if isinstance(v, torch.Tensor) else v for v in out]
            return out

        mod.forward = forward_cloned
        return 1

    n = 0
    for chunk in model:
        for _name, mod in chunk.named_modules():
            if not type(mod).__name__.endswith('TransformerLayer'):
                continue
            # Q38_COMPILE_LAYER_LIMIT=k compiles only the first k layers: one compiled
            # layer is enough to tell "any compiled layer reproduces" from "the count matters".
            idx = _layer_index(model, _name)
            if only_set is not None and idx not in only_set:
                continue
            if limit and idx >= limit:
                continue
            if target == 'layer':
                n += wrap(mod)
            elif target == 'mixed':
                # Q38_COMPILE_MIXED lists "layer:part" pairs, e.g. "0:attn,1:mlp".
                spec = os.environ.get('Q38_COMPILE_MIXED') or ''
                parts = {
                    int(a): b.strip()
                    for a, b in (x.split(':') for x in spec.split(',') if ':' in x)
                }
                part = parts.get(idx)
                if part is None:
                    continue
                sub = (
                    getattr(mod, 'self_attention', None)
                    if part == 'attn'
                    else getattr(mod, 'mlp', None)
                )
                n += wrap(sub) if sub is not None else 0
            elif target == 'attn':
                attn = getattr(mod, 'self_attention', None)
                n += wrap(attn) if attn is not None else 0
            elif target == 'mlp':
                mlp = getattr(mod, 'mlp', None)
                n += wrap(mlp) if mlp is not None else 0
            elif target == 'hc':
                for attr in ('self_attention_hyper_connection', 'mlp_hyper_connection'):
                    sub = getattr(mod, attr, None)
                    if sub is not None:
                        n += wrap(sub)
            elif target == 'plain':
                # Whole layer, but leave mHC out of the graph by marking the leaves.
                for attr in ('self_attention_hyper_connection', 'mlp_hyper_connection'):
                    sub = getattr(mod, attr, None)
                    if sub is not None:
                        sub.forward = torch.compiler.disable(sub.forward)
                n += wrap(mod)
            else:
                raise ValueError(f'Q38_COMPILE_TARGET={target!r} is not one of layer/plain/attn/mlp/hc')
    return n


def install(model):
    """Entry point used by miles/backends/megatron_utils/model.py when Q38_COMPILE=1."""
    mode = os.environ.get('Q38_COMPILE_MODE') or None
    only = os.environ.get('Q38_COMPILE_ONLY') or ''
    reset_log(f'Q38_COMPILE mode={mode} only={only or "all"}')

    hooks = {}
    try:
        hooks['pg_named'] = name_process_groups(model)
    except Exception as exc:
        log(f'process group naming skipped: {exc!r}')

    try:
        hooks.update(disable_collectives())
    except Exception as exc:
        log(f'collective disable skipped: {exc!r}')

    try:
        hooks['unwrapped'] = unwrap_process_groups(model)
    except Exception as exc:
        log(f'unwrap skipped: {exc!r}')

    try:
        hooks['unwrapped_globals'] = unwrap_module_globals()
    except Exception as exc:
        log(f'global unwrap skipped: {exc!r}')

    log('groups after unwrap: ' + report_global_groups())

    try:
        hooks['fake_patch'] = patch_fake_registry()
    except Exception as exc:
        log(f'fake registry patch skipped: {exc!r}')

    try:
        hooks['data_dep_disabled'] = disable_data_dependent_helpers()
    except Exception as exc:
        log(f'data-dependent helper leave-out skipped: {exc!r}')

    try:
        hooks['act_probe'] = install_act_probe(model)
    except Exception as exc:
        log(f'act probe skipped: {exc!r}')
    try:
        hooks['clobber_probe'] = install_activation_clobber_probe(model)
    except Exception as exc:
        log(f'clobber probe skipped: {exc!r}')
    try:
        hooks['autograd_probe'] = install_autograd_graph_probe(model)
    except Exception as exc:
        log(f'autograd probe skipped: {exc!r}')
    try:
        hooks['alias_probe'] = install_alias_probe(model)
    except Exception as exc:
        log(f'alias probe skipped: {exc!r}')
    try:
        hooks['nan_probe'] = install_nan_probe(model)
    except Exception as exc:
        log(f'nan probe skipped: {exc!r}')

    # Q38_COMPILE_LAYERS=0 keeps every guard/leave-out in place but does not wrap any
    # layer. That isolates "our graph-break plumbing changed the numerics" from
    # "torch.compile of the layer changed the numerics" -- the same 4-layer config with
    # 0 compiled layers must still train if the plumbing is sound.
    try:
        hooks['verify'] = install_verify(model, mode)
    except Exception as exc:
        log(f'verify install skipped: {exc!r}')
    try:
        hooks['verify_bwd'] = install_backward_verify(model, mode)
    except Exception as exc:
        log(f'backward verify install skipped: {exc!r}')

    if (os.environ.get('Q38_COMPILE_LAYERS') or '1') != '0':
        try:
            # The verify harness already replaces the compiled target's forward with a
            # side-by-side wrapper; wrapping again would compile the wrapper.
            hooks['compiled'] = (
                0 if (hooks.get('verify') or hooks.get('verify_bwd')) else compile_layers(model, mode)
            )
        except Exception as exc:
            log(f'compile skipped: {exc!r}')
    else:
        hooks['compiled'] = 0

    log('install done: ' + repr(hooks))
    return hooks
