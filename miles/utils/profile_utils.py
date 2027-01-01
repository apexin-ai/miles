import logging
import time
import traceback
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from miles.utils.memory_utils import print_memory

if TYPE_CHECKING:
    from miles.utils.args.runtime import TrainerConfig

logger = logging.getLogger(__name__)


class TrainProfiler:
    def __init__(self, args: "TrainerConfig") -> None:
        self.args = args
        self._torch_profiler_overall = None
        self._memory_profiler_overall = None

        if _torch_profiler_enabled(args, name="train_overall"):
            self._torch_profiler_overall = _create_torch_profiler(args, name="train_overall")

        if args.backend.record_memory_history and ("train_overall" in args.profile_target):
            self._memory_profiler_overall = _BaseMemoryProfiler.create(args)
            self._memory_profiler_overall.start()

    def on_init_end(self):
        if self._torch_profiler_overall is not None:
            self._torch_profiler_overall.start()

    def step(self, rollout_id: int):
        if self._torch_profiler_overall is not None:
            self._torch_profiler_overall.step()

        if (
            self._memory_profiler_overall is not None
            and ((s := self.args.memory_snapshot_num_steps) is not None)
            and (rollout_id == s - 1)
        ):
            self._memory_profiler_overall.stop()

    def iterate_train_actor(self, iterator):
        return _profile_simple_loop(iterator, self.args, name="train_actor")

    def iterate_train_log_probs(self, iterator):
        return _profile_simple_loop(iterator, self.args, name="train_log_probs")


def _torch_profiler_enabled(args: "TrainerConfig", name: str) -> bool:
    if not (args.backend.use_pytorch_profiler and name in args.profile_target):
        return False
    # Megatron's --profile-ranks: an empty list profiles every rank.
    return not args.backend.profile_ranks or torch.distributed.get_rank() in args.backend.profile_ranks


def _profile_simple_loop(iterator, args: "TrainerConfig", name: str):
    if not _torch_profiler_enabled(args, name=name):
        yield from iterator
        return

    torch_profiler = _create_torch_profiler(args, name=name)
    torch_profiler.start()
    for item in iterator:
        yield item
        torch_profiler.step()


def _light_profiler_kwargs() -> dict:
    """Opt-in reductions for the trace size / export cost.

    MILES_PROFILE_CUDA_ONLY=1 -> collect only CUDA activity. On the v9.3 production trace,
    15.3M of 17.5M events were CPU-side (cpu_op 6.1M, ac2g 5.5M, cuda_runtime 3.7M); dropping
    them keeps kernel/memcpy and removes most of the event volume.
    MILES_PROFILE_TRACE_ONLY=1 -> kineto writes only the trace, skipping table building.
    """
    import os

    kw = {}
    if os.environ.get("MILES_PROFILE_CUDA_ONLY") == "1":
        kw["activities"] = [torch.profiler.ProfilerActivity.CUDA]
    if os.environ.get("MILES_PROFILE_TRACE_ONLY") == "1":
        kw["experimental_config"] = torch.profiler._ExperimentalConfig(trace_only=True)
    return kw


def _create_torch_profiler(args: "TrainerConfig", name: str) -> torch.profiler.profile:
    return torch.profiler.profile(
        **_light_profiler_kwargs(),
        schedule=torch.profiler.schedule(
            # TODO the train_actor and train_log_probs ones may need to have different args to control step
            wait=max(args.backend.profile_step_start - 1, 0),
            warmup=1 if args.backend.profile_step_start > 0 else 0,
            active=args.backend.profile_step_end - args.backend.profile_step_start,
            repeat=1,
        ),
        on_trace_ready=torch.profiler.tensorboard_trace_handler(
            args.backend.tensorboard_dir,
            worker_name=f"{name}_rank_{torch.distributed.get_rank()}",
            use_gzip=True,
        ),
        # As in Megatron's own profiler: shapes and stacks only on request, memory and FLOPs never (no Megatron flag).
        # Per-op recording turns one large-model train step into a trace of tens of GB per rank.
        record_shapes=args.backend.pytorch_profiler_collect_shapes,
        with_stack=args.backend.pytorch_profiler_collect_callstack,
    )


class _BaseMemoryProfiler:
    @staticmethod
    def create(args):
        c = {
            "torch": _TorchMemoryProfiler,
            "memray": _MemrayMemoryProfiler,
        }[args.memory_recorder]
        return c(args)

    def __init__(self, args: "TrainerConfig") -> None:
        self._path_dump = (
            Path(args.memory_snapshot_dir)
            / f"memory_snapshot_time{time.time()}_rank{torch.distributed.get_rank()}_{args.backend.memory_snapshot_path}"
        )

    def start(self):
        raise NotImplementedError

    def stop(self):
        raise NotImplementedError


class _TorchMemoryProfiler(_BaseMemoryProfiler):
    def start(self):
        logger.info("Attach OOM dump memory history.")

        torch.cuda.memory._record_memory_history(
            max_entries=1000000,
            # record stack information for the trace events
            # trace_alloc_record_context=True,
            stacks="all",
        )

        def oom_observer(device, alloc, device_alloc, device_free):
            logger.info(
                f"Observe OOM, will dump snapshot to {self._path_dump}. ({device=} {alloc=} {device_alloc=} {device_free=}; stacktrace is as follows)"
            )
            traceback.print_stack()
            torch.cuda.memory._dump_snapshot(self._path_dump)
            print_memory("when oom")

        torch._C._cuda_attach_out_of_memory_observer(oom_observer)

    def stop(self):
        logger.info(f"Dump memory snapshot to: {self._path_dump}")
        torch.cuda.memory._dump_snapshot(self._path_dump)
        torch.cuda.memory._record_memory_history(enabled=None)


class _MemrayMemoryProfiler(_BaseMemoryProfiler):
    def __init__(self, args):
        super().__init__(args)
        assert args.memory_snapshot_num_steps is not None, "In memray, must provide --memory-snapshot-num-steps"

    def start(self):
        logger.info("Memray tracker started.")
        import memray

        self._tracker = memray.Tracker(
            file_name=self._path_dump,
            native_traces=True,
        )
        self._tracker.__enter__()

    def stop(self):
        logger.info(f"Memray tracker stopped and dump snapshot to: {self._path_dump}")
        self._tracker.__exit__(None, None, None)


_RL_KINETO_TRAIN_STEP_COUNTER = 0


def _parse_int_set(spec: str) -> set[int]:
    out: set[int] = set()
    for tok in (spec or "").replace(";", ",").split(","):
        tok = tok.strip()
        if not tok:
            continue
        if "-" in tok:
            a, b = tok.split("-", 1)
            out.update(range(int(a), int(b) + 1))
        else:
            out.add(int(tok))
    return out


class RLMicrobatchKinetoProfiler:
    """Bounded microbatch-window Kineto profiler for long-step RL training.

    Avoids profiling all 1000-2600 microbatches in an RL step (which bloats RAM and
    takes minutes to export). Instead profiles ONLY a narrow steady-state window
    `[mb_start, mb_start + mb_count)` on selected ranks (default: rank 0 PP0 & rank 8 PP1)
    and selected train steps (default: steps 0,1,5), exporting gzipped Chrome/Kineto JSON
    to `MILES_RL_KINETO_DIR` and stopping immediately once the window completes.
    """

    def __init__(self, *, forward_only: bool, num_microbatches: int, out_dir: str | None = None):
        import os

        global _RL_KINETO_TRAIN_STEP_COUNTER
        self._prof = None
        self._active = False
        self._stopped = False
        self._mb_idx = 0
        self._stop_after_mb = 0
        self._step_id = -1
        self._rank = -1

        if forward_only:
            return
        if os.environ.get("MILES_RL_KINETO_PROFILE", "0").strip().lower() not in ("1", "true", "yes"):
            return

        mb_start = max(1, int(os.environ.get("MILES_RL_KINETO_MB_START", "8") or "8"))
        mb_count = max(1, int(os.environ.get("MILES_RL_KINETO_MB_COUNT", "8") or "8"))
        # Automatically ignore tiny synthetic warmup_no_step calls (e.g. 2 microbatches).
        if num_microbatches < mb_start + mb_count:
            return

        step_id = _RL_KINETO_TRAIN_STEP_COUNTER
        _RL_KINETO_TRAIN_STEP_COUNTER += 1
        self._step_id = step_id

        target_steps = _parse_int_set(os.environ.get("MILES_RL_KINETO_STEPS", "0,1,5"))
        every_n = int(os.environ.get("MILES_RL_KINETO_EVERY_N_STEPS", "0") or "0")
        if step_id not in target_steps and not (every_n > 0 and step_id % every_n == 0):
            return

        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        self._rank = rank
        rank_spec = os.environ.get("MILES_RL_KINETO_RANKS", "0,8").strip()
        if rank_spec and rank not in _parse_int_set(rank_spec):
            return

        prof_dir = os.environ.get("MILES_RL_KINETO_DIR", "").strip() or (out_dir or "")
        if not prof_dir:
            tb_dir = os.environ.get("TENSORBOARD_DIR", "").strip()
            prof_dir = str(Path(tb_dir).parent / "profiles") if tb_dir else "/tmp/miles_rl_profiles"
        Path(prof_dir).mkdir(parents=True, exist_ok=True)
        self._prof_dir = prof_dir
        self._mb_start = mb_start
        self._mb_count = mb_count
        self._stop_after_mb = mb_start + mb_count

        cuda_only = os.environ.get("MILES_RL_KINETO_CUDA_ONLY", "0").strip() == "1"
        trace_only = os.environ.get("MILES_RL_KINETO_TRACE_ONLY", "1").strip() != "0"
        activities = (
            [torch.profiler.ProfilerActivity.CUDA]
            if cuda_only
            else [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
        )
        kw: dict = {"activities": activities}
        if trace_only:
            kw["experimental_config"] = torch.profiler._ExperimentalConfig(trace_only=True)

        self._prof = torch.profiler.profile(
            **kw,
            schedule=torch.profiler.schedule(
                wait=max(mb_start - 1, 0),
                warmup=1,
                active=mb_count,
                repeat=1,
            ),
            on_trace_ready=torch.profiler.tensorboard_trace_handler(
                prof_dir,
                worker_name=f"rl_train_step{step_id}_rank{rank}",
                use_gzip=True,
            ),
            record_shapes=False,
            with_stack=False,
        )
        self._active = True

    def __enter__(self):
        if self._prof is not None:
            try:
                self._prof.start()
                logger.info(
                    "[RL-KINETO] Started microbatch-window profiler: step=%d rank=%d mb=[%d,%d) dir=%s",
                    self._step_id,
                    self._rank,
                    self._mb_start,
                    self._stop_after_mb,
                    self._prof_dir,
                )
            except Exception as exc:
                logger.warning("[RL-KINETO] Failed to start profiler (continuing unprofiled): %s", exc)
                self._prof = None
                self._active = False
        return self

    def wrap_forward_step(self, forward_step_fn):
        if not self._active or self._prof is None:
            return forward_step_fn

        def _wrapped(*f_args, **f_kwargs):
            out = forward_step_fn(*f_args, **f_kwargs)
            self.on_microbatch_end()
            return out

        return _wrapped

    def on_microbatch_end(self):
        if self._prof is None or self._stopped:
            return
        self._mb_idx += 1
        try:
            self._prof.step()
            if self._mb_idx >= self._stop_after_mb:
                self._prof.stop()
                self._stopped = True
                logger.info(
                    "[RL-KINETO] Exported trace and stopped profiler after mb=%d: step=%d rank=%d dir=%s",
                    self._mb_idx,
                    self._step_id,
                    self._rank,
                    self._prof_dir,
                )
        except Exception as exc:
            logger.warning("[RL-KINETO] Profiler step/stop failed (disabling): %s", exc)
            self._stopped = True
            self._prof = None

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self._prof is not None and not self._stopped:
            try:
                self._prof.stop()
            except Exception as exc:
                logger.warning("[RL-KINETO] Profiler exit stop failed: %s", exc)
            self._stopped = True
        return False
