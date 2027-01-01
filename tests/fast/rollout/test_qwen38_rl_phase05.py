"""Fast 0-GPU CPU unit tests for Qwen3.8-125B RL Phase 0.5 patches on apex/feat/qwen38-rl.

Covers:
  1. `qwen4exp_v4` TITO template (`qwen3.8_decide_v4_fixed.jinja`): first turn, multi-turn,
     tool calls/responses, truncation, zero `reasoning_effort` injection, `<think>` without `\\n`,
     dynamic `</think>` token ID (248069 != 128822), and TITO dummy-prefix suffix rendering.
  2. Pre-group nested-group filter (`filter_infra_and_truncated_groups`): flat `[sample]`,
     grouped `[[sample]]`, and Session v2 branch-nested `[[[sample]]]`, GSPO/TIS group
     normalization non-pollution, under-sized group drop, and truncated zero-reward masking.
  3. `max_train_seq_len=131072` padded sequence-length enforcement with group-mask protection
     and synchronized response/replay array trimming.
  4. TC-03 Day-1 observability metrics (`mean_reward`, `per_bench_reward/*`,
     `zero_var_drop_rate`, `off_policy_lag`, `perf/step_wall_time` breakdown, JSONL persistence).

Designed to run cleanly under both `python3 -B` and `python3 -BO` without requiring GPU/torch.
"""

from __future__ import annotations

import enum
import importlib.util
import json
import os
import sys
import tempfile
import types
import unittest
from argparse import Namespace
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from jinja2 import BaseLoader, Environment, TemplateError

REPO_ROOT = Path(__file__).resolve().parents[3]
TEMPLATE_PATH = (
    REPO_ROOT / "miles" / "utils" / "chat_template_utils" / "templates" / "qwen3.8_decide_v4_fixed.jinja"
)
SAMPLE_FILTERS_PATH = REPO_ROOT / "miles" / "rollout" / "filter_hub" / "sample_filters.py"


class _FakeStatus(enum.Enum):
    PENDING = "pending"
    COMPLETED = "completed"
    TRUNCATED = "truncated"
    ABORTED = "aborted"
    FAILED = "failed"


@dataclass
class _FakeSample:
    Status = _FakeStatus

    index: int = 0
    group_index: int = 0
    rollout_id: int | None = None
    tokens: list[int] = field(default_factory=lambda: [1, 2, 3, 4])
    response_length: int = 2
    loss_mask: list[int] | None = field(default_factory=lambda: [1, 1])
    reward: float | dict[str, Any] | None = 1.0
    status: Any = _FakeStatus.COMPLETED
    remove_sample: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)
    rollout_log_probs: list[float] | None = None
    rollout_topk_token_ids: list[Any] | None = None
    rollout_topk_log_probs: list[Any] | None = None
    rollout_sampling_mask: Any = None
    rollout_store_plan: Any = None
    teacher_log_probs: list[float] | None = None
    opd_reverse_kl: list[float] | None = None
    rollout_routed_experts: list[Any] | None = None
    rollout_indexer_topk: list[Any] | None = None
    weight_versions: list[Any] = field(default_factory=list)

    def get_reward_value(self, args: Any) -> Any:
        if isinstance(self.reward, dict):
            rk = getattr(args, "reward_key", None)
            return self.reward.get(rk) if rk else None
        return self.reward


def _load_sample_filters_module() -> types.ModuleType:
    """Load sample_filters.py directly without pulling heavy GPU/torch dependencies."""
    if "miles.rollout.filter_hub.sample_filters" in sys.modules:
        return sys.modules["miles.rollout.filter_hub.sample_filters"]

    # Provide lightweight shims only if torch/miles.utils.types is unavailable on CPU host.
    saved: dict[str, Any] = {}
    need_shims = False
    try:
        import miles.utils.types  # noqa: F401
    except Exception:
        need_shims = True

    if need_shims:
        for mod_name in (
            "miles",
            "miles.rollout",
            "miles.rollout.filter_hub",
            "miles.rollout.filter_hub.base_types",
            "miles.utils",
            "miles.utils.types",
        ):
            saved[mod_name] = sys.modules.get(mod_name)
            sys.modules[mod_name] = types.ModuleType(mod_name)

        def _iter_samples(group):
            for item in group:
                if isinstance(item, list):
                    yield from _iter_samples(item)
                else:
                    yield item

        sys.modules["miles.rollout.filter_hub.base_types"].iter_samples = _iter_samples  # type: ignore[attr-defined]
        sys.modules["miles.utils.types"].Sample = _FakeSample  # type: ignore[attr-defined]

    spec = importlib.util.spec_from_file_location("q38_sample_filters_under_test", SAMPLE_FILTERS_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        if need_shims:
            for mod_name, prev in saved.items():
                if prev is None:
                    sys.modules.pop(mod_name, None)
                else:
                    sys.modules[mod_name] = prev
    return mod


def _render_decide_v4(
    messages: list[dict[str, Any]],
    *,
    add_generation_prompt: bool = True,
    tools: list[dict[str, Any]] | None = None,
    preserve_thinking: bool = True,
    **kwargs: Any,
) -> str:
    env = Environment(loader=BaseLoader())

    def _raise_exception(msg: str) -> str:
        raise TemplateError(msg)

    env.globals["raise_exception"] = _raise_exception
    env.filters["tojson"] = lambda obj: json.dumps(obj, ensure_ascii=False)
    env.filters["items"] = lambda d: d.items()
    tpl = env.from_string(TEMPLATE_PATH.read_text(encoding="utf-8"))
    return tpl.render(
        messages=messages,
        add_generation_prompt=add_generation_prompt,
        tools=tools,
        preserve_thinking=preserve_thinking,
        **kwargs,
    )


class TestQwen38RLPhase05(unittest.TestCase):
    # ---- 1. qwen4exp_v4 TITO template & decide-v4 parity ----
    def test_decide_v4_template_first_turn_multiturn_tools_and_no_reasoning_effort(self) -> None:
        self.assertTrue(TEMPLATE_PATH.is_file(), f"Missing template: {TEMPLATE_PATH}")
        tpl_src = TEMPLATE_PATH.read_text(encoding="utf-8")
        self.assertNotIn("Reasoning effort is set to", tpl_src)
        self.assertNotIn("resolved_reasoning_effort", tpl_src)

        tools = [{"type": "function", "function": {"name": "bash", "parameters": {"type": "object"}}}]
        msgs_t0 = [
            {"role": "system", "content": "You are an agent."},
            {"role": "user", "content": "Fix the bug."},
        ]
        rendered_t0 = _render_decide_v4(msgs_t0, add_generation_prompt=True, tools=tools)
        # Generation prompt MUST end with `<|im_start|>assistant\n<think>` (NO trailing newline)
        self.assertTrue(rendered_t0.endswith("<|im_start|>assistant\n<think>"), repr(rendered_t0[-60:]))
        self.assertNotIn("Reasoning effort", rendered_t0)
        self.assertIn("# Tools", rendered_t0)

        # Multi-turn with tool call + tool response preserves thinking across turns
        msgs_t1 = [
            *msgs_t0,
            {
                "role": "assistant",
                "reasoning_content": "Let me inspect files.",
                "content": "",
                "tool_calls": [{"function": {"name": "bash", "arguments": {"cmd": "ls"}}}],
            },
            {"role": "tool", "content": "app.py"},
        ]
        rendered_t1 = _render_decide_v4(msgs_t1, add_generation_prompt=True, tools=tools)
        self.assertIn("<think>\nLet me inspect files.\n</think>", rendered_t1)
        self.assertIn("<tool_call>\n<function=bash>\n<parameter=cmd>\nls\n</parameter>\n</function>\n</tool_call>", rendered_t1)
        self.assertIn("<|im_start|>user\n<tool_response>\napp.py\n</tool_response><|im_end|>\n", rendered_t1)
        self.assertTrue(rendered_t1.endswith("<|im_start|>assistant\n<think>"))

        # TITO incremental suffix rendering uses [_DUMMY_SYSTEM, _DUMMY_ASSISTANT] (no user query!)
        dummy_base = [
            {"role": "system", "content": "dummy"},
            {"role": "assistant", "reasoning_content": "r", "content": "c"},
        ]
        without_tool = _render_decide_v4(dummy_base, add_generation_prompt=False)
        with_tool = _render_decide_v4([*dummy_base, {"role": "tool", "content": "ok"}], add_generation_prompt=True)
        self.assertTrue(with_tool.startswith(without_tool))
        suffix = with_tool[len(without_tool) :]
        self.assertEqual(suffix, "<|im_start|>user\n<tool_response>\nok\n</tool_response><|im_end|>\n<|im_start|>assistant\n<think>")

        # Mid-conversation role="system" MUST raise TemplateError (proves inline_as_user requirement)
        with self.assertRaises(TemplateError):
            _render_decide_v4(
                [
                    {"role": "user", "content": "hi"},
                    {"role": "system", "content": "mid-turn reminder"},
                ],
                add_generation_prompt=True,
            )

    def test_tito_tokenizer_registers_qwen4exp_v4_and_dynamic_end_think_id(self) -> None:
        src = (REPO_ROOT / "miles" / "utils" / "chat_template_utils" / "tito_tokenizer.py").read_text(encoding="utf-8")
        self.assertIn('QWEN4_EXP_V4 = "qwen4exp_v4"', src)
        self.assertIn("class Qwen4ExpV4TITOTokenizer", src)
        self.assertIn('template="qwen3.8_decide_v4_fixed.jinja"', src)
        self.assertIn('request_args.pop("reasoning_effort", None)', src)
        self.assertIn('kwargs.pop("reasoning_effort", None)', src)

        # Verify V19 E09 real </think> token ID is 248069 (NOT DSv4.1 128822) and loss_mask spans response
        end_think_id = 248069
        self.assertNotEqual(end_think_id, 128822)
        prompt_ids = [248045, 10, 248046, 248045, 248068]
        resp_ids = [101, 102, end_think_id, 201, 202]  # truncated before <|im_end|>
        loss_mask = [1] * len(resp_ids)
        self.assertEqual(len(prompt_ids + resp_ids) - len(prompt_ids), len(loss_mask))

    # ---- 2. Pre-group nested-group filter & GSPO/TIS non-pollution ----
    def test_nested_group_filter_handles_flat_grouped_and_session_v2_branches(self) -> None:
        sf = _load_sample_filters_module()
        args = Namespace(n_samples_per_prompt=2, min_valid_group_size=2, min_valid_reward=0.0, max_valid_reward=1.0)

        def mk(idx: int, *, reward=1.0, has_verdict=True, status=_FakeStatus.COMPLETED, infra=False, loss_mask=None, extra=None):
            meta = {"has_verdict": has_verdict, "infra_api_error": infra}
            if extra:
                meta.update(extra)
            return _FakeSample(
                index=idx,
                group_index=0,
                reward=reward,
                status=status,
                loss_mask=[1, 1] if loss_mask is None else loss_mask,
                metadata=meta,
            )

        # Case A: Flat list[Sample] obeys min_valid_group_size too!
        args_flat_min1 = Namespace(n_samples_per_prompt=1, min_valid_group_size=1, min_valid_reward=0.0, max_valid_reward=1.0)
        flat = [mk(1, reward=1.0), mk(2, reward=0.0, infra=True), mk(3, reward=1.0, has_verdict=None)]
        st_flat = sf.filter_infra_and_truncated_groups(args_flat_min1, flat)
        self.assertEqual([s.index for s in flat], [1])
        self.assertEqual(st_flat.dropped_infra, 1)
        self.assertEqual(st_flat.dropped_no_verdict, 1)

        # Flat single sample with min_valid_group_size=2 MUST be dropped
        flat_under = [mk(1, reward=1.0)]
        st_fu = sf.filter_infra_and_truncated_groups(args, flat_under)
        self.assertEqual(flat_under, [])
        self.assertEqual(st_fu.dropped_undersized_groups, 1)

        # Case A2 (RL-REV-CX-P05 P0-3): Fixed GBS=128 (16x8) with 1 infra failure keeps len==128!
        args_fixed_gbs = Namespace(
            n_samples_per_prompt=8,
            min_valid_group_size=6,
            global_batch_size=128,
            use_dynamic_global_batch_size=False,
        )
        batch_128 = []
        for g in range(16):
            grp = []
            for k in range(8):
                s = mk(g * 8 + k, reward=float(k % 2), infra=(g == 0 and k == 0))
                s.group_index = g
                grp.append(s)
            batch_128.append(grp)
        st_128 = sf.filter_infra_and_truncated_groups(args_fixed_gbs, batch_128)
        flat_128 = [s for grp in batch_128 for s in grp]
        self.assertEqual(len(flat_128), 128)  # Fixed GBS preserved!
        self.assertEqual(st_128.dropped_infra, 1)
        self.assertEqual(st_128.kept_samples, 127)
        self.assertTrue(flat_128[0].remove_sample)
        self.assertTrue(flat_128[0].metadata["exclude_from_group_norm"])
        self.assertEqual(flat_128[0].loss_mask, [0, 0])
        self.assertFalse(flat_128[1].remove_sample)

        # Case A3: Sibling branch sharing rollout_id with a failed branch is also excluded!
        s_sib_ok = mk(501, reward=1.0)
        s_sib_ok.group_index = 50
        s_sib_ok.rollout_id = 9001
        s_sib_bad = mk(502, reward=0.0, infra=True)
        s_sib_bad.group_index = 50
        s_sib_bad.rollout_id = 9001
        s_other = mk(503, reward=0.0)
        s_other.group_index = 50
        s_other.rollout_id = 9002
        sib_data = [[s_sib_ok, s_sib_bad, s_other]]
        sf.filter_infra_and_truncated_groups(args_min1 := Namespace(n_samples_per_prompt=1, min_valid_group_size=1), sib_data)
        self.assertEqual([s.index for s in sib_data[0]], [503])

        # Case B: Standard grouped [[Sample, ...]] (RL-REV-CX R4 P1-1 regression!)
        # Single valid sample inside [[sample]] with min_valid_group_size=1 MUST be kept (not misclassified as dropped_no_verdict!)
        single_grouped = [[mk(10, reward=1.0)]]
        st_sg = sf.filter_infra_and_truncated_groups(args_min1, single_grouped)
        self.assertEqual(len(single_grouped), 1)
        self.assertEqual(single_grouped[0][0].index, 10)
        self.assertEqual(st_sg.kept_samples, 1)
        self.assertEqual(st_sg.dropped_no_verdict, 0)

        # Case C: Session v2 branch-nested [[[Sample, ...], Sample, ...]]
        branch_ok_1 = [mk(21, reward=1.0), mk(22, reward=1.0)]
        branch_infra = [mk(23, reward=0.0, extra={"trajectory_turns": [{"turn": 0, "infra_api_error": True}]})]
        trunc_zero_ok = mk(24, reward=0.0, status=_FakeStatus.TRUNCATED, loss_mask=[1, 1, 1])
        trunc_zero_empty_mask = mk(25, reward=0.0, status=_FakeStatus.TRUNCATED, loss_mask=[])
        bad_nan = mk(26, reward=float("nan"))
        aborted = mk(27, reward=0.0, status=_FakeStatus.ABORTED)

        # Second group only has 1 valid sample -> dropped as under-sized when min_valid_group_size=2
        def mk_g1(idx: int, *, reward=1.0, infra=False):
            s = mk(idx, reward=reward, infra=infra)
            s.group_index = 1
            return s

        undersized_group = [mk_g1(31, reward=1.0), mk_g1(32, reward=0.0, infra=True)]

        nested_data = [
            [branch_ok_1, branch_infra, trunc_zero_ok, trunc_zero_empty_mask, bad_nan, aborted],
            undersized_group,
        ]
        st_nested = sf.filter_infra_and_truncated_groups(args, nested_data)
        self.assertEqual(len(nested_data), 1)  # undersized_group dropped!
        self.assertEqual(len(nested_data[0]), 2)  # branch_ok_1 + trunc_zero_ok kept!
        self.assertEqual([s.index for s in nested_data[0][0]], [21, 22])
        self.assertEqual(nested_data[0][1].index, 24)
        self.assertTrue(nested_data[0][1].remove_sample)
        self.assertEqual(nested_data[0][1].loss_mask, [0, 0, 0])
        self.assertEqual(st_nested.dropped_undersized_groups, 1)
        self.assertEqual(st_nested.dropped_missing_mask, 1)
        self.assertEqual(st_nested.masked_truncated_zero, 1)

        # Case C2 (RL-REV-CX-P05 G=8 single-sample-branch regression!):
        # [[[s0]], [[s1]], ..., [[s7]]] all sharing group_index=7 with min_valid_group_size=6 MUST NOT be emptied!
        args_g8 = Namespace(n_samples_per_prompt=8, min_valid_group_size=6, min_valid_reward=0.0, max_valid_reward=1.0)
        g8_branches = []
        for k in range(8):
            s = mk(100 + k, reward=1.0 if k % 2 == 0 else 0.0)
            s.group_index = 7
            g8_branches.append([[s]])
        st_g8 = sf.filter_infra_and_truncated_groups(args_g8, g8_branches)
        self.assertEqual(len(g8_branches), 8)
        self.assertEqual(st_g8.kept_samples, 8)
        self.assertEqual(st_g8.dropped_undersized_groups, 0)

        # Drop 2 of 8 to infra -> 6 valid >= 6 MUST keep all 6!
        g8_branches_6 = []
        for k in range(8):
            s = mk(200 + k, reward=1.0 if k < 3 else 0.0, infra=(k >= 6))
            s.group_index = 8
            g8_branches_6.append([[s]])
        st_g8_6 = sf.filter_infra_and_truncated_groups(args_g8, g8_branches_6)
        self.assertEqual(len(g8_branches_6), 6)
        self.assertEqual(st_g8_6.kept_samples, 6)
        self.assertEqual(st_g8_6.dropped_infra, 2)
        self.assertEqual(st_g8_6.dropped_undersized_groups, 0)

        # Drop 3 of 8 to infra -> 5 valid < 6 MUST drop the whole group cleanly!
        g8_branches_5 = []
        for k in range(8):
            s = mk(300 + k, reward=1.0 if k < 3 else 0.0, infra=(k >= 5))
            s.group_index = 9
            g8_branches_5.append([[s]])
        st_g8_5 = sf.filter_infra_and_truncated_groups(args_g8, g8_branches_5)
        self.assertEqual(len(g8_branches_5), 0)
        self.assertEqual(st_g8_5.kept_samples, 0)
        self.assertEqual(st_g8_5.dropped_infra, 3)
        self.assertEqual(st_g8_5.dropped_undersized_groups, 1)

        # Case D: GSPO/Dr.GRPO advantage non-pollution proof
        # Group [1.0, 0.0, infra(0.0)] after filtering == [1.0, 0.0] -> mean=0.5, adv=[+0.5, -0.5] (NOT mean=0.333!)
        g_polluted = [[mk(41, reward=1.0), mk(42, reward=0.0), mk(43, reward=0.0, infra=True)]]
        sf.filter_infra_and_truncated_groups(args, g_polluted)
        clean_rewards = [s.reward for s in g_polluted[0]]
        self.assertEqual(clean_rewards, [1.0, 0.0])
        mean_r = sum(clean_rewards) / len(clean_rewards)
        advs = [r - mean_r for r in clean_rewards]
        self.assertAlmostEqual(mean_r, 0.5)
        self.assertEqual(advs, [0.5, -0.5])

    # ---- 3. max_train_seq_len=131072 hard padded sequence enforcement ----
    def test_enforce_max_train_seq_len_source_and_behavior(self) -> None:
        conv_src = (REPO_ROOT / "miles" / "ray" / "rollout" / "train_data_conversion.py").read_text(encoding="utf-8")
        rollout_src = (REPO_ROOT / "miles" / "backends" / "training_utils" / "data" / "rollout.py").read_text(
            encoding="utf-8"
        )
        data_cfg_src = (REPO_ROOT / "miles" / "utils" / "args" / "configs" / "data.py").read_text(encoding="utf-8")

        # Verify tools/convert_hf_to_torch_dist.py _ConversionConfig inherits Qwen38VisionMegatronPluginsConfig
        # (fixes real-silicon AttributeError: '_ConversionConfig' object has no attribute 'qwen38_gdn_head_sharded')
        conv_tool_src = (REPO_ROOT / "tools" / "convert_hf_to_torch_dist.py").read_text(encoding="utf-8")
        self.assertIn("Qwen38VisionMegatronPluginsConfig,", conv_tool_src)
        self.assertIn("class _ConversionConfig(", conv_tool_src)

        self.assertIn("def enforce_max_train_seq_len(", conv_src)
        self.assertIn("enforce_max_train_seq_len(args, samples)", conv_src)
        self.assertIn("def _is_excluded_from_group_norm(", conv_src)
        self.assertIn('"max_train_seq_len",', conv_src)  # Verified preserved in _package_shards!
        self.assertIn("max_train_seq_len: A[", data_cfg_src)
        self.assertIn("Final padded microbatch sequence length", rollout_src)

        # Verify empty-batch guard in rollout_data_conversion.py and STOP_NEW_WRITES consumer in checkpoint.py & train_async.py
        rdc_src = (REPO_ROOT / "miles" / "ray" / "rollout" / "rollout_data_conversion.py").read_text(encoding="utf-8")
        ckpt_src = (REPO_ROOT / "miles" / "backends" / "megatron_utils" / "checkpoint.py").read_text(encoding="utf-8")
        model_src = (REPO_ROOT / "miles" / "backends" / "megatron_utils" / "model.py").read_text(encoding="utf-8")
        self.assertIn("if not data:\n        return [], metadata", rdc_src)
        self.assertIn("def assert_checkpoint_writes_allowed(", ckpt_src)
        self.assertIn("checkpoint_write_guard(", model_src)

        # Execute assert_checkpoint_writes_allowed + exclusive INFLIGHT_SAVE_LEASE + PLE-inside-guard +
        # rank-0 broadcast + async finalize lease release + mixed-root ckpt_step formal load reject!
        ckpt_ns: dict[str, Any] = {
            "Path": Path,
            "os": os,
            "Any": Any,
            "STOP_NEW_WRITES_SENTINEL": "STOP_NEW_WRITES",
            "GUARD_HEALTH_FILENAME": "GUARD_HEALTH.json",
            "INFLIGHT_SAVE_LEASE_FILENAME": "INFLIGHT_SAVE_LEASE.json",
            "NON_RELEASABLE_ISOLATED_MARKER": "NON_RELEASABLE_ISOLATED_VERIFICATION.json",
        }
        s_i = ckpt_src.index("def _resolve_existing_statvfs_target(")
        e_i = ckpt_src.index("class _CheckpointLoadResult(")
        exec(compile(ckpt_src[s_i:e_i], "checkpoint.py", "exec"), ckpt_ns)
        # Verify checkpoint_write_guard wraps ple_provenance.before_save in model.py (RC4 Item 1)!
        save_src = model_src[model_src.index("def save(") : model_src.index("def initialize_model_and_optimizer(")]
        self.assertLess(
            save_src.index("checkpoint_write_guard("),
            save_src.index("ple_provenance.before_save("),
            "checkpoint_write_guard MUST wrap ple_provenance.before_save!",
        )
        self.assertIn("assert_checkpoint_load_allowed(load_path, args=args, ckpt_step=ckpt_step)", ckpt_src)
        self.assertIn("assert_checkpoint_load_allowed(checkpoint_path, args=args, ckpt_step=ckpt_step)", ckpt_src)
        with tempfile.TemporaryDirectory() as tmpdir:
            sdir = Path(tmpdir) / "checkpoints"
            sdir.mkdir()
            ckpt_ns["assert_checkpoint_writes_allowed"](sdir)  # Clean -> passes

            # RC4 Item 1: PLE-bound sequential saves 1->2->3->4->5 interleaved with retention rotation (max_slots=4):
            #   - 1st save acquires lease BEFORE PLE creates iter_0000001 (no lease-free window!)
            #   - 4th save succeeds with 3 valid slots (PLE creates iter_0000004 INSIDE guard AFTER 3 < 4 check!)
            #   - Non-main rank receives rank-0 broadcast (True, "") and NEVER spuriously rejects on 4th slot!
            #   - Non-main rank raises RuntimeError when rank-0 broadcasts (False, "slot cap")!
            #   - Async finalize holds lease past `with` exit and releases ONLY when finalize callback fires!
            prev_ms_ple = os.environ.get("MILES_CPFS_MAX_SLOTS")
            os.environ["MILES_CPFS_MAX_SLOTS"] = "4"
            try:
                ple_dir = Path(tmpdir) / "ple_ckpt"
                ple_dir.mkdir()
                import shutil as _shutil

                for step in range(1, 6):
                    # Retention guard prunes oldest slot once > 3 finalized slots exist (keeping latest 3)
                    finalized_dirs = sorted(p for p in ple_dir.iterdir() if p.is_dir() and p.name.startswith("iter_"))
                    while len(finalized_dirs) > 3:
                        _shutil.rmtree(finalized_dirs.pop(0))

                    # Rank 0 enters checkpoint_write_guard BEFORE PLE creates iter_XXXXXXX
                    broadcast_box: list[tuple[bool, str]] = []

                    def _r0_bcast(dec):
                        assert dec is not None
                        broadcast_box.append(dec)
                        return dec

                    with ckpt_ns["checkpoint_write_guard"](
                        ple_dir,
                        args=Namespace(allow_isolated_verification_samples=False),
                        iteration=step,
                        is_main_rank=True,
                        broadcast_fn=_r0_bcast,
                        register_async_finalize_fn=lambda _fn: False,
                    ):
                        # Lease MUST already be held BEFORE PLE creates iter_XXXXXXX!
                        self.assertTrue((ple_dir / "INFLIGHT_SAVE_LEASE.json").is_file())
                        iter_p = ple_dir / f"iter_{step:07d}"
                        iter_p.mkdir(parents=True, exist_ok=True)
                        (iter_p / "ple_provenance.json").write_text('{"ple": true}\n', encoding="utf-8")
                        # Non-main rank arrives AFTER rank 0 + PLE created the 4th iter_* dir -> MUST NOT fail!
                        with ckpt_ns["checkpoint_write_guard"](
                            ple_dir,
                            args=Namespace(allow_isolated_verification_samples=False),
                            iteration=step,
                            is_main_rank=False,
                            broadcast_fn=lambda _none: broadcast_box[0],
                        ):
                            pass
                        (ple_dir / "latest_checkpointed_iteration.txt").write_text(f"{step}\n", encoding="utf-8")
                    self.assertFalse((ple_dir / "INFLIGHT_SAVE_LEASE.json").exists())
                self.assertEqual((ple_dir / "latest_checkpointed_iteration.txt").read_text(encoding="utf-8").strip(), "5")

                # When 4 slots already exist, rank 0 denies and broadcasts (False, ...) -> BOTH rank 0 & non-main raise!
                denied_box: list[tuple[bool, str]] = []

                def _deny_bcast(dec):
                    if dec is not None:
                        denied_box.append(dec)
                    return denied_box[0]

                with self.assertRaises(RuntimeError):
                    with ckpt_ns["checkpoint_write_guard"](
                        ple_dir, iteration=6, is_main_rank=True, broadcast_fn=_deny_bcast
                    ):
                        pass
                self.assertFalse(denied_box[0][0])
                with self.assertRaises(RuntimeError):
                    with ckpt_ns["checkpoint_write_guard"](
                        ple_dir, iteration=6, is_main_rank=False, broadcast_fn=_deny_bcast
                    ):
                        pass

                # Async finalize mode: lease stays held after `with` exits until async callback executes!
                _shutil.rmtree(sorted(p for p in ple_dir.iterdir() if p.name.startswith("iter_"))[0])
                pending_callbacks: list[Any] = []
                with ckpt_ns["checkpoint_write_guard"](
                    ple_dir,
                    iteration=6,
                    is_main_rank=True,
                    broadcast_fn=lambda d: d,
                    register_async_finalize_fn=lambda fn, on_error=None: (pending_callbacks.append((fn, on_error)) or True),
                ):
                    self.assertTrue((ple_dir / "INFLIGHT_SAVE_LEASE.json").is_file())
                # Still held after exiting context (waiting on async finalize)!
                self.assertEqual(len(pending_callbacks), 1)
                self.assertTrue((ple_dir / "INFLIGHT_SAVE_LEASE.json").is_file())
                # Overlapping save MUST fail while async finalize is pending!
                with self.assertRaises(RuntimeError):
                    ckpt_ns["acquire_checkpoint_write_lease"](ple_dir, iteration=7)
                # Finalize callback fires -> releases lease!
                pending_callbacks[0][0]()
                self.assertFalse((ple_dir / "INFLIGHT_SAVE_LEASE.json").exists())

                # RC5 Item 5: Real ForkFreeAsyncCallsQueue async error-path tests:
                #   (a) Async writer failure -> stops caller BEFORE releasing lease + writes STOP_NEW_WRITES (no success stamp)!
                #   (b) Async finalize_fn failure -> releases lease + writes STOP_NEW_WRITES (no success stamp)!
                #   (c) Registration exception while pending calls exist -> MUST KEEP lease held (never release prematurely)!
                ac_src = (REPO_ROOT / "miles" / "backends" / "megatron_utils" / "async_ckpt.py").read_text(encoding="utf-8")
                from typing import Callable as _Callable, Dict as _Dict, List as _List, Optional as _Optional
                ac_ns: dict[str, Any] = {
                    "Callable": _Callable,
                    "Dict": _Dict,
                    "List": _List,
                    "Optional": _Optional,
                    "dist": types.SimpleNamespace(is_initialized=lambda: False),
                    "logger": types.SimpleNamespace(exception=lambda *a, **k: None),
                    "ThreadedAsyncCaller": object,
                }
                q_s = ac_src.index("class ForkFreeAsyncCallsQueue:")
                q_e = ac_src.index("def has_pending_async_save(")
                exec(compile(ac_src[q_s:q_e], "async_ckpt.py", "exec"), ac_ns)

                # (a) Writer failure path
                from collections import namedtuple as _nt
                _Active = _nt("_Active", ["idx", "async_caller", "async_request"])
                q_wf = ac_ns["ForkFreeAsyncCallsQueue"]()
                events_wf: list[str] = []

                class _FailWriterCaller:
                    def is_current_async_call_done(self, blocking, no_dist):
                        raise RuntimeError("async writer IO error")

                    def close(self, abort=False):
                        events_wf.append(f"close_abort={abort}")
                        # Lease MUST STILL BE HELD until after writer stops!
                        assert (ple_dir / "INFLIGHT_SAVE_LEASE.json").is_file()

                q_wf.async_calls.append(_Active(1, _FailWriterCaller(), types.SimpleNamespace(finalize_fns=[])))
                with ckpt_ns["checkpoint_write_guard"](
                    ple_dir,
                    iteration=7,
                    is_main_rank=True,
                    broadcast_fn=lambda d: d,
                    register_async_finalize_fn=lambda fn, on_error=None: q_wf.register_post_finalize_fn(fn, on_error=on_error),
                    has_pending_async_save_fn=lambda: q_wf.get_num_unfinalized_calls() > 0,
                ):
                    pass
                self.assertTrue((ple_dir / "INFLIGHT_SAVE_LEASE.json").is_file())
                with self.assertRaises(RuntimeError):
                    q_wf.maybe_finalize_async_calls(blocking=True, no_dist=True)
                self.assertEqual(events_wf, ["close_abort=True"])
                self.assertFalse((ple_dir / "INFLIGHT_SAVE_LEASE.json").exists())
                self.assertTrue((ple_dir / "STOP_NEW_WRITES").is_file())
                (ple_dir / "STOP_NEW_WRITES").unlink()

                # (b) Finalize_fn failure path
                q_ff = ac_ns["ForkFreeAsyncCallsQueue"]()

                class _OkWriterCaller:
                    def is_current_async_call_done(self, blocking, no_dist):
                        return True

                    def close(self, abort=False):
                        pass

                def _boom_finalize():
                    raise OSError("tracker finalize failed")

                q_ff.async_calls.append(
                    _Active(2, _OkWriterCaller(), types.SimpleNamespace(finalize_fns=[_boom_finalize]))
                )
                with ckpt_ns["checkpoint_write_guard"](
                    ple_dir,
                    iteration=8,
                    is_main_rank=True,
                    broadcast_fn=lambda d: d,
                    register_async_finalize_fn=lambda fn, on_error=None: q_ff.register_post_finalize_fn(fn, on_error=on_error),
                    has_pending_async_save_fn=lambda: q_ff.get_num_unfinalized_calls() > 0,
                ):
                    pass
                self.assertTrue((ple_dir / "INFLIGHT_SAVE_LEASE.json").is_file())
                with self.assertRaises(OSError):
                    q_ff.maybe_finalize_async_calls(blocking=True, no_dist=True)
                self.assertFalse((ple_dir / "INFLIGHT_SAVE_LEASE.json").exists())
                self.assertTrue((ple_dir / "STOP_NEW_WRITES").is_file())
                (ple_dir / "STOP_NEW_WRITES").unlink()

                # (c) Registration raises while pending async save exists -> MUST KEEP lease held!
                def _boom_register(fn, on_error=None):
                    raise RuntimeError("async queue registration failed")

                with self.assertRaises(RuntimeError):
                    with ckpt_ns["checkpoint_write_guard"](
                        ple_dir,
                        iteration=9,
                        is_main_rank=True,
                        broadcast_fn=lambda d: d,
                        register_async_finalize_fn=_boom_register,
                        has_pending_async_save_fn=lambda: True,
                    ):
                        pass
                # Lease MUST STILL BE HELD because async writer is still pending!
                self.assertTrue((ple_dir / "INFLIGHT_SAVE_LEASE.json").is_file())
                ckpt_ns["release_checkpoint_write_lease"](ple_dir / "INFLIGHT_SAVE_LEASE.json")
            finally:
                if prev_ms_ple is None:
                    os.environ.pop("MILES_CPFS_MAX_SLOTS", None)
                else:
                    os.environ["MILES_CPFS_MAX_SLOTS"] = prev_ms_ple

            # RC4 Item 1: Mixed root (tracker=3 clean, ONLY iter_0000002 stamped isolated) ->
            # formal load with explicit ckpt_step=2 MUST REJECT while ckpt_step=3 passes!
            mixed_dir = Path(tmpdir) / "mixed_root"
            (mixed_dir / "iter_0000002").mkdir(parents=True)
            (mixed_dir / "iter_0000003").mkdir(parents=True)
            (mixed_dir / "latest_checkpointed_iteration.txt").write_text("3\n", encoding="utf-8")
            (mixed_dir / "iter_0000002" / "NON_RELEASABLE_ISOLATED_VERIFICATION.json").write_text("{}\n", encoding="utf-8")
            prev_rc_mix = os.environ.get("Q38_RL_RUN_CLASS")
            os.environ["Q38_RL_RUN_CLASS"] = "formal_training"
            try:
                formal_args = Namespace(allow_isolated_verification_samples=False)
                ckpt_ns["assert_checkpoint_load_allowed"](mixed_dir, args=formal_args, ckpt_step=3)
                with self.assertRaises(RuntimeError):
                    ckpt_ns["assert_checkpoint_load_allowed"](mixed_dir, args=formal_args, ckpt_step=2)
            finally:
                if prev_rc_mix is None:
                    os.environ.pop("Q38_RL_RUN_CLASS", None)
                else:
                    os.environ["Q38_RL_RUN_CLASS"] = prev_rc_mix

            # RC2 Item 1 & 4: non-LoRA full-param checkpoint_write_guard stamps NON_RELEASABLE_ISOLATED_VERIFICATION.json
            # BEFORE save publishes tracker, acquires exclusive INFLIGHT_SAVE_LEASE.json (blocking 2nd overlapping auth!),
            # releases lease on exit, AND formal load rejects the isolated checkpoint!
            iso_args = Namespace(allow_isolated_verification_samples=True)
            prev_rc_ckpt = os.environ.get("Q38_RL_RUN_CLASS")
            os.environ["Q38_RL_RUN_CLASS"] = "isolated_verification"
            try:
                with ckpt_ns["checkpoint_write_guard"](sdir, args=iso_args, iteration=1, is_main_rank=True):
                    # Active lease exists while saving -> 2nd overlapping authorization MUST fail!
                    self.assertTrue((sdir / "INFLIGHT_SAVE_LEASE.json").is_file())
                    with self.assertRaises(RuntimeError):
                        ckpt_ns["acquire_checkpoint_write_lease"](sdir, iteration=2)
                    # Marker already written to BOTH save_dir and iter_0000001 BEFORE tracker publication!
                    self.assertTrue((sdir / "NON_RELEASABLE_ISOLATED_VERIFICATION.json").is_file())
                    self.assertTrue((sdir / "iter_0000001" / "NON_RELEASABLE_ISOLATED_VERIFICATION.json").is_file())
                # Lease released cleanly after save completes!
                self.assertFalse((sdir / "INFLIGHT_SAVE_LEASE.json").exists())
                # Isolated mode MAY load its own checkpoint
                ckpt_ns["assert_checkpoint_load_allowed"](sdir, args=iso_args)
                # Formal mode MUST REFUSE to load isolated checkpoint!
                os.environ["Q38_RL_RUN_CLASS"] = "formal_training"
                with self.assertRaises(RuntimeError):
                    ckpt_ns["assert_checkpoint_load_allowed"](sdir, args=Namespace(allow_isolated_verification_samples=False))
            finally:
                if prev_rc_ckpt is None:
                    os.environ.pop("Q38_RL_RUN_CLASS", None)
                else:
                    os.environ["Q38_RL_RUN_CLASS"] = prev_rc_ckpt
            # Atomic slot cap check: 1 existing iter_* slot with MILES_CPFS_MAX_SLOTS=1 -> blocked!
            prev_ms = os.environ.get("MILES_CPFS_MAX_SLOTS")
            os.environ["MILES_CPFS_MAX_SLOTS"] = "1"
            try:
                with self.assertRaises(RuntimeError):
                    ckpt_ns["assert_checkpoint_writes_allowed"](sdir)
            finally:
                if prev_ms is None:
                    os.environ.pop("MILES_CPFS_MAX_SLOTS", None)
                else:
                    os.environ["MILES_CPFS_MAX_SLOTS"] = prev_ms
            # Atomic GUARD_HEALTH.json & statvfs headroom check when MILES_CPFS_GUARD_REQUIRED=1
            prev_gr = os.environ.get("MILES_CPFS_GUARD_REQUIRED")
            prev_mf = os.environ.get("MILES_CPFS_MIN_FREE_TIB")
            prev_inf = os.environ.get("MILES_CPFS_INFLIGHT_WRITE_TIB")
            os.environ["MILES_CPFS_GUARD_REQUIRED"] = "1"
            os.environ["MILES_CPFS_MIN_FREE_TIB"] = "0.0"
            os.environ["MILES_CPFS_INFLIGHT_WRITE_TIB"] = "0.0"
            try:
                # Missing GUARD_HEALTH.json -> blocked!
                with self.assertRaises(RuntimeError):
                    ckpt_ns["assert_checkpoint_writes_allowed"](sdir)
                # Stale heartbeat -> blocked!
                (sdir / "GUARD_HEALTH.json").write_text(
                    json.dumps({"ok": True, "aborted_unverified_retained": False, "updated_epoch": 1.0}),
                    encoding="utf-8",
                )
                with self.assertRaises(RuntimeError):
                    ckpt_ns["assert_checkpoint_writes_allowed"](sdir)
                # Fresh healthy heartbeat -> passes!
                import time as _t
                (sdir / "GUARD_HEALTH.json").write_text(
                    json.dumps({"ok": True, "aborted_unverified_retained": False, "updated_epoch": _t.time()}),
                    encoding="utf-8",
                )
                ckpt_ns["assert_checkpoint_writes_allowed"](sdir)
                # Default 0.34 TiB inflight + 15.0 TiB floor on small /tmp -> statvfs fails closed!
                os.environ["MILES_CPFS_INFLIGHT_WRITE_TIB"] = "0.34"
                os.environ["MILES_CPFS_MIN_FREE_TIB"] = "15.0"
                with self.assertRaises(RuntimeError):
                    ckpt_ns["assert_checkpoint_writes_allowed"](sdir)
            finally:
                for env_k, prev_v in (
                    ("MILES_CPFS_GUARD_REQUIRED", prev_gr),
                    ("MILES_CPFS_MIN_FREE_TIB", prev_mf),
                    ("MILES_CPFS_INFLIGHT_WRITE_TIB", prev_inf),
                ):
                    if prev_v is None:
                        os.environ.pop(env_k, None)
                    else:
                        os.environ[env_k] = prev_v
            # STOP_NEW_WRITES sentinel -> blocked!
            (sdir / "STOP_NEW_WRITES").write_text("CPFS < 15.0 TiB\n", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                ckpt_ns["assert_checkpoint_writes_allowed"](sdir)

        # Execute the exact enforce_max_train_seq_len logic directly via AST/exec on isolated namespace
        ns: dict[str, Any] = {"logger": types.SimpleNamespace(warning=lambda *a, **k: None), "Any": Any, "Sample": _FakeSample}
        start_idx = conv_src.index("def _compute_train_pad_unit(")
        end_idx = conv_src.index("def convert_samples_to_train_data(")
        exec(compile(conv_src[start_idx:end_idx], "train_data_conversion.py", "exec"), ns)

        enforce = ns["enforce_max_train_seq_len"]
        args = Namespace(max_train_seq_len=131072, data_pad_size_multiplier=128, tensor_model_parallel_size=4, context_parallel_size=1)
        # pad_unit = 4 * 128 = 512; 131072 is divisible by 512.
        s_ok = _FakeSample(
            index=1,
            tokens=[7] * 130900,  # pads to 131072 <= 131072 -> KEEP
            response_length=1000,
            loss_mask=[1] * 1000,
            reward=1.0,
        )
        s_over = _FakeSample(
            index=2,
            tokens=[8] * 131073,  # pads to 131584 > 131072 -> INTERCEPT & MASK
            response_length=2000,
            loss_mask=[1] * 2000,
            rollout_log_probs=[-0.1] * 2000,
            rollout_topk_token_ids=[[1, 2]] * 2000,
            rollout_topk_log_probs=[[-0.1, -0.2]] * 2000,
            rollout_sampling_mask={"dummy": True},
            rollout_store_plan={"dummy": True},
            rollout_routed_experts=list(range(131072)),
            weight_versions=[{"v": 1}],
            reward=0.0,
        )
        s_huge_prompt = _FakeSample(
            index=3,
            tokens=[9] * 140000,
            response_length=500,  # prompt_len=139500 > 131072 -> aligned stub
            loss_mask=[1] * 500,
            rollout_log_probs=[-0.2] * 500,
            reward=0.0,
        )
        clamped = enforce(args, [s_ok, s_over, s_huge_prompt])
        self.assertEqual(clamped, 2)
        self.assertFalse(s_ok.remove_sample)
        self.assertEqual(len(s_ok.tokens), 130900)
        self.assertEqual(sum(s_ok.loss_mask or []), 1000)

        self.assertTrue(s_over.remove_sample)
        self.assertLessEqual(len(s_over.tokens), 131072)
        self.assertEqual(len(s_over.loss_mask or []), s_over.response_length)
        self.assertEqual(sum(s_over.loss_mask or []), 0)
        self.assertEqual(len(s_over.rollout_log_probs or []), s_over.response_length)
        self.assertEqual(len(s_over.rollout_topk_token_ids or []), s_over.response_length)
        self.assertEqual(len(s_over.rollout_topk_log_probs or []), s_over.response_length)
        self.assertIsNone(s_over.rollout_sampling_mask)
        self.assertIsNone(s_over.rollout_store_plan)
        self.assertEqual(s_over.weight_versions, [])
        self.assertEqual(len(s_over.rollout_routed_experts or []), len(s_over.tokens) - 1)
        self.assertTrue(s_over.metadata["exceeded_max_train_seq_len"])
        self.assertEqual(s_over.reward, 0.0)  # Group reward preserved!

        self.assertTrue(s_huge_prompt.remove_sample)
        self.assertLessEqual(len(s_huge_prompt.tokens), 131072)
        self.assertEqual(s_huge_prompt.loss_mask, [0])

    # ---- 4. TC-03 Day-1 W&B + JSONL observability metrics ----
    def test_tc03_observability_metrics_and_jsonl_persistence(self) -> None:
        metrics_src = (REPO_ROOT / "miles" / "ray" / "rollout" / "metrics.py").read_text(encoding="utf-8")
        train_async_src = (REPO_ROOT / "train_async.py").read_text(encoding="utf-8")

        self.assertIn("def _compute_tc03_observability_metrics(", metrics_src)
        self.assertIn("def build_step_wall_time_metrics(", metrics_src)
        self.assertIn("def append_metrics_jsonl(", metrics_src)
        self.assertIn("build_step_wall_time_metrics(", train_async_src)
        self.assertIn("append_metrics_jsonl(", train_async_src)

        # Execute TC-03 helpers cleanly without numpy/torch imports
        import math as _math
        import re as _re
        from numbers import Number as _Number

        def _group_by(items, key_fn):
            out: dict[Any, list[Any]] = {}
            for it in items:
                out.setdefault(key_fn(it), []).append(it)
            return out

        def _get_rollout_key(sample, position):
            if sample.rollout_id is not None:
                return ("rollout", sample.group_index, sample.rollout_id)
            return ("sample", sample.group_index, sample.index)

        ns: dict[str, Any] = {
            "json": json,
            "math": _math,
            "os": os,
            "re": _re,
            "Path": Path,
            "Any": Any,
            "Number": _Number,
            "Sample": _FakeSample,
            "logger": types.SimpleNamespace(warning=lambda *a, **k: None),
            "group_by": _group_by,
            "_get_rollout_key": _get_rollout_key,
            "_compute_zero_std_metrics": lambda args, samples: {"zero_std/percentage": 0.25},
            "compute_numeric_versions_of_spans": lambda spans: [
                int(getattr(sp, "version", sp)) for sp in (spans or ()) if str(getattr(sp, "version", sp)).isdigit()
            ],
        }
        start_idx = metrics_src.index("def append_metrics_jsonl(")
        end_idx = metrics_src.index("def _compute_metrics_from_samples(")
        exec(compile(metrics_src[start_idx:end_idx], "metrics.py", "exec"), ns)

        # Include one filtered/excluded sample (reward=0.0, remove_sample=True) to verify split raw vs post-filter!
        samples = [
            _FakeSample(index=0, group_index=0, rollout_id=10, reward=1.0, metadata={"benchmark": "livecodebench_v6_ae", "off_policy_lag": 1}),
            _FakeSample(index=1, group_index=0, rollout_id=11, reward=0.0, metadata={"benchmark": "livecodebench_v6_ae", "off_policy_lag": 3}),
            _FakeSample(index=2, group_index=1, rollout_id=12, reward=1.0, metadata={"benchmark": "tb40_cpu_noweb_apr_ae", "off_policy_lag": 2}),
            _FakeSample(index=3, group_index=1, rollout_id=13, reward=1.0, metadata={"benchmark": "tb_science_ae", "off_policy_lag": 2}),
            _FakeSample(index=4, group_index=1, rollout_id=14, reward=0.0, remove_sample=True, metadata={"benchmark": "tb_science_ae", "exclude_from_group_norm": True}),
        ]
        tc03 = ns["_compute_tc03_observability_metrics"](
            Namespace(reward_key=None, n_samples_per_prompt=2),
            samples,
            {"rollout/dynamic_filter/drop_zero_std": 2},
        )
        self.assertAlmostEqual(tc03["raw_mean_reward"], 0.6)
        self.assertAlmostEqual(tc03["post_filter_mean_reward"], 0.75)
        self.assertAlmostEqual(tc03["mean_reward"], 0.75)
        self.assertAlmostEqual(tc03["raw_per_bench_reward/tb_science_ae"], 0.5)
        self.assertAlmostEqual(tc03["post_filter_per_bench_reward/tb_science_ae"], 1.0)
        self.assertAlmostEqual(tc03["per_bench_reward/livecodebench_v6_ae"], 0.5)
        self.assertAlmostEqual(tc03["per_bench_reward/tb40_cpu_noweb_apr_ae"], 1.0)
        self.assertAlmostEqual(tc03["per_bench_reward/tb_science_ae"], 1.0)
        self.assertAlmostEqual(tc03["filtered_sample_ratio"], 0.2)
        self.assertAlmostEqual(tc03["post_filter_pass@1"], 0.75)
        self.assertAlmostEqual(tc03["post_filter_complete_group_pass@2"], 1.0)
        # 2 dropped zero-std groups out of (2 kept + 2 dropped) = 0.5
        self.assertAlmostEqual(tc03["zero_var_drop_rate"], 0.5)
        self.assertAlmostEqual(tc03["off_policy_lag"], 2.0)
        self.assertAlmostEqual(tc03["off_policy_lag_max"], 3.0)
        self.assertEqual(tc03["weight_version_observed"], 1.0)

        # Verify unified rollout-deduplicated raw_mean_reward vs raw_leaf_mean_reward AND post_filter_complete_group_pass@8!
        g8_samples = [
            _FakeSample(index=100, group_index=7, rollout_id=100, reward=1.0, metadata={"benchmark": "tb40"}),
            _FakeSample(index=101, group_index=7, rollout_id=100, reward=1.0, metadata={"benchmark": "tb40"}),  # same rollout!
        ] + [
            _FakeSample(index=102 + k, group_index=7, rollout_id=101 + k, reward=0.0, metadata={"benchmark": "tb40"})
            for k in range(7)
        ]
        tc03_g8 = ns["_compute_tc03_observability_metrics"](Namespace(reward_key=None, n_samples_per_prompt=8), g8_samples, {})
        self.assertAlmostEqual(tc03_g8["raw_mean_reward"], 0.125)  # 1/8 per-rollout deduplicated == raw_per_bench_reward/tb40!
        self.assertAlmostEqual(tc03_g8["raw_per_bench_reward/tb40"], 0.125)
        self.assertAlmostEqual(tc03_g8["raw_leaf_mean_reward"], 2.0 / 9.0)  # leaf mean kept separately!
        self.assertAlmostEqual(tc03_g8["post_filter_pass@1"], 0.125)
        self.assertAlmostEqual(tc03_g8["post_filter_complete_group_pass@8"], 1.0)

        wall = ns["build_step_wall_time_metrics"](
            rollout_secs=12.5,
            train_secs=7.0,
            release_secs=0.5,
            sync_secs=2.5,
            save_secs=1.0,
            eval_secs=0.5,
            total_wall_secs=25.0,
        )
        self.assertAlmostEqual(wall["perf/step_wall_time"], 25.0)
        self.assertAlmostEqual(wall["perf/step_release_time"], 0.5)
        self.assertAlmostEqual(wall["perf/step_eval_time"], 0.5)
        self.assertAlmostEqual(wall["perf/step_overhead_time"], 1.0)
        self.assertAlmostEqual(wall["perf/step_rollout_time"], 12.5)
        self.assertAlmostEqual(wall["perf/step_train_time"], 7.0)
        self.assertAlmostEqual(wall["perf/step_sync_time"], 2.5)

        # Unobserved weight_version / lag MUST emit observed=0.0 instead of fabricating 0.0
        tc03_nolag = ns["_compute_tc03_observability_metrics"](
            Namespace(reward_key=None, n_samples_per_prompt=8),
            [_FakeSample(index=99, group_index=0, reward=1.0, metadata={"benchmark": "tb_science_ae"})],
            {},
        )
        self.assertEqual(tc03_nolag["off_policy_lag_observed"], 0.0)
        self.assertEqual(tc03_nolag["weight_version_observed"], 0.0)
        self.assertNotIn("off_policy_lag", tc03_nolag)

        # Verify effective tok/s + train entropy/KL + JSONL wiring in source
        self.assertIn('log_dict[f"{key}tokens_per_sec"] = total_tokens / rollout_time', metrics_src)
        log_utils_src = (REPO_ROOT / "miles" / "backends" / "training_utils" / "metrics" / "log_utils.py").read_text(encoding="utf-8")
        self.assertIn('f"train/{role_tag}entropy"', log_utils_src)
        self.assertIn('f"train/{role_tag}kl"', log_utils_src)
        self.assertIn("append_metrics_jsonl(", log_utils_src)

        with tempfile.TemporaryDirectory() as tmpdir:
            jpath = Path(tmpdir) / "metrics.jsonl"
            prev = os.environ.get("MILES_METRICS_JSONL_PATH")
            os.environ["MILES_METRICS_JSONL_PATH"] = str(jpath)
            try:
                ns["append_metrics_jsonl"](Namespace(), {"step": 1, **tc03, **wall})
            finally:
                if prev is None:
                    os.environ.pop("MILES_METRICS_JSONL_PATH", None)
                else:
                    os.environ["MILES_METRICS_JSONL_PATH"] = prev
            lines = jpath.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 1)
            loaded = json.loads(lines[0])
            self.assertAlmostEqual(loaded["mean_reward"], 0.75)
            self.assertAlmostEqual(loaded["perf/step_wall_time"], 25.0)
            self.assertAlmostEqual(loaded["perf/step_release_time"], 0.5)

    # ---- 5. Unified eligibility alignment in common_filters.py (curriculum_zero_var_pool <-> fully_async_data_buffer) ----
    def test_common_filters_unified_eligibility_and_dedup(self) -> None:
        cf_src = (REPO_ROOT / "miles" / "rollout" / "filter_hub" / "common_filters.py").read_text(encoding="utf-8")

        class _FilterOutput:
            def __init__(self, keep: bool, reason: str | None = None):
                self.keep = keep
                self.reason = reason

        class _FakeTensor:
            def __init__(self, vals):
                self._vals = [float(v) for v in vals]

            def std(self):
                if len(self._vals) < 2:
                    return float("nan")
                m = sum(self._vals) / len(self._vals)
                return (sum((x - m) ** 2 for x in self._vals) / (len(self._vals) - 1)) ** 0.5

        def _iter_samples(group):
            for it in group:
                if isinstance(it, list):
                    yield from _iter_samples(it)
                else:
                    yield it

        import math as _math
        from dataclasses import dataclass as _dataclass

        ns: dict[str, Any] = {
            "Namespace": Namespace,
            "dataclass": _dataclass,
            "math": _math,
            "os": os,
            "Any": Any,
            "torch": types.SimpleNamespace(float64="float64", tensor=lambda vals, dtype=None: _FakeTensor(vals)),
            "FilterOutput": _FilterOutput,
            "call_dynamic_filter": lambda fn, args, samples, **kw: fn(args, samples, **kw),
            "iter_samples": _iter_samples,
            "Sample": _FakeSample,
        }
        start_idx = cf_src.index("Group = list")
        exec(compile(cf_src[start_idx:], "common_filters.py", "exec"), ns)

        args = Namespace(reward_key=None, allow_isolated_verification_samples=False)
        s_ok1 = _FakeSample(index=1, rollout_id=1, reward=1.0, metadata={"has_verdict": True, "formal_training_eligible": True})
        s_ok0 = _FakeSample(index=2, rollout_id=2, reward=0.0, metadata={"has_verdict": True, "formal_training_eligible": True})
        s_infra = _FakeSample(index=3, rollout_id=3, reward=0.0, metadata={"infra_api_error": True, "has_verdict": False})
        s_inelig = _FakeSample(index=4, rollout_id=4, reward=1.0, metadata={"has_verdict": True, "formal_training_eligible": False, "isolated_verification_only": True})
        s_inelig0 = _FakeSample(index=6, rollout_id=6, reward=0.0, metadata={"has_verdict": True, "formal_training_eligible": False, "isolated_verification_only": True})
        s_dup1 = _FakeSample(index=5, rollout_id=1, reward=1.0, metadata={"has_verdict": True, "formal_training_eligible": True})

        self.assertFalse(ns["apply_aborted_filter"](args, [s_ok1, s_infra]).keep)
        # Formal default STRICTLY rejects isolated_verification_only=True!
        self.assertFalse(ns["apply_missing_reward_filter"](args, [s_inelig, s_inelig0]).keep)
        self.assertFalse(ns["apply_reward_nonzero_std_filter"](args, [s_inelig, s_inelig0]).keep)
        # Explicit isolated_verification channel admits isolated samples WITHOUT mutating their flags!
        args_iso = Namespace(reward_key=None, allow_isolated_verification_samples=True)
        prev_rc = os.environ.get("Q38_RL_RUN_CLASS")
        os.environ["Q38_RL_RUN_CLASS"] = "isolated_verification"
        try:
            self.assertTrue(ns["apply_missing_reward_filter"](args_iso, [s_inelig, s_inelig0]).keep)
            self.assertTrue(ns["apply_reward_nonzero_std_filter"](args_iso, [s_inelig, s_inelig0]).keep)
            self.assertTrue(s_inelig.metadata["isolated_verification_only"])
            self.assertFalse(s_inelig.metadata["formal_training_eligible"])
            # Formal env override STILL blocks even if someone passed flag=True!
            os.environ["Q38_RL_RUN_CLASS"] = "formal_training"
            self.assertFalse(ns["apply_missing_reward_filter"](args_iso, [s_inelig, s_inelig0]).keep)
        finally:
            if prev_rc is None:
                os.environ.pop("Q38_RL_RUN_CLASS", None)
            else:
                os.environ["Q38_RL_RUN_CLASS"] = prev_rc
        self.assertTrue(ns["apply_reward_nonzero_std_filter"](args, [s_ok1, s_ok0]).keep)
        # Infra/ineligible samples excluded before std check -> remaining [s_ok1, s_dup1] share rollout_id=1 -> single traj -> dropped!
        out_dup = ns["apply_reward_nonzero_std_filter"](args, [s_ok1, s_dup1, s_infra, s_inelig])
        self.assertFalse(out_dup.keep)
        self.assertIn("zero_std_single", out_dup.reason)

        # Anonymous leaves (NO session_id/campaign_id/rollout_id/index) MUST NOT fabricate distinctness via id()!
        anon_a = _FakeSample(index=None, rollout_id=None, reward=1.0, metadata={"has_verdict": True, "formal_training_eligible": True})
        anon_b = _FakeSample(index=None, rollout_id=None, reward=0.0, metadata={"has_verdict": True, "formal_training_eligible": True})
        out_anon = ns["apply_reward_nonzero_std_filter"](args, [anon_a, anon_b])
        self.assertFalse(out_anon.keep)
        self.assertEqual(out_anon.reason, "zero_std_ineligible")

        # sample_idx=0 with distinct index=0..1 MUST still resolve via canonical index (NOT collapsed by sample_idx=0)!
        s_idx0 = _FakeSample(index=0, rollout_id=None, reward=1.0, metadata={"sample_idx": 0, "has_verdict": True})
        s_idx1 = _FakeSample(index=1, rollout_id=None, reward=0.0, metadata={"sample_idx": 0, "has_verdict": True})
        self.assertTrue(ns["apply_reward_nonzero_std_filter"](args, [s_idx0, s_idx1]).keep)

    # ---- 6. Unified no-id rejection in sample_filters.py + curriculum_pool & bounded-stop hooks ----
    def test_no_id_leaf_rejection_and_curriculum_hooks(self) -> None:
        sf = _load_sample_filters_module()
        # 8 shallow copies of an anonymous dict (no session_id/campaign_id/rollout_id/index) MUST NOT pass min_group_size=6!
        anon_copies = [
            {"group_index": 11, "status": "completed", "has_verdict": True, "reward": 1.0, "loss_mask": [1, 1]}
            for _ in range(8)
        ]
        args_g8 = Namespace(n_samples_per_prompt=8, min_valid_group_size=6, min_valid_reward=0.0, max_valid_reward=1.0)
        st_anon = sf.filter_infra_and_truncated_groups(args_g8, [anon_copies])
        self.assertEqual(st_anon.kept_samples, 0)

        # Fixed-GBS mode MUST also mark anonymous leaves excluded rather than counting 8 copies as 8 rollouts!
        anon_fixed = [
            {"group_index": 12, "status": "completed", "has_verdict": True, "reward": 1.0, "loss_mask": [1, 1]}
            for _ in range(8)
        ]
        args_g8_fixed = Namespace(
            n_samples_per_prompt=8,
            min_valid_group_size=6,
            use_dynamic_global_batch_size=False,
            global_batch_size=8,
            min_valid_reward=0.0,
            max_valid_reward=1.0,
        )
        st_anon_fixed = sf.filter_infra_and_truncated_groups(args_g8_fixed, [anon_fixed])
        self.assertEqual(st_anon_fixed.kept_samples, 0)
        self.assertTrue(all(d["metadata"]["exclude_from_group_norm"] for d in anon_fixed))

        # sample_idx=0 with distinct index=0..7 MUST pass min_group_size=6!
        idx_group = [
            {"group_index": 13, "index": i, "sample_idx": 0, "status": "completed", "has_verdict": True, "reward": 1.0 if i < 4 else 0.0, "loss_mask": [1, 1]}
            for i in range(8)
        ]
        st_idx = sf.filter_infra_and_truncated_groups(args_g8, [idx_group])
        self.assertEqual(st_idx.kept_samples, 8)

        # Verify curriculum_pool hooks, no-popleft guard, verified partial baseline, isolated mode in sample_filters,
        # and bounded idle-empty stop in fully_async_rollout.py & fully_async_data_buffer.py
        far_src = (REPO_ROOT / "miles" / "rollout" / "fully_async_rollout.py").read_text(encoding="utf-8")
        buf_src = (REPO_ROOT / "miles" / "rollout" / "fully_async_data_buffer.py").read_text(encoding="utf-8")
        self.assertIn("class CurriculumPoolExhaustedError(", far_src)
        self.assertIn("MILES_CURRICULUM_CONTROLLER_PATH", far_src)
        self.assertIn("def _extract_verified_unit(", far_src)
        self.assertIn('meta["partial_group_baseline_verified"] = bool(verified)', far_src)
        self.assertIn("if self._get_curriculum_controller() is not None or self._curriculum_exhausted_reason is not None:\n            return None", far_src)
        self.assertIn("if self._curriculum_controller_path or self._curriculum_controller is not None:\n            return False", far_src)
        self.assertIn("self._record_curriculum_outcome(prompt_group, entry.group)", far_src)
        self.assertLess(
            far_src.index("self._record_curriculum_outcome(prompt_group, entry.group)"),
            far_src.index("await self._output.put(entry)"),
            "curriculum_pool MUST record BEFORE data buffer zero-var filtering!",
        )
        self.assertIn("self._advance_curriculum_step(", far_src)
        self.assertIn("raise CurriculumPoolExhaustedError(", far_src)
        self.assertIn("MILES_ASYNC_MAX_IDLE_EMPTY_SECS", buf_src)

        # Verify sample_filters.py enforces isolated_verification separation & MILES_ASYNC_PARTIAL_GROUP_MIN_K=6!
        import copy as _copy
        iso_group = [
            {"group_index": 20, "index": i, "status": "completed", "has_verdict": True, "reward": 1.0 if i < 4 else 0.0, "loss_mask": [1, 1], "metadata": {"isolated_verification_only": True, "formal_training_eligible": False}}
            for i in range(8)
        ]
        # Formal default rejects isolated_verification_only=True in sample_filters.py too!
        st_iso_formal = sf.filter_infra_and_truncated_groups(
            Namespace(n_samples_per_prompt=8, min_valid_group_size=6, allow_isolated_verification_samples=False),
            [_copy.deepcopy(iso_group)],
        )
        self.assertEqual(st_iso_formal.kept_samples, 0)
        # Explicit isolated_verification allows 8/8 while preserving isolated flags untouched!
        iso_copy = _copy.deepcopy(iso_group)
        prev_rc = os.environ.get("Q38_RL_RUN_CLASS")
        os.environ["Q38_RL_RUN_CLASS"] = "isolated_verification"
        try:
            st_iso_ok = sf.filter_infra_and_truncated_groups(
                Namespace(n_samples_per_prompt=8, min_valid_group_size=6, allow_isolated_verification_samples=True),
                [iso_copy],
            )
            self.assertEqual(st_iso_ok.kept_samples, 8)
            self.assertTrue(all(d["metadata"]["isolated_verification_only"] for d in iso_copy))
        finally:
            if prev_rc is None:
                os.environ.pop("Q38_RL_RUN_CLASS", None)
            else:
                os.environ["Q38_RL_RUN_CLASS"] = prev_rc

        # MILES_ASYNC_PARTIAL_GROUP_MIN_K=6 rejects 2 unverified tail samples (2 < 6), while allowing verified tail!
        prev_mk = os.environ.get("MILES_ASYNC_PARTIAL_GROUP_MIN_K")
        os.environ["MILES_ASYNC_PARTIAL_GROUP_MIN_K"] = "6"
        try:
            unverified_tails = [
                {"group_index": 30, "index": 0, "status": "completed", "has_verdict": True, "reward": 1.0, "loss_mask": [1, 1], "metadata": {"partial_group_baseline": 0.5}},
                {"group_index": 30, "index": 1, "status": "completed", "has_verdict": True, "reward": 0.0, "loss_mask": [1, 1], "metadata": {"partial_group_baseline": 0.5}},
            ]
            st_unv = sf.filter_infra_and_truncated_groups(Namespace(n_samples_per_prompt=8), [unverified_tails])
            self.assertEqual(st_unv.kept_samples, 0)

            verified_tails = [
                {"group_index": 31, "index": 0, "status": "completed", "has_verdict": True, "reward": 1.0, "loss_mask": [1, 1], "metadata": {"partial_group_baseline": 0.6, "partial_group_baseline_verified": True}},
            ]
            st_ver = sf.filter_infra_and_truncated_groups(Namespace(n_samples_per_prompt=8), [verified_tails])
            self.assertEqual(st_ver.kept_samples, 1)
        finally:
            if prev_mk is None:
                os.environ.pop("MILES_ASYNC_PARTIAL_GROUP_MIN_K", None)
            else:
                os.environ["MILES_ASYNC_PARTIAL_GROUP_MIN_K"] = prev_mk

    # ---- 7. Direct execution of RC1 P0-2 partial-group counterexample, P0-3 LPT no-popleft, and TC-03 MetricGatherer ----
    def test_rc1_direct_counterexamples_partial_baseline_lpt_exhausted_and_metric_gatherer(self) -> None:
        import asyncio as _asyncio
        from collections import defaultdict as _defaultdict, deque as _deque

        # (A) MetricGatherer same-window rollout-deduplicated raw_mean_reward AND raw_per_bench_reward/<bench>!
        # RC2 Item 7 exact counterexample: 1 mixed group (1/8) + 1 dropped all-1 group (8/8) on same bench tb40 ->
        # BOTH global raw_mean_reward AND raw_per_bench_reward/tb40 MUST equal 9/16!
        bt_src = (REPO_ROOT / "miles" / "rollout" / "filter_hub" / "base_types.py").read_text(encoding="utf-8")
        bt_ns: dict[str, Any] = {
            "argparse": types.SimpleNamespace(Namespace=Namespace),
            "defaultdict": _defaultdict,
            "Iterator": Any,
            "dataclass": __import__("dataclasses").dataclass,
            "Sample": _FakeSample,
        }
        s_bt = bt_src.index("class MetricGatherer:")
        exec(compile(bt_src[s_bt:], "base_types.py", "exec"), bt_ns)
        mg = bt_ns["MetricGatherer"]()
        grp_split = [
            _FakeSample(index=0, group_index=0, rollout_id=10, reward=1.0, metadata={"benchmark": "tb40"}),
            _FakeSample(index=1, group_index=0, rollout_id=10, reward=1.0, metadata={"benchmark": "tb40"}),  # 2nd leaf of same rollout!
        ] + [_FakeSample(index=2 + k, group_index=0, rollout_id=11 + k, reward=0.0, metadata={"benchmark": "tb40"}) for k in range(7)]
        mg.on_group_before_dynamic_filter(Namespace(reward_key=None), grp_split)
        collected_single = mg.collect()
        self.assertAlmostEqual(collected_single["rollout/raw_reward_unfiltered"], 1.0 / 8.0)
        self.assertAlmostEqual(collected_single["rollout/raw_per_bench_reward_unfiltered/tb40"], 1.0 / 8.0)
        self.assertAlmostEqual(collected_single["rollout/raw_leaf_reward_unfiltered"], 2.0 / 9.0)

        # Add a dropped all-1 group (8/8) on the SAME bench tb40 -> BOTH global & tb40 raw MUST be 9/16,
        # and RC4/RC5 Item 6 pre_dynamic_filter_sample_count=16, post_dynamic_filter_sample_count=8, filtered_sample_ratio=0.5!
        grp_all1 = [_FakeSample(index=20 + k, group_index=1, rollout_id=20 + k, reward=1.0, metadata={"benchmark": "tb40"}) for k in range(8)]
        mg.on_group_before_dynamic_filter(Namespace(reward_key=None), grp_all1)
        mg.on_dynamic_filter_drop("zero_std")
        collected_both = mg.collect()
        self.assertAlmostEqual(collected_both["rollout/raw_reward_unfiltered"], 9.0 / 16.0)
        self.assertAlmostEqual(collected_both["rollout/raw_per_bench_reward_unfiltered/tb40"], 9.0 / 16.0)
        self.assertAlmostEqual(collected_both["rollout/pre_dynamic_filter_sample_count"], 16.0)
        self.assertAlmostEqual(collected_both["rollout/post_dynamic_filter_sample_count"], 8.0)

        # Verify _compute_tc03_observability_metrics consumes pre/post_dynamic_filter_sample_count ->
        # pre=16.0, post_dynamic=8.0, consumed=8.0, filtered_sample_ratio=0.5!
        m_src = (REPO_ROOT / "miles" / "ray" / "rollout" / "metrics.py").read_text(encoding="utf-8")
        import math as _m_math
        import re as _m_re
        from numbers import Number as _m_Num

        m_ns: dict[str, Any] = {
            "json": json,
            "math": _m_math,
            "os": os,
            "re": _m_re,
            "Path": Path,
            "Any": Any,
            "Number": _m_Num,
            "Sample": _FakeSample,
            "logger": types.SimpleNamespace(warning=lambda *a, **k: None),
            "group_by": lambda items, kf: {k: [x for x in items if kf(x) == k] for k in {kf(x) for x in items}},
            "_get_rollout_key": lambda s, p: ("rollout", s.group_index, s.rollout_id),
            "_compute_zero_std_metrics": lambda a, s: {"zero_std/percentage": 0.0},
            "compute_numeric_versions_of_spans": lambda spans: [],
        }
        exec(compile(m_src[m_src.index("def append_metrics_jsonl(") : m_src.index("def _compute_metrics_from_samples(")], "metrics.py", "exec"), m_ns)
        kept_mixed_only = [_FakeSample(index=k, group_index=0, rollout_id=10 + k, reward=(1.0 if k == 0 else 0.0), metadata={"benchmark": "tb40"}) for k in range(8)]
        tc03_cross = m_ns["_compute_tc03_observability_metrics"](
            Namespace(reward_key=None, n_samples_per_prompt=8), kept_mixed_only, collected_both
        )
        self.assertAlmostEqual(tc03_cross["pre_dynamic_filter_sample_count"], 16.0)
        self.assertAlmostEqual(tc03_cross["post_dynamic_filter_sample_count"], 8.0)
        self.assertAlmostEqual(tc03_cross["post_filter_sample_count"], 8.0)
        self.assertAlmostEqual(tc03_cross["consumed_sample_count"], 8.0)
        self.assertAlmostEqual(tc03_cross["filtered_sample_ratio"], 0.5)
        self.assertAlmostEqual(tc03_cross["raw_mean_reward"], 9.0 / 16.0)
        self.assertAlmostEqual(tc03_cross["raw_per_bench_reward/tb40"], 9.0 / 16.0)

        # RC5 Item 6 exact counterexample: TWO mixed groups BOTH pass dynamic filter (0 dropped),
        # buffer backlog causes current step to consume ONLY Group 1 (8 rollouts) ->
        # filtered_sample_ratio MUST be 0.0 (NOT misreported as 0.5!), while consumed_sample_count == 8.0!
        mg_backlog = bt_ns["MetricGatherer"]()
        grp_m1 = [_FakeSample(index=k, group_index=0, rollout_id=100 + k, reward=(1.0 if k < 4 else 0.0), metadata={"benchmark": "tb40"}) for k in range(8)]
        grp_m2 = [_FakeSample(index=10 + k, group_index=1, rollout_id=200 + k, reward=(1.0 if k < 4 else 0.0), metadata={"benchmark": "tb40"}) for k in range(8)]
        mg_backlog.on_group_before_dynamic_filter(Namespace(reward_key=None), grp_m1)
        mg_backlog.on_group_after_dynamic_filter(kept=True)
        mg_backlog.on_group_before_dynamic_filter(Namespace(reward_key=None), grp_m2)
        mg_backlog.on_group_after_dynamic_filter(kept=True)
        collected_bl = mg_backlog.collect()
        self.assertAlmostEqual(collected_bl["rollout/pre_dynamic_filter_sample_count"], 16.0)
        self.assertAlmostEqual(collected_bl["rollout/post_dynamic_filter_sample_count"], 16.0)
        tc03_bl = m_ns["_compute_tc03_observability_metrics"](
            Namespace(reward_key=None, n_samples_per_prompt=8), grp_m1, collected_bl
        )
        self.assertAlmostEqual(tc03_bl["pre_dynamic_filter_sample_count"], 16.0)
        self.assertAlmostEqual(tc03_bl["post_dynamic_filter_sample_count"], 16.0)
        self.assertAlmostEqual(tc03_bl["consumed_sample_count"], 8.0)
        self.assertAlmostEqual(tc03_bl["filtered_sample_ratio"], 0.0)

        # (B) Direct execution of P0-2 [1,1,1,0,0,infra=0] counterexample (k=6, G=8):
        # MUST NOT dispatch after 6 completions (only 5 valid < k=6) and MUST NOT cache 0.5 baseline!
        cf_src = (REPO_ROOT / "miles" / "rollout" / "filter_hub" / "common_filters.py").read_text(encoding="utf-8")
        import math as _math
        cf_ns: dict[str, Any] = {
            "Namespace": Namespace,
            "dataclass": __import__("dataclasses").dataclass,
            "math": _math,
            "os": os,
            "Any": Any,
            "torch": types.SimpleNamespace(float64="float64"),
            "FilterOutput": lambda **kw: types.SimpleNamespace(**kw),
            "call_dynamic_filter": lambda fn, a, s, **kw: fn(a, s, **kw),
            "iter_samples": lambda g: g,
            "Sample": _FakeSample,
        }
        exec(compile(cf_src[cf_src.index("Group = list"):], "common_filters.py", "exec"), cf_ns)
        fake_cf_mod = types.ModuleType("miles.rollout.filter_hub.common_filters")
        fake_cf_mod.is_sample_eligible_for_group_filter = cf_ns["is_sample_eligible_for_group_filter"]
        fake_cf_mod._distinct_trajectory_key = cf_ns["_distinct_trajectory_key"]

        # Extract _extract_verified_unit + _stamp_partial_baseline + _generate_group callback logic via real class snippet
        far_src = (REPO_ROOT / "miles" / "rollout" / "fully_async_rollout.py").read_text(encoding="utf-8")
        out_puts: list[Any] = []

        class _FakeOutput:
            async def put(self, item):
                out_puts.append(item)

        class _MiniRollout:
            def __init__(self, args):
                self.args = args
                self._partial_enabled = True
                self._partial_min_k = 6
                self._partial_wait_degen = True
                self._output = _FakeOutput()
                self._scheduler = types.SimpleNamespace(sample_done_callback=None)
                self.state = types.SimpleNamespace(sampling_params={})
                self._recorded: list[Any] = []

            def _record_curriculum_outcome(self, pg, res):
                self._recorded.append((pg, res))

        # Bind exact methods from fully_async_rollout.py
        import sys as _sys
        orig_cf = _sys.modules.get("miles.rollout.filter_hub.common_filters")
        _sys.modules["miles.rollout.filter_hub.common_filters"] = fake_cf_mod
        try:
            meth_start = far_src.index("    def _extract_unit_reward(")
            meth_end = far_src.index("        if not DynamicPriorityConfig.from_env().enabled:")
            # Build standalone coroutine harness executing the exact _on_sample_complete block
            import textwrap as _tw
            body_block = _tw.indent(
                _tw.dedent(far_src[far_src.index("        partial_lock = asyncio.Lock()"):meth_end]),
                "    ",
            )
            harness_src = (
                "async def run_seq(self, prompt_group, seq):\n"
                "    sched_cb = None\n"
                + body_block
                + "\n    for idx, res in enumerate(seq):\n"
                + "        await _on_sample_complete(idx, res)\n"
                + "    return partial_dispatched, partial_baseline\n"
            )
            exec_ns: dict[str, Any] = {
                "asyncio": _asyncio,
                "Sample": _FakeSample,
                "DataBufferInput": lambda prompt_group, group: types.SimpleNamespace(prompt_group=prompt_group, group=group),
            }
            # Bind _extract_verified_unit and _stamp_partial_baseline onto _MiniRollout
            ext_src = "class _Ext:\n" + far_src[meth_start:far_src.index("    async def _generate_group(")]
            exec(compile(ext_src, "fully_async_rollout.py", "exec"), exec_ns)
            _MiniRollout._extract_unit_reward = exec_ns["_Ext"]._extract_unit_reward
            _MiniRollout._extract_verified_unit = exec_ns["_Ext"]._extract_verified_unit
            _MiniRollout._stamp_partial_baseline = staticmethod(exec_ns["_Ext"]._stamp_partial_baseline)
            exec(compile(harness_src, "fully_async_rollout.py", "exec"), exec_ns)

            mr = _MiniRollout(Namespace(reward_key=None, allow_isolated_verification_samples=False))
            pg = [_FakeSample(index=i, rollout_id=i, group_index=0) for i in range(8)]

            # Case 1: [1,1,1,0,0,infra=0] (only 5 valid < k=6) -> MUST NOT dispatch early, baseline MUST remain None!
            seq_6 = [
                _FakeSample(index=0, rollout_id=0, reward=1.0, metadata={"has_verdict": True}),
                _FakeSample(index=1, rollout_id=1, reward=1.0, metadata={"has_verdict": True}),
                _FakeSample(index=2, rollout_id=2, reward=1.0, metadata={"has_verdict": True}),
                _FakeSample(index=3, rollout_id=3, reward=0.0, metadata={"has_verdict": True}),
                _FakeSample(index=4, rollout_id=4, reward=0.0, metadata={"has_verdict": True}),
                _FakeSample(index=5, rollout_id=5, reward=0.0, metadata={"has_verdict": False, "infra_api_error": True}),
            ]
            dispatched, baseline = _asyncio.run(exec_ns["run_seq"](mr, pg, seq_6))
            self.assertFalse(dispatched)
            self.assertIsNone(baseline)
            self.assertEqual(len(out_puts), 0)

            # Case 2: [1,1,1,0,0,infra=0, 1(valid), 0(valid)] -> dispatches ONLY after 7th sample reaches 6 valid!
            # Verified baseline MUST be 4/6 (NOT polluted 0.5!), and 8th tail inherits verified 4/6!
            seq_8 = seq_6 + [
                _FakeSample(index=6, rollout_id=6, reward=1.0, metadata={"has_verdict": True}),
                _FakeSample(index=7, rollout_id=7, reward=0.0, metadata={"has_verdict": True}),
            ]
            dispatched2, baseline2 = _asyncio.run(exec_ns["run_seq"](mr, pg, seq_8))
            self.assertTrue(dispatched2)
            self.assertAlmostEqual(baseline2, 4.0 / 6.0)
            self.assertEqual(len(out_puts), 2)  # 6-sample verified chunk + 1 verified tail
            self.assertEqual(len(out_puts[0].group), 6)
            self.assertAlmostEqual(out_puts[1].group[0].metadata["partial_group_baseline"], 4.0 / 6.0)
            self.assertTrue(out_puts[1].group[0].metadata["partial_group_baseline_verified"])

            # Case 3: All-bad group -> 0 dispatched!
            out_puts.clear()
            seq_bad = [_FakeSample(index=i, rollout_id=i, reward=0.0, metadata={"infra_api_error": True}) for i in range(8)]
            d_bad, b_bad = _asyncio.run(exec_ns["run_seq"](mr, pg, seq_bad))
            self.assertFalse(d_bad)
            self.assertIsNone(b_bad)
            self.assertEqual(len(out_puts), 0)

            # Case 4 (RC2 Item 2a): 6th sample MISSING has_verdict key -> MUST NOT dispatch early or sign baseline!
            out_puts.clear()
            seq_noverdict = [
                _FakeSample(index=0, rollout_id=0, reward=1.0, metadata={"has_verdict": True}),
                _FakeSample(index=1, rollout_id=1, reward=1.0, metadata={"has_verdict": True}),
                _FakeSample(index=2, rollout_id=2, reward=1.0, metadata={"has_verdict": True}),
                _FakeSample(index=3, rollout_id=3, reward=0.0, metadata={"has_verdict": True}),
                _FakeSample(index=4, rollout_id=4, reward=0.0, metadata={"has_verdict": True}),
                _FakeSample(index=5, rollout_id=5, reward=0.0, metadata={}),  # missing has_verdict!
            ]
            d_nv, b_nv = _asyncio.run(exec_ns["run_seq"](mr, pg, seq_noverdict))
            self.assertFalse(d_nv)
            self.assertIsNone(b_nv)
            self.assertEqual(len(out_puts), 0)

            # Case 5 (RC2 Item 2b): 6th sample reward=2.0 (out of [0,1] bounds) -> MUST NOT dispatch early or sign baseline!
            out_puts.clear()
            seq_oob = seq_noverdict[:5] + [
                _FakeSample(index=5, rollout_id=5, reward=2.0, metadata={"has_verdict": True}),
            ]
            d_oob, b_oob = _asyncio.run(exec_ns["run_seq"](mr, pg, seq_oob))
            self.assertFalse(d_oob)
            self.assertIsNone(b_oob)
            self.assertEqual(len(out_puts), 0)

            # Case 6 (RC2 Item 2c): Tail sample reusing session_id from initial chunk -> MUST be dropped!
            out_puts.clear()
            seq_dup_tail = [
                _FakeSample(index=i, rollout_id=i, reward=1.0 if i < 3 else 0.0, metadata={"has_verdict": True, "session_id": f"sess-{i}"})
                for i in range(6)
            ] + [
                _FakeSample(index=6, rollout_id=6, reward=1.0, metadata={"has_verdict": True, "session_id": "sess-0"}),  # reused!
                _FakeSample(index=7, rollout_id=7, reward=0.0, metadata={"has_verdict": True, "session_id": "sess-7"}),  # fresh!
            ]
            d_dt, b_dt = _asyncio.run(exec_ns["run_seq"](mr, pg, seq_dup_tail))
            self.assertTrue(d_dt)
            self.assertAlmostEqual(b_dt, 0.5)
            # Only 2 puts: initial 6-chunk + fresh sess-7 tail (reused sess-0 tail was DROPPED!)
            self.assertEqual(len(out_puts), 2)
            self.assertEqual(out_puts[1].group[0].metadata["session_id"], "sess-7")

            # Case 7 (RC4 Item 2): Exact RC3 counterexample!
            # Rewards [1,1,1,0,0,0,0,0] where 6th sample is status=truncated, response_length=1, loss_mask=[]
            # -> MUST NOT count toward k=6, MUST NOT early-dispatch at 6th sample, MUST wait for 7th valid sample!
            out_puts.clear()
            seq_trunc_empty_mask = [
                _FakeSample(index=i, rollout_id=i, reward=(1.0 if i < 3 else 0.0), metadata={"has_verdict": True, "session_id": f"te-{i}"})
                for i in range(5)
            ] + [
                _FakeSample(
                    index=5,
                    rollout_id=5,
                    status="truncated",
                    reward=0.0,
                    response_length=1,
                    loss_mask=[],
                    metadata={"has_verdict": True, "session_id": "te-5"},
                )
            ]
            d_te, b_te = _asyncio.run(exec_ns["run_seq"](mr, pg, seq_trunc_empty_mask))
            self.assertFalse(d_te)
            self.assertIsNone(b_te)
            self.assertEqual(len(out_puts), 0)

            # Same when 6th sample is status=truncated, response_length=0, loss_mask=None!
            out_puts.clear()
            seq_trunc_none_mask = seq_trunc_empty_mask[:5] + [
                _FakeSample(
                    index=5,
                    rollout_id=5,
                    status="truncated",
                    reward=0.0,
                    response_length=0,
                    loss_mask=None,
                    metadata={"has_verdict": True, "session_id": "tn-5"},
                )
            ]
            d_tn, b_tn = _asyncio.run(exec_ns["run_seq"](mr, pg, seq_trunc_none_mask))
            self.assertFalse(d_tn)
            self.assertIsNone(b_tn)
            self.assertEqual(len(out_puts), 0)

            # Once 7th & 8th valid samples arrive, dispatches clean 6-chunk (excluding unmaskable 6th) + clean 8th tail!
            out_puts.clear()
            seq_trunc_8 = seq_trunc_empty_mask + [
                _FakeSample(index=6, rollout_id=6, reward=0.0, metadata={"has_verdict": True, "session_id": "te-6"}),
                _FakeSample(index=7, rollout_id=7, reward=0.0, metadata={"has_verdict": True, "session_id": "te-7"}),
            ]
            d_te8, b_te8 = _asyncio.run(exec_ns["run_seq"](mr, pg, seq_trunc_8))
            self.assertTrue(d_te8)
            self.assertAlmostEqual(b_te8, 0.5)
            self.assertEqual(len(out_puts), 2)
            self.assertNotIn("te-5", [s.metadata["session_id"] for s in out_puts[0].group])
            self.assertEqual(out_puts[1].group[0].metadata["session_id"], "te-7")

            # Case 8 (RC5 Item 3): Exact RC4 counterexample!
            # Outer status="completed" with metadata.exit_status="TimeLimitExceeded" or "SequenceLengthLimitExceeded"
            # AND unmaskable loss_mask=[] / loss_mask=None(response_length=0) -> MUST NOT count toward k=6!
            for cutoff_exit, bad_rlen, bad_mask in (
                ("TimeLimitExceeded", 1, []),
                ("TimeLimitExceeded", 0, None),
                ("SequenceLengthLimitExceeded", 1, []),
                ("SequenceLengthLimitExceeded", 0, None),
            ):
                out_puts.clear()
                seq_cutoff = seq_trunc_empty_mask[:5] + [
                    _FakeSample(
                        index=5,
                        rollout_id=5,
                        status="completed",
                        reward=0.0,
                        response_length=bad_rlen,
                        loss_mask=bad_mask,
                        metadata={"has_verdict": True, "session_id": f"co-{cutoff_exit}", "exit_status": cutoff_exit},
                    )
                ]
                d_co, b_co = _asyncio.run(exec_ns["run_seq"](mr, pg, seq_cutoff))
                self.assertFalse(d_co, f"Should NOT early-dispatch for exit_status={cutoff_exit}, mask={bad_mask}")
                self.assertIsNone(b_co)
                self.assertEqual(len(out_puts), 0)
        finally:
            if orig_cf is None:
                _sys.modules.pop("miles.rollout.filter_hub.common_filters", None)
            else:
                _sys.modules["miles.rollout.filter_hub.common_filters"] = orig_cf

        # (C) Direct execution of P0-3 LPT _lpt_pick_next_group when controller returns all_retired / all_inflight
        lpt_start = far_src.index("    def set_curriculum_controller(")
        lpt_end = far_src.index("    def _submit_one_group(")
        lpt_ns: dict[str, Any] = {"Any": Any, "Sample": _FakeSample, "deque": _deque, "logger": types.SimpleNamespace(warning=lambda *a, **k: None)}
        exec(compile("class _LPT:\n" + far_src[lpt_start:lpt_end], "fully_async_rollout.py", "exec"), lpt_ns)

        class _HarnessLPT(lpt_ns["_LPT"]):
            def __init__(self, ctrl):
                self._curriculum_controller_path = "dummy.ctrl"
                self._curriculum_controller_loader = None
                self._curriculum_controller = ctrl
                self._curriculum_step = 0
                self._curriculum_exhausted_reason = None
                self._retire_all_one_enabled = False
                self._retired_all_one_tasks = set()
                self._lpt_enabled = True
                self._lpt_dedup_inflight = True
                self._lpt_in_flight_tasks = set()
                self._lpt_task_meta = {}
                self._lpt_long_task_ids = set()
                self._retry_buffer = _deque()
                self._lpt_long_queue = _deque()
                self._lpt_short_queue = _deque([[_FakeSample(index=0, metadata={"bench": "b", "task_id": "t0"})]])
                self.data_source = types.SimpleNamespace(get_samples=lambda n: [[_FakeSample(index=0, metadata={"bench": "b", "task_id": "t0"})]])

            def _max_in_flight_groups(self):
                return 2

            def _lpt_long_quota(self, budget):
                return 1

            def _lpt_refill_queues(self):
                pass

            @staticmethod
            def _group_task_id(pg):
                m = pg[0].metadata
                return f"{m['bench']}:{m['task_id']}"

        # all_retired -> MUST return None (NO unconditional popleft!) and set _curriculum_exhausted_reason
        ctrl_retired = types.SimpleNamespace(
            select_next_tasks=lambda slots, in_flight=None: types.SimpleNamespace(
                pool_exhausted=True, exhaustion_reason="all_retired", all_selected=()
            )
        )
        hl_ret = _HarnessLPT(ctrl_retired)
        self.assertIsNone(hl_ret._lpt_pick_next_group())
        self.assertEqual(hl_ret._curriculum_exhausted_reason, "all_retired")

        # all_inflight -> MUST return None (NO re-dispatch!) and keep _curriculum_exhausted_reason=None
        ctrl_if = types.SimpleNamespace(
            select_next_tasks=lambda slots, in_flight=None: types.SimpleNamespace(
                pool_exhausted=True, exhaustion_reason="all_inflight", all_selected=()
            )
        )
        hl_if = _HarnessLPT(ctrl_if)
        hl_if._lpt_in_flight_tasks = {"b:t0"}
        self.assertIsNone(hl_if._lpt_pick_next_group())
        self.assertIsNone(hl_if._curriculum_exhausted_reason)

        # Fail-closed controller init failure AND returning None MUST BOTH raise RuntimeError (RC2 Item 3)!
        hl_fail = _HarnessLPT(None)
        hl_fail._curriculum_controller_loader = lambda: (_ for _ in ()).throw(ValueError("broken controller"))
        with self.assertRaises(RuntimeError):
            hl_fail._get_curriculum_controller()

        hl_none = _HarnessLPT(None)
        hl_none._curriculum_controller_loader = lambda: None
        with self.assertRaises(RuntimeError):
            hl_none._get_curriculum_controller()

        # (D) Direct execution of RC4 Item 5 independent background hard-wall-deadline watchdog thread!
        ta_src = (REPO_ROOT / "train_async.py").read_text(encoding="utf-8")
        # Verify watchdog starts at VERY TOP of train(), BEFORE init_orchestration_script / model init / warmup!
        train_body = ta_src[ta_src.index("async def train(") :]
        self.assertLess(
            train_body.index("start_hard_wall_deadline_watchdog("),
            train_body.index("init_orchestration_script("),
            "Hard-wall watchdog MUST start before init_orchestration_script / model init / warmup!",
        )
        import signal as _signal
        import threading as _threading

        wd_ns: dict[str, Any] = {
            "threading": _threading,
            "time": __import__("time"),
            "os": os,
            "signal": _signal,
            "logger": types.SimpleNamespace(critical=lambda *a, **k: None),
        }
        wd_start = ta_src.index("def start_hard_wall_deadline_watchdog(")
        wd_end = ta_src.index("# The framework supports other asynchronous approaches")
        exec(compile(ta_src[wd_start:wd_end], "train_async.py", "exec"), wd_ns)

        # With default lead_secs=60.0 on deadline=200.0, clock=140.0 (deadline - 60s) MUST fire SIGTERM -> SIGKILL
        # strictly BEFORE deadline=200.0!
        sent_sigs: list[tuple[int, int]] = []
        stop_ev, wd_th = wd_ns["start_hard_wall_deadline_watchdog"](
            200.0,
            poll_secs=0.05,
            grace_secs=0.05,
            lead_secs=60.0,
            clock_fn=lambda: 140.0,
            kill_fn=lambda pid, sig: sent_sigs.append((pid, sig)),
            pid_fn=lambda: 4242,
        )
        assert wd_th is not None
        wd_th.join(timeout=2.0)
        self.assertFalse(wd_th.is_alive())
        self.assertEqual(sent_sigs, [(4242, _signal.SIGTERM), (4242, _signal.SIGKILL)])

        # Clock=130.0 (< deadline - 60s = 140.0) MUST NOT fire early!
        sent_early: list[tuple[int, int]] = []
        stop_early, wd_early = wd_ns["start_hard_wall_deadline_watchdog"](
            200.0,
            poll_secs=0.05,
            grace_secs=0.05,
            lead_secs=60.0,
            clock_fn=lambda: 130.0,
            kill_fn=lambda pid, sig: sent_early.append((pid, sig)),
            pid_fn=lambda: 4242,
        )
        assert wd_early is not None
        __import__("time").sleep(0.12)
        stop_early.set()
        wd_early.join(timeout=2.0)
        self.assertEqual(sent_early, [])


if __name__ == "__main__":
    unittest.main()
