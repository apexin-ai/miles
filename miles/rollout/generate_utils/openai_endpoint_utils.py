"""
Utilities for the OpenAI endpoint
"""

import asyncio
import hashlib
import logging
import random
from argparse import Namespace

from miles.rollout.generate_utils.sampling_mask import should_return_sampling_mask
from miles.rollout.session.errors import OutputStoreContractError
from miles.rollout.session.priority import (
    DynamicPriorityConfig,
    GroupPriorityTracker,
    lookup_sample_priority_tracker,
)
from miles.rollout.session.samples.codec import (
    COMPUTED_FIELDS,
    COMPUTED_FIELDS_V2,
    ROLLOUT_SAMPLING_MASK_FIELDS,
    SamplesReply,
    decode_samples_and_merge_input_sample,
)
from miles.rollout.session.types import CreateSessionRequest
from miles.utils.http_utils import PostStatusError, post, post_buffer_no_retry
from miles.utils.output_store.plan import StorePlanError
from miles.utils.types import Sample

logger = logging.getLogger(__name__)

_SESSION_REQUEST_TIMEOUT = 120


def _resolve_prefill_group_key(sample: Sample | None) -> str | None:
    """Return a deterministic task/group key shared by all N rollouts of the same prompt."""
    if sample is None:
        return None
    meta = sample.metadata if isinstance(sample.metadata, dict) else {}
    task_id = str(meta.get("instance_id") or meta.get("task_id") or "").strip()
    if task_id:
        bench = str(meta.get("benchmark") or meta.get("bench") or "").strip()
        return f"{bench}:{task_id}" if bench else task_id
    group_idx = getattr(sample, "group_index", None)
    if group_idx is not None:
        return f"group:{group_idx}"
    prompt = getattr(sample, "prompt", None)
    if prompt:
        raw = prompt if isinstance(prompt, str) else str(prompt)
        digest = hashlib.blake2b(raw.encode("utf-8", errors="ignore"), digest_size=8).hexdigest()
        return f"prompt:{digest}"
    return None


class OpenAIEndpointTracer:
    def __init__(
        self,
        router_url: str,
        session_id: str,
        session_server_instance_id: str | None = None,
        samples_wire_fields: tuple[str, ...] = COMPUTED_FIELDS,
        agent_router_url: str | None = None,
        priority_tracker: GroupPriorityTracker | None = None,
    ):
        self.router_url = router_url
        self.session_id = session_id
        self.base_url = f"{router_url}/sessions/{session_id}"
        # The agent may run outside the cluster; the driver's own calls stay on base_url.
        self.agent_base_url = f"{agent_router_url or router_url}/sessions/{session_id}"
        self.session_server_instance_id = session_server_instance_id
        # The samples-wire allowlist must match the server's encode: v1 default,
        # extended under --use-session-server v2 (create() selects from args;
        # direct constructions keep v1).
        self.samples_wire_fields = samples_wire_fields
        self._priority_tracker = priority_tracker

    @property
    def session_server_id(self) -> str:
        """``ip:port`` of the instance owning this session, as recorded in sample metadata."""
        return self.router_url.removeprefix("http://")

    @staticmethod
    async def create(
        args: Namespace,
        *,
        evaluation: bool = False,
        sampling_params: dict | None = None,
        extra_key: str | None = None,
        sample: Sample | None = None,
    ):
        instances = args.session_server_instances
        if not instances:
            raise RuntimeError(
                "session_server_instances is not set. Pass --use-session-server to start the session server."
            )
        # The only routing decision in the system: pick the owning instance once
        # per session; every later touch of the session reuses this URL.
        instance = random.choice(instances)
        session_url = instance.url
        # Drop engine-only sampling fields before validating the session creation body.
        session_params = {
            key: value for key, value in (sampling_params or {}).items() if key in CreateSessionRequest.model_fields
        }
        priority_tracker = None
        priority_fields: dict = {}
        if not evaluation and DynamicPriorityConfig.from_env().enabled:
            priority_tracker = lookup_sample_priority_tracker(sample)
            if priority_tracker is not None:
                priority_fields = priority_tracker.initial_create_fields()
        prefill_group_key = _resolve_prefill_group_key(sample)
        body = CreateSessionRequest.model_validate(
            {
                **session_params,
                **priority_fields,
                "evaluation": evaluation,
                "extra_key": extra_key,
                "prefill_group_key": prefill_group_key,
            }
        )
        use_v2 = args.use_session_server == "v2"
        samples_wire_fields = COMPUTED_FIELDS_V2 if use_v2 else COMPUTED_FIELDS
        if should_return_sampling_mask(args, sampling_params, evaluation=evaluation):
            samples_wire_fields += ROLLOUT_SAMPLING_MASK_FIELDS
        response = await post(f"{session_url}/sessions", body.model_dump(exclude_none=True), action="post")
        session_id = response["session_id"]
        if priority_tracker is not None:
            priority_tracker.register_session(session_url, session_id)
        return OpenAIEndpointTracer(
            router_url=session_url,
            session_id=session_id,
            session_server_instance_id=instance.instance_id,
            samples_wire_fields=samples_wire_fields,
            agent_router_url=instance.external_url,
            priority_tracker=priority_tracker,
        )

    async def collect_samples(
        self, input_sample: Sample, *, max_seq_len: int | None, agent_metadata: dict | None = None
    ) -> SamplesReply:
        """Fetch server-assembled training samples for this session."""
        body: dict = {"max_seq_len": max_seq_len}
        if agent_metadata is not None:
            body["metadata"] = agent_metadata
        reply = None
        try:
            # Timeouts and transport errors propagate after cleanup, for `generate` to handle.
            payload = await post_buffer_no_retry(
                f"{self.base_url}/samples",
                body,
                timeout=_SESSION_REQUEST_TIMEOUT,
            )
            reply = await asyncio.to_thread(
                decode_samples_and_merge_input_sample,
                payload,
                input_sample,
                fields=self.samples_wire_fields,
            )
        except PostStatusError as exc:
            if exc.status == OutputStoreContractError.status_code:
                # Raised again here so the rollout stops, as for a StorePlanError on /generate.
                raise StorePlanError(f"session {self.session_id}: {exc.body}") from exc
            raise
        finally:
            if self._priority_tracker is not None:
                self._priority_tracker.unregister_session(self.session_id)
            # Without a decoded reply, the session's DELETE also deletes the objects it handed over.
            delete_url = self.base_url if reply is not None else f"{self.base_url}?samples_received=false"
            try:
                await asyncio.wait_for(
                    post(delete_url, {}, action="delete"),
                    timeout=_SESSION_REQUEST_TIMEOUT,
                )
            except Exception as e:
                logger.warning(f"Failed to delete session {self.session_id} after collecting samples: {e}")

        return reply
