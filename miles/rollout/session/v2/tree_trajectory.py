"""Session-as-forest data model: trajectory nodes and attach-point search.

The forest is append-only and ``seq`` (commit order) is the only ordering
key. Everything here is synchronous pure data — serving policy,
concurrency, and tokenization live one layer up in ``session_state``.
"""

from array import array
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from miles.rollout.session.types import SessionRecord
from miles.rollout.session.v2.record_spool import read_spooled_record
from miles.utils.chat_template_utils.message_matcher_hub import SessionMessageMatcher, strict_message_matches

MAX_NODES = 1024


def _common_prefix_len(a: list[int], b: list[int]) -> int:
    """Longest common prefix length, fast-pathed for TITO append-only turns."""
    la, lb = len(a), len(b)
    n = la if la < lb else lb
    if n == 0:
        return 0
    # Fast path 1: exact prefix match (99%+ of turns).
    if a[:n] == b[:n]:
        return n
    # Fast path 2: TITO trimmed a small suffix (<= 16 stop tokens).
    k0 = max(0, n - 16)
    if k0 > 0 and a[:k0] == b[:k0]:
        for i in range(k0, n):
            if a[i] != b[i]:
                return i
        return n
    # Fallback: linear scan.
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n


@dataclass
class TrajectoryNode:
    """End of one model generation (SessionRecord is 1:1 with the node).

    Token IDs are stored in O(T) delta form (``_parent_keep_len`` + compact
    4-byte ``array('i')`` ``_delta_token_ids``) instead of O(T^2) Python
    ``list[int]`` snapshots, and cold ``SessionRecord`` payloads can live on
    local NVMe via ``_record_path`` until ``collect_samples()`` reads them.
    """

    delta_messages: list[dict[str, Any]]
    completion_span: tuple[int, int]  # this node's sampled completion within token_ids
    seq: int  # per-session logical commit order — THE ordering key
    committed_at: float  # wall clock, decoration only (NTP-unsafe; never order by this)
    response_id: str  # upstream response id: the agent-branch <-> leaf join key
    finish_reason: str
    num_tokens: int
    _parent_keep_len: int
    _delta_token_ids: array = field(repr=False)
    _record: SessionRecord | None = field(default=None, repr=False)
    _record_path: Path | None = field(default=None, repr=False)
    spec_meta_info: dict[str, Any] | None = field(default=None, repr=False)
    # Full resolved request for this generation, held by reference: read-only once committed.
    turn_args: dict[str, Any] = field(default_factory=dict)
    parent: "TrajectoryNode | None" = None
    children: list["TrajectoryNode"] = field(default_factory=list, repr=False)

    @property
    def token_ids(self) -> list[int]:
        """Reconstruct full root->node token IDs on demand from O(T) delta arrays."""
        if self.parent is None and self._parent_keep_len == 0:
            return self._delta_token_ids.tolist()
        buf = array("i")
        for node in self.path_nodes():
            if len(buf) > node._parent_keep_len:
                del buf[node._parent_keep_len :]
            buf.extend(node._delta_token_ids)
        return buf.tolist()

    @property
    def record(self) -> SessionRecord:
        """Return the in-memory ``SessionRecord`` or materialize it from NVMe spool."""
        if self._record is not None:
            return self._record
        if self._record_path is not None:
            prompt_len = self.completion_span[0]
            prompt_ids = self.token_ids[:prompt_len]
            return read_spooled_record(self._record_path, prompt_token_ids=prompt_ids)
        raise RuntimeError(f"TrajectoryNode seq={self.seq} has neither in-memory record nor spooled record path")

    @property
    def truncated(self) -> bool:
        return self.finish_reason == "length"

    def path_nodes(self) -> list["TrajectoryNode"]:
        nodes: list[TrajectoryNode] = []
        node: TrajectoryNode | None = self
        while node is not None:
            nodes.append(node)
            node = node.parent
        nodes.reverse()
        return nodes

    def path_messages(self) -> list[dict[str, Any]]:
        return [message for node in self.path_nodes() for message in node.delta_messages]


@dataclass(frozen=True)
class AttachPoint:
    """Result of matching a request against the tree."""

    node: "TrajectoryNode | None"  # None = new root
    matched_messages: int  # request messages consumed by the attach node's path
    best_overlap: int  # diagnostics only: deepest overlap seen, incl. partial deltas


class SessionTree:
    """Forest of trajectory nodes plus the append-only commit surface."""

    def __init__(self) -> None:
        self.roots: list[TrajectoryNode] = []
        self.nodes: list[TrajectoryNode] = []  # creation (seq) order

    def leaves(self) -> list[TrajectoryNode]:
        return [node for node in self.nodes if not node.children]

    def snapshot(self) -> "SessionTree":
        """Copy the tree structure without copying committed messages, tokens or records."""
        tree = SessionTree()
        for node in self.nodes:
            parent = tree.nodes[node.parent.seq] if node.parent is not None else None
            copied = replace(node, parent=parent, children=[])
            tree.nodes.append(copied)
            if parent is None:
                tree.roots.append(copied)
            else:
                parent.children.append(copied)
        return tree

    def create_node(
        self,
        parent: TrajectoryNode | None,
        *,
        delta_messages: list[dict[str, Any]],
        token_ids: list[int],
        completion_span: tuple[int, int],
        committed_at: float,
        response_id: str,
        record: SessionRecord | None = None,
        record_path: Path | None = None,
        spec_meta_info: dict[str, Any] | None = None,
        finish_reason: str,
        turn_args: dict[str, Any] | None = None,
        parent_token_ids: list[int] | None = None,
    ) -> TrajectoryNode:
        if len(self.nodes) >= MAX_NODES:
            raise ValueError(
                f"node cap reached ({MAX_NODES}): the session cannot branch or extend "
                f"further — this almost always means the harness is not replaying "
                f"history verbatim"
            )
        if record is None and record_path is None:
            raise ValueError("create_node requires either record or record_path")
        if parent is None:
            keep_len = 0
            delta_arr = array("i", token_ids)
        else:
            p_ids = parent_token_ids if parent_token_ids is not None else parent.token_ids
            keep_len = _common_prefix_len(p_ids, token_ids)
            delta_arr = array("i", token_ids[keep_len:])
        node = TrajectoryNode(
            delta_messages=list(delta_messages),
            completion_span=completion_span,
            seq=len(self.nodes),
            committed_at=committed_at,
            response_id=response_id,
            finish_reason=finish_reason,
            num_tokens=len(token_ids),
            _parent_keep_len=keep_len,
            _delta_token_ids=delta_arr,
            _record=record,
            _record_path=record_path,
            spec_meta_info=spec_meta_info,
            turn_args=turn_args or {},
            parent=parent,
        )
        self.nodes.append(node)
        if parent is None:
            self.roots.append(node)
        else:
            parent.children.append(node)
        return node

    def find_attach_point(
        self,
        request_messages: list[dict[str, Any]],
        *,
        message_matcher: SessionMessageMatcher | None = None,
    ) -> AttachPoint:
        """Deepest node whose full path messages are a prefix of the request.

        Message equivalence is decided by *message_matcher* (defaults to the
        strict matcher).  A node is only entered after its parent's delta is
        fully consumed; ties on depth (twins whose deltas both match) go to
        the latest ``seq``.  Pure judgment — never mutates the forest.
        """
        matcher = message_matcher if message_matcher is not None else strict_message_matches
        best: TrajectoryNode | None = None
        best_matched = -1
        best_overlap = 0

        stack = [(root, 0) for root in reversed(self.roots)]
        while stack:
            node, offset = stack.pop()
            delta = node.delta_messages
            i = 0
            while (
                i < len(delta)
                and offset + i < len(request_messages)
                and matcher(delta[i], request_messages[offset + i])
            ):
                i += 1
            best_overlap = max(best_overlap, offset + i)
            if i < len(delta):
                continue  # partial delta: this node (and its subtree) is not a candidate
            matched = offset + len(delta)
            if matched > best_matched or (matched == best_matched and best is not None and node.seq > best.seq):
                best, best_matched = node, matched
            stack.extend((child, matched) for child in reversed(node.children))

        if best is None:
            return AttachPoint(node=None, matched_messages=0, best_overlap=best_overlap)
        return AttachPoint(node=best, matched_messages=best_matched, best_overlap=best_overlap)
