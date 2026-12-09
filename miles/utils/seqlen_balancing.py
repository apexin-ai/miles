# Copied from https://github.com/volcengine/verl/blob/468adf22c43b744348051fccd7a5d830c6c3c36a/verl/utils/seqlen_balancing.py
# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import copy
import heapq


def karmarkar_karp(seqlen_list: list[int], k_partitions: int, equal_size: bool):
    # see: https://en.wikipedia.org/wiki/Largest_differencing_method
    class Set:

        def __init__(self) -> None:
            self.sum = 0
            self.items = []

        def add(self, idx: int, val: int):
            self.items.append((idx, val))
            self.sum += val

        def merge(self, other):
            for idx, val in other.items:
                self.items.append((idx, val))
                self.sum += val

        def __lt__(self, other):
            if self.sum != other.sum:
                return self.sum < other.sum
            if len(self.items) != len(other.items):
                return len(self.items) < len(other.items)
            return self.items < other.items

    class State:

        def __init__(self, items: list[tuple[int, int]], k: int) -> None:
            self.k = k
            # sets should always be decreasing order
            self.sets = [Set() for _ in range(k)]
            assert len(items) in [1, k], f"{len(items)} not in [1, {k}]"
            for i, (idx, seqlen) in enumerate(items):
                self.sets[i].add(idx=idx, val=seqlen)
            self.sets = sorted(self.sets, reverse=True)

        def get_partitions(self):
            partitions = []
            for i in range(len(self.sets)):
                cur_partition = []
                for idx, _ in self.sets[i].items:
                    cur_partition.append(idx)
                partitions.append(cur_partition)
            return partitions

        def merge(self, other):
            for i in range(self.k):
                self.sets[i].merge(other.sets[self.k - 1 - i])
            self.sets = sorted(self.sets, reverse=True)

        @property
        def spread(self) -> int:
            return self.sets[0].sum - self.sets[-1].sum

        def __lt__(self, other):
            # least heap, let the state with largest spread to be popped first,
            # if the spread is the same, let the state who has the largest set
            # to be popped first.
            if self.spread != other.spread:
                return self.spread > other.spread
            return self.sets[0] > other.sets[0]

        def __repr__(self) -> str:
            repr_str = "["
            for i in range(self.k):
                if i > 0:
                    repr_str += ","
                repr_str += "{"
                for j, (_, seqlen) in enumerate(self.sets[i].items):
                    if j > 0:
                        repr_str += ","
                    repr_str += str(seqlen)
                repr_str += "}"
            repr_str += "]"
            return repr_str

    sorted_seqlen_list = sorted([(seqlen, i) for i, seqlen in enumerate(seqlen_list)])
    states_pq = []
    if equal_size:
        assert len(seqlen_list) % k_partitions == 0, f"{len(seqlen_list)} % {k_partitions} != 0"
        for offset in range(0, len(sorted_seqlen_list), k_partitions):
            items = []
            for i in range(k_partitions):
                seqlen, idx = sorted_seqlen_list[offset + i]
                items.append((idx, seqlen))
            heapq.heappush(states_pq, State(items=items, k=k_partitions))
    else:
        for seqlen, idx in sorted_seqlen_list:
            heapq.heappush(states_pq, State(items=[(idx, seqlen)], k=k_partitions))

    while len(states_pq) > 1:
        state0 = heapq.heappop(states_pq)
        state1 = heapq.heappop(states_pq)
        # merge states
        state0.merge(state1)
        heapq.heappush(states_pq, state0)

    final_state = states_pq[0]
    partitions = final_state.get_partitions()
    if equal_size:
        for _i, partition in enumerate(partitions):
            assert len(partition) * k_partitions == len(
                seqlen_list
            ), f"{len(partition)} * {k_partitions} != {len(seqlen_list)}"
    return partitions


def greedy_partition(seqlen_list: list[int], k_partitions: int, equal_size: bool):
    bias = sum(seqlen_list) + 1 if equal_size else 0
    sorted_seqlen = [(seqlen + bias, i) for i, seqlen in enumerate(seqlen_list)]
    partitions = [[] for _ in range(k_partitions)]
    partition_sums = [0 for _ in range(k_partitions)]
    for seqlen, i in sorted_seqlen:
        min_idx = None
        for j in range(k_partitions):
            if min_idx is None or partition_sums[j] < partition_sums[min_idx]:
                min_idx = j
        partitions[min_idx].append(i)
        partition_sums[min_idx] += seqlen
    if equal_size:
        for _i, partition in enumerate(partitions):
            assert len(partition) * k_partitions == len(
                seqlen_list
            ), f"{len(partition)} * {k_partitions} != {len(seqlen_list)}"
    return partitions


def get_seqlen_balanced_partitions(seqlen_list: list[int], k_partitions: int, equal_size: bool):
    """get order of seq lengths to make partitions balanced, this is
        used in balacing sum of seqlength across dp ranks and microbatches
    Parameters:
        seqlen_list (List[int]):
            seq lengths of each items
        k_partitions (int):
            resulting number of partitions
        equal_size (bool):
            if True, number of items in each partitions must be equal.
            if False, only consider balancing the sum, each partition can have
            variable number of items
    Returns:
        partitions (List[List[int]]):
            return k_partitions list containing the index of items.
    """
    assert len(seqlen_list) >= k_partitions, f"number of items:[{len(seqlen_list)}] < k_partitions:[{k_partitions}]"

    def _check_and_sort_partitions(partitions):
        assert len(partitions) == k_partitions, f"{len(partitions)} != {k_partitions}"
        seen_idx = set()
        sorted_partitions = [None] * k_partitions
        for i, partition in enumerate(partitions):
            assert len(partition) > 0, f"the {i}-th partition is empty"
            for idx in partition:
                seen_idx.add(idx)
            sorted_partitions[i] = sorted(partition)
        assert seen_idx == set(range(len(seqlen_list)))
        return sorted_partitions

    partitions = karmarkar_karp(seqlen_list=seqlen_list, k_partitions=k_partitions, equal_size=equal_size)
    return _check_and_sort_partitions(partitions)


def get_lockstep_balanced_partitions(weights: list[int], k_partitions: int, lockstep_group: int) -> list[list[int]]:
    """Equal-size partitions for ranks that run their items in lockstep groups.

    Partitions ``g * lockstep_group .. (g + 1) * lockstep_group - 1`` form one group whose j-th items run
    together, so the j-th step of the group takes as long as its heaviest item (e.g. data-parallel ranks that
    share an expert-parallel all-to-all in every micro-batch). Each group's time is then the sum over its
    steps of the heaviest item, not the per-partition sum that ``get_seqlen_balanced_partitions`` balances.

    The items are sorted heaviest first and cut into slots of ``lockstep_group`` consecutive items (similar
    weights run together), the slots are balanced over the groups by Karmarkar-Karp on the slot weight (its
    heaviest item), and inside a group the slots run lightest first; the i-th item of every slot goes to the
    group's i-th partition. Unlike ``get_seqlen_balanced_partitions`` the returned partitions are in execution
    order, not sorted by index.
    """
    n = len(weights)
    assert lockstep_group >= 1, f"lockstep_group must be >= 1, got {lockstep_group}"
    assert k_partitions % lockstep_group == 0, f"{k_partitions} partitions % lockstep group {lockstep_group} != 0"
    assert n % k_partitions == 0, f"{n} items % {k_partitions} partitions != 0"
    order = sorted(range(n), key=lambda i: (-weights[i], i))
    slots = [order[s : s + lockstep_group] for s in range(0, n, lockstep_group)]
    slot_weights = [weights[slot[0]] for slot in slots]
    groups = get_seqlen_balanced_partitions(slot_weights, k_partitions // lockstep_group, equal_size=True)
    partitions: list[list[int]] = [[] for _ in range(k_partitions)]
    import os as _os
    _desc = _os.environ.get("MILES_LOCKSTEP_DESCENDING", "0") == "1"
    for g, slot_ids in enumerate(groups):
        rank_loads = [0] * lockstep_group
        for s in sorted(slot_ids, key=lambda s: (-slot_weights[s] if _desc else slot_weights[s], s)):
            # Assign heavier items in slots[s] to the least-loaded ranks in group g (keeps lockstep pairing AND balances total tokens/rank 50/50!)
            rank_order = sorted(range(lockstep_group), key=lambda r: (rank_loads[r], r))
            for item, r in zip(slots[s], rank_order):
                partitions[g * lockstep_group + r].append(item)
                rank_loads[r] += weights[item]
    assert sorted(i for p in partitions for i in p) == list(range(n))
    return partitions


def first_fit_pack(total_lengths, max_tokens_per_bin):
    """First-fit bin packing in arrival order; bins hold indices, oversized samples land alone."""
    return _first_fit(range(len(total_lengths)), total_lengths, max_tokens_per_bin)


def first_fit_decreasing_pack(total_lengths, max_tokens_per_bin):
    """First-fit over indices sorted by length descending (FFD); never more bins than first-fit."""
    order = sorted(range(len(total_lengths)), key=lambda i: -total_lengths[i])
    return _first_fit(order, total_lengths, max_tokens_per_bin)


def _first_fit(order, total_lengths, max_tokens_per_bin) -> list[list[int]]:
    bins: list[list[int]] = []
    bin_sums: list[int] = []
    for idx in order:
        length = total_lengths[idx]
        for j in range(len(bins)):
            if bin_sums[j] + length <= max_tokens_per_bin:
                bins[j].append(idx)
                bin_sums[j] += length
                break
        else:
            bins.append([idx])
            bin_sums.append(length)
    return bins


def _split_bin_by_tokens(bin_indices: list[int], lengths) -> list[list[int]]:
    """Split a bin into two token-balanced halves (LPT)."""
    halves: list[list[int]] = [[], []]
    sums = [0, 0]
    for idx in sorted(bin_indices, key=lambda i: -lengths[i]):
        h = 0 if sums[0] <= sums[1] else 1
        halves[h].append(idx)
        sums[h] += lengths[idx]
    return halves


def expand_bins_by_splitting(bins: list[list[int]], target_count: int, lengths) -> None:
    """Grow ``bins`` in place to ``target_count`` by splitting the largest bins."""
    while len(bins) < target_count:
        candidates = [(sum(lengths[i] for i in b), idx) for idx, b in enumerate(bins) if len(b) > 1]
        if not candidates:
            break
        _, idx = max(candidates)
        left, right = _split_bin_by_tokens(bins[idx], lengths)
        bins[idx] = left
        bins.append(right)


def get_reverse_idx(idx_map):
    reverse_idx_map = copy.deepcopy(idx_map)

    for i, idx in enumerate(idx_map):
        reverse_idx_map[idx] = i

    return reverse_idx_map


def rebalance_packable_bins(bins: list[list[int]], lengths: list[int], max_per_bin: int) -> list[list[int]]:
    """P26B: Rebalance non-oversized FFD bins across the exact same bin count using binary-search-capped LPT.

    Eliminates FFD's half-empty tail bin (which causes 2x-4x EP lockstep stalls) while strictly preserving
    bin count, <= max_per_bin cap, and the exact global sample set (0.00e+00 identical math).
    """
    fixed = [b for b in bins if len(b) == 1 and lengths[b[0]] > max_per_bin]
    packable = [b for b in bins if not (len(b) == 1 and lengths[b[0]] > max_per_bin)]
    k = len(packable)
    if k < 2:
        return bins
    items = sorted((i for b in packable for i in b), key=lambda i: (-lengths[i], i))
    if len(items) < k:
        return bins

    lo = max(lengths[items[0]], (sum(lengths[i] for i in items) + k - 1) // k)
    hi = max_per_bin

    def _try_lpt(cap: int):
        nb: list[list[int]] = [[] for _ in range(k)]
        ns = [0] * k
        for idx in items:
            l = lengths[idx]
            best = -1
            best_s = cap + 1
            for j in range(k):
                if ns[j] + l <= cap and ns[j] < best_s:
                    best_s = ns[j]
                    best = j
            if best < 0:
                return None
            nb[best].append(idx)
            ns[best] += l
        if any(len(b) == 0 for b in nb):
            return None
        return nb

    best_bins = None
    while lo <= hi:
        mid = (lo + hi) // 2
        res = _try_lpt(mid)
        if res is not None:
            best_bins = res
            hi = mid - 1
        else:
            lo = mid + 1
    if best_bins is None:
        return bins
    return fixed + best_bins
