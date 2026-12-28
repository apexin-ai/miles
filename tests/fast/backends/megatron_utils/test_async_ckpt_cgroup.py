"""CPU unit tests for P1-CX-04 cgroup v2 / v1 / unlimited host RAM detection in async_ckpt."""

from __future__ import annotations

from pathlib import Path

from miles.backends.megatron_utils.async_ckpt import get_available_host_ram_bytes

GIB = 1 << 30


def _write_meminfo(path: Path, mem_avail_gib: int) -> None:
    kb = mem_avail_gib * (GIB // 1024)
    path.write_text(f"MemTotal:       {kb * 2} kB\nMemAvailable:   {kb} kB\n", encoding="utf-8")


def test_cgroup_v2_nested_pod_slice_limit_beats_host_memavailable(tmp_path: Path):
    """Privileged B300 Pod: root has no limit, container scope is 'max', parent pod slice caps at 1536 GiB."""
    cg_root = tmp_path / "cgroup"
    pod_slice = cg_root / "kubepods.slice" / "kubepods-burstable.slice" / "kubepods-burstable-pod1234.slice"
    scope = pod_slice / "cri-containerd-abcd.scope"
    scope.mkdir(parents=True)

    # Container scope has memory.max=max, pod slice has 1536 GiB with 1100 GiB current (300 GiB inactive_file).
    (scope / "memory.max").write_text("max\n", encoding="utf-8")
    (scope / "memory.current").write_text(f"{1100 * GIB}\n", encoding="utf-8")
    (pod_slice / "memory.max").write_text(f"{1536 * GIB}\n", encoding="utf-8")
    (pod_slice / "memory.current").write_text(f"{1100 * GIB}\n", encoding="utf-8")
    (pod_slice / "memory.stat").write_text(f"anon {800 * GIB}\ninactive_file {300 * GIB}\n", encoding="utf-8")

    proc_cg = tmp_path / "proc_cgroup"
    proc_cg.write_text(
        "0::/kubepods.slice/kubepods-burstable.slice/kubepods-burstable-pod1234.slice/cri-containerd-abcd.scope\n",
        encoding="utf-8",
    )
    meminfo = tmp_path / "meminfo"
    _write_meminfo(meminfo, 3424)

    avail = get_available_host_ram_bytes(
        proc_cgroup=proc_cg,
        cgroup_v2_root=cg_root,
        cgroup_v1_memory_root=tmp_path / "missing_v1",
        meminfo=meminfo,
    )
    # 1536 - (1100 - 300) = 736 GiB, strictly below host MemAvailable 3424 GiB.
    assert avail == 736 * GIB


def test_cgroup_v2_ancestor_tighter_limit_wins(tmp_path: Path):
    """When both scope and an ancestor slice have finite limits, the tighter headroom wins."""
    cg_root = tmp_path / "cgroup"
    parent = cg_root / "kubepods.slice" / "pod1.slice"
    leaf = parent / "c1.scope"
    leaf.mkdir(parents=True)

    (leaf / "memory.max").write_text(f"{1000 * GIB}\n", encoding="utf-8")
    (leaf / "memory.current").write_text(f"{100 * GIB}\n", encoding="utf-8")
    (parent / "memory.max").write_text(f"{600 * GIB}\n", encoding="utf-8")
    (parent / "memory.current").write_text(f"{250 * GIB}\n", encoding="utf-8")
    (parent / "memory.stat").write_text(f"inactive_file {50 * GIB}\n", encoding="utf-8")

    proc_cg = tmp_path / "proc_cgroup"
    proc_cg.write_text("0::/kubepods.slice/pod1.slice/c1.scope\n", encoding="utf-8")
    meminfo = tmp_path / "meminfo"
    _write_meminfo(meminfo, 3000)

    avail = get_available_host_ram_bytes(
        proc_cgroup=proc_cg,
        cgroup_v2_root=cg_root,
        cgroup_v1_memory_root=tmp_path / "missing_v1",
        meminfo=meminfo,
    )
    # parent headroom = 600 - (250 - 50) = 400 GiB < leaf 900 GiB < host 3000 GiB.
    assert avail == 400 * GIB


def test_cgroup_v1_nested_memory_limit_and_total_inactive_file(tmp_path: Path):
    """cgroup v1 hierarchy uses memory.limit_in_bytes, memory.usage_in_bytes, and total_inactive_file."""
    v1_root = tmp_path / "cgroup_v1_mem"
    pod_dir = v1_root / "kubepods" / "burstable" / "pod999"
    ctr_dir = pod_dir / "container0"
    ctr_dir.mkdir(parents=True)

    # Container unlimited sentinel (~9.22e18); pod has 1536 GiB limit.
    (ctr_dir / "memory.limit_in_bytes").write_text("9223372036854771712\n", encoding="utf-8")
    (ctr_dir / "memory.usage_in_bytes").write_text(f"{500 * GIB}\n", encoding="utf-8")
    (pod_dir / "memory.limit_in_bytes").write_text(f"{1536 * GIB}\n", encoding="utf-8")
    (pod_dir / "memory.usage_in_bytes").write_text(f"{1000 * GIB}\n", encoding="utf-8")
    (pod_dir / "memory.stat").write_text(
        f"inactive_file {10 * GIB}\ntotal_inactive_file {200 * GIB}\n",
        encoding="utf-8",
    )

    proc_cg = tmp_path / "proc_cgroup"
    proc_cg.write_text(
        "6:cpu,cpuacct:/kubepods/burstable/pod999/container0\n"
        "4:memory:/kubepods/burstable/pod999/container0\n",
        encoding="utf-8",
    )
    meminfo = tmp_path / "meminfo"
    _write_meminfo(meminfo, 3424)

    avail = get_available_host_ram_bytes(
        proc_cgroup=proc_cg,
        cgroup_v2_root=tmp_path / "missing_v2",
        cgroup_v1_memory_root=v1_root,
        meminfo=meminfo,
    )
    # 1536 - (1000 - 200) = 736 GiB.
    assert avail == 736 * GIB


def test_cgroup_unlimited_falls_back_to_memavailable(tmp_path: Path):
    """When cgroup v2 is 'max' and v1 is sentinel/absent, falls back to /proc/meminfo MemAvailable."""
    cg_root = tmp_path / "cgroup"
    leaf = cg_root / "kubepods.slice" / "pod_unlim.slice"
    leaf.mkdir(parents=True)
    (leaf / "memory.max").write_text("max\n", encoding="utf-8")
    (leaf / "memory.current").write_text(f"{100 * GIB}\n", encoding="utf-8")

    proc_cg = tmp_path / "proc_cgroup"
    proc_cg.write_text("0::/kubepods.slice/pod_unlim.slice\n", encoding="utf-8")
    meminfo = tmp_path / "meminfo"
    _write_meminfo(meminfo, 2048)

    avail = get_available_host_ram_bytes(
        proc_cgroup=proc_cg,
        cgroup_v2_root=cg_root,
        cgroup_v1_memory_root=tmp_path / "missing_v1",
        meminfo=meminfo,
    )
    assert avail == 2048 * GIB


def test_cgroup_path_traversal_ignored_and_missing_all_returns_none(tmp_path: Path):
    """Invalid '..' cgroup paths are rejected safely; missing meminfo & cgroups returns None."""
    proc_cg = tmp_path / "proc_cgroup"
    proc_cg.write_text("0::/../../etc\n", encoding="utf-8")

    avail = get_available_host_ram_bytes(
        proc_cgroup=proc_cg,
        cgroup_v2_root=tmp_path / "missing_v2",
        cgroup_v1_memory_root=tmp_path / "missing_v1",
        meminfo=tmp_path / "missing_meminfo",
    )
    assert avail is None
