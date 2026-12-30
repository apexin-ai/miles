"""Verify trainer_id isolation for NVMe disk-backed optimizer state and TMS disk backup directories."""

import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

import pytest

from miles.ray.specs.train import compute_trainer_env_vars
from miles.utils import disk_backed_tensor as dbt


def test_optimizer_state_dir_root_namespaces_by_trainer_id(tmp_path: Path):
    actor_args = SimpleNamespace(offload_train_disk_dir=str(tmp_path), trainer_id="actor")
    critic_args = SimpleNamespace(offload_train_disk_dir=str(tmp_path), trainer_id="critic")
    multi_actor_args = SimpleNamespace(offload_train_disk_dir=str(tmp_path), trainer_id="actor-1")
    legacy_stub_args = SimpleNamespace(offload_train_disk_dir=str(tmp_path))

    assert dbt.optimizer_state_dir_root(actor_args) == str(tmp_path / "optimizer_state" / "actor")
    assert dbt.optimizer_state_dir_root(critic_args) == str(tmp_path / "optimizer_state" / "critic")
    assert dbt.optimizer_state_dir_root(multi_actor_args) == str(tmp_path / "optimizer_state" / "actor-1")
    assert dbt.optimizer_state_dir_root(legacy_stub_args) == str(tmp_path / "optimizer_state" / "actor")


def test_critic_purge_rank_dir_preserves_actor_optimizer_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(dbt.torch.distributed, "get_rank", lambda: 0)

    actor_args = SimpleNamespace(offload_train_disk_dir=str(tmp_path), trainer_id="actor")
    critic_args = SimpleNamespace(offload_train_disk_dir=str(tmp_path), trainer_id="critic")

    actor_rank_dir = Path(dbt.purge_rank_dir(dbt.optimizer_state_dir_root(actor_args)))
    actor_shard = actor_rank_dir / "dense_moments.bin"
    actor_shard.write_bytes(b"actor-fp32-moments")

    critic_rank_dir = Path(dbt.purge_rank_dir(dbt.optimizer_state_dir_root(critic_args)))
    critic_shard = critic_rank_dir / "dense_moments.bin"
    critic_shard.write_bytes(b"critic-fp32-moments")

    assert actor_rank_dir != critic_rank_dir
    assert actor_shard.is_file() and actor_shard.read_bytes() == b"actor-fp32-moments"
    assert critic_shard.is_file() and critic_shard.read_bytes() == b"critic-fp32-moments"


def test_compute_trainer_env_vars_namespaces_tms_disk_backup_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    fake_so = tmp_path / "libtms.so"
    fake_so.write_bytes(b"TMS_INIT_ENABLE_DISK_BACKUP")
    pkg = ModuleType("torch_memory_saver")
    pkg.__path__ = []
    utils = ModuleType("torch_memory_saver.utils")
    utils.get_binary_path_from_package = MagicMock(return_value=fake_so)
    monkeypatch.setitem(sys.modules, "torch_memory_saver", pkg)
    monkeypatch.setitem(sys.modules, "torch_memory_saver.utils", utils)

    ctx = SimpleNamespace(cell_index=1, worker_in_cell_index=3)
    dirs = {}
    for trainer_id in ("actor", "critic", "actor-1"):
        args = SimpleNamespace(
            trainer_id=trainer_id,
            train_env_vars={},
            dumper_source_patcher_config_train=None,
            offload_train=True,
            train_backend="megatron",
            offload_train_target="disk",
            offload_train_disk_chunk_mb=256,
            offload_train_disk_dir="/data2/offload",
        )
        env = compute_trainer_env_vars(args, ctx, fp8_scales="1")
        assert env["TMS_INIT_ENABLE_DISK_BACKUP"] == "1"
        assert env["TMS_INIT_ENABLE_CPU_BACKUP"] == "0"
        dirs[trainer_id] = env["TMS_DISK_BACKUP_DIR"]

    assert dirs == {
        "actor": "/data2/offload/actor/cell00001_rank00003",
        "critic": "/data2/offload/critic/cell00001_rank00003",
        "actor-1": "/data2/offload/actor-1/cell00001_rank00003",
    }


@pytest.mark.parametrize(
    "bad_id", [None, "", "   ", "actor\n", "actor\r", "../critic", "a/b", "a\\b", ".hidden", "bad id"]
)
def test_invalid_trainer_id_rejected_in_both_nvme_entrypoints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad_id
):
    fake_so = tmp_path / "libtms.so"
    fake_so.write_bytes(b"TMS_INIT_ENABLE_DISK_BACKUP")
    pkg = ModuleType("torch_memory_saver")
    pkg.__path__ = []
    utils = ModuleType("torch_memory_saver.utils")
    utils.get_binary_path_from_package = MagicMock(return_value=fake_so)
    monkeypatch.setitem(sys.modules, "torch_memory_saver", pkg)
    monkeypatch.setitem(sys.modules, "torch_memory_saver.utils", utils)

    with pytest.raises(ValueError):
        dbt.optimizer_state_dir_root(SimpleNamespace(offload_train_disk_dir=str(tmp_path), trainer_id=bad_id))

    ctx = SimpleNamespace(cell_index=0, worker_in_cell_index=0)
    bad_args = SimpleNamespace(
        trainer_id=bad_id,
        train_env_vars={},
        dumper_source_patcher_config_train=None,
        offload_train=True,
        train_backend="megatron",
        offload_train_target="disk",
        offload_train_disk_chunk_mb=256,
        offload_train_disk_dir=str(tmp_path),
    )
    with pytest.raises(ValueError):
        compute_trainer_env_vars(bad_args, ctx, fp8_scales="1")


def test_critic_cannot_fallback_to_actor_when_trainer_id_omitted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    with pytest.raises(ValueError):
        dbt.optimizer_state_dir_root(SimpleNamespace(offload_train_disk_dir=str(tmp_path), use_critic=True))
    with pytest.raises(ValueError):
        dbt.optimizer_state_dir_root(SimpleNamespace(offload_train_disk_dir=str(tmp_path), role="critic"))
    with pytest.raises(ValueError):
        dbt.optimizer_state_dir_root(SimpleNamespace(offload_train_disk_dir=str(tmp_path), trainer_role="critic"))

    fake_so = tmp_path / "libtms.so"
    fake_so.write_bytes(b"TMS_INIT_ENABLE_DISK_BACKUP")
    pkg = ModuleType("torch_memory_saver")
    pkg.__path__ = []
    utils = ModuleType("torch_memory_saver.utils")
    utils.get_binary_path_from_package = MagicMock(return_value=fake_so)
    monkeypatch.setitem(sys.modules, "torch_memory_saver", pkg)
    monkeypatch.setitem(sys.modules, "torch_memory_saver.utils", utils)
    ctx = SimpleNamespace(cell_index=0, worker_in_cell_index=0)
    omitted_args = SimpleNamespace(
        train_env_vars={},
        dumper_source_patcher_config_train=None,
        offload_train=True,
        train_backend="megatron",
        offload_train_target="disk",
        offload_train_disk_chunk_mb=256,
        offload_train_disk_dir=str(tmp_path),
    )
    with pytest.raises(ValueError):
        compute_trainer_env_vars(omitted_args, ctx, fp8_scales="1")


def test_megatron_config_id_validation_raises_value_error_even_under_dash_o():
    import ast
    import os
    import subprocess

    repo_root = Path(__file__).resolve().parents[3]
    mc_path = repo_root / "miles" / "backends" / "megatron_utils" / "megatron_config.py"
    tree = ast.parse(mc_path.read_text(encoding="utf-8"))
    bare_asserts = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
    assert bare_asserts == [], f"megatron_config.py still has bare asserts on lines {bare_asserts}"

    script = (
        "import sys; from types import SimpleNamespace\n"
        "sys.path.insert(0, " + repr(str(repo_root)) + ")\n"
        "from miles.backends.megatron_utils.megatron_config import (\n"
        "    _assert_valid_trainer_ids, _assert_no_declared_critic, CRITIC_ROLE\n"
        ")\n"
        "for bad in (['actor', 'actor'], [''], ['actor\\n'], ['../critic'], ['a/b'], ['a' * 100]):\n"
        "    try:\n"
        "        _assert_valid_trainer_ids(bad)\n"
        "    except ValueError:\n"
        "        pass\n"
        "    else:\n"
        "        raise RuntimeError(f'failed to reject {bad!r} under -O')\n"
        "try:\n"
        "    _assert_no_declared_critic(SimpleNamespace(trainers=[SimpleNamespace(model_id='m1', role=CRITIC_ROLE)]))\n"
        "except ValueError:\n"
        "    pass\n"
        "else:\n"
        "    raise RuntimeError('failed to reject declared critic under -O')\n"
        "print('DASH_O_VALIDATION_OK')\n"
    )
    env = {**os.environ, "PYTHONPATH": str(repo_root)}
    proc = subprocess.run([sys.executable, "-O", "-c", script], env=env, capture_output=True, text=True, check=True)
    assert "DASH_O_VALIDATION_OK" in proc.stdout
