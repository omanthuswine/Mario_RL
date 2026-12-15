"""Bản sửa lỗi va chạm: đúng byte, chỉ bật khi huấn luyện, không để lại dấu vết."""
from pathlib import Path

import pytest
from gym_super_mario_bros import smb_env
from omegaconf import OmegaConf

from mario_ppo import rom_fix
from mario_ppo.env import make_env

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = [("4-1-sua-va-cham.yaml", "4-1", "4-1-tv4-b2.yaml"), ("7-1-sua-va-cham.yaml", "7-1", "4-1-tv4-b2.yaml")]


@pytest.mark.parametrize("mode", ["vanilla", "pixel"])
def test_patch_changes_only_the_branch(mode):
    rom = Path(smb_env.rom_path(False, mode)).read_bytes()
    fixed = rom_fix.patch_collision(rom)
    start = 16 + 0xD853 - 0x8000
    assert len(fixed) == len(rom)
    assert [i for i in range(len(rom)) if rom[i] != fixed[i]] == [start + 3, start + 4]
    with pytest.raises(ValueError):
        rom_fix.patch_collision(fixed)


def test_fixed_collision_restores_original_after_error():
    original = smb_env.rom_path
    with pytest.raises(RuntimeError):
        with rom_fix.fixed_collision():
            path = Path(smb_env.rom_path(False, "pixel"))
            assert path.read_bytes() == rom_fix.patch_collision(Path(original(False, "pixel")).read_bytes())
            raise RuntimeError
    assert smb_env.rom_path is original
    assert not path.exists()


@pytest.mark.parametrize("fix,eval_mode,expected", [(True, False, 1), (True, True, 0), (False, False, 0)])
def test_fix_only_applies_to_training(monkeypatch, fix, eval_mode, expected):
    calls, patch = [], rom_fix.patch_collision
    monkeypatch.setattr(rom_fix, "patch_collision", lambda rom: calls.append(1) or patch(rom))
    env = make_env("1-1", fix_collision=fix, eval_mode=eval_mode)
    try:
        env.reset(seed=0)
        env.step(1)
        env.reset()  # tệp tạm đã xóa, reset vẫn phải chạy
    finally:
        env.close()
    assert len(calls) == expected


@pytest.mark.parametrize("name,level,base", CONFIGS)
def test_configs(name, level, base):
    cfg, ref = OmegaConf.load(ROOT / "configs" / name), OmegaConf.load(ROOT / "configs" / base)
    assert cfg.level == level and cfg.env.fix_collision is True
    assert OmegaConf.is_missing(cfg, "init_from") and cfg.resume is None
    assert cfg.algo.total_steps <= 10_000_000
    assert cfg.algo.total_steps % (cfg.algo.num_envs * cfg.algo.num_steps) == 0
    del cfg.env["fix_collision"]
    cfg.algo.total_steps = ref.algo.total_steps
    assert cfg.env == ref.env and cfg.algo == ref.algo and cfg.model == ref.model
