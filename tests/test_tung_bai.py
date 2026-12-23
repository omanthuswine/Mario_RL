"""Kiểm tra cách dạy từng bài (tung-bai/): luật dừng, cấu hình các bài, và các phần thêm vào mã học để phục vụ nó."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from mario_ppo.env import make_env
from mario_ppo.ky_nang import SkillBonus
from mario_ppo.model import ActorCritic
from mario_ppo.train import _load_weights
from mario_ppo.wrappers import ACTION_SETS
from test_ky_nang import _RamEnv

GOC = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("day", GOC / "tung-bai/day.py")
day = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(day)


def _kq(co, nam=20, xu=0.0):
    return {"co": co, "nam_dau": nam, "xu": xu}


def test_stop_needs_two_passes_in_a_row_with_old_skill_kept():
    bai = {"dat": {"nam_dau": 18, "co": 17}}
    assert day.chon([_kq(20)], bai) is None  # mới đạt một lần
    assert day.chon([_kq(20), _kq(16), _kq(20)], bai) is None  # tụt cờ thì đếm lại
    assert day.chon([_kq(20), _kq(20, nam=17), _kq(20)], bai) is None
    assert day.chon([_kq(3), _kq(17, nam=18), _kq(18)], bai) == 2
    assert day.chon([_kq(3), _kq(20)], bai, het=True) is None  # hết trần mà mới đạt một lần: không cho qua


def test_open_ended_skill_stops_when_it_no_longer_grows():
    bai = {"dat": {"co": 17}, "tang": "xu"}
    lan = [_kq(18, xu=2), _kq(18, xu=5), _kq(10, xu=9), _kq(18, xu=4.9)]  # lần nhiều xu nhất lại mất cờ: không tính
    assert day.chon(lan[:3], bai) is None
    assert day.chon(lan, bai) == 1
    assert day.chon(lan[:2], bai, het=True) == 1
    assert day.chon([_kq(3, xu=9)], bai, het=True) is None


def test_measures_count_games_not_events():
    v = {"flag": True, "stomp": 1, "fire": 2, "bump": 0, "coin": 3, "flag_top": 1.0, "sao": 0, "ham": 1, "mo": [1, 2]}
    kq = day.do([dict(v, an=[[410, 0], [1258, 1]]), dict(v, flag=False, fire=0, an=[[1300, 0]])])
    assert (kq["co"], kq["nam_dau"], kq["hoa"], kq["lua"]) == (1, 1, 1, 1)
    assert (kq["quai"], kq["xu"], kq["o"], kq["ham"]) == (2.0, 3.0, 2.0, 2)


@pytest.mark.parametrize("man", ["1-1", "4-1", "4-1-mat-dat"])
def test_every_lesson_config_builds_a_playable_env(man):
    tep = OmegaConf.load(GOC / f"tung-bai/man-{man}.yaml")
    cfg = tep.chung
    for bai in tep.bai:
        cfg = OmegaConf.merge(cfg, bai.get("hoc") or {})
        assert cfg.algo.total_steps % (cfg.algo.num_envs * cfg.algo.num_steps) == 0
        env = make_env(tep.man, seed=0, gamma=cfg.algo.gamma, **OmegaConf.to_container(cfg.env, resolve=True))
        for _ in range(3):
            obs, _ = env.reset()
            obs, *_, info = env.step(1)
        assert obs.shape == (4, 84, 84) and {"skills", "practice"} <= set(info)
        env.close()
    assert cfg.env.get("start_replay") is None  # bài cuối học đúng như lúc chấm: luôn từ đầu màn


def test_item_upto_pays_only_inside_the_lesson():
    nut = json.loads((GOC / "mario_ppo/khoi_dau/1-1-hoathap-a.json").read_text(encoding="utf-8"))["nut"]
    env = make_env("1-1", seed=0, weights=(1.0, 0.0, 0.0, 0.0, 0.0), skill_bonus={"item": 12.0, "power_up": 50.0, "item_upto": 700})
    env.reset(seed=0)
    while not isinstance(env, SkillBonus):
        env = env.env
    tra = 0.0
    for b in nut:
        _, r, *_, info = env.step(b)
        tra += float(r[0]) if r[0] > 5 else 0.0  # một khung chạy được nhiều nhất vài phần mười
    assert tra == pytest.approx(62.0, abs=1.0)  # nấm x = 336: đội 12 + ăn 50
    # Đường này còn đội trúng ô 1-UP ẩn (x = 1024) và ăn hoa (x = 1248): vẫn đếm nhưng không trả
    assert info["skills"]["item"] == 3 and info["skills"]["power_up"] == 2


def test_near_block_is_zero_sum_unless_the_block_is_hit():
    class _X(_RamEnv):
        def step(self, action):
            obs, r, te, tr, info = super().step(action)
            return obs, r, te, tr, dict(info, x_pos=self.script[self.t - 1]["x"])

    def chay(script, **them):
        env = SkillBonus(_X(script), {"near_block": 0.5, "block_x": 336, **them})
        env.reset()
        return [float(env.step(0)[1][0]) for _ in script]

    qua = chay([{"x": x} for x in (40, 240, 300, 336, 346, 400, 500)])  # chạy qua ô: được bao nhiêu mất lại bấy nhiêu
    assert qua == pytest.approx([0.0, 0.0, 30.0, 18.0, -5.0, -27.0, -16.0]) and sum(qua) == pytest.approx(0.0)
    ra = {0x14: 1, 0x1B: 0x2E}  # món đồ chui ra: giữ phần đã cộng, từ đó không tính nữa
    assert chay([{"x": 300}, {"x": 340, **ra}, {"x": 500}]) == pytest.approx([30.0, 16.0, 0.0])
    # block_lead 14 khung: chạy hết cỡ (48/16 điểm ảnh mỗi khung) tới x = 312 coi như đã ở 354, nên bấm phanh từ đó hơn điểm chạy tiếp
    toi = [{"x": 300, 0x57: 48}, {"x": 312, 0x57: 48}]
    phanh, tiep = (chay([*toi, s], block_lead=14) for s in ({"x": 322, 0x57: 40}, {"x": 324, 0x57: 48}))
    assert phanh == pytest.approx([45.0, -6.0, -1.5]) and tiep == pytest.approx([45.0, -6.0, -6.0])
    assert chay([{"x": 330, 0x57: 256 - 16}], block_lead=14) == pytest.approx([38.0])  # vận tốc âm: đang lùi
    with pytest.raises(ValueError):
        SkillBonus(_X([]), {"near_block": 0.5})


def test_boxes_pull_mario_back_and_death_takes_it_away():
    """Lại gần ô chưa đội thì cộng, bỏ đi thì trừ đúng bằng đó; đội xong giữ phần đã cộng; chết thì mất hết phần chưa đội."""
    class _X(_RamEnv):
        def reset(self, seed=None, options=None):
            obs, info = super().reset()
            self.ram[0x74E], self.ram[0x725], self.ram[0xB5], self.ram[0xCE] = 1, 2, 1, 176  # trên mặt đất, đã vẽ tới cột 32
            self.ram[O_THAP] = self.ram[O_CAO] = 0xC0
            return obs, info

        def step(self, action):
            obs, r, te, tr, info = super().step(action)
            return obs, r, te, tr, dict(info, x_pos=self.script[self.t - 1]["x"])

    def chay(script, **them):
        env = SkillBonus(_X(script), {"box": 10.0, "boxes": [[256, 7], [352, 3]], **them})
        env.reset()
        return [float(env.step(0)[1][0]) for _ in script], env

    O_THAP, O_CAO = 0x500 + 208 + 16 * 7, 0x500 + 208 + 16 * 3 + 6  # cột 16 và cột 22, đều ở trang 1
    gan = {"box_near": 0.5, "boxes": [[256, 7]]}
    qua, _ = chay([{"x": x} for x in (100, 200, 256, 300, 400)], **gan)
    assert qua == pytest.approx([0.0, 20.0, 28.0, -22.0, -26.0]) and sum(qua) == pytest.approx(0.0)
    doi, env = chay([{"x": 256}, {"x": 256, O_THAP: 0x23}, {"x": 256, O_THAP: 0xC4}, {"x": 400}], **gan)
    assert doi == pytest.approx([48.0, 10.0, 0.0, 0.0]) and env.counts["box"] == 1  # ô nảy lên là mở, chỉ thưởng một lần
    assert chay([{"x": 256}, {"x": 250, "chet": True}], **gan)[0] == pytest.approx([48.0, -48.0])
    # Ô trên cao: leo lên hàng gạch dưới (64 điểm ảnh) được cộng, rơi xuống mất lại; cao hơn nữa không cộng thêm
    leo, _ = chay([{"x": 352}, {"x": 352, 0xCE: 112}, {"x": 352, 0xCE: 60}, {"x": 352, 0xCE: 176}], box_high=0.1)
    assert leo == pytest.approx([0.0, 6.4, 0.0, -6.4])
    # Cột này đã bị trang sau ghi đè (đã vẽ tới cột 60) thì không đoán bừa
    assert chay([{"x": 256, 0x725: 3, 0x726: 12, O_THAP: 0xC4}])[1].counts["box"] == 0
    # Ống xuống hầm: đứng trên miệng ống được kéo lại như ô trên cao, chui xuống thì được thưởng và giữ phần đã cộng, dưới hầm không kéo nữa
    ong, env = chay([{"x": 1608}, {"x": 1608, 0xCE: 112}, {"x": 40, 0x74E: 2}, {"x": 400, 0x74E: 2}], pipe=20.0, pipe_at=1608, box_near=0.5, box_high=0.1)
    assert ong == pytest.approx([48.0, 6.4, 20.0, 0.0]) and env.counts["pipe"] == 1
    with pytest.raises(ValueError):
        SkillBonus(_X([]), {"box": 5.0})


def test_per_env_gives_each_env_its_own_tracks():
    duong = [{"file": f"1-1-o-{o}-{c}", "box": [int(o.split("-")[0]), int(o.split("-")[1])], "hi": h, "lo": h - 8, "step": 4}
             for o, c, h in (("256-7", 0, 76), ("256-7", 14, 132), ("1696-7", 0, 884))]
    rep = {"steps_per_frame": 4, "auto": {"until": 1e9, "p": 1.0, "per_env": 2, "tracks": duong}}
    lay = [[t["name"] for t in SkillBonus(_RamEnv([]), {"boxes": [[256, 7], [1696, 7]]}, start_replay=rep, index=i).tracks] for i in range(3)]
    a, b, c = (d["file"] for d in duong)
    assert lay == [[a, b], [a, c], [b, c]]


def test_surface_only_ignores_underground_coins():
    env = SkillBonus(_RamEnv([{0x74E: 1, "coins": 1}, {0x74E: 2, "coins": 2}]), {"coin": 5.0, "surface_only": 1})
    env.reset()
    assert [float(env.step(0)[1][0]) for _ in range(2)] == [5.0, 0.0]
    assert env.counts["coin"] == 2


def test_new_buttons_keep_the_old_policy(tmp_path):
    assert ACTION_SETS["complex"][:7] == ACTION_SETS["simple"]
    cu, moi = ActorCritic(7, in_channels=4), ActorCritic(12, in_channels=4)
    torch.save({"model": cu.state_dict()}, tmp_path / "a.pt")
    _load_weights(moi, tmp_path / "a.pt", "cpu")
    x = torch.randint(0, 255, (5, 4, 84, 84), dtype=torch.uint8)
    (a, va), (b, vb) = cu(x), moi(x)
    np.testing.assert_allclose(a.detach().numpy(), b[:, :7].detach().numpy(), atol=1e-5)
    np.testing.assert_allclose(va.detach().numpy(), vb.detach().numpy(), atol=1e-5)
    assert float(b[:, 7:].detach().abs().max()) == 0.0


def test_fine_part_of_a_track_moves_one_decision_at_a_time():
    env = make_env("1-1", seed=0, skill_bonus={"coin": 0.0}, start_replay={"steps_per_frame": 4, "auto": {"until": 1, "p": 0.5, "tracks": [
        {"file": "1-1-hoathap-a", "hi": 296, "lo": 8, "step": 12, "fine": [140, 164]}]}})
    while not isinstance(env, SkillBonus):
        env = env.env
    cuts = env.tracks[0]["cuts"]
    assert cuts[:2] == [296, 284] and cuts[-2:] == [20, 8]
    assert [c for c in cuts if 128 <= c <= 176] == [176, 164, 160, 156, 152, 148, 144, 140, 128]


def test_short_practice_is_cut_after_eating_or_when_too_slow():
    def moi(khung):
        env = make_env("1-1", seed=0, skill_bonus={"coin": 0.0}, start_replay={"steps_per_frame": 4, "auto": {"until": 1e9, "p": 1.0, "short": 1.0,
                       "tracks": [{"file": "1-1-hoathap-a", "hi": khung, "lo": khung, "step": 12}]}})
        while not isinstance(env, SkillBonus):
            env = env.env
        env.reset(seed=0)
        return env

    nut = json.loads((GOC / "mario_ppo/khoi_dau/1-1-hoathap-a.json").read_text(encoding="utf-8"))["nut"]
    env, an = moi(296), None
    for n, b in enumerate(nut[296:] + [0] * 99, 1):  # làm đúng đường đã ghi: ăn nấm ở khung 308
        *_, term, cut, info = env.step(b)
        an = an or (n if info["skills"]["power_up"] else None)
        if term or cut:
            break
    assert an == 12 and (term, cut) == (False, True) and n == an + 64
    env, n = moi(660), 0
    while True:  # đứng yên trước ô hoa: hết giờ tập thì cắt, không phải thua
        *_, term, cut, info = env.step(0)
        n += 1
        if term or cut:
            break
    assert (term, cut) == (False, True) and n == int(1.5 * (752 - 660)) + 160 and info["skills"]["power_up"] == 0


def test_adaptive_practice_is_fast_when_easy_and_fine_when_hard():
    """Người học giả: chỗ dễ luôn làm được; từ nấc 40 mỗi nấc chỉ làm được sau khi đã tập đúng nấc liền trước nó."""
    env = make_env("1-1", seed=0, skill_bonus={"coin": 0.0}, start_replay={"steps_per_frame": 4, "auto": {"until": 1e9, "p": 1.0, "adapt": True, "tracks": [
        {"file": "1-1-hoathap-a", "hi": 296, "lo": 8, "step": 4}]}})
    while not isinstance(env, SkillBonus):
        env = env.env
    t, biet, luot, toi_40 = env.tracks[0], 40, 0, None
    env.track = None
    while t["level"] < len(t["cuts"]) - 1:
        env._auto_start()
        ok = env.at <= biet
        biet = max(biet, env.at + 1) if ok else biet
        env.counts = {"power_up": int(ok)}
        luot += 1
        toi_40 = toi_40 or (luot if t["level"] >= 40 else None)
        assert luot < 2000 and t["base"] <= t["level"]
    assert toi_40 < 60  # 40 nấc dễ: không phải tập đủ từng nấc (3 lượt x 40)


def test_dead_button_is_revived_without_changing_the_order_of_the_others(tmp_path):
    """init_logit_scale và init_action_bias: nút lùi được bấm thử lại, thứ tự ưu tiên giữa các nút còn lại không đổi."""
    cu, moi = ActorCritic(7), ActorCritic(7)
    with torch.no_grad():
        cu.policy.bias[6] = -20.0  # nút lùi đã chết
    torch.save({"model": cu.state_dict()}, tmp_path / "a.pt")
    x = torch.randint(0, 255, (3, 4, 84, 84), dtype=torch.uint8)
    a, va = cu(x)
    _load_weights(moi, tmp_path / "a.pt", "cpu", action_bias=[6, 2.5])
    b, vb = moi(x)
    assert torch.allclose(b[:, 6], a[:, 6] + 2.5) and torch.allclose(a[:, :6], b[:, :6]) and torch.allclose(va, vb)
    _load_weights(moi, tmp_path / "a.pt", "cpu", logit_scale=0.25, action_bias=[6, 1.0])
    c, _ = moi(x)
    assert torch.allclose(c[:, :6], a[:, :6] * 0.25, atol=1e-5) and torch.allclose(c[:, 6], a[:, 6] * 0.25 + 1.0, atol=1e-5)
    assert torch.softmax(a, -1)[:, 6].max() < 1e-7 < 1e-3 < torch.softmax(c, -1)[:, 6].min()


def test_half_of_the_envs_train_on_the_original_game(monkeypatch):
    from mario_ppo import rom_fix
    calls, patch = [], rom_fix.patch_collision
    monkeypatch.setattr(rom_fix, "patch_collision", lambda rom: calls.append(1) or patch(rom))
    da_sua = []
    for seed in range(4):
        calls.clear()
        make_env("4-1", seed=seed, fix_collision="half").close()
        da_sua.append(len(calls))
    assert da_sua == [0, 1, 0, 1]
    calls.clear()
    make_env("4-1", seed=1, fix_collision="half", eval_mode=True).close()
    assert not calls  # lúc chấm luôn là game gốc
