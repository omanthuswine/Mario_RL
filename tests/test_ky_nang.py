"""Kiểm tra SkillBonus: từng sự việc trên bộ nhớ giả, và trên game thật."""
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest

from mario_ppo.env import make_env
from mario_ppo.ky_nang import SkillBonus

BONUS = {"coin": 1.0, "stomp": 1.5, "fire": 2.5, "bump": 1.0, "item": 3.0, "power_up": 5.0, "power_down": -5.0, "flag_top": 4.0}


class _RamEnv(gym.Env):
    """Mỗi bước ghi một từ điển {địa chỉ: giá trị} vào bộ nhớ giả."""
    observation_space = gym.spaces.Box(0, 255, (4, 4, 3), np.uint8)
    action_space = gym.spaces.Discrete(1)

    def __init__(self, script):
        self.script, self.ram = script, np.zeros(2048, np.uint8)

    def reset(self, seed=None, options=None):
        self.ram[:] = 0
        self.ram[0x0F:0x14] = 1
        self.t = 0
        return np.zeros((4, 4, 3), np.uint8), {}

    def step(self, action):
        s = self.script[self.t]
        self.t += 1
        for k, v in s.items():
            if isinstance(k, int):
                self.ram[k] = v
        info = {"coins": s.get("coins", 0), "flag_get": s.get("flag", False)}
        return (np.zeros((4, 4, 3), np.uint8), np.zeros(5, np.float32), s.get("flag", False) or s.get("chet", False),
                False, info)


def _run(script, bonus=None, x_weight=1.0):
    env = SkillBonus(_RamEnv(script), bonus or BONUS, x_weight=x_weight)
    env.reset()
    out = [env.step(0) for _ in script]
    return [float(o[1][0]) for o in out], out[-1][4]["skills"]


@pytest.mark.parametrize("script, expected", [
    ([{"coins": 1}, {"coins": 1}], [1.0, 0.0]),
    ([{"coins": 99}, {"coins": 0}], [99.0, 1.0]),  # đủ 100 xu thì game quay về 0
    ([{0x1E: 4}, {0x1E: 4}], [1.5, 0.0]),  # giẫm chỉ tính một lần
    ([{0x1E: 4}, {0x1E: 0}, {0x1E: 4}], [1.5, 0.0, 0.0]),  # giẫm lại cùng con rùa: không thưởng nữa
    ([{0x1E: 4}, {0x0F: 0, 0x1E: 0}, {0x0F: 1}, {0x1E: 4}], [1.5, 0.0, 0.0, 1.5]),  # quái mới ở cùng ô
    ([{0x24: 1}, {0x24: 0x80, 0x1E: 0x22}, {0x24: 0x81}], [0.0, 2.5, 0.0]),  # quả lửa nổ đúng khung quái chết
    ([{0x1E: 0x22, 0x9F: 1}], [1.0]),  # đội gạch: Mario đang rơi xuống
    ([{0x1E: 0x20, 0x9F: 0xFC}], [1.5]),  # giẫm Lakitu: rơi luôn, Mario nảy lên
    ([{0x14: 1, 0x1B: 0x2E}, {}, {0x14: 0}, {0x14: 1}], [3.0, 0.0, 0.0, 3.0]),  # mỗi vật phẩm hiện ra tính một lần
    ([{0x14: 1, 0x1B: 0x2F}], [0.0]),  # dây leo không phải vật phẩm
    ([{0x756: 1}, {0x756: 2}, {0x756: 0}], [5.0, 5.0, -5.0]),
    ([{0x756: 1}, {0x756: 0, "chet": True}], [5.0, 0.0]),  # chết đã có phạt riêng
    ([{0x10F: 0, "flag": True}], [4.0]),
    ([{0x10F: 3, "flag": True}], [1.0]),
    ([{0x10F: 4, "flag": True}], [0.0]),
])
def test_events(script, expected):
    assert _run(script)[0] == pytest.approx(expected)


def test_chase_is_zero_sum_and_only_while_item_visible():
    seen = {0x14: 1, 0x1B: 0x2E, 0x8C: 100}  # vật phẩm ở x = 100
    script = [{0x86: 100}, {**seen, 0x86: 100}, {0x86: 110}, {0x86: 104}, {0x86: 100}, {0x14: 0, 0x86: 130}]
    env = SkillBonus(_RamEnv(script), {"chase": 0.5})
    env.reset()
    r = [float(env.step(0)[1][0]) for _ in script]
    assert r == pytest.approx([0.0, 0.0, -5.0, 3.0, 2.0, 0.0])



def test_chase_lead_and_refund():
    """chase_lead: phanh lại là có điểm dù còn trôi ra xa. chase_refund: bỏ đi không ăn thì tổng bằng 0, ăn được thì giữ nguyên."""
    do = {0x14: 1, 0x1B: 0x2E, 0x8C: 100}
    di = [{**do, 0x86: x, 0x57: v} for x, v in ((100, 48), (112, 48), (124, 48))]  # chạy đi luôn
    phanh = [{**do, 0x86: x, 0x57: v} for x, v in ((100, 48), (111, 40), (120, 24))]
    diem = lambda script, bonus: _run(script, bonus)[0]  # noqa: E731
    b = {"chase": 1.0, "chase_lead": 14, "chase_refund": 1}
    assert diem(di, b) == pytest.approx([0, -12, -12]) and diem(phanh, b) == pytest.approx([0, -4, 5])
    assert diem([*di, {0x14: 0}], b) == pytest.approx([0, -12, -12, 24])
    assert diem([*di, {0x14: 0, 0x756: 1}], b) == pytest.approx([0, -12, -12, 0])
    assert diem([*di, {0x14: 0}], {"chase": 1.0}) == pytest.approx([0, -12, -12, 0])  # mặc định như cũ: không trả lại


def test_approach_pays_only_new_closest_never_penalizes():
    seen = {0x14: 1, 0x1B: 0x2E, 0x8C: 100}  # vật phẩm ở x = 100
    script = [{**seen, 0x86: 160}, {**seen, 0x86: 170}, {**seen, 0x86: 150}, {**seen, 0x86: 155}, {**seen, 0x86: 140},
              {0x14: 0, 0x86: 120}]
    env = SkillBonus(_RamEnv(script), {"approach": 0.5})
    env.reset()
    r = [float(env.step(0)[1][0]) for _ in script]
    assert r == pytest.approx([0.0, 0.0, 5.0, 0.0, 5.0, 0.0])  # chạy xa không bị trừ, quay lại chỗ cũ không được cộng

class _XEnv(_RamEnv):
    """Như môi trường gốc: thành phần 0 của thưởng là dx x 5/150, info có x_pos; script là dãy x."""

    def reset(self, seed=None, options=None):
        self.x = 0
        obs, info = super().reset(seed=seed, options=options)
        return obs, {**info, "x_pos": 0}

    def step(self, action):
        obs, r, term, trunc, info = super().step(action)
        x = self.script[self.t - 1]["x"]
        r[0], self.x = (x - self.x) * 5 / 150, x
        return obs, r, term, trunc, {**info, "x_pos": x}


def test_back_free_only_pays_new_ground():
    script = [{"x": x} for x in (30, 60, 30, 0, 30, 60, 90)]  # tiến 60, lùi 60, đi lại 60, rồi vượt thêm 30
    env = SkillBonus(_XEnv(script), {"back_free": 1})
    env.reset()
    r = [float(env.step(0)[1][0]) for _ in script]
    assert r == pytest.approx([1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0])
    plain = SkillBonus(_XEnv(script), {})
    plain.reset()
    assert sum(float(plain.step(0)[1][0]) for _ in script) == pytest.approx(3.0)  # tổng như nhau, chỉ khác lúc nhận


def test_x_weight_and_unknown_key():
    assert _run([{"coins": 1}], x_weight=2.0)[0] == pytest.approx([0.5])
    with pytest.raises(ValueError, match="khóa lạ"):
        SkillBonus(_RamEnv([]), {"xu": 1.0})


def test_eval_mode_never_has_skill_bonus():
    env = make_env("1-1", eval_mode=True, skill_bonus=BONUS)
    try:
        while isinstance(env, gym.Wrapper):
            assert not isinstance(env, SkillBonus)
            env = env.env
    finally:
        env.close()


def test_real_game_fireball_kill():
    """Cho Mario có lửa, đi và nhả/bấm B theo nhịp: phải hạ được quái bằng lửa, và chỉ tính là lửa."""
    env = make_env("1-1", normalize_reward=False, skill_bonus=BONUS)
    try:
        env.reset(seed=0)
        ram = env.unwrapped.ram
        ram[0x756], ram[0x754] = 2, 0
        total = 0.0
        for n in range(40):
            _, r, term, _, info = env.step(4 if n % 12 in (4, 5, 6) else 1 if n % 3 == 0 else 3)
            total = max(total, r)
            if info["skills"]["fire"]:
                break
        assert info["skills"]["fire"] == 1 and info["skills"]["stomp"] == 0
        assert total >= 2.5
    finally:
        env.close()


@pytest.mark.parametrize("start, status", [({"fire": 1.0}, 2), ({"big": 1.0}, 1), ({}, 0)])
def test_start_power(start, status):
    """Bắt đầu với sức mạnh cho sẵn không được tính là ăn nấm, và không làm hỏng game."""
    env = make_env("1-1", normalize_reward=False, skill_bonus=BONUS, start_power=start)
    try:
        env.reset(seed=0)
        ram = env.unwrapped.ram
        for _ in range(10):
            _, _, term, _, info = env.step(1)
        assert int(ram[0x756]) == status and int(ram[0x754]) == (0 if status else 1)
        assert info["skills"]["power_up"] == 0 and not term and info["x_pos"] > 60
    finally:
        env.close()


def test_start_power_rejects_bad_values():
    for bad in ({"fire": 0.7, "big": 0.5}, {"lua": 0.1}, {"fire": -0.1}):
        with pytest.raises(ValueError, match="start_power"):
            SkillBonus(_RamEnv([]), BONUS, start_power=bad)


def test_start_replay_lands_on_recorded_path():
    rec = json.loads((Path(__file__).parents[1] / "mario_ppo/khoi_dau/1-1-e0.json").read_text(encoding="utf-8"))
    env = make_env("1-1", seed=0, skill_bonus={"coin": 0.0}, start_replay={"file": "1-1-e0", "p": 1.0, "upto": 0.5})
    xs = set()
    for s in range(4):
        _, info = env.reset(seed=s)
        assert info["x_pos"] in rec["x"][: len(rec["x"]) // 2]  # đúng một điểm trên đường đã ghi
        xs.add(info["x_pos"])
    env.close()
    assert len(xs) > 1


def test_start_replay_x_ranges():
    env = make_env("1-1", seed=0, skill_bonus={"coin": 0.0},
                   start_replay={"file": "1-1-e0", "p": 1.0, "x_ranges": [[1180, 1250]]})
    for s in range(3):
        _, info = env.reset(seed=s)
        assert 1180 <= info["x_pos"] <= 1250
    env.close()
    with pytest.raises(ValueError, match="không khung nào"):
        make_env("1-1", skill_bonus={"coin": 0.0}, start_replay={"file": "1-1-e0", "p": 1.0, "x_ranges": [[-9, -1]]})


def test_start_replay_frames_mushroom_path():
    rec = json.loads((Path(__file__).parents[1] / "mario_ppo/khoi_dau/1-1-nam.json").read_text(encoding="utf-8"))
    f = rec["nam_khung"]
    env = make_env("1-1", seed=0, skill_bonus={"coin": 0.0}, start_replay={"file": "1-1-nam", "p": 1.0, "upto": 1.0,
                                                                          "frames": [f + 1, len(rec["nut"])]})
    sb = env
    while not isinstance(sb, SkillBonus):
        sb = sb.env
    for s in range(3):
        env.reset(seed=s)
        ram = sb.env.unwrapped.ram
        assert ram[0x14] and ram[0x1B] == 0x2E and ram[0x39] == 0  # nấm đang trên màn hình, Mario còn nhỏ
        assert ram[0x756] == 0
    env.close()


def test_start_replay_stages_switch_and_end():
    f = json.loads((Path(__file__).parents[1] / "mario_ppo/khoi_dau/1-1-nam336.json").read_text(encoding="utf-8"))["nam_khung"]
    env = make_env("1-1", seed=0, skill_bonus={"coin": 0.0}, start_replay={"steps_per_frame": 4, "stages": [
        {"until": 100, "p": 1.0, "starts": [{"file": "1-1-nam336", "upto": 1.0, "frames": [f + 1, f + 100]}]},
        {"until": 200, "p": 1.0, "starts": [{"file": "1-1-nam", "upto": 1.0, "frames": [300, 440], "big": True}]}]})
    sb = env
    while not isinstance(sb, SkillBonus):
        sb = sb.env
    ram = sb.env.unwrapped.ram
    env.reset(seed=0)
    assert ram[0x14] and ram[0x1B] == 0x2E and ram[0x756] == 0  # chặng 1: nấm ở ô x = 336 đang hiện, Mario nhỏ
    assert abs(int(ram[0x73]) * 256 + int(ram[0x8C]) - 336) < 80
    sb.frames_seen = 25  # 25 khung x 4 = 100 bước tác tử: sang chặng 2
    _, info = env.reset(seed=1)
    assert info["x_pos"] > 600 and ram[0x756] == 1  # trước ô x = 1248, Mario đã to
    sb.frames_seen = 50  # hết các chặng: đầu màn, Mario nhỏ
    env.reset(seed=2)
    assert int(ram[0x6D]) * 256 + int(ram[0x86]) < 60 and ram[0x756] == 0
    env.close()


def test_start_replay_stages_need_step_scale():
    with pytest.raises(ValueError, match="steps_per_frame"):
        make_env("1-1", skill_bonus={"coin": 0.0}, start_replay={"stages": [{"until": 1, "p": 1.0, "starts": []}]})


def _skill(env):
    while not isinstance(env, SkillBonus):
        env = env.env
    return env


@pytest.mark.parametrize("luu", [
    {"file": "1-1-hoa", "p": 1.0, "upto": 1.0, "frames": [840, 840], "slots": 1},
    {"steps_per_frame": 4, "auto": {"until": 1e9, "p": 1.0, "tracks": [{"file": "1-1-hoa", "hi": 840, "lo": 840, "step": 4}]}},  # lưu mốc 64 khung
])
def test_saved_start_is_identical_to_replaying(luu):
    """Nạp trạng thái lưu sẵn phải giống hệt phát lại cả đường: RAM, ảnh, thưởng về sau; và không làm hỏng lượt đầu màn."""
    kw = dict(seed=0, skill_bonus={"coin": 1.0, "power_up": 5.0}, normalize_reward=False)
    rep = {"file": "1-1-hoa", "p": 1.0, "upto": 1.0, "frames": [840, 840]}
    slow, fast = make_env("1-1", start_replay=rep, **kw), make_env("1-1", start_replay=luu, **kw)
    fresh = make_env("1-1", **kw)
    for turn in range(3):  # lượt 2, 3 của fast dùng lại bản lưu
        a, _ = slow.reset(seed=turn)
        b, info = fast.reset(seed=turn)
        assert info["practice"] and np.array_equal(a, b)
        assert np.array_equal(_skill(slow).env.unwrapped.ram, _skill(fast).env.unwrapped.ram)
        for act in (2, 1, 3, 0, 1, 1, 4, 2) * 3:
            x, y = slow.step(act), fast.step(act)
            assert np.array_equal(x[0], y[0]) and x[1] == pytest.approx(y[1]) and x[2] == y[2]
            if x[2]:
                break
    _skill(fast).stages, _skill(fast).auto = [], None
    a, _ = fresh.reset(seed=9)
    b, info = fast.reset(seed=9)
    assert "practice" not in info and np.array_equal(a, b)
    for _ in range(40):
        x, y = fresh.step(1), fast.step(1)
        assert np.array_equal(x[0], y[0]) and x[1] == pytest.approx(y[1])
    for e in (slow, fresh):
        e.close()


def test_flower_path_gives_real_fire_and_star_life_counted():
    rec = json.loads((Path(__file__).parents[1] / "mario_ppo/khoi_dau/1-1-hoa.json").read_text(encoding="utf-8"))
    env = make_env("1-1", seed=0, skill_bonus={"coin": 0.0})
    env.reset(seed=0)
    sb = _skill(env)
    for b in rec["nut"]:
        sb.step(b)
    assert sb.env.unwrapped.ram[0x756] == 2 and sb.counts["power_up"] == 2  # nấm ở x = 1248 rồi hoa ở ô cao x = 1744
    assert sb.counts["star"] == (1 if rec["sao"] else 0) and sb.counts["life"] == 0
    ram = sb.env.unwrapped.ram
    ram[0x75A] += 1
    ram[0x79F] = 30 if not ram[0x79F] else ram[0x79F]
    sb.step(0)
    assert sb.counts["life"] == 1
    env.close()


def test_saved_start_uses_fixed_game_when_training_on_fixed_game():
    """Máy của chỗ tập phải chạy cùng bản game với máy gốc: game đã sửa va chạm thì cả hai đều đã sửa, và giống hệt phát lại cả đường."""
    kw = dict(seed=0, skill_bonus={"coin": 1.0}, normalize_reward=False, fix_collision=True)
    rep = {"file": "4-1-b3", "p": 1.0, "upto": 1.0, "frames": [300, 300]}
    slow, fast = make_env("4-1", start_replay=rep, **kw), make_env("4-1", start_replay={**rep, "slots": 1}, **kw)
    a, _ = slow.reset(seed=0)
    b, info = fast.reset(seed=0)
    assert info["practice"] and np.array_equal(a, b)
    assert "mario-fix-" in str(_skill(fast).env.unwrapped._rom_path)
    for act in (1, 2, 1, 4, 1, 1, 2, 3) * 12:
        x, y = slow.step(act), fast.step(act)
        assert np.array_equal(x[0], y[0]) and x[1] == pytest.approx(y[1]) and x[2] == y[2]
        if x[2]:
            break
    slow.close()


def test_auto_start_moves_back_only_after_success():
    """Chỗ thả chỉ lùi về đầu màn khi đã ăn được đồ ở nấc hiện tại; hỏng nhiều thì trở lại nấc dễ hơn; hết "until" thì luôn đầu màn."""
    rep = {"steps_per_frame": 4, "auto": {"until": 1e9, "p": 1.0, "tracks": [{"file": "1-1-nam336", "hi": 200, "lo": 160, "step": 20}]}}
    env = make_env("1-1", seed=0, skill_bonus={"coin": 0.0}, start_replay=rep)
    sb = _skill(env)
    t = sb.tracks[0]
    assert t["cuts"] == [200, 180, 160] and t["level"] == 0
    for ok in (True, False, False, True):
        sb.track, sb.at, sb.counts = t, 0, {**sb.counts, "power_up": int(ok)}
        sb._auto_start()
    assert t["level"] == 0  # 2 trong 4: chưa đủ
    for ok in (True, True):
        sb.track, sb.at, sb.counts = t, 0, {**sb.counts, "power_up": int(ok)}
        sb._auto_start()
    assert t["level"] == 1 and t["last"] == []
    for _ in range(6):
        sb.track, sb.at, sb.counts = t, 1, {**sb.counts, "power_up": 0}
        sb._auto_start()
    assert t["level"] == 0
    sb.track, sb.at, sb.counts = t, 2, {**sb.counts, "power_up": 1}  # thử trước nấc khó mà được
    sb._auto_start()
    assert t["level"] == 2
    obs, info = env.reset(seed=1)
    assert info["practice"] and 300 < info["x_pos"] < 370
    sb.auto["until"] = 0
    _, info = env.reset(seed=2)
    ram = sb.env.unwrapped.ram
    assert "practice" not in info and int(ram[0x6D]) * 256 + int(ram[0x86]) < 60
    env.close()


def test_practice_start_shows_the_real_last_four_images():
    """4 ảnh lúc thả vào chỗ tập phải giống hệt 4 ảnh có được khi chơi từ đầu màn tới đó, và các bước sau cũng vậy."""
    from mario_ppo.wrappers import ButtonActions
    rec = json.loads((Path(__file__).parents[1] / "mario_ppo/khoi_dau/1-1-nam336.json").read_text(encoding="utf-8"))["nut"]
    kw = dict(seed=0, skill_bonus={"coin": 0.0}, normalize_reward=False)
    tap = make_env("1-1", start_replay={"file": "1-1-nam336", "p": 1.0, "upto": 1.0, "frames": [120, 120], "slots": 1}, **kw)
    that = make_env("1-1", **kw)
    a, info = tap.reset(seed=0)
    b, _ = that.reset(seed=0)
    nut = that
    while not isinstance(nut, ButtonActions):
        nut = nut.env
    con = list(rec[:120])
    nut.step = lambda _a: nut.env.step(con.pop(0))  # bấm đúng nút đã ghi của từng khung
    for _ in range(30):
        b, *_ = that.step(0)
    del nut.step
    assert info["practice"] and "history" not in info and not con
    assert np.array_equal(a, b)
    assert not np.array_equal(a[0], a[3])  # Mario đang chạy nên 4 ảnh khác nhau
    for act in (1, 2, 3, 0, 6, 1, 1, 2):
        a, b = tap.step(act)[0], that.step(act)[0]
        assert np.array_equal(a, b)
    tap.close()
    that.close()


def test_auto_track_waits_for_the_one_before_it():
    rep = {"steps_per_frame": 4, "auto": {"until": 1e9, "p": 1.0, "tracks": [
        {"file": "1-1-nam336", "hi": 200, "lo": 180, "step": 20}, {"file": "1-1-nam", "hi": 500, "lo": 480, "step": 20, "w": 1e6, "after": 0}]}}
    env = make_env("1-1", seed=0, skill_bonus={"coin": 0.0}, start_replay=rep)
    sb = _skill(env)
    for level, cho in ((0, "1-1-nam336"), (1, "1-1-nam")):  # đường thứ hai (tỉ trọng rất lớn) chỉ được chọn khi đường đầu đã tới nấc cuối
        sb.tracks[0]["level"], sb.track = level, None
        sb._auto_start()
        assert sb.track["name"] == cho
    env.close()


def test_flower_zero_pays_for_the_mushroom_only():
    """flower: 0 thì đội ra hoa, lại gần hoa, ăn hoa không được điểm; nấm vẫn được đủ và mọi sự việc vẫn được đếm."""
    rec = json.loads((Path(__file__).parents[1] / "mario_ppo/khoi_dau/1-1-hoathap-a.json").read_text(encoding="utf-8"))
    tong, dem = {}, {}
    for ten, bonus in {"khong": {"coin": 0.0}, "co": {"item": 5.0, "power_up": 7.0, "chase": 0.1},
                       "bo_hoa": {"item": 5.0, "power_up": 7.0, "chase": 0.1, "flower": 0}}.items():
        env = make_env("1-1", seed=0, skill_bonus=bonus)
        env.reset(seed=0)
        sb = _skill(env)
        th = [float(sb.step(b)[1][0]) for b in rec["nut"]]
        n, k = rec["moc"]["an_nam"], rec["moc"]["doi_o_hoa"] - 1  # ăn xong nấm; ngay trước lúc đội ô hoa
        tong[ten], dem[ten] = (sum(th[:n]), sum(th[n:k]), sum(th[k:])), dict(sb.counts)
        env.close()
    assert dem["co"] == dem["bo_hoa"] and dem["co"]["power_up"] == 2
    assert tong["bo_hoa"][0] == pytest.approx(tong["co"][0], abs=1e-3) and tong["co"][0] > tong["khong"][0] + 11  # nấm: như cũ
    assert tong["bo_hoa"][1] == pytest.approx(tong["co"][1], abs=1e-3)  # đoạn giữa (có đội ra nấm 1-UP rồi bỏ đi): như cũ
    assert tong["bo_hoa"][2] == pytest.approx(tong["khong"][2], abs=1e-3) and tong["co"][2] > tong["khong"][2] + 10  # hoa: 0
