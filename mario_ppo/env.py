"""Tạo môi trường mo-supermario-v0 đã tiền xử lý (khung có sẵn; nhóm thêm mẹo huấn luyện và tùy chọn sửa lỗi va chạm,
tất cả chỉ bật khi eval_mode=False).

Chuỗi wrapper (từ trong ra ngoài):
  môi trường gốc -> DeathPenaltyFix -> XPosWrapFix -> [SkillBonus] -> [RecordFrames] -> ButtonActions -> FrameSkip
  -> [RandomNoopStart] -> [mẹo của nhóm: StickyAction, FlagBonus, NoProgressTruncation] -> ScalarizeReward
  -> GrayResize -> FrameStack -> RecordEpisodeStatistics -> [NormalizeReward]

eval_mode=True (script đánh giá dùng): bỏ mẹo huấn luyện, bỏ NOOP ngẫu nhiên, bỏ chuẩn hóa phần thưởng.
Phần quan sát (FrameSkip, GrayResize, FrameStack) phải GIỐNG HỆT khi huấn luyện, nếu không chính sách
sẽ nhận đầu vào khác với lúc học.
"""
import gymnasium as gym
import mo_gymnasium as mo

from mario_ppo.wrappers import (ACTION_SETS, ButtonActions, DeathPenaltyFix, FlagBonus, FrameSkip, GrayResize,
                                NoProgressTruncation, RandomNoopStart, RecordFrames, ScalarizeReward, StickyAction,
                                XPosWrapFix)

# [x_pos, time, death, coin, enemy]; môi trường đã co giãn mỗi thành phần theo hệ số 5/150.
DEFAULT_WEIGHTS = (1.0, 1.0, 2.0, 0.05, 0.05)


def parse_level(level):
    """'1-1' -> (1, 1)."""
    world, stage = (int(v) for v in str(level).split("-"))
    if not (1 <= world <= 8 and 1 <= stage <= 4):
        raise ValueError(f"invalid level {level!r}")
    return world, stage


def make_env(level="1-1", seed=None, actions="simple", frame_skip=4, frame_stack=4, size=84,
             weights=DEFAULT_WEIGHTS, noop_max=0, normalize_reward=True, gamma=0.9, eval_mode=False,
             record_frames=False, **tricks):
    """`tricks`: các khóa bổ sung trong mục env của cấu hình, dành cho mẹo của nhóm (mặc định bỏ qua)."""
    # Sửa ROM phải áp dụng ngay lúc tạo môi trường gốc nên không đặt được trong khối `if not eval_mode:`
    # bên dưới; điều kiện `not eval_mode` vẫn bảo đảm lúc chấm luôn dùng game gốc.
    fix = tricks.get("fix_collision", False)
    if fix == "half":  # nửa số môi trường (hạt giống lẻ) chạy game đã sửa, nửa kia chạy game gốc
        fix = bool((seed or 0) % 2)
    if not eval_mode and fix:
        from mario_ppo.rom_fix import fixed_collision
        with fixed_collision():  # huấn luyện trên game đã sửa lỗi bỏ sót va chạm, xem rom_fix.py
            env = mo.make("mo-supermario-v0", target=parse_level(level))
    else:  # đánh giá luôn chạy game gốc
        env = mo.make("mo-supermario-v0", target=parse_level(level))
    env = DeathPenaltyFix(env)
    env = XPosWrapFix(env)
    if not eval_mode and tricks.get("skill_bonus"):
        from mario_ppo.ky_nang import SkillBonus
        env = SkillBonus(env, dict(tricks["skill_bonus"]), x_weight=float(weights[0]),
                         start_power=tricks.get("start_power"), start_replay=tricks.get("start_replay"), index=seed or 0)
    if record_frames:
        env = RecordFrames(env)
    env = ButtonActions(env, ACTION_SETS[actions])
    env = FrameSkip(env, skip=frame_skip)
    if not eval_mode:
        if noop_max:
            env = RandomNoopStart(env, noop_max)
        if tricks.get("sticky_prob", 0.0):
            env = StickyAction(env, float(tricks["sticky_prob"]))
        if tricks.get("flag_bonus", 0.0):
            env = FlagBonus(env, float(tricks["flag_bonus"]), x_weight=float(weights[0]))
        if tricks.get("max_no_progress_steps", 0):
            env = NoProgressTruncation(
                env,
                int(tricks["max_no_progress_steps"]),
                as_terminal=bool(tricks.get("no_progress_as_terminal", False)),
            )
    env = ScalarizeReward(env, weights)
    env = GrayResize(env, size=size)
    env = gym.wrappers.FrameStackObservation(env, frame_stack)
    if not eval_mode and tricks.get("start_replay"):
        from mario_ppo.ky_nang import PracticeHistory
        env = PracticeHistory(env)  # lượt tập giữa màn: 4 ảnh đầu là ảnh thật, không phải một ảnh lặp 4 lần
    env = gym.wrappers.RecordEpisodeStatistics(env)  # lợi tức thô (chưa chuẩn hóa) trong info["episode"]
    if normalize_reward and not eval_mode:
        env = gym.wrappers.NormalizeReward(env, gamma=gamma)
    if seed is not None:
        env.reset(seed=seed)
        env.action_space.seed(seed)
    return env
