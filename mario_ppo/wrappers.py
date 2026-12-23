"""Wrapper Gymnasium cho mo-supermario-v0.

Phần có sẵn của đề: chuyển hành động, sửa lỗi của môi trường gốc, xuất phát ngẫu nhiên, ghi khung hình.
Phần nhóm cài: FrameSkip, GrayResize, ScalarizeReward, và các wrapper mẹo huấn luyện ở cuối tệp
(FlagBonus, NoProgressTruncation, StickyAction), bật trong env.py khi eval_mode=False.
"""
import cv2
import gymnasium as gym
import numpy as np
from gym_super_mario_bros.actions import COMPLEX_MOVEMENT, RIGHT_ONLY, SIMPLE_MOVEMENT

# Các tập hành động có thể chọn qua cấu hình env.actions. Hành động 0 luôn là NOOP.
ACTION_SETS = {
    "right_only": RIGHT_ONLY,
    "simple": SIMPLE_MOVEMENT,
    "simple_down": SIMPLE_MOVEMENT + [["down"]],  # thêm DOWN để chui ống
    "complex": COMPLEX_MOVEMENT,
}

_BUTTON_BITS = {"right": 0x80, "left": 0x40, "down": 0x20, "up": 0x10,
                "start": 0x08, "select": 0x04, "B": 0x02, "A": 0x01, "NOOP": 0x00}


# ---------------------------------------------------------------------------------------------------------
# CÓ SẴN
# ---------------------------------------------------------------------------------------------------------

class ButtonActions(gym.ActionWrapper):
    """Discrete(256) (mặt nạ bit của tay cầm NES) -> Discrete(len(movements))."""

    def __init__(self, env, movements=SIMPLE_MOVEMENT):
        super().__init__(env)
        self._masks = [sum(_BUTTON_BITS[b] for b in combo) for combo in movements]
        self.action_space = gym.spaces.Discrete(len(self._masks))

    def action(self, action):
        return self._masks[int(action)]


class DeathPenaltyFix(gym.Wrapper):
    """Môi trường gốc kết thúc lượt ngay khi Mario bắt đầu chết, trước khi số mạng giảm, nên thành phần
    phần thưởng 'death' luôn bằng 0. Wrapper này trả lại phần phạt -25 (đã co giãn như các thành phần khác).
    Bọc trực tiếp môi trường gốc (trước FrameSkip)."""

    DEATH_INDEX = 2  # thứ tự mục tiêu: [x_pos, time, death, coin, enemy]

    def __init__(self, env):
        super().__init__(env)
        self.penalty = -25.0 * env.unwrapped.reward_space.shape[0] / 150.0

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        if terminated and not info.get("flag_get", False):
            reward = np.array(reward, dtype=np.float32, copy=True)
            if reward[self.DEATH_INDEX] == 0.0:
                reward[self.DEATH_INDEX] = self.penalty
        return obs, reward, terminated, truncated, info


class XPosWrapFix(gym.Wrapper):
    """Tọa độ x 16 bit có thể tràn (lâu đài mê cung đưa Mario về bên trái x = 0), khiến môi trường trả một
    phần thưởng x khổng lồ trong một khung. Bỏ các bước nhảy x không thể có. Bọc môi trường gốc."""

    MAX_DX = 16

    def __init__(self, env):
        super().__init__(env)
        self.scale = env.unwrapped.reward_space.shape[0] / 150.0

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        if abs(reward[0]) > self.MAX_DX * self.scale:
            reward = np.array(reward, dtype=np.float32, copy=True)
            reward[0] = 0.0
        x = info.get("x_pos")
        if x is not None and x >= 0x8000:
            info = dict(info, x_pos=int(x) - 0x10000)
        return obs, reward, terminated, truncated, info


class RandomNoopStart(gym.Wrapper):
    """Mỗi lượt bắt đầu sau một số ngẫu nhiên 0..max_noops bước NOOP, để chính sách không học thuộc một
    nhịp thời gian duy nhất. Script đánh giá dùng cùng ý tưởng với các số NOOP cố định theo seed."""

    NOOP = 0

    def __init__(self, env, max_noops):
        super().__init__(env)
        self.max_noops = max_noops

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        if info.get("practice"):  # lượt tập giữa màn (ky_nang.py, chỉ khi huấn luyện): không đứng chờ
            return obs, info
        for _ in range(int(self.np_random.integers(0, self.max_noops + 1))):
            obs, _, terminated, truncated, info = self.env.step(self.NOOP)
            if terminated or truncated:
                return self.env.reset()
        return obs, info


class RecordFrames(gym.Wrapper):
    """Giữ mọi khung hình RGB của lượt hiện tại trong self.frames (để ghi video)."""

    def __init__(self, env):
        super().__init__(env)
        self.frames = []

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.frames = [obs.copy()]
        return obs, info

    def step(self, action):
        out = self.env.step(action)
        self.frames.append(out[0].copy())
        return out


# ---------------------------------------------------------------------------------------------------------
# Nhóm cài đặt (phần TODO của đề)
# ---------------------------------------------------------------------------------------------------------

class FrameSkip(gym.Wrapper):
    """Lặp lại một hành động `skip` khung hình liên tiếp.

    Mục đích: mỗi quyết định của tác tử kéo dài nhiều khung, giảm số bước cần học và tăng tốc thu dữ liệu.

    step(action) phải:
      - gọi self.env.step(action) tối đa `skip` lần, dừng sớm nếu lượt kết thúc hoặc bị cắt;
      - trả tổng phần thưởng véc-tơ (np.float32, cùng shape với phần thưởng gốc);
      - trả quan sát là max theo từng điểm ảnh của HAI khung cuối (NES nhấp nháy sprite giữa các khung);
        nếu chỉ chạy được một khung thì trả khung đó;
      - trả terminated, truncated, info của khung cuối cùng.
    """

    def __init__(self, env, skip=4):
        super().__init__(env)
        if skip < 1:
            raise ValueError("skip must be >= 1")
        self.skip = skip

    def step(self, action):
        total_reward = None
        prev_obs = None
        obs = None
        terminated = truncated = False
        info = {}
        for _ in range(self.skip):
            prev_obs = obs
            obs, reward, terminated, truncated, info = self.env.step(action)
            r = np.asarray(reward, dtype=np.float32)
            # Cộng phần thưởng mọi khung, không chỉ khung cuối, để không mất quãng đường đi được ở các khung giữa.
            total_reward = r.copy() if total_reward is None else total_reward + r
            if terminated or truncated:
                break
        if prev_obs is not None:
            # NES vẽ sprite xen kẽ giữa các khung; lấy max hai khung cuối để kẻ địch không biến mất khỏi ảnh.
            obs = np.maximum(prev_obs, obs)
        return obs, total_reward, terminated, truncated, info


class GrayResize(gym.ObservationWrapper):
    """Ảnh RGB (H, W, 3) uint8 -> ảnh xám (size, size) uint8.

    Mục đích: giảm kích thước đầu vào của mạng (240x256x3 -> 84x84) mà vẫn giữ đủ thông tin để chơi.
    Ảnh xám phải theo độ sáng (luminance, như cv2.COLOR_RGB2GRAY), không phải trung bình ba kênh.
    Cập nhật self.observation_space cho đúng shape mới.
    """

    def __init__(self, env, size=84):
        super().__init__(env)
        self.size = size
        self.observation_space = gym.spaces.Box(0, 255, shape=(size, size), dtype=np.uint8)

    def observation(self, obs):
        gray = cv2.cvtColor(obs, cv2.COLOR_RGB2GRAY)
        # INTER_AREA lấy trung bình vùng điểm ảnh khi thu nhỏ, ít răng cưa hơn nội suy tuyến tính.
        return cv2.resize(gray, (self.size, self.size), interpolation=cv2.INTER_AREA)


class ScalarizeReward(gym.Wrapper):
    """Phần thưởng véc-tơ 5 mục tiêu [x_pos, time, death, coin, enemy] -> số thực w · r.

    Mục đích: PPO cần phần thưởng vô hướng; trọng số w quyết định tác tử ưu tiên điều gì.
    - __init__: lưu trọng số; ném ValueError nếu số trọng số khác số mục tiêu
      (env.unwrapped.reward_space.shape[0], hoặc 5 nếu môi trường không có reward_space).
    - step: trả phần thưởng kiểu float của Python; giữ véc-tơ gốc trong info["vector_reward"].
    """

    def __init__(self, env, weights):
        super().__init__(env)
        reward_space = getattr(env.unwrapped, "reward_space", None)
        n_obj = reward_space.shape[0] if reward_space is not None else 5
        w = np.asarray(weights, dtype=np.float32)
        if w.ndim != 1 or w.shape[0] != n_obj:
            raise ValueError(f"expected {n_obj} weights, got {w.shape}")
        self.weights = w

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        vec = np.asarray(reward, dtype=np.float32)
        # Giữ véc-tơ gốc để ghi log từng thành phần. Ba lần chạy nộp dùng w = [1, 1, 2, 0, 0]:
        # thưởng tiến phải, phạt mất thời gian, phạt chết gấp đôi, bỏ qua xu và điểm hạ địch.
        info = dict(info, vector_reward=vec.copy())
        return obs, float(np.dot(self.weights, vec)), terminated, truncated, info


# ---------------------------------------------------------------------------------------------------------
# Wrapper mẹo huấn luyện của nhóm (env.py chỉ bật khi eval_mode=False, không ảnh hưởng lúc chấm)
# ---------------------------------------------------------------------------------------------------------

class FlagBonus(gym.Wrapper):
    """Cộng thêm phần thưởng `bonus` (đơn vị sau trọng số) khi Mario chạm cờ (info['flag_get']).

    Vì đặt trước ScalarizeReward, cộng bonus / x_weight vào thành phần x_pos (chỉ số 0) của véc-tơ phần thưởng.
    Lý do: véc-tơ phần thưởng gốc không có thành phần riêng cho việc chạm cờ, trong khi đề chấm theo tỉ lệ
    chạm cờ. Ba lần chạy nộp dùng bonus = 5.
    """

    def __init__(self, env, bonus, x_weight=1.0):
        super().__init__(env)
        if bonus != 0.0 and x_weight == 0.0:
            raise ValueError("x_weight must be non-zero when flag_bonus != 0")
        self.bonus = float(bonus)
        self.delta_x = float(bonus) / float(x_weight) if bonus != 0.0 else 0.0

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        if self.delta_x != 0.0 and info.get("flag_get", False):
            reward = np.array(reward, dtype=np.float32, copy=True)
            reward[0] += self.delta_x
        return obs, reward, terminated, truncated, info


class NoProgressTruncation(gym.Wrapper):
    """Kết thúc sớm lượt nếu x_pos cực đại không tăng trong `max_steps` bước liên tiếp.

    Lý do: lượt bị kẹt (ví dụ đứng trước ống) chỉ sinh dữ liệu vô ích cho tới khi hết giờ.
    Mặc định trả truncated=True để GAE vẫn bootstrap giá trị cuối lượt (Pardo et al., 2018), vì Mario chưa
    chết; as_terminal=True coi như kết thúc thật (terminated=True). Ba lần chạy nộp dùng max_steps = 150,
    as_terminal=False.
    """

    def __init__(self, env, max_steps, as_terminal=False):
        super().__init__(env)
        if max_steps < 1:
            raise ValueError("max_steps must be >= 1")
        self.max_steps = int(max_steps)
        self.as_terminal = bool(as_terminal)
        self._best_x = None
        self._stale_steps = 0

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._best_x = info.get("x_pos")
        self._stale_steps = 0
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        if not (terminated or truncated):
            x = info.get("x_pos")
            if x is not None:
                if self._best_x is None or x > self._best_x:
                    self._best_x = x
                    self._stale_steps = 0
                else:
                    self._stale_steps += 1
                    if self._stale_steps >= self.max_steps:
                        if self.as_terminal:
                            terminated = True
                        else:
                            truncated = True
        return obs, reward, terminated, truncated, info


class StickyAction(gym.Wrapper):
    """Với xác suất `sticky_prob`, lặp lại hành động của bước trước (Machado et al., 2018).

    Tùy chọn thêm ngẫu nhiên khi huấn luyện; ba lần chạy nộp đặt sticky_prob = 0 (tắt).
    """

    def __init__(self, env, sticky_prob):
        super().__init__(env)
        if not 0.0 <= sticky_prob <= 1.0:
            raise ValueError("sticky_prob must be in [0, 1]")
        self.sticky_prob = float(sticky_prob)
        self._last_action = None

    def reset(self, **kwargs):
        self._last_action = None
        return self.env.reset(**kwargs)

    def step(self, action):
        if self._last_action is not None and self.sticky_prob > 0.0 and self.np_random.random() < self.sticky_prob:
            action = self._last_action
        self._last_action = int(action)
        return self.env.step(action)
