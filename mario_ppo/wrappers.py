"""Wrapper Gymnasium cho mo-supermario-v0.

Phần CÓ SẴN (không cần sửa): chuyển hành động, sửa lỗi của môi trường gốc, xuất phát ngẫu nhiên, ghi khung hình.
Phần TODO: FrameSkip, GrayResize, ScalarizeReward. Có thể thêm wrapper riêng của nhóm ở cuối tệp
(ví dụ cắt lượt khi Mario đứng yên, thưởng khi chạm cờ, ...) và bật chúng trong env.py.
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
# TODO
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
        self.skip = skip

    def step(self, action):
        total = None              # tổng phần thưởng véc-tơ, tạo khi biết shape của phần thưởng gốc
        prev = last = None        # hai khung cuối: kế cuối và cuối
        for _ in range(self.skip):
            obs, reward, terminated, truncated, info = self.env.step(action)
            if total is None:
                total = np.zeros_like(reward, dtype=np.float32)
            total += np.asarray(reward, dtype=np.float32)
            prev, last = last, obs
            if terminated or truncated:
                break
        # Max theo điểm ảnh của hai khung cuối để không mất sprite nhấp nháy; chỉ một khung thì trả khung đó.
        obs = last if prev is None else np.maximum(prev, last)
        return obs, total, terminated, truncated, info


class GrayResize(gym.ObservationWrapper):
    """Ảnh RGB (H, W, 3) uint8 -> ảnh xám (size, size) uint8.

    Mục đích: giảm kích thước đầu vào của mạng (240x256x3 -> 84x84) mà vẫn giữ đủ thông tin để chơi.
    Ảnh xám phải theo độ sáng (luminance, như cv2.COLOR_RGB2GRAY), không phải trung bình ba kênh.
    Cập nhật self.observation_space cho đúng shape mới.
    """

    def __init__(self, env, size=84):
        super().__init__(env)
        self.size = size
        self.observation_space = gym.spaces.Box(0, 255, (size, size), np.uint8)

    def observation(self, obs):
        gray = cv2.cvtColor(obs, cv2.COLOR_RGB2GRAY)  # Y = 0,299 R + 0,587 G + 0,114 B
        # INTER_AREA lấy trung bình vùng khi thu nhỏ, ít răng cưa hơn INTER_LINEAR.
        small = cv2.resize(gray, (self.size, self.size), interpolation=cv2.INTER_AREA)
        return small.astype(np.uint8, copy=False)


class ScalarizeReward(gym.Wrapper):
    """Phần thưởng véc-tơ 5 mục tiêu [x_pos, time, death, coin, enemy] -> số thực w · r.

    Mục đích: PPO cần phần thưởng vô hướng; trọng số w quyết định tác tử ưu tiên điều gì.
    - __init__: lưu trọng số; ném ValueError nếu số trọng số khác số mục tiêu
      (env.unwrapped.reward_space.shape[0], hoặc 5 nếu môi trường không có reward_space).
    - step: trả phần thưởng kiểu float của Python; giữ véc-tơ gốc trong info["vector_reward"].
    """

    def __init__(self, env, weights):
        super().__init__(env)
        # Môi trường giả trong bài kiểm tra không có reward_space, khi đó mặc định 5 mục tiêu.
        reward_space = getattr(env.unwrapped, "reward_space", None)
        n = reward_space.shape[0] if reward_space is not None else 5
        self.weights = np.asarray(weights, np.float32)
        if len(self.weights) != n:
            raise ValueError(f"ScalarizeReward: môi trường có {n} mục tiêu nhưng nhận "
                             f"{len(self.weights)} trọng số")

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        vec = np.asarray(reward, np.float32)
        # Tạo dict mới thay vì sửa info cũ, để không đổi dữ liệu mà wrapper bên trong còn giữ.
        info = dict(info, vector_reward=vec)
        return obs, float(np.dot(self.weights, vec)), terminated, truncated, info


# ---------------------------------------------------------------------------------------------------------
# Wrapper bổ sung của nhóm (tùy chọn) - thêm ở đây
# ---------------------------------------------------------------------------------------------------------
# Cả ba wrapper dưới đây chỉ dùng khi huấn luyện (make_env bật trong khối `if not eval_mode:`) và đều nằm
# SAU FrameSkip, TRƯỚC ScalarizeReward: mỗi "bước" là một quyết định của tác tử (frame_skip khung hình) và
# phần thưởng còn là véc-tơ 5 chiều [x_pos, time, death, coin, enemy].

class StickyAction(gym.Wrapper):
    """Hành động "dính" (Machado et al. 2018): với xác suất `prob`, môi trường bỏ qua hành động mới và
    thực thi lại hành động đã thực thi ở bước trước.

    Mục đích: thêm tính ngẫu nhiên vào môi trường NES vốn tất định, để chính sách không học thuộc một
    chuỗi nút bấm cố định mà phải phản ứng với trạng thái.
    Vị trí: sau FrameSkip, nên một lần "dính" giữ hành động cũ trọn một bước tác tử (frame_skip khung).
    Tham số: `prob` là xác suất mỗi bước tác tử, 0 <= prob < 1 (prob = 1 thì hành động mới không bao giờ
    được thực thi). Dùng self.np_random nên tái tạo được khi reset(seed=...).
    """

    NOOP = 0

    def __init__(self, env, prob):
        super().__init__(env)
        if not 0.0 <= prob < 1.0:
            raise ValueError(f"StickyAction: prob phải thỏa 0 <= prob < 1, nhận {prob!r}")
        self.prob = float(prob)
        self.last_action = self.NOOP

    def reset(self, **kwargs):
        self.last_action = self.NOOP
        return self.env.reset(**kwargs)

    def step(self, action):
        if self.np_random.random() < self.prob:
            action = self.last_action
        self.last_action = action  # hành động thực sự được thực thi
        return self.env.step(action)


class FlagBonus(gym.Wrapper):
    """Cộng thêm `bonus` vào thành phần x_pos (reward[0]) ở bước Mario chạm cờ.

    Mục đích: phần thưởng x_pos gần cột cờ rất nhỏ so với rủi ro chết, nên thưởng thêm một khoản lớn khi
    hoàn thành màn để tác tử ưu tiên chạm cờ.
    Vị trí: sau FrameSkip, trước ScalarizeReward (phần thưởng còn là véc-tơ).
    Tham số: `bonus` tính theo đơn vị của thành phần x_pos trong véc-tơ, CHƯA nhân trọng số. make_env chia
    khóa cấu hình `flag_bonus` (đơn vị phần thưởng sau trọng số) cho weights[0] trước khi truyền vào đây.
    Chỉ thưởng tối đa một lần mỗi lượt.
    """

    def __init__(self, env, bonus):
        super().__init__(env)
        self.bonus = float(bonus)
        self._paid = False

    def reset(self, **kwargs):
        self._paid = False
        return self.env.reset(**kwargs)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        if terminated and info.get("flag_get") and not self._paid:
            reward = np.array(reward, dtype=np.float32, copy=True)  # không sửa mảng của wrapper bên trong
            reward[0] += self.bonus
            self._paid = True
        return obs, reward, terminated, truncated, info


class NoProgressTruncation(gym.Wrapper):
    """Cắt lượt khi Mario không vượt được x lớn nhất của lượt trong `max_steps` bước tác tử liên tiếp.

    Mục đích: tác tử hay kẹt trước ống hoặc bậc thang và tiêu hết đồng hồ của màn mà không học thêm gì;
    cắt sớm để dành mẫu cho các trạng thái có ích.
    Vị trí: sau FrameSkip và SAU RandomNoopStart, để các bước NOOP đầu lượt không bị tính là "không tiến".
    Tham số: `max_steps` là số bước tác tử (mỗi bước = frame_skip khung hình), số nguyên dương.
    `as_terminal=False` (mặc định): trả truncated=True, train.py bootstrap giá trị từ quan sát cuối, vì
      thời hạn này không thuộc trạng thái mà mạng nhìn thấy (Pardo et al. 2018).
    `as_terminal=True`: trả terminated=True (giá trị sau đó coi là 0); chỉ dùng cho thí nghiệm E3.
    Khi cắt, info có thêm khóa "no_progress" = True.
    """

    def __init__(self, env, max_steps, as_terminal=False):
        super().__init__(env)
        if isinstance(max_steps, bool) or int(max_steps) != max_steps or max_steps <= 0:
            raise ValueError(f"NoProgressTruncation: max_steps phải là số nguyên dương, nhận {max_steps!r}")
        self.max_steps = int(max_steps)
        self.as_terminal = bool(as_terminal)
        self.best_x = None
        self.counter = 0

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.best_x = info.get("x_pos")
        self.counter = 0
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        x = info.get("x_pos")
        if self.best_x is None or (x is not None and x > self.best_x):
            self.best_x = x
            self.counter = 0
        else:
            self.counter += 1
        if self.counter >= self.max_steps and not (terminated or truncated):
            if self.as_terminal:
                terminated = True
            else:
                truncated = True
            info = dict(info, no_progress=True)  # dict mới, không sửa info của wrapper bên trong
        return obs, reward, terminated, truncated, info
