"""Phần thưởng dùng trong huấn luyện dựa trên điểm và khoảng cách sprite."""

import gymnasium as gym

from mario_ppo.sprite_clearance import closest_sprite, sprite_tiles


class ScoreAndClearance(gym.Wrapper):
    """Dùng thành phần thứ năm cho điểm thật, vật phẩm và khoảng cách địch."""

    SCORE_INDEX = 4
    CLEARANCE = 6
    STATUS = {"small": 0, "tall": 1, "fireball": 2}

    def __init__(self, env, score_weight, clearance_weight, powerup_reward, jump_zone=None):
        super().__init__(env)
        self.score_weight = float(score_weight)
        self.clearance_weight = float(clearance_weight)
        self.powerup_reward = float(powerup_reward)
        self.tiles = sprite_tiles(self.unwrapped._rom_path)
        self.jump_zone = tuple(jump_zone) if jump_zone is not None else None
        if self.jump_zone is not None:
            start, end, ground, target, bonus = self.jump_zone
            if start >= end or ground <= target or bonus < 0:
                raise ValueError("jump_zone cần [x đầu, x cuối, y mặt bệ, y mục tiêu, thưởng]")
        self.score = self.power = 0
        self.jump_height = 0.0

    def reset(self, **kwargs):
        result = self.env.reset(**kwargs)
        self.score = self.power = 0
        self.jump_height = 0.0
        return result

    def _jump_bonus(self, x, ram):
        if self.jump_zone is None:
            return 0.0
        start, end, ground, target, bonus = self.jump_zone
        if not start <= x <= end or ram[0xB5] != 1:
            return 0.0
        height = min(1.0, (ground - int(ram[0xCE])) / (ground - target))
        increase = max(0.0, height - self.jump_height)
        self.jump_height += increase
        return bonus * increase

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        # MO-Gymnasium cộng 10.000 điểm ngoài bảng điểm của trò chơi khi chạm cờ.
        score = int(info["score"]) - (10_000 if info["flag_get"] else 0)
        power = self.STATUS[info["status"]]
        gain = max(0, score - self.score) / 100
        upgrade = max(0, power - self.power)
        self.score = max(self.score, score)
        self.power = max(self.power, power)
        ram = self.unwrapped.ram
        gap, _, _ = closest_sprite(ram, self.tiles, self.CLEARANCE)
        proximity = max(0, self.CLEARANCE - gap) / self.CLEARANCE
        reward[self.SCORE_INDEX] = (
            self.score_weight * gain + self.powerup_reward * upgrade
            - self.clearance_weight * proximity + self._jump_bonus(info["x_pos"], ram)
        )
        return obs, reward, terminated, truncated, info
