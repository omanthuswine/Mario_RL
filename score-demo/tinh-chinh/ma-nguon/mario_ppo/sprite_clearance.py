"""Ước lượng khoảng cách nhìn thấy từ vùng pixel đục của sprite NES."""

from functools import lru_cache
from pathlib import Path

import numpy as np


# Enemy_Flag, Enemy_ID, Enemy_State và các offset OAM theo SMBDIS.
# https://gist.github.com/emilyst/976f75ca3a2c51daa831
ENEMY_IDS = frozenset(range(0x16)) | {0x2D, 0x33}
PLANT = 0x0D
SLOTS = 6
SCORE_DIGITS = slice(0x07DE, 0x07E4)


@lru_cache(maxsize=4)
def _oriented_tiles(rom_path):
    rom = Path(rom_path).read_bytes()
    start = 16 + (512 if rom[6] & 4 else 0) + 16384 * rom[4]
    # Các sprite của hai bản ROM dùng bảng mẫu đầu tiên.
    chr_data = np.frombuffer(rom[start:start + 4096], dtype=np.uint8).reshape(256, 16)
    opaque = np.unpackbits(chr_data[:, :8] | chr_data[:, 8:], axis=1).reshape(256, 8, 8)
    return {
        (flip, index): tile[::(-1 if flip & 2 else 1), ::(-1 if flip & 1 else 1)]
        for flip in range(4)
        for index, tile in enumerate(opaque)
    }


@lru_cache(maxsize=4)
def sprite_tiles(rom_path):
    result = {}
    for key, tile in _oriented_tiles(rom_path).items():
        y, x = np.nonzero(tile)
        if len(x):
            result[key] = (int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1)
    return result


@lru_cache(maxsize=4)
def sprite_rows(rom_path):
    return {key: tuple(int(value) for value in np.packbits(tile, axis=1, bitorder="little")[:, 0])
            for key, tile in _oriented_tiles(rom_path).items()}


def _boxes(ram, offset, count, tiles, bottom=240):
    boxes = []
    for tile in range(count):
        index = 0x200 + ((offset + tile * 4) & 0xFF)
        y, number, flags, x = map(int, ram[index:index + 4])
        bounds = tiles.get((flags >> 6, number))
        if y >= bottom or bounds is None:
            continue
        left, top, right, end = bounds
        y += 1
        if y + top < bottom and x + left < 256:
            boxes.append((x + left, y + top, min(256, x + right), min(bottom, y + end)))
    return boxes


def nearby_enemies(ram, radius):
    world_x = (int(ram[0x6D]) << 8) + int(ram[0x86])
    for slot in range(SLOTS):
        kind = int(ram[0x16 + slot])
        if ram[0x0F + slot] != 1 or kind not in ENEMY_IDS or int(ram[0x1E + slot]) & 0x20:
            continue
        enemy_x = (int(ram[0x6E + slot]) << 8) + int(ram[0x87 + slot])
        if abs(world_x - enemy_x) <= (32 + radius):
            pipe_rim = int(ram[0x434 + slot]) if kind == PLANT else 240
            yield slot, kind, pipe_rim


def closest_sprite(ram, tiles, radius=8):
    """Trả (khoảng cách, id địch, ô địch), dùng mép hộp pixel từng ô 8×8.

    Giá trị âm khi các hộp giao nhau, 0 khi hai mép kề nhau. Đây là phép đo
    bảo thủ vì phần trong một hộp đôi khi vẫn chứa pixel trong suốt.
    """
    best = (radius + 1, None, None)
    player = None
    for slot, kind, pipe_rim in nearby_enemies(ram, radius):
        if player is None:
            player = _boxes(ram, int(ram[0x6E4]), 8, tiles)
        enemy = _boxes(ram, int(ram[0x6E5 + slot]), 6, tiles, pipe_rim)
        for px, py, pr, pb in player:
            for ex, ey, er, eb in enemy:
                gap = max(ex - pr, px - er, ey - pb, py - eb)
                if gap < best[0]:
                    best = (gap, kind, slot)
    return best


def _mask(ram, offset, count, rows, bottom=240):
    mask = {}
    screen = (1 << 256) - 1
    for tile in range(count):
        index = 0x200 + ((offset + tile * 4) & 0xFF)
        y, number, flags, x = map(int, ram[index:index + 4])
        if y + 1 >= bottom:
            continue
        for row, bits in enumerate(rows[flags >> 6, number], start=y + 1):
            if bits and row < bottom:
                mask[row] = mask.get(row, 0) | ((bits << x) & screen)
    return mask


def sprite_pixel_contact(ram, rows, *, ignore_slots=()):
    """Đếm pixel sprite đục chồng lên nhau, kèm dấu hiệu kề sát trong 1 pixel."""
    player = _mask(ram, int(ram[0x6E4]), 8, rows)
    overlap = 0
    touches = False
    for slot, _, pipe_rim in nearby_enemies(ram, 1):
        if slot in ignore_slots:
            continue
        enemy = _mask(ram, int(ram[0x6E5 + slot]), 6, rows, pipe_rim)
        for y, bits in player.items():
            at = enemy.get(y, 0)
            overlap += (bits & at).bit_count()
            adjacent_rows = at | enemy.get(y - 1, 0) | enemy.get(y + 1, 0)
            touches |= bool(bits & (adjacent_rows | (adjacent_rows << 1) | (adjacent_rows >> 1)))
    return overlap, touches
