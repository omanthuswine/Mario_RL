"""Tóm tắt điểm thật và khoảng cách sprite từ dữ liệu của lượt đánh giá.

Dữ liệu đầu vào là các tệp .npz có RAM từng khung và kết quả từng lượt.
Khoảng cách là ước lượng bảo thủ từ hộp bao pixel đục của từng ô sprite.
"""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from gym_super_mario_bros._roms import rom_path

from mario_ppo.sprite_clearance import (SCORE_DIGITS, closest_sprite, sprite_pixel_contact,
                                        sprite_rows, sprite_tiles)


def inspect_episode(file, tiles, masks, margin):
    with np.load(file) as episode:
        return inspect_frames(episode["ram"], str(file.stem), bool(episode["flag_get"]),
                              int(episode["coins"]), tiles, masks, margin)


def lakitu_stomps(ram):
    """Xác nhận cú giậm bằng vị trí, vận tốc bật nảy và trạng thái Lakitu bị hạ."""
    before, after = ram[:-1], ram[1:]
    slots = range(6)
    stomp_frames = {}
    for slot in slots:
        old_state = before[:, 0x1E + slot]
        new_state = after[:, 0x1E + slot]
        dy = before[:, 0xCF + slot].astype(int) - before[:, 0xCE]
        player_x = before[:, 0x6D].astype(int) * 256 + before[:, 0x86]
        enemy_x = before[:, 0x6E + slot].astype(int) * 256 + before[:, 0x87 + slot]
        hit = (
            (before[:, 0x0F + slot] == 1) & (after[:, 0x0F + slot] == 1) &
            (before[:, 0x16 + slot] == 0x11) & (after[:, 0x16 + slot] == 0x11) &
            ((old_state & 0x20) == 0) & ((new_state & 0x20) != 0) &
            (before[:, 0xB5] == before[:, 0xB6 + slot]) &
            (dy >= 0) & (dy <= 24) & (abs(player_x - enemy_x) <= 24) &
            (before[:, 0x9F] < 128) & (after[:, 0x9F] >= 128)
        )
        for index in np.flatnonzero(hit):
            stomp_frames.setdefault(int(index), []).append(slot)
    return stomp_frames


def inspect_frames(ram, trial, won, coins, tiles, masks, margin):
    distance = [closest_sprite(frame, tiles, radius=margin) for frame in ram]
    score = int(ram[-1, SCORE_DIGITS] @ np.array([100000, 10000, 1000, 100, 10, 1]))
    nearest, nearest_kind, _ = min(distance, key=lambda row: row[0])
    frame = next(index for index, row in enumerate(distance) if row[0] == nearest)
    squeezed = Counter(str(kind) for gap, kind, _ in distance if gap <= 0)
    pixel_contacts = {i: sprite_pixel_contact(ram[i], masks)
                      for i, (gap, _, _) in enumerate(distance) if gap <= 0}
    stomps = lakitu_stomps(ram)
    stomp_contacts = {
        i for i, slots in stomps.items() if i in pixel_contacts and pixel_contacts[i][1]
        and not sprite_pixel_contact(ram[i], masks, ignore_slots=slots)[1]
    }
    contact_count = sum(adjacent for _, adjacent in pixel_contacts.values())
    return {
        "trial": trial,
        "flag_get": won,
        "score": score,
        "coins": coins,
        "powerup": bool(np.any(ram[:, 0x756] > 0)),
        "max_x": int((ram[:, 0x6D].astype(int) * 256 + ram[:, 0x86]).max()),
        "min_gap": nearest,
        "nearest_enemy_id": nearest_kind,
        "nearest_frame": frame,
        "contact_frames": contact_count,
        "stomp_contact_frames": len(stomp_contacts),
        "unexpected_contact_frames": contact_count - len(stomp_contacts),
        "confirmed_lakitu_stomps": sum(len(slots) for slots in stomps.values()),
        "min_gap_away_from_stomp": min(
            (gap for i, (gap, _, _) in enumerate(distance) if i not in stomp_contacts), default=nearest),
        "overlap_frames": sum(overlap > 0 for overlap, _ in pixel_contacts.values()),
        "bounds_contact_frames": sum(squeezed.values()),
        "near_frames": sum(gap < margin for gap, _, _ in distance),
        "bounds_contact_enemy_ids": dict(squeezed),
    }


def summarize(episodes):
    wins = [r for r in episodes if r["flag_get"]]
    return {
        "episodes": len(episodes),
        "wins": len(wins),
        "clean_wins": sum(r["contact_frames"] == 0 for r in wins),
        "wins_without_unexpected_contact": sum(
            r.get("unexpected_contact_frames", r["contact_frames"]) == 0 for r in wins),
        "average_score": round(sum(r["score"] for r in episodes) / len(episodes), 1),
        "average_score_on_wins": round(sum(r["score"] for r in wins) / len(wins), 1) if wins else None,
        "average_coins": round(sum(r["coins"] for r in episodes) / len(episodes), 1),
        "powerup_runs": sum(r["powerup"] for r in episodes),
        "contact_frames_on_wins": sum(r["contact_frames"] for r in wins),
        "overlap_frames_on_wins": sum(r["overlap_frames"] for r in wins),
        "near_frames_on_wins": sum(r["near_frames"] for r in wins),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--margin", type=int, default=6)
    args = parser.parse_args()
    rom = rom_path(False, "pixel")
    tiles, masks = sprite_tiles(rom), sprite_rows(rom)
    results = [inspect_episode(file, tiles, masks, args.margin) for file in sorted(args.directory.glob("*.npz"))]
    if not results:
        parser.error("thư mục chưa có dữ liệu đánh giá")
    seeds = sorted({r["trial"].split("-")[0] for r in results}, key=int)
    output = {
        "margin": args.margin,
        "summary": summarize(results),
        "seeds": {seed: summarize([r for r in results if r["trial"].startswith(f"{seed}-")]) for seed in seeds},
        "trials": results,
    }
    args.out.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output["summary"]), flush=True)


if __name__ == "__main__":
    main()
