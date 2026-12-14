"""Đọc điểm NES sau khi trò chơi cộng thưởng cột cờ, giờ và pháo hoa."""


def finish_frames(game, max_frames=1800):
    """Tiếp tục đoạn tự chạy sau cột cờ, dừng trước khung đầu của màn kế."""
    stage = int(game._world), int(game._stage)
    for _ in range(max_frames):
        game._frame_advance(0)
        if (int(game._world), int(game._stage)) != stage:
            return True
        yield game.screen
    return False


def settled_score(game):
    frames = finish_frames(game)
    while True:
        try:
            next(frames)
        except StopIteration as end:
            if not end.value:
                raise RuntimeError("Chưa cộng xong điểm cuối màn.")
            return int(game._score)
