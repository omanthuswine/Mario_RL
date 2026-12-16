"""Sửa lỗi bỏ sót va chạm của Super Mario Bros. Chỉ dùng khi huấn luyện (env.fix_collision: true).

Thủ tục va chạm Mario - quái của game ($D853) mở đầu bằng LDA FrameCounter; LSR; BCS thoát, tức là chỉ xét
ở khung hình chẵn. Mario và quái chạm nhau đúng một khung hình lẻ thì game bỏ qua, nên Mario đi xuyên
kẻ địch (ví dụ cây ăn thịt ở 4-1 và 7-1) mà không chết. Bản sửa thay lệnh nhảy BCS bằng hai lệnh NOP để game xét mọi khung hình.

Việc sửa làm trên bản sao tạm của tệp game đã cài, xóa ngay sau khi trình giả lập nạp xong.
Không sửa thư viện và không đưa tệp game vào repo.
"""
import contextlib
import tempfile
from pathlib import Path

from gym_super_mario_bros import smb_env

_ROUTINE = 16 + 0xD853 - 0x8000  # 16 byte đầu tệp iNES, PRG nạp tại $8000
_ORIGINAL = bytes.fromhex("a5094ab0f4")
_FIXED = bytes.fromhex("a5094aeaea")


def patch_collision(rom):
    """Trả bản sao đã sửa của nội dung tệp game; báo lỗi nếu không đúng phiên bản game đã biết."""
    end = _ROUTINE + len(_ORIGINAL)
    if rom[_ROUTINE:end] != _ORIGINAL:
        raise ValueError("Tệp game khác phiên bản đã kiểm tra, không sửa được lỗi va chạm.")
    return rom[:_ROUTINE] + _FIXED + rom[end:]


@contextlib.contextmanager
def fixed_collision():
    """Môi trường tạo trong khối `with` chạy game đã sửa; ra khỏi khối thì trở lại game gốc."""
    original = smb_env.rom_path
    with tempfile.TemporaryDirectory(prefix="mario-fix-") as tmp:
        if not tmp.isascii():
            raise ValueError(f"Thư mục tạm {tmp!r} có ký tự ngoài ASCII, nes-py không đọc được.")

        def patched(lost_levels, rom_mode):
            out = Path(tmp) / f"smb-{rom_mode}.nes"
            if not out.exists():
                out.write_bytes(patch_collision(Path(original(lost_levels, rom_mode)).read_bytes()))
            return str(out)

        smb_env.rom_path = patched
        try:
            yield
        finally:
            smb_env.rom_path = original
