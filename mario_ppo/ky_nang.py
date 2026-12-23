"""Thưởng kỹ năng (hạ quái, ăn xu, ăn nấm/hoa, chạm đỉnh cờ). Chỉ dùng khi huấn luyện (env.skill_bonus).

Đọc bộ nhớ của game để biết sự việc gì vừa xảy ra, chỉ để TÍNH THƯỞNG và ĐẾM. Mạng vẫn chỉ nhìn 4 ảnh xám,
đúng quy định 2 của Mục 3.5. Thành phần "enemy" có sẵn của môi trường không dùng được cho việc này: nó là
số điểm tăng thêm, nên ăn nấm (1000 điểm) đáng giá bằng 10 con quái, và không phân biệt giẫm với ném lửa.
"""
import contextlib
import json
from pathlib import Path

import gymnasium as gym
import numpy as np

from mario_ppo.rom_fix import fixed_collision
from mario_ppo.wrappers import GrayResize

SKILLS = ("coin", "stomp", "fire", "bump", "item", "power_up", "power_down", "star", "life", "flag_top", "box", "pipe")

_ENEMY_ACTIVE, _ENEMY_TYPE, _ENEMY_STATE = 0x000F, 0x0016, 0x001E  # 5 ô quái liên tiếp
_FIREBALL_STATE = 0x0024  # 2 quả lửa; 0x80 là khung vừa nổ
_ITEM_ACTIVE, _ITEM_TYPE = 0x0014, 0x001B  # ô thứ sáu dành riêng cho vật phẩm chui ra từ gạch; 0x2E: nấm, hoa, sao
_ITEM_X, _MARIO_X = (0x0073, 0x008C), (0x006D, 0x0086)  # (trang 256 điểm ảnh, vị trí trong trang)
_MARIO_V = 0x0057  # vận tốc ngang của Mario, có dấu, đơn vị 1/16 điểm ảnh mỗi khung; chạy hết cỡ là 48
_STATUS = 0x0756  # 0 nhỏ, 1 to, 2 có lửa
_SIZE = 0x0754  # 0 to, 1 nhỏ
_ITEM_KIND = 0x0039  # 0 nấm, 1 hoa, 2 sao, 3 mạng
_STAR_TIMER, _LIVES = 0x079F, 0x075A  # còn bất tử nhờ sao bao lâu; số mạng
_VRAM_BUFFER = 0x0301  # lệnh vẽ chờ sẵn; nội dung dưới đây tô Mario màu trắng đỏ như khi ăn hoa thật
_FIRE_PALETTE = (0x3F, 0x10, 0x04, 0x22, 0x37, 0x27, 0x16, 0x00)
# Trạng thái Python và con trỏ của một máy NES (nes_py + mo-gymnasium), để đổi máy mà các wrapper khác không biết
_MACHINE = ("_env", "screen", "ram", "controllers", "_has_backup", "_time_last", "_x_position_last", "coin", "x_pos", "time", "score",
            "stage_bonus", "lives", "done")
_AREA = 0x074E  # loại vùng: 1 là trên mặt đất, 2 là hầm
_MARIO_Y, _ON_SCREEN = 0x00CE, 0x00B5  # độ cao (176 khi đứng trên đất, nhỏ dần khi lên cao); 1 là đang trong màn hình
_TILES, _NEXT_COLUMN = 0x0500, (0x0725, 0x0726)  # bản đồ ô 13 x 16 của hai trang gần nhất; cột tiếp theo game sẽ vẽ (trang, cột)
_BOX_OPENED = (0xC4, 0x23, 0x00)  # ô rỗng, ô đang nảy lên
_POLE = 0x010F  # bậc chạm cột cờ: 0 là đỉnh (5000 điểm), 4 là chân cột (100 điểm)


class SkillBonus(gym.Wrapper):
    """Cộng thưởng cho từng kỹ năng vào thành phần x_pos (như FlagBonus) và đếm trong info["skills"].

    bonus: từ điển {tên kỹ năng: thưởng, đơn vị sau trọng số}; kỹ năng không nêu thì thưởng 0, vẫn được đếm.
      coin        mỗi xu
      stomp       giẫm chết một quái (rùa: lần giẫm đầu tiên)
      fire        hạ một quái bằng quả lửa
      bump        hạ một quái bằng cách khác (đội gạch, mai rùa)
      item        đội gạch cho nấm, hoa hoặc sao chui ra (bước giữa, trước khi ăn được)
      power_up    nhỏ -> to, to -> có lửa
      power_down  bị quái chạm mà mất nấm hoặc lửa (nên để số âm)
      star        ăn được sao
      life        ăn được nấm 1-UP (thêm một mạng)
      chase       mỗi điểm ảnh Mario lại GẦN vật phẩm đang hiện trên màn hình, ra xa thì bị trừ đúng bằng đó. Đi ra rồi quay
                  lại được tổng bằng 0 nên không cày điểm được. Không phải kỹ năng nên không đếm.
      chase_lead  (tùy chọn) như block_lead: đo từ chỗ Mario sẽ dừng, để vừa phanh là có điểm.
      chase_refund  khác 0 thì món đồ trôi khỏi màn hình mà chưa ăn được trả lại đúng phần chase đã trừ, tổng về 0. Không có nó thì đội ô rồi
                  bỏ đi bị lỗ, và một bản thử từng học luôn cách né ô (đội được 15/20 ván tụt xuống 0/20).
      approach    mỗi điểm ảnh Mario tới GẦN vật phẩm hơn mọi lúc trước đó (kể từ khi vật phẩm này hiện ra); không bao giờ
                  trừ. Khác chase: chạy xa không bị phạt, nên không có lý do né đội ô (v2 bị lách đúng chỗ này); đi qua đi lại
                  cũng không cày được vì chỉ tính khi phá kỷ lục gần nhất. Tổng tối đa = approach x khoảng cách lúc hiện ra.
      flag_top    thưởng lớn nhất khi chạm đỉnh cờ; giảm đều theo 5 bậc, chân cột được 0
      back_free   khác 0 thì thay thưởng tiến độ x bằng phần VƯỢT QUA chỗ xa nhất từng tới: đi lùi không bị trừ, đi lại đoạn
                  cũ không được cộng. Quay lại hạ quái chỉ còn tốn thời gian (thành phần time vẫn phạt). Không đếm.
      flower      0 thì hoa không được thưởng gì (đội cho hoa ra, lại gần, ăn), vẫn đếm; mặc định 1. Dùng khi ô hoa nằm cạnh hố (4-1,
                  x = 2368): 12 điểm đội ô đủ làm Mario chịu rơi hố, vì với gamma 0,97 phần còn lại của màn chỉ đáng vài điểm.
      item_upto   chỉ trả thưởng nấm, hoa, sao (item, chase, approach, power_up) khi Mario chưa quá x này: mỗi bài học chỉ dạy một món
                  (tung-bai/). Không đặt thì cả màn.
      near_block  mỗi điểm ảnh Mario lại GẦN ô đang học (tọa độ block_x), ra xa bị trừ đúng bằng đó; chỉ tính trong vòng 96 điểm ảnh và tới
                  khi món đồ chui ra. Chạy qua ô thì tổng bằng 0 nên không cày được, dừng lại đội ô thì giữ được phần đã cộng. Cho tín hiệu
                  ngay từng bước để học phanh, thay vì phải chờ tới lúc đội trúng ô (thưởng theo thế năng, Ng và cộng sự 1999).
      block_lead  (tùy chọn) đo khoảng cách từ chỗ Mario SẼ dừng, tức vị trí + block_lead khung x vận tốc, thay vì từ chỗ đang đứng. Chạy hết
                  cỡ cần khoảng 42 điểm ảnh mới phanh xong, tức 14 khung: đợi chạy quá ô mới bị trừ điểm thì đã phanh không kịp.
      box         đội mở một ô trong danh sách boxes: [[x, hàng], ...], hàng 7 là ô thấp, hàng 3 là ô trên cao phải đứng lên gạch mới tới.
      box_near    như near_block nhưng cho MỌI ô chưa đội trong boxes: lại gần được cộng, bỏ đi bị trừ đúng bằng đó, đội xong thì giữ phần
                  đã cộng. Chết thì bị lấy lại hết, để không đổi mạng lấy điểm lại gần.
      box_high    ô trên cao: mỗi điểm ảnh Mario ở CAO hơn mặt đất khi đang ngay dưới ô (trong 40 điểm ảnh), tối đa 64 tức độ cao của hàng
                  gạch dưới; rơi xuống bị trừ lại. Dạy bước giữa: leo lên hàng gạch.
      box_lead    như block_lead, cho box_near.
      pipe        chui ống xuống hầm. pipe_at: x lúc đứng giữa miệng ống; có nó thì ống cũng kéo Mario lại gần và lên cao như một ô trên cao.
      surface_only  khác 0 thì xu dưới hầm không được trả thưởng, vẫn đếm: chui ống 1-1 là bỏ nửa màn có hoa, sao và 11 quái.
    start_power: {"fire": p1, "big": p2}, tỉ lệ số lượt bắt đầu khi Mario đã có lửa / đã to (dạy từ dễ đến khó: được nếm
      thưởng của việc ném lửa trước khi biết tự kiếm hoa). Ghi vào bộ nhớ game nên CHỈ dùng khi huấn luyện.
    start_replay: {"file": tên, "p": p, "upto": u}, với xác suất p bắt đầu lượt học ở giữa màn: phát lại một đoạn đầu dài
      ngẫu nhiên (tối đa u x độ dài) của dãy nút trong khoi_dau/<tên>.json (ghi bằng thu-sai/ghi_duong_e0.py). Để Mario
      nhỏ được tập ở những chỗ chính sách cũ chạy vụt qua (ô nấm). CHỈ dùng khi huấn luyện; lúc chấm bắt đầu đầu màn.
      "x_ranges": [[lo, hi], ...] (tùy chọn) chỉ thả ở những khung mà đường đã ghi có x trong các đoạn này.
      "frames": [lo, hi] (tùy chọn) chỉ thả sau lo..hi khung (vd đường 1-1-nam: trong lúc nấm đang chui ra, khởi đầu sát đích).
      "big": true (tùy chọn) Mario đã to lúc được thả (đội ô nấm khi đã to thì ra hoa).
      "slots": n (tùy chọn) mỗi kiểu khởi đầu chỉ dùng n chỗ thả cách đều và lưu sẵn trạng thái, không phải phát lại cả đường mỗi lượt.
      Dạy theo chặng trong MỘT lần huấn luyện: {"steps_per_frame": num_envs / frame_skip, "stages": [{"until": số bước tác tử,
      "p": p, "starts": [{file, frames, ...}, ...]}, ...]}; mỗi lượt lấy chặng đầu tiên chưa quá "until", chọn đều một kiểu
      trong starts; hết các chặng thì luôn bắt đầu đầu màn. Số bước đếm lại từ 0 nếu resume.
      Lùi dần theo KẾT QUẢ thay vì theo số bước: {"steps_per_frame": .., "auto": {"until": số bước, "p": p, "tracks": [{"file": tên,
      "hi": khung sát món đồ, "lo": khung xa nhất, "step": khung mỗi nấc, "w": tỉ trọng}, ...]}}. Mỗi đường bắt đầu ở "hi"; chỗ thả chỉ
      lùi một nấc về đầu màn khi 3 trong 4 lượt gần nhất ở nấc hiện tại ăn được đồ (ý tưởng của Salimans & Chen, arXiv 1812.03381).
      "after": i (tùy chọn) chỉ tập đường này khi đường thứ i đã lùi tới nấc cuối.
      "fine": [lo, hi] (tùy chọn) trong đoạn khung này mỗi nấc chỉ lùi 4 khung, tức thêm đúng một lần bấm nút. Dùng ở chỗ phải căn cú
      nhảy: lùi 12 khung thì phải thử trúng 3 lần liền mới được thưởng, nên chỗ tập kẹt lại (đo được ở ô nấm và ô hoa 1-1).
      "adapt": true (tùy chọn, cạnh "p") bước lùi tự co giãn: thạo thì lần sau lùi gấp đôi (tối đa 8 nấc), hỏng cả 6 lượt thì chia đôi
      khoảng vừa lùi, nhỏ nhất 1 nấc. Đặt step: 4 (một lần bấm) để chỗ nào Mario còn thói quen cũ thì chỉ phải đổi từng nút một.
      "p_done": q (tùy chọn, cạnh "p") tỉ lệ lượt tập khi mọi đường đã lùi tới nấc cuối, để dành bước cho chơi từ đầu màn.
      "box": [x, hàng] hoặc "goal": tên kỹ năng (tùy chọn, của một đường) lượt tập tính là được khi đội mở ô này / làm được việc này (star,
      pipe) mà còn sống, thay cho "ăn được đồ".
      "per_env": n (tùy chọn, cạnh "p") mỗi môi trường chỉ tập n đường (chia theo số thứ tự môi trường). 16 đường mà môi trường nào cũng tập cả
      16 thì mỗi đường được quá ít lượt: 600 nghìn bước mới lùi được 3 đến 7 nấc. Đường có "fixed": true/false chỉ giao cho môi trường chạy
      game đã sửa va chạm / game gốc, vì ăn nấm xong hai game lệch nhau một khung nên phát lại đường của bên kia là sai.
      "short": s (tùy chọn, cạnh "p") tỉ lệ lượt tập dừng ngay sau khi ăn được, hoặc khi quá lâu mà chưa ăn được, để tập lại chứ không
      chơi nốt cả màn. Dừng kiểu cắt lượt (truncated): giá trị phần còn lại lấy từ critic, nên không phải là phạt.
    Bọc môi trường gốc trước FrameSkip để xét từng khung: quả lửa nổ và quái chết xảy ra trong cùng một khung.
    """

    def __init__(self, env, bonus, x_weight=1.0, start_power=None, start_replay=None, index=0):
        super().__init__(env)
        unknown = set(bonus) - {*SKILLS, "chase", "back_free", "approach", "flower", "item_upto", "surface_only", "near_block", "block_x", "block_lead",
                               "chase_lead", "chase_refund", "boxes", "box_near", "box_high", "box_lead", "pipe_at"}
        if unknown:
            raise ValueError(f"skill_bonus: khóa lạ {sorted(unknown)}, chỉ nhận {SKILLS}")
        if any(bonus.values()) and x_weight == 0.0:
            raise ValueError("x_weight must be non-zero when skill_bonus != 0")
        self.bonus = {k: float(bonus.get(k, 0.0)) for k in SKILLS}
        self.chase = float(bonus.get("chase", 0.0))
        self.chase_lead, self.chase_refund = float(bonus.get("chase_lead") or 0.0), bool(bonus.get("chase_refund", 0))
        self.back_free = bool(bonus.get("back_free", 0))
        self.flower = bool(bonus.get("flower", 1))
        self.approach = float(bonus.get("approach", 0.0))
        self.item_upto = float(bonus.get("item_upto") or "inf")
        self.surface_only = bool(bonus.get("surface_only", 0))
        self.near_block, self.block_x = float(bonus.get("near_block") or 0.0), float(bonus.get("block_x") or 0.0)
        self.block_lead = float(bonus.get("block_lead") or 0.0)
        self.boxes = [(int(x), int(row)) for x, row in bonus.get("boxes") or []]
        self.box_near, self.box_high = float(bonus.get("box_near") or 0.0), float(bonus.get("box_high") or 0.0)
        self.box_lead = float(bonus.get("box_lead") or 0.0)
        self.pipe = (int(bonus["pipe_at"]), 0) if bonus.get("pipe_at") else None  # coi như một ô ở hàng 0 để tính lực kéo
        if (self.bonus["box"] or self.box_near or self.box_high) and not (self.boxes or self.pipe):
            raise ValueError("box, box_near, box_high cần boxes: danh sách [x, hàng] của các ô")
        if self.near_block and not self.block_x:
            raise ValueError("near_block cần block_x: tọa độ x của ô đang học")
        space = getattr(env.unwrapped, "reward_space", None)
        self.x_scale = (space.shape[0] if space is not None else 5) / 150.0  # môi trường gốc trả dx x 5/150
        self.x_weight = float(x_weight)
        start = dict(start_power or {})
        if set(start) - {"fire", "big"} or min(start.values(), default=0) < 0 or sum(start.values()) > 1:
            raise ValueError(f"start_power phải có dạng {{fire: p1, big: p2}} với p1 + p2 <= 1, nhận {start}")
        self.p_fire, self.p_big = float(start.get("fire", 0.0)), float(start.get("big", 0.0))
        rep = dict(start_replay or {})
        # Không có "stages" thì là một chặng duy nhất kéo dài tới hết.
        stages = rep.get("stages") or ([{"until": float("inf"), "p": rep.get("p", 0.0), "starts": [rep]}] if rep.get("p") else [])
        self.steps_per_frame = float(rep.get("steps_per_frame", 0.0))
        if rep.get("stages") and self.steps_per_frame <= 0:
            raise ValueError("start_replay: có stages thì phải đặt steps_per_frame = num_envs / frame_skip")
        self.stages = [(float(st["until"]), float(st["p"]), [self._load_start(s) for s in st.get("starts", [])]) for st in stages]
        self.slots = int(rep.get("slots", 0))
        self.auto, self.track, self.at = rep.get("auto"), None, 0  # đường đang tập và nấc của lượt này
        if self.auto:
            if self.steps_per_frame <= 0:
                raise ValueError("start_replay: có auto thì phải đặt steps_per_frame = num_envs / frame_skip")
            self.slots = self.slots or 1  # dùng cơ chế lưu sẵn trạng thái
            self.short, self.adapt = float(self.auto.get("short", 0.0)), bool(self.auto.get("adapt", False))
            self.tracks, tracks, n = [], list(self.auto["tracks"]), int(self.auto.get("per_env") or 0)
            if n:
                if any(t.get("after") is not None for t in tracks):
                    raise ValueError("start_replay.auto: per_env không dùng chung với after")
                if any("fixed" in t for t in tracks):  # fix_collision: half, môi trường số lẻ chạy game đã sửa
                    fixed = "mario-fix-" in str(getattr(env.unwrapped, "_rom_path", ""))
                    tracks, index = [t for t in tracks if bool(t["fixed"]) == fixed], index // 2
                tracks = [tracks[i] for i in sorted({(index * n + j) % len(tracks) for j in range(n)})]
            for t in tracks:
                buttons, _, big = self._load_start({"file": t["file"], "upto": 1.0})
                hi, lo, fine = int(t["hi"]), int(t["lo"]), t.get("fine") or (1, 0)
                cuts = sorted({*range(hi, lo - 1, -int(t["step"])), *(c for c in range(hi, lo - 1, -4) if fine[0] <= c <= fine[1])}, reverse=True)
                if not cuts or cuts[0] > len(buttons) or cuts[-1] < 4:
                    raise ValueError(f"start_replay.auto: hi, lo không hợp với đường {t['file']} ({len(buttons)} khung)")
                rec = json.loads((Path(__file__).parent / "khoi_dau" / f"{t['file']}.json").read_text(encoding="utf-8"))
                eat = min((v for k, v in rec.get("moc", {}).items() if k.startswith("an_") and v >= hi), default=len(buttons))  # khung ăn được món đang tập
                self.tracks.append({"name": t["file"], "buttons": buttons, "big": big, "cuts": cuts, "w": float(t.get("w", 1.0)), "eat": eat,
                                    "level": 0, "last": [], "after": t.get("after"), "base": 0, "stride": 1,
                                    "box": tuple(map(int, t["box"])) if t.get("box") else None, "goal": t.get("goal")})
                if self.tracks[-1]["goal"] not in (None, *SKILLS):
                    raise ValueError(f"start_replay.auto: goal lạ {t['goal']}")
                if self.tracks[-1]["box"] and self.tracks[-1]["box"] not in self.boxes:
                    raise ValueError(f"start_replay.auto: ô {t['box']} của đường {t['file']} không có trong boxes")
        self.left = None  # lượt tập ngắn: còn bao nhiêu khung thì cắt; None là chơi tới hết màn
        self.saved, self.home = {}, None  # các máy NES đã dừng sẵn ở chỗ tập; máy NES gốc
        self.frames_seen = 0  # khung đã học trong môi trường này (không tính khung phát lại), để biết đang ở chặng nào

    @staticmethod
    def _load_start(s):
        """Một kiểu khởi đầu -> (dãy nút, các chỗ được phép thả, có làm Mario to không)."""
        rec = json.loads((Path(__file__).parent / "khoi_dau" / f"{s['file']}.json").read_text(encoding="utf-8"))
        n = int(len(rec["nut"]) * float(s.get("upto", 0.9)))  # mặc định 0,9: không thả sát cột cờ
        ranges, (lo_f, hi_f) = s.get("x_ranges"), s.get("frames", [0, n])
        cuts = [i + 1 for i in range(n) if lo_f <= i + 1 <= hi_f
                and (not ranges or any(lo <= rec["x"][i] <= hi for lo, hi in ranges))]
        if not cuts:
            raise ValueError(f"start_replay: không khung nào của {s['file']} hợp với x_ranges {ranges}, frames {[lo_f, hi_f]}")
        return [int(b) for b in rec["nut"]], cuts, bool(s.get("big", False))

    def _pick_start(self):
        """Kiểu khởi đầu của lượt này theo chặng hiện tại; None là đầu màn."""
        steps = self.frames_seen * self.steps_per_frame
        for until, p, starts in self.stages:
            if steps < until:
                return starts[int(self.np_random.integers(len(starts)))] if starts and self.np_random.random() < p else None
        return None

    def _auto_start(self):
        """Ghi kết quả lượt tập vừa xong, dời nấc nếu cần, rồi chọn lượt mới: None là đầu màn, còn lại (dãy nút, [khung], to)."""
        t = self.track
        if t is not None:
            ok = self._reached(t) and not (self._died and (t["box"] or t["goal"]))
            old = t["level"]
            if self.at == t["level"]:
                t["last"] = (t["last"] + [ok])[-6:]
                if sum(t["last"][-4:]) >= 3:
                    t["base"], t["level"] = old, min(old + t["stride"], len(t["cuts"]) - 1)
                    t["stride"] = min(2 * t["stride"], 8) if self.adapt else 1
                elif len(t["last"]) == 6 and not any(t["last"]):  # hỏng cả 6 lượt: quá khó, về nấc dễ hơn
                    gap = old - t["base"]
                    if self.adapt and gap > 0:
                        t["level"], t["stride"] = t["base"] + gap // 2, 1  # giữa nấc đã thạo và nấc vừa hỏng
                    else:
                        t["base"] = t["level"] = max(old - 1, 0)
            elif ok and self.at > t["level"]:
                t["base"], t["level"] = old, self.at  # thử nấc khó hơn mà được thì nhảy tới luôn
            if t["level"] != old:
                t["last"] = []
                print(f"[tap] {t['name']} khung {t['cuts'][t['level']]} (nấc {t['level']}/{len(t['cuts']) - 1}) "
                      f"buoc {int(self.frames_seen * self.steps_per_frame)}", flush=True)
        self.track = self.left = None
        done = [t["level"] == len(t["cuts"]) - 1 for t in self.tracks]
        p = self.auto.get("p_done", self.auto["p"]) if all(done) else self.auto["p"]
        if self.frames_seen * self.steps_per_frame >= self.auto["until"] or self.np_random.random() >= p:
            return None
        ready = [t for t in self.tracks if t["after"] is None or done[int(t["after"])]]
        w = np.array([t["w"] for t in ready])
        t = self.track = ready[int(self.np_random.choice(len(w), p=w / w.sum()))]
        u, top = self.np_random.random(), len(t["cuts"]) - 1
        if u < 0.7:
            self.at = t["level"]
        elif u < 0.85:
            self.at = min(t["level"] + int(self.np_random.integers(1, 4)), top)  # thử trước nấc khó hơn
        else:
            self.at = int(self.np_random.integers(t["level"] + 1))  # ôn nấc dễ
        if self.np_random.random() < self.short:
            self.left = int(1.5 * (t["eat"] - t["cuts"][self.at])) + 160  # gấp rưỡi đường đã ghi, cộng 40 lần bấm
        return t["buttons"], [t["cuts"][self.at]], t["big"]

    def _reached(self, t):
        """Lượt tập trên đường t đã làm được việc cần tập chưa."""
        return t["box"] in self._opened if t["box"] else self.counts[t["goal"] or "power_up"] > 0

    def _play(self, buttons, **kwargs):
        """Phát lại dãy nút từ đầu màn; chết giữa chừng (không xảy ra với đường đã kiểm) thì bắt đầu lại từ đầu màn.

        info["history"]: ba ảnh ở 12, 8, 4 khung trước đó, để PracticeHistory xếp thành chồng ảnh thật. Thiếu nó thì chồng ảnh là một ảnh
        lặp 4 lần: mạng tưởng Mario đứng yên và chỉ học được mẹo nhận ra lượt tập. Mỗi ảnh là một khung, không lấy max hai khung, cho khớp
        ảnh mạng thật sự thấy: bộ giả lập trả cùng một vùng nhớ ở mọi khung nên max(prev_obs, obs) trong FrameSkip bằng chính khung cuối."""
        last = []
        for b in buttons:
            obs, _, term, trunc, info = self.env.step(b)
            if term or trunc:
                return self.env.reset(**kwargs)
            last = [*last[-12:], np.array(obs)]
        return obs, dict(info, history=[last[max(len(last) - 1 - k, 0)] for k in (12, 8, 4)])

    def _use(self, machine):
        u = self.env.unwrapped
        for k, v in machine.items():
            setattr(u, k, v)

    def _machine(self, buttons, tu):
        """Máy NES đã chạy sẵn buttons[:tu] rồi lưu lại; tạo ở lần đầu, các lần sau dùng lại. Mỗi máy chỉ giữ được một bản lưu, và bản lưu
        của máy gốc đã dùng cho reset, nên mỗi mốc có một máy riêng."""
        u, key = self.env.unwrapped, (id(buttons), tu)
        if key not in self.saved:
            sua = "mario-fix-" in str(u._rom_path)  # máy gốc chạy game đã sửa va chạm (rom_fix.py) thì máy của chỗ tập cũng vậy
            with fixed_collision() if sua else contextlib.nullcontext():
                m = type(u)(*u._ezpickle_args, **u._ezpickle_kwargs)
            m.reset()
            for b in buttons[:tu]:
                m.step(b)
            m._backup()
            self.saved[key] = {k: getattr(m, k) for k in _MACHINE}
        return self.saved[key]

    def _load_saved(self, buttons, cut):
        """Như _play(buttons[:cut]) nhưng chạy tiếp từ mốc đã lưu gần nhất (game giống hệt, xem test). Mốc sớm hơn cut ít nhất 16 khung để có
        4 ảnh thật và info. Lùi dần (auto) thì chỗ thả đổi liên tục, nên chỉ lưu mỗi 64 khung một mốc: phát lại 700 khung cho từng chỗ thả
        mới từng làm tốc độ học tụt từ 550 xuống 125 bước mỗi giây."""
        tu = self._mark(cut)
        self._use(self._machine(buttons, tu))
        self.env.unwrapped._restore()
        return self._play(buttons[tu:cut])

    def _mark(self, cut):
        return max(cut - 16, 0) // 64 * 64 if self.auto else max(cut - 16, 0)

    def _speed(self):
        v = int(self.env.unwrapped.ram[_MARIO_V])
        return v - 256 * (v > 127)  # ô nhớ 8 bit có dấu

    def _snapshot(self):
        ram = self.env.unwrapped.ram
        item_x, mario_x = (int(ram[page]) * 256 + int(ram[x]) for page, x in (_ITEM_X, _MARIO_X))
        return {
            "distance": abs(item_x - mario_x - self.chase_lead * self._speed() / 16),
            "active": [int(ram[_ENEMY_ACTIVE + i]) for i in range(5)],
            "type": [int(ram[_ENEMY_TYPE + i]) for i in range(5)],
            "state": [int(ram[_ENEMY_STATE + i]) for i in range(5)],
            "fireball": [int(ram[_FIREBALL_STATE + i]) for i in range(2)],
            "status": int(ram[_STATUS]),
            "kind": int(ram[_ITEM_KIND]),
            "star": int(ram[_STAR_TIMER]),
            "lives": int(ram[_LIVES]),
            "area": int(ram[_AREA]),
            "item": bool(ram[_ITEM_ACTIVE]) and int(ram[_ITEM_TYPE]) == 0x2E,
        }

    def reset(self, **kwargs):
        if self.home is not None:
            self._use(self.home)  # lượt trước là lượt tập: trả lại máy NES gốc trước khi reset
        obs, info = self.env.reset(**kwargs)
        start = self._auto_start() if self.auto else self._pick_start()
        if start:
            # Khởi đầu giữa màn: phát lại một đoạn đầu ngẫu nhiên của đường đã ghi (game tất định từ lúc reset).
            buttons, cuts, big = start
            if self.slots:
                if self.home is None:
                    self.home = {k: getattr(self.env.unwrapped, k) for k in _MACHINE}
                    for t in self.tracks if self.auto else []:  # tạo hết các mốc ngay từ đầu, 16 môi trường làm song song
                        for tu in sorted({self._mark(c) for c in t["cuts"]}):
                            self._machine(t["buttons"], tu)
                few = sorted({cuts[int(i)] for i in np.linspace(0, len(cuts) - 1, self.slots)})
                obs, info = self._load_saved(buttons, few[int(self.np_random.integers(len(few)))])
                info = dict(info, practice=True)  # RandomNoopStart thấy thì không bắt đứng chờ (dễ lỡ mất nấm)
            else:
                obs, info = self._play(buttons[: cuts[int(self.np_random.integers(len(cuts)))]], **kwargs)
            if big and int(self.env.unwrapped.ram[_STATUS]) == 0:
                self.env.unwrapped.ram[_SIZE], self.env.unwrapped.ram[_STATUS] = 0, 1
        if self.p_fire or self.p_big:
            u = self.np_random.random()
            if u < self.p_fire + self.p_big:
                ram = self.env.unwrapped.ram
                ram[_SIZE], ram[_STATUS] = 0, 2 if u < self.p_fire else 1
                if u < self.p_fire:
                    for i, v in enumerate(_FIRE_PALETTE):
                        ram[_VRAM_BUFFER + i] = v
        self.practice = bool(start)  # lượt này là lượt tập giữa màn: nhật ký huấn luyện không tính vào thành tích
        self.counts = dict.fromkeys(SKILLS, 0)
        self._prev = self._snapshot()
        self._dead = [False] * 5  # ô quái này đã được tính chưa, để giẫm lại cùng một mai rùa không được thưởng nữa
        self._coins = int(info.get("coins", 0))
        self._max_x = int(info.get("x_pos", 0))
        self._closest = None  # khoảng cách gần nhất tới vật phẩm đang hiện (approach)
        self._chased = 0.0  # tổng điểm chase đã trả cho vật phẩm đang hiện
        self._to_block = None if self._prev["item"] else self._block_distance(info)  # None: món đồ đã ra, thôi tính near_block
        self._died = False
        self._opened = {b for b in self.boxes if self._box_is_open(b)}  # ô đã mở trong đoạn phát lại: không thưởng, không kéo Mario lại
        self._pull = self._box_pull(info)
        return obs, info

    def _block_distance(self, info):
        return min(abs(int(info.get("x_pos", 0)) + self.block_lead * self._speed() / 16 - self.block_x), 96.0)

    def _box_is_open(self, box):
        """Ô đã bị đội chưa; None khi bộ đệm bản đồ không còn (hoặc chưa) giữ cột này."""
        ram, (x, row) = self.env.unwrapped.ram, box
        col, drawn = x // 16, int(ram[_NEXT_COLUMN[0]]) * 16 + int(ram[_NEXT_COLUMN[1]])
        if not col < drawn <= col + 32 or int(ram[_AREA]) != 1:
            return None
        return int(ram[_TILES + 208 * (col // 16 % 2) + 16 * row + col % 16]) in _BOX_OPENED

    def _box_pull(self, info):
        """Thế năng của từng ô chưa đội: càng gần (và càng cao, với ô trên cao) càng lớn; xa hơn 96 điểm ảnh thì bằng 0."""
        if not (self.box_near or self.box_high) or int(self.env.unwrapped.ram[_AREA]) != 1:  # dưới hầm tọa độ x đếm lại từ đầu
            return {}
        ram, x = self.env.unwrapped.ram, int(info.get("x_pos", 0))
        stop = x + self.box_lead * self._speed() / 16
        lift = min(max(176 - int(ram[_MARIO_Y]), 0), 64) if int(ram[_ON_SCREEN]) == 1 else 0
        return {b: self.box_near * max(96 - abs(stop - b[0]), 0) + (self.box_high * lift if b[1] <= 4 and abs(x - b[0]) <= 40 else 0)
                for b in [*self.boxes, *([self.pipe] if self.pipe else [])] if b not in self._opened}

    def _events(self, now, info, terminated):
        ev = dict.fromkeys(SKILLS, 0.0)
        prev = self._prev
        coins = int(info["coins"])
        ev["coin"] = (coins - self._coins) % 100  # game quay về 0 khi đủ 100 xu
        self._coins = coins

        exploded = any(p < 0x80 and n == 0x80 for p, n in zip(prev["fireball"], now["fireball"]))
        for i in range(5):
            if not now["active"][i] or now["type"][i] != prev["type"][i]:
                self._dead[i] = False
            if not now["active"][i] or self._dead[i]:
                continue
            was, is_ = prev["state"][i], now["state"][i]
            knocked = is_ & 0x20 and not was & 0x20  # bit 5: bị hạ và rơi khỏi màn hình
            stomped = is_ == 0x04 and was != 0x04  # bị giẫm bẹp (nấm độc) hoặc rụt vào mai (rùa)
            if knocked and exploded:
                ev["fire"] += 1
            elif stomped or (knocked and self.env.unwrapped.ram[0x009F] >= 0x80):
                ev["stomp"] += 1  # quái bị giẫm rơi luôn (Lakitu, Hammer Bro): Mario đang nảy lên
            elif knocked:
                ev["bump"] += 1
            self._dead[i] = bool(knocked or stomped)

        # Đội ô mới khi món cũ còn trên màn hình thì game thay luôn món cũ: nhận ra nhờ loại vật phẩm đổi
        ev["item"] = int(now["item"] and (not prev["item"] or now["kind"] != prev["kind"]))
        change = now["status"] - prev["status"]
        if change > 0:
            ev["power_up"] = 1  # từ nhỏ ăn hoa vẫn chỉ thành to, nên mỗi lần chỉ lên một bậc
        elif change < 0 and not terminated:
            ev["power_down"] = 1
        ev["star"] = int(now["star"] > 0 and prev["star"] == 0)
        ev["life"] = int(now["lives"] == prev["lives"] + 1)
        x = int(info.get("x_pos", 0))
        new = [b for b in self.boxes if b not in self._opened and abs(b[0] - x) <= 48 and self._box_is_open(b)]
        self._opened.update(new)
        ev["box"] = len(new)
        ev["pipe"] = int(prev["area"] == 1 and now["area"] == 2)
        if ev["pipe"] and self.pipe:
            self._opened.add(self.pipe)
        if terminated and info.get("flag_get", False):
            ev["flag_top"] = (4 - min(4, int(self.env.unwrapped.ram[_POLE]))) / 4.0
        return ev

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.frames_seen += 1
        now, prev = self._snapshot(), self._prev
        ev = self._events(now, info, terminated)
        self._prev = now
        for k, v in ev.items():
            self.counts[k] += v
        if self.left is not None and not terminated:
            self.left = min(self.left, 65) - 1 if self._reached(self.track) else self.left - 1  # xong thì thêm 64 khung cho Mario lớn hẳn, đáp xuống hẳn
            truncated = truncated or self.left <= 0
        hoa = not self.flower and now["kind"] == 1  # món đang hiện là hoa và hoa không được thưởng
        xa = int(info.get("x_pos", 0)) > self.item_upto  # đã qua đoạn của bài đang học
        khong = ({"item"} if hoa or xa else set()) | ({"power_up"} if xa or (not self.flower and now["status"] == 2) else set())
        if self.surface_only and int(self.env.unwrapped.ram[_AREA]) == 2:
            khong.add("coin")
        extra = sum(self.bonus[k] * v for k, v in ev.items() if k not in khong)
        if self.back_free:
            x = int(info.get("x_pos", self._max_x))
            reward = np.array(reward, dtype=np.float32, copy=True)
            if reward[0] != 0.0:  # bằng 0 khi các wrapper trước đã bỏ một bước nhảy x vô lý (qua ống, sau khi chết)
                reward[0] = max(0, x - self._max_x) * self.x_scale
            self._max_x = max(self._max_x, x)
        if self.approach and not xa:
            if not now["item"]:
                self._closest = None
            elif self._closest is None or not prev["item"]:
                self._closest = now["distance"]  # vật phẩm vừa hiện: mốc ban đầu, chưa thưởng
            elif now["distance"] < self._closest:
                extra += self.approach * min(self._closest - now["distance"], 16)
                self._closest = now["distance"]
        if self.near_block and self._to_block is not None:
            d = self._block_distance(info)
            extra += self.near_block * (self._to_block - d)
            self._to_block = None if now["item"] and d < 32 else d
        self._died = terminated and not info.get("flag_get", False)
        if self._pull or self.box_near or self.box_high:
            pull = {} if self._died else self._box_pull(info)  # chết: lấy lại hết phần đã cộng của các ô chưa đội
            extra += sum(pull.get(b, 0.0) - v for b, v in self._pull.items() if b not in self._opened)
            self._pull = pull
        if self.chase and now["item"] and prev["item"] and not hoa and not xa:
            d = self.chase * float(np.clip(prev["distance"] - now["distance"], -16, 16))
            extra, self._chased = extra + d, self._chased + d
        elif not now["item"]:
            if self.chase_refund and prev["item"] and not ev["power_up"]:
                extra -= self._chased
            self._chased = 0.0
        if extra:
            reward = np.array(reward, dtype=np.float32, copy=True)
            reward[0] += extra / self.x_weight
        return obs, reward, terminated, truncated, dict(info, skills=dict(self.counts), practice=self.practice)


class PracticeHistory(gym.Wrapper):
    """Lượt tập giữa màn (start_replay): thay chồng ảnh lặp của FrameStackObservation bằng các ảnh thật dẫn tới chỗ tập. Bọc ngay ngoài
    FrameStackObservation. CHỈ dùng khi huấn luyện; lượt bắt đầu từ đầu màn không đổi gì."""

    def __init__(self, env):
        super().__init__(env)
        self.gray = env
        while not isinstance(self.gray, GrayResize):
            self.gray = self.gray.env

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        frames = info.pop("history", None)
        if frames:
            q = self.env.obs_queue  # cũ nhất ở đầu, ảnh hiện tại ở cuối
            for i in range(min(len(q) - 1, len(frames))):
                q[-2 - i] = self.gray.observation(frames[-1 - i])
            obs = np.stack(q)
        return obs, info
