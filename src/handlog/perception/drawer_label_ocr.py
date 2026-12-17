"""Local Korean OCR + Jamo fuzzy matcher + white-divider compartment outline snapper for lab drawers."""

from __future__ import annotations

import math
import re
import threading
from dataclasses import dataclass
from typing import Any

import numpy as np

# Hangul Unicode Jamo decomposition tables (pure Python, zero external deps)
_CHO = (
    "ㄱ", "ㄲ", "ㄴ", "ㄷ", "ㄸ", "ㄹ", "ㅁ", "ㅂ", "ㅃ", "ㅅ",
    "ㅆ", "ㅇ", "ㅈ", "ㅉ", "ㅊ", "ㅋ", "ㅌ", "ㅍ", "ㅎ",
)
_JUNG = (
    "ㅏ", "ㅐ", "ㅑ", "ㅒ", "ㅓ", "ㅔ", "ㅕ", "ㅖ", "ㅗ", "ㅘ",
    "ㅙ", "ㅚ", "ㅛ", "ㅜ", "ㅝ", "ㅞ", "ㅟ", "ㅠ", "ㅡ", "ㅢ", "ㅣ",
)
_JONG = (
    "", "ㄱ", "ㄲ", "ㄳ", "ㄴ", "ㄵ", "ㄶ", "ㄷ", "ㄹ", "ㄺ",
    "ㄻ", "ㄼ", "ㄽ", "ㄾ", "ㄿ", "ㅀ", "ㅁ", "ㅂ", "ㅄ", "ㅅ",
    "ㅆ", "ㅇ", "ㅈ", "ㅊ", "ㅋ", "ㅌ", "ㅍ", "ㅎ",
)

# Visually confusable Jamo / Latin groups under small-font / acrylic glare OCR
_CONFUSABLE_GROUPS = (
    {"ㅐ", "ㅔ", "ㅓ", "ㅕ", "ㅖ"},
    {"ㅗ", "ㅛ", "ㅜ", "ㅠ", "ㅝ", "ㅡ"},
    {"ㅏ", "ㅑ", "ㅣ"},
    {"ㄱ", "ㅋ", "ㄲ"},
    {"ㄷ", "ㅌ", "ㄸ"},
    {"ㅂ", "ㅍ", "ㅃ", "ㅁ"},
    {"ㅈ", "ㅊ", "ㅅ", "ㅆ", "ㅉ"},
    {"ㄴ", "ㄹ"},
    {"l", "i", "1", "c"},
    {"o", "0", "u", "v"},
    {"e", "c"},
    {"g", "b", "s", "6"},
)
_CONFUSABLE_MAP: dict[str, set[str]] = {}
for _grp in _CONFUSABLE_GROUPS:
    for _ch in _grp:
        _CONFUSABLE_MAP.setdefault(_ch, set()).update(_grp)


def normalize_ocr_text(text: str) -> str:
    """Keep Hangul syllables/jamo, ASCII alphanumerics; lowercase & strip whitespace/punctuation."""
    return re.sub(r"[^0-9a-zA-Z가-힣ㄱ-ㅎㅏ-ㅣ]", "", text or "").lower()


def to_jamo(text: str) -> str:
    """Decompose Hangul syllables into Jamo sequence while keeping alphanumerics."""
    out: list[str] = []
    for ch in normalize_ocr_text(text):
        code = ord(ch)
        if 0xAC00 <= code <= 0xD7A3:
            idx = code - 0xAC00
            cho = idx // 588
            jung = (idx % 588) // 28
            jong = idx % 28
            out.append(_CHO[cho])
            out.append(_JUNG[jung])
            if jong:
                out.append(_JONG[jong])
        else:
            out.append(ch)
    return "".join(out)


def jamo_similarity(a: str, b: str) -> float:
    """Weighted Levenshtein similarity in Jamo space with low penalty for OCR-confusable strokes."""
    ja, jb = to_jamo(a), to_jamo(b)
    if not ja or not jb:
        return 0.0
    if ja == jb:
        return 1.0
    na, nb = len(ja), len(jb)
    prev = [float(j) for j in range(nb + 1)]
    for i in range(1, na + 1):
        ca = ja[i - 1]
        cur = [float(i)] + [0.0] * nb
        conf_a = _CONFUSABLE_MAP.get(ca)
        for j in range(1, nb + 1):
            cb = jb[j - 1]
            if ca == cb:
                sub_cost = 0.0
            elif conf_a is not None and cb in conf_a:
                sub_cost = 0.35
            else:
                sub_cost = 1.0
            cur[j] = min(prev[j] + 1.0, cur[j - 1] + 1.0, prev[j - 1] + sub_cost)
        prev = cur
    dist = prev[nb]
    return max(0.0, 1.0 - dist / float(max(na, nb)))


def jamo_best_substring_similarity(haystack: str, needle: str) -> float:
    """Highest Jamo similarity of `needle` against any window inside `haystack` (handles merged labels)."""
    jh, jn = to_jamo(haystack), to_jamo(needle)
    if not jh or not jn:
        return 0.0
    if jn in jh:
        return 1.0
    if len(jh) <= len(jn) + 2:
        return jamo_similarity(haystack, needle)
    best = 0.0
    w = len(jn)
    for start in range(0, len(jh) - w + 1):
        sub = jh[start : start + w]
        # Fast direct Jamo edit similarity on window
        na, nb = len(sub), len(jn)
        prev = [float(j) for j in range(nb + 1)]
        for i in range(1, na + 1):
            ca = sub[i - 1]
            cur = [float(i)] + [0.0] * nb
            conf_a = _CONFUSABLE_MAP.get(ca)
            for j in range(1, nb + 1):
                cb = jn[j - 1]
                cost = 0.0 if ca == cb else (0.35 if (conf_a and cb in conf_a) else 1.0)
                cur[j] = min(prev[j] + 1.0, cur[j - 1] + 1.0, prev[j - 1] + cost)
            prev = cur
        sim = max(0.0, 1.0 - prev[nb] / float(max(na, nb)))
        if sim > best:
            best = sim
    return best


# Slot-specific disambiguation rules so sibling drawers (e.g. 아두이노 나노 vs 우노, LED 적 vs 녹) NEVER collide
SLOT_MATCH_RULES: dict[str, dict[str, Any]] = {
    "arduino_uno": {
        "phrases": ["아두이노 우노", "아두이노우노", "우노"],
        "required_any": ["우노", "uno"],
        "forbidden": [
            "나노", "메가", "미니", "기타", "쉴드", "센서", "스위치",
            "모터", "솔레노이드", "엔코더", "nano", "mega", "mini",
        ],
        "strip_prefix": "아두이노",
    },
    "breadboard": {
        "phrases": ["브레드보드", "브레드 보드", "브래드보드", "브레드"],
        "required_any": ["브레드", "레드보드", "브래드", "bread"],
        "forbidden": ["센서", "모터", "아두이노"],
    },
    "ultrasonic_sensor": {
        "phrases": ["초음파센서", "초음파 센서", "초음파"],
        "required_any": ["초음파", "음파", "조음파", "초음"],
        "forbidden": ["가속도", "자이로", "기울기", "피에조", "충격", "컬러", "사운드", "온습도", "각종", "water"],
    },
    "jumper_wires": {
        "phrases": ["전선", "점퍼선", "점퍼와이어", "점퍼 케이블"],
        "required_any": ["전선", "점퍼", "와이어"],
        "forbidden": ["전원", "센서", "모터", "아두이노", "스위치"],
    },
    "led_green": {
        "phrases": ["LED 녹", "LED녹", "녹색 LED"],
        "required_any": ["녹"],
        "forbidden": ["적", "황", "rgb", "uv", "매트릭스", "막대"],
        "also_want": ["led", "엘이디", "ced", "ied"],
    },
    "mini_dc_motor": {
        "phrases": ["미니 DC모터", "미니DC모터", "미니 모터"],
        "required_any": ["미니"],
        "forbidden": ["아두이노", "스텝", "진동", "서보", "드라이버"],
    },
    "motor_driver": {
        "phrases": ["모터드라이버", "모터 드라이버"],
        "required_any": ["드라이버"],
        "forbidden": ["쉴드"],
    },
}

# Known neighbor labels across the user's 6x11 lab parts cabinet for partial-view contextual inference
# Coordinates are (row_0idx, col_0idx) in the 11-row x 6-col cabinet grid
CABINET_GRID_LABELS: list[dict[str, Any]] = [
    # Left half (cols 0, 1, 2)
    {"id": "arduino_uno", "label": "아두이노 우노", "row": 0, "col": 0},
    {"id": "_n_etc_ard", "label": "기타 아두이노", "row": 0, "col": 1},
    {"id": "_n_ard_shield", "label": "아두이노 쉴드", "row": 0, "col": 2},
    {"id": "_n_ard_nano", "label": "아두이노 나노", "row": 1, "col": 0},
    {"id": "_n_ard_mini", "label": "아두이노 미니", "row": 1, "col": 2},
    {"id": "_n_ard_mega", "label": "아두이노 메가", "row": 2, "col": 0},
    {"id": "_n_cer_cap", "label": "세라믹콘덴서", "row": 3, "col": 0},
    {"id": "_n_thermistor", "label": "써미스터", "row": 3, "col": 1},
    {"id": "_n_transistor", "label": "트랜지스터", "row": 3, "col": 2},
    {"id": "_n_cds", "label": "CDS", "row": 4, "col": 0},
    {"id": "_n_coil", "label": "코일", "row": 4, "col": 1},
    {"id": "_n_mosfet", "label": "MOSFET", "row": 4, "col": 2},
    {"id": "_n_pot", "label": "가변저항", "row": 5, "col": 0},
    {"id": "_n_relay", "label": "릴레이", "row": 5, "col": 1},
    {"id": "_n_regulator", "label": "레귤레이터", "row": 5, "col": 2},
    {"id": "_n_wifi", "label": "Wi-Fi 모듈", "row": 6, "col": 1},
    {"id": "breadboard", "label": "브레드보드", "row": 7, "col": 0},
    {"id": "_n_various_sensor", "label": "각종 센서", "row": 7, "col": 1},
    {"id": "ultrasonic_sensor", "label": "초음파센서", "row": 7, "col": 2},
    {"id": "_n_imu", "label": "가속도 자이로센서", "aliases": ["자이로센서", "가속도센서"], "row": 8, "col": 0},
    {"id": "_n_tilt", "label": "기울기센서", "row": 8, "col": 1},
    {"id": "_n_piezo", "label": "피에조센서", "row": 8, "col": 2},
    {"id": "_n_shock", "label": "충격센서", "row": 9, "col": 0},
    {"id": "_n_color", "label": "컬러센서", "row": 9, "col": 1},
    {"id": "_n_sound", "label": "사운드센서", "row": 9, "col": 2},
    {"id": "_n_dht", "label": "온습도센서", "row": 10, "col": 0},
    {"id": "_n_water", "label": "WaterLevel센서", "row": 10, "col": 1},
    {"id": "_n_keypad", "label": "키패드", "row": 10, "col": 2},
    # Right half (cols 3, 4, 5)
    {"id": "jumper_wires", "label": "전선", "row": 1, "col": 3},
    {"id": "_n_bt", "label": "블루투스 모듈", "row": 2, "col": 3},
    {"id": "_n_joystick", "label": "조이스틱", "row": 3, "col": 3},
    {"id": "_n_encoder", "label": "로터리엔코더 모듈", "row": 3, "col": 4},
    {"id": "_n_stepper", "label": "스텝모터", "row": 4, "col": 3},
    {"id": "mini_dc_motor", "label": "미니 DC모터", "row": 4, "col": 4},
    {"id": "_n_vib", "label": "코인형 진동모터", "row": 4, "col": 5},
    {"id": "motor_driver", "label": "모터드라이버", "row": 5, "col": 3},
    {"id": "_n_md_shield", "label": "모터 드라이버 쉴드", "row": 5, "col": 4},
    {"id": "_n_dc_motor", "label": "DC모터", "row": 5, "col": 5},
    {"id": "_n_fan", "label": "쿨링팬", "row": 6, "col": 3},
    {"id": "_n_solenoid", "label": "솔레노이드", "row": 7, "col": 3},
    {"id": "_n_buzzer", "label": "부저", "row": 7, "col": 4},
    {"id": "_n_photo", "label": "포토다이오드", "row": 7, "col": 5},
    {"id": "_n_led_red", "label": "LED 적", "row": 8, "col": 3},
    {"id": "led_green", "label": "LED 녹", "row": 8, "col": 4},
    {"id": "_n_led_yellow", "label": "LED 황", "row": 8, "col": 5},
    {"id": "_n_led_rgb", "label": "LED RGB", "row": 9, "col": 4},
    {"id": "_n_led_uv", "label": "UV LED", "row": 9, "col": 5},
    {"id": "_n_7seg", "label": "7세그먼트", "row": 10, "col": 3},
    {"id": "_n_led_mat", "label": "LED 매트릭스", "row": 10, "col": 4},
    {"id": "_n_led_bar", "label": "LED 막대", "row": 10, "col": 5},
]
_SLOT_GRID_POS: dict[str, tuple[int, int]] = {item["id"]: (item["row"], item["col"]) for item in CABINET_GRID_LABELS}


def score_text_for_slot(ocr_text: str, slot_id: str, slot_label: str, aliases: list[str] | None = None) -> float:
    """Return [0, 1] confidence that `ocr_text` belongs to drawer `slot_id` / `slot_label`."""
    norm = normalize_ocr_text(ocr_text)
    if len(norm) < 2:
        return 0.0

    rule = SLOT_MATCH_RULES.get(slot_id)
    if rule:
        # Reject immediately if a sibling forbidden discriminator clearly appears
        for forb in rule.get("forbidden", []):
            fn = normalize_ocr_text(forb)
            if fn and fn in norm:
                return 0.0
            if len(fn) >= 2 and jamo_best_substring_similarity(norm, fn) >= 0.86:
                return 0.0

        # Check required distinctive token
        req_any = rule.get("required_any", [])
        if req_any:
            # Strip shared family prefix (e.g. "아두이노") before checking short suffix ("우노")
            # so "아두이노" ("이노") itself can NEVER false-match "우노"!
            check_target = norm
            strip_pref = rule.get("strip_prefix")
            if strip_pref:
                sp = normalize_ocr_text(strip_pref)
                if sp in check_target:
                    check_target = check_target.replace(sp, "", 1)
                elif len(check_target) >= len(sp) and jamo_similarity(check_target[: len(sp)], sp) >= 0.72:
                    check_target = check_target[len(sp) :]
                # After stripping prefix, suffix must not be empty and must cleanly match the full distinctive word
                if len(check_target) < 2:
                    return 0.0
                req_best = max(
                    max(
                        1.0 if normalize_ocr_text(rq) == check_target else 0.0,
                        jamo_similarity(check_target, rq),
                    )
                    for rq in req_any
                )
                if req_best < 0.78:
                    return 0.0
            else:
                req_best = max(
                    max(
                        1.0 if normalize_ocr_text(rq) in check_target else 0.0,
                        jamo_best_substring_similarity(check_target, rq),
                    )
                    for rq in req_any
                )
                if req_best < 0.72:
                    return 0.0
        else:
            req_best = 0.0

        # Optional companion token (e.g. "LED" for "LED 녹")
        also_want = rule.get("also_want")
        if also_want:
            also_best = max(jamo_best_substring_similarity(norm, aw) for aw in also_want)
            if also_best < 0.62:
                return 0.0

        phrases = list(rule.get("phrases", [])) + [slot_label] + list(aliases or [])
        best_phrase = max(
            max(jamo_similarity(norm, p), jamo_best_substring_similarity(norm, p) * 0.96)
            for p in phrases
            if p
        )
        return max(best_phrase, req_best * 0.90)

    # Generic SOP fallback (works on ANY unseen cabinet/label without hardcoding)
    candidates = [slot_label] + list(aliases or [])
    best = 0.0
    for cand in candidates:
        cn = normalize_ocr_text(cand)
        if not cn:
            continue
        if cn in norm or (len(norm) >= 2 and norm in cn and len(norm) / len(cn) >= 0.6):
            best = max(best, 0.95)
        best = max(best, jamo_similarity(norm, cn))
    return best


def match_cabinet_neighbor_label(ocr_text: str) -> tuple[dict[str, Any] | None, float]:
    """Match an OCR string against all 50+ known cabinet labels (for partial-view grid inference)."""
    norm = normalize_ocr_text(ocr_text)
    if len(norm) < 2:
        return None, 0.0
    best_item = None
    best_score = 0.0
    for item in CABINET_GRID_LABELS:
        sid = item["id"]
        lbl = item["label"]
        if sid in SLOT_MATCH_RULES:
            sc = score_text_for_slot(ocr_text, sid, lbl)
        else:
            cands = [lbl] + list(item.get("aliases", []))
            sc = max(jamo_similarity(norm, c) for c in cands)
            # Short 2-char labels require stricter exactness
            if len(normalize_ocr_text(lbl)) <= 3 and sc < 0.86:
                sc = 0.0
        if sc > best_score:
            best_score = sc
            best_item = item
    if best_item is not None and best_score >= 0.74:
        return best_item, best_score
    return None, 0.0


def snap_drawer_quad_from_text_box(
    gray: np.ndarray,
    text_box_px: np.ndarray,
    aspect: float = 1.77,
) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    """Given an OCR text 4-point polygon in pixel coords, snap to the physical drawer compartment dividers.

    Returns (drawer_quad_norm, text_quad_norm), both 4-tuples of (x, y) in [0, 1].
    Handles tilted phone angles by rotating a local patch around the text baseline, snapping the
    bright white plastic dividers (left, right, top, bottom), and rotating the snapped quad back.
    """
    import cv2

    gh, gw = gray.shape[:2]
    pts = np.asarray(text_box_px, dtype=np.float32).reshape(4, 2)
    # Order corners TL, TR, BR, BL using top-edge direction
    top_vec = pts[1] - pts[0]
    tw = float(np.linalg.norm(top_vec))
    th = float(np.linalg.norm(pts[3] - pts[0]))
    if tw < 4.0 or th < 3.0:
        xs, ys = pts[:, 0], pts[:, 1]
        tw = max(8.0, float(xs.max() - xs.min()))
        th = max(6.0, float(ys.max() - ys.min()))
        theta = 0.0
    else:
        theta = math.atan2(float(top_vec[1]), float(top_vec[0]))
        if abs(theta) > math.radians(32.0):
            theta = 0.0

    tcx = float(pts[:, 0].mean())
    tcy = float(pts[:, 1].mean())
    text_quad_norm = [(round(float(p[0] / gw), 4), round(float(p[1] / gh), 4)) for p in pts]

    # Estimate drawer width prior from label text dimensions
    est_w = max(tw * 1.45, th * 6.8)
    est_h = est_w / aspect

    # Rotate local ROI upright around text center if phone is tilted > 2 degrees
    use_rot = abs(theta) > math.radians(2.0)
    if use_rot:
        deg = math.degrees(theta)
        M = cv2.getRotationMatrix2D((tcx, tcy), deg, 1.0)
        M_inv = cv2.getRotationMatrix2D((tcx, tcy), -deg, 1.0)
        work_gray = cv2.warpAffine(gray, M, (gw, gh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        pts_rot = (pts @ M[:, :2].T) + M[:, 2]
        tx1, ty1 = float(pts_rot[:, 0].min()), float(pts_rot[:, 1].min())
        tx2, ty2 = float(pts_rot[:, 0].max()), float(pts_rot[:, 1].max())
        rcx = 0.5 * (tx1 + tx2)
    else:
        work_gray = gray
        tx1, ty1 = float(pts[:, 0].min()), float(pts[:, 1].min())
        tx2, ty2 = float(pts[:, 0].max()), float(pts[:, 1].max())
        rcx = tcx
        M_inv = None

    # 1) Snap LEFT & RIGHT white plastic dividers across acrylic drawer body below the label strip
    by1 = int(np.clip(ty2 + 0.25 * th, 0, gh - 2))
    by2 = int(np.clip(ty1 + est_h * 0.90, by1 + 4, gh))
    band = work_gray[by1:by2, :].astype(np.float32)
    col_prof = np.percentile(band, 65, axis=0)
    k = max(3, int(round(est_w * 0.03)) | 1)
    col_smooth = cv2.GaussianBlur(col_prof.reshape(1, -1), (k, 1), 0).ravel()

    lx_min = int(np.clip(rcx - est_w * 0.85, 0, gw - 1))
    lx_max = int(np.clip(min(tx1 + 0.1 * tw, rcx - est_w * 0.30), lx_min + 1, gw))
    rx_min = int(np.clip(max(tx2 - 0.1 * tw, rcx + est_w * 0.30), 0, gw - 2))
    rx_max = int(np.clip(rcx + est_w * 0.85, rx_min + 1, gw))

    ix_l = max(0, int(tx1))
    ix_r = min(gw, int(tx2) + 1)
    interior_med = float(np.median(col_smooth[ix_l:ix_r])) if ix_r > ix_l else 115.0
    bright_thresh = max(135.0, interior_med + 18.0)

    left_seg = col_smooth[lx_min:lx_max]
    right_seg = col_smooth[rx_min:rx_max]

    left_x = rcx - est_w * 0.5
    right_x = rcx + est_w * 0.5
    got_l = len(left_seg) > 0 and float(left_seg.max()) > bright_thresh
    got_r = len(right_seg) > 0 and float(right_seg.max()) > bright_thresh

    if got_l:
        # Favor bright divider peak closest to prior half-width
        xs = np.arange(lx_min, lx_max, dtype=np.float32)
        prior_l = rcx - est_w * 0.5
        scores_l = left_seg - 28.0 * np.abs((xs - prior_l) / max(10.0, est_w))
        left_x = float(lx_min + int(np.argmax(scores_l)))
    if got_r:
        xs = np.arange(rx_min, rx_max, dtype=np.float32)
        prior_r = rcx + est_w * 0.5
        scores_r = right_seg - 28.0 * np.abs((xs - prior_r) / max(10.0, est_w))
        right_x = float(rx_min + int(np.argmax(scores_r)))

    if got_l and not got_r:
        right_x = min(float(gw - 1), rcx + (rcx - left_x))
    elif got_r and not got_l:
        left_x = max(0.0, rcx - (right_x - rcx))

    dw = max(tw * 1.15, right_x - left_x)
    dh_prior = dw / aspect

    # 2) Snap TOP & BOTTOM white dividers inside drawer interior columns
    ix1 = int(np.clip(left_x + dw * 0.12, 0, gw - 2))
    ix2 = int(np.clip(right_x - dw * 0.12, ix1 + 2, gw))
    row_prof = np.percentile(work_gray[:, ix1:ix2].astype(np.float32), 65, axis=1)
    rk = max(3, int(round(dh_prior * 0.05)) | 1)
    row_smooth = cv2.GaussianBlur(row_prof.reshape(-1, 1), (1, rk), 0).ravel()

    ty_min = int(np.clip(ty1 - th * 0.78, 0, gh - 2))
    ty_max = int(np.clip(ty1 + th * 0.25, ty_min + 1, gh))
    top_seg = row_smooth[ty_min:ty_max]
    if len(top_seg) > 0 and float(top_seg.max()) > 132.0:
        ys_t = np.arange(ty_min, ty_max, dtype=np.float32)
        prior_t = ty1 - th * 0.30
        scores_t = top_seg - 28.0 * np.abs((ys_t - prior_t) / max(6.0, th))
        top_y = float(ty_min + int(np.argmax(scores_t)))
    else:
        top_y = max(0.0, ty1 - th * 0.35)

    # Keep bottom divider search tight around 1.0 * dh_prior so it doesn't jump to the next row's label strip
    by_min = int(np.clip(top_y + dh_prior * 0.80, 0, gh - 2))
    by_max = int(np.clip(top_y + dh_prior * 1.18, by_min + 1, gh))
    bot_seg = row_smooth[by_min:by_max]
    if len(bot_seg) > 0 and float(bot_seg.max()) > 132.0:
        ys_b = np.arange(by_min, by_max, dtype=np.float32)
        prior_b = top_y + dh_prior
        scores_b = bot_seg - 45.0 * np.abs((ys_b - prior_b) / max(10.0, dh_prior))
        bot_y = float(by_min + int(np.argmax(scores_b)))
    else:
        bot_y = min(float(gh - 1), top_y + dh_prior)

    corners = np.float32([[left_x, top_y], [right_x, top_y], [right_x, bot_y], [left_x, bot_y]])
    if use_rot and M_inv is not None:
        corners = (corners @ M_inv[:, :2].T) + M_inv[:, 2]

    drawer_quad_norm = [(round(float(p[0] / gw), 4), round(float(p[1] / gh), 4)) for p in corners]
    return drawer_quad_norm, text_quad_norm


@dataclass
class OCRSlotHit:
    slot_id: str
    quad: list[tuple[float, float]]
    text_quad: list[tuple[float, float]] | None
    read_text: str
    score: float
    source: str  # "ocr" (direct text match) | "ocr_grid" (neighbor label inference)


# Process-wide singleton RapidOCR Korean engine so starting new sessions costs 0ms reload time
_SHARED_OCR_ENGINE: Any = None
_SHARED_OCR_LOCK = threading.Lock()
_SHARED_OCR_INIT_TRIED = False


def get_shared_korean_ocr() -> Any:
    """Lazy-load offline Korean PP-OCRv5 ONNX engine once per server process."""
    global _SHARED_OCR_ENGINE, _SHARED_OCR_INIT_TRIED
    if _SHARED_OCR_ENGINE is not None:
        return _SHARED_OCR_ENGINE
    with _SHARED_OCR_LOCK:
        if _SHARED_OCR_ENGINE is not None or _SHARED_OCR_INIT_TRIED:
            return _SHARED_OCR_ENGINE
        _SHARED_OCR_INIT_TRIED = True
        try:
            from rapidocr import LangRec, ModelType, OCRVersion, RapidOCR

            _SHARED_OCR_ENGINE = RapidOCR(
                params={
                    "Det.ocr_version": OCRVersion.PPOCRV5,
                    "Det.model_type": ModelType.MOBILE,
                    "Det.thresh": 0.22,
                    "Det.box_thresh": 0.36,
                    "Det.unclip_ratio": 1.75,
                    "Rec.ocr_version": OCRVersion.PPOCRV5,
                    "Rec.lang_type": LangRec.KOREAN,
                    "Rec.model_type": ModelType.MOBILE,
                    "Global.use_cls": False,
                    "Global.text_score": 0.35,
                    "EngineConfig.onnxruntime.intra_op_num_threads": 2,
                    "EngineConfig.onnxruntime.inter_op_num_threads": 1,
                }
            )
        except Exception:
            _SHARED_OCR_ENGINE = None
        return _SHARED_OCR_ENGINE


class DrawerLabelOCR:
    """Detects drawer labels in partial or close-up views via offline Korean OCR and snaps compartment outlines."""

    def __init__(self, drawer_slots: dict[str, dict[str, Any]]) -> None:
        self.drawer_slots = drawer_slots
        self._engine = get_shared_korean_ocr()

    @property
    def available(self) -> bool:
        return self._engine is not None

    def scan(
        self,
        image_rgb: np.ndarray,
        hands: list[Any],
        target_drawer_ids: list[str],
    ) -> tuple[dict[str, OCRSlotHit], list[str]]:
        """Run offline Korean OCR on `image_rgb`, match target & neighbor labels, and snap compartment outlines.

        Returns `(hits_by_slot_id, raw_detected_texts)`.
        """
        if self._engine is None or not target_drawer_ids:
            return {}, []

        try:
            import cv2
        except ImportError:
            return {}, []

        h, w = image_rgb.shape[:2]
        if h < 32 or w < 32:
            return {}, []

        # Keep crisp text resolution (up to 800px longest side) for reliable small Korean label reading
        scale = min(1.0, 800.0 / float(max(w, h)))
        ow, oh = max(64, int(round(w * scale))), max(48, int(round(h * scale)))
        bgr = cv2.cvtColor(
            cv2.resize(image_rgb, (ow, oh), interpolation=cv2.INTER_AREA) if scale < 1.0 else image_rgb,
            cv2.COLOR_RGB2BGR,
        )

        # Mask out foreground hands with neutral gray so hands don't create false OCR text boxes
        ocr_input = bgr.copy()
        for hand in hands:
            b = getattr(hand, "bbox", None)
            if b is None:
                continue
            x1 = max(0, int((b.x1 - 0.01) * ow))
            y1 = max(0, int((b.y1 - 0.01) * oh))
            x2 = min(ow, int((b.x2 + 0.01) * ow))
            y2 = min(oh, int((b.y2 + 0.01) * oh))
            ocr_input[y1:y2, x1:x2] = 128

        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

        try:
            res = self._engine(ocr_input)
        except Exception:
            return {}, []

        if res is None or not getattr(res, "txts", None) or res.boxes is None:
            return {}, []

        raw_texts: list[str] = []
        direct_hits: dict[str, OCRSlotHit] = {}
        matched_grid_anchors: list[dict[str, Any]] = []

        for box, txt, ocr_score in zip(res.boxes, res.txts, res.scores):
            clean = str(txt or "").strip()
            if not clean:
                continue
            raw_texts.append(clean)
            pts = np.asarray(box, dtype=np.float32).reshape(4, 2)

            # 1) Try direct match against every requested target drawer slot
            best_sid = None
            best_match_score = 0.0
            for sid in target_drawer_ids:
                spec = self.drawer_slots.get(sid)
                if not spec:
                    continue
                lbl = str(spec.get("label", sid))
                aliases = list(spec.get("aliases", []))
                sc = score_text_for_slot(clean, sid, lbl, aliases)
                if sc > best_match_score:
                    best_match_score = sc
                    best_sid = sid

            if best_sid is not None and best_match_score >= 0.72:
                combined = float(best_match_score * 0.75 + float(ocr_score) * 0.25)
                prev = direct_hits.get(best_sid)
                if prev is None or combined > prev.score:
                    drawer_quad, text_quad = snap_drawer_quad_from_text_box(gray, pts)
                    direct_hits[best_sid] = OCRSlotHit(
                        slot_id=best_sid,
                        quad=drawer_quad,
                        text_quad=text_quad,
                        read_text=clean,
                        score=round(combined, 3),
                        source="ocr",
                    )
                if best_sid in _SLOT_GRID_POS:
                    r, c = _SLOT_GRID_POS[best_sid]
                    drawer_quad_use = direct_hits[best_sid].quad
                    matched_grid_anchors.append(
                        {
                            "id": best_sid,
                            "row": r,
                            "col": c,
                            "label": clean,
                            "quad": drawer_quad_use,
                            "cx": sum(p[0] for p in drawer_quad_use) * 0.25,
                            "cy": sum(p[1] for p in drawer_quad_use) * 0.25,
                            "w": max(p[0] for p in drawer_quad_use) - min(p[0] for p in drawer_quad_use),
                            "h": max(p[1] for p in drawer_quad_use) - min(p[1] for p in drawer_quad_use),
                            "score": combined,
                        }
                    )
                continue

            # 2) Otherwise check if it's a known neighbor label on the 6x11 cabinet
            nb_item, nb_score = match_cabinet_neighbor_label(clean)
            if nb_item is not None:
                drawer_quad, _ = snap_drawer_quad_from_text_box(gray, pts)
                matched_grid_anchors.append(
                    {
                        "id": nb_item["id"],
                        "row": nb_item["row"],
                        "col": nb_item["col"],
                        "label": nb_item["label"],
                        "quad": drawer_quad,
                        "cx": sum(p[0] for p in drawer_quad) * 0.25,
                        "cy": sum(p[1] for p in drawer_quad) * 0.25,
                        "w": max(p[0] for p in drawer_quad) - min(p[0] for p in drawer_quad),
                        "h": max(p[1] for p in drawer_quad) - min(p[1] for p in drawer_quad),
                        "score": nb_score,
                    }
                )

        # 3) Contextual partial-view grid inference for any target slot not yet directly read
        missing = [sid for sid in target_drawer_ids if sid not in direct_hits and sid in _SLOT_GRID_POS]
        if missing and matched_grid_anchors:
            # Deduplicate anchors by (row, col), keeping highest score
            by_rc: dict[tuple[int, int], dict[str, Any]] = {}
            for a in matched_grid_anchors:
                rc = (a["row"], a["col"])
                if rc not in by_rc or a["score"] > by_rc[rc]["score"]:
                    by_rc[rc] = a
            anchors = list(by_rc.values())

            # Case A: 2+ distinct cabinet labels read -> fit similarity transform from (col, row) -> (cx, cy)
            M_grid = None
            if len(anchors) >= 2:
                src_rc = np.float32([[a["col"], a["row"]] for a in anchors]).reshape(-1, 1, 2)
                dst_xy = np.float32([[a["cx"], a["cy"]] for a in anchors]).reshape(-1, 1, 2)
                # Use aspect-corrected grid coordinates (col * 1.77, row) so estimateAffinePartial2D handles rotation+scale!
                # Account for image aspect ratio (ow / oh) when normalizing x vs y
                img_ar = float(ow) / float(oh)
                cell_ar = 1.77
                src_iso = np.float32([[a["col"] * cell_ar, a["row"]] for a in anchors]).reshape(-1, 1, 2)
                dst_iso = np.float32([[a["cx"] * img_ar, a["cy"]] for a in anchors]).reshape(-1, 1, 2)
                M_aff, inl = cv2.estimateAffinePartial2D(src_iso, dst_iso, method=cv2.RANSAC, ransacReprojThreshold=0.06)
                if M_aff is not None and inl is not None and int(inl.sum()) >= 2:
                    # Verify reasonable positive scale (drawer height between 4% and 55% of frame height)
                    sc_y = float(math.hypot(M_aff[0, 0], M_aff[1, 0]))
                    if 0.04 <= sc_y <= 0.55:
                        M_grid = (M_aff, img_ar, cell_ar, sc_y)

            avg_w = float(np.median([a["w"] for a in anchors]))
            avg_h = float(np.median([a["h"] for a in anchors]))

            for sid in missing:
                tr, tc = _SLOT_GRID_POS[sid]
                pred_cx, pred_cy, pred_w, pred_h = None, None, avg_w, avg_h
                ref_note = ""

                if M_grid is not None:
                    M_aff, img_ar, cell_ar, sc_y = M_grid
                    pt = np.float32([tc * cell_ar, tr, 1.0])
                    out = M_aff @ pt
                    pred_cx = float(out[0]) / img_ar
                    pred_cy = float(out[1])
                    pred_h = sc_y * 0.96
                    pred_w = (sc_y * cell_ar) / img_ar * 0.96
                    ref_note = "주변 라벨 정렬"
                else:
                    # Case B: Exactly 1 immediately adjacent neighbor (Manhattan dist == 1, same half of cabinet)
                    for a in anchors:
                        dr = tr - a["row"]
                        dc = tc - a["col"]
                        same_half = (tr >= 0) and ((tc < 3) == (a["col"] < 3))
                        if abs(dr) + abs(dc) == 1 and same_half and a["score"] >= 0.78:
                            pred_cx = a["cx"] + dc * a["w"] * 1.03
                            pred_cy = a["cy"] + dr * a["h"] * 1.03
                            pred_w = a["w"]
                            pred_h = a["h"]
                            ref_note = f"인접 '{a['label']}' 기준"
                            break

                if pred_cx is None or pred_cy is None:
                    continue
                # Only report if projected compartment lies meaningfully inside the visible partial view
                if not (-0.08 <= pred_cx <= 1.08 and -0.08 <= pred_cy <= 1.08):
                    continue

                # Snap projected compartment tightly to local white plastic dividers!
                est_tx1 = (pred_cx - pred_w * 0.28) * ow
                est_tx2 = (pred_cx + pred_w * 0.28) * ow
                est_ty1 = (pred_cy - pred_h * 0.42) * oh
                est_ty2 = (pred_cy - pred_h * 0.26) * oh
                fake_text_box = np.float32(
                    [[est_tx1, est_ty1], [est_tx2, est_ty1], [est_tx2, est_ty2], [est_tx1, est_ty2]]
                )
                snapped_quad, _ = snap_drawer_quad_from_text_box(gray, fake_text_box)
                direct_hits[sid] = OCRSlotHit(
                    slot_id=sid,
                    quad=snapped_quad,
                    text_quad=None,
                    read_text=ref_note,
                    score=0.78,
                    source="ocr_grid",
                )

        return direct_hits, raw_texts[:12]
