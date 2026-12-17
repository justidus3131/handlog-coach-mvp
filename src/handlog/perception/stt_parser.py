"""Local streaming STT (faster-whisper) and high-accuracy Korean numeric/intent rule parser."""

from __future__ import annotations

import re
import time
from typing import Any

import numpy as np

from handlog.core.schemas import SOPGraph, SOPStep, VoiceEvent, VoiceIntent

# Unit normalization dictionary (spoken Korean & symbols -> canonical lab unit)
UNIT_ALIASES: dict[str, str] = {
    "밀리그램": "mg",
    "엠지": "mg",
    "mg": "mg",
    "킬로그램": "kg",
    "키로그램": "kg",
    "키로": "kg",
    "kg": "kg",
    "그램": "g",
    "그람": "g",
    "g": "g",
    "마이크로리터": "uL",
    "마이크로": "uL",
    "ul": "uL",
    "µl": "uL",
    "μl": "uL",
    "밀리리터": "mL",
    "미리리터": "mL",
    "밀리": "mL",
    "미리": "mL",
    "엠엘": "mL",
    "씨씨": "mL",
    "cc": "mL",
    "ml": "mL",
    "리터": "L",
    "l": "L",
    "섭씨": "°C",
    "도씨": "°C",
    "도": "°C",
    "°c": "°C",
    "℃": "°C",
    "알피엠": "rpm",
    "rpm": "rpm",
    "바": "bar",
    "bar": "bar",
    "파스칼": "Pa",
    "킬로파스칼": "kPa",
    "kpa": "kPa",
    "피피엠": "ppm",
    "ppm": "ppm",
    "몰농도": "M",
    "몰": "M",
    "퍼센트": "%",
    "프로": "%",
    "%": "%",
    "분": "min",
    "초": "sec",
    "시간": "hr",
}

SINO_DIGITS: dict[str, int] = {
    "영": 0,
    "공": 0,
    "일": 1,
    "이": 2,
    "삼": 3,
    "사": 4,
    "오": 5,
    "육": 6,
    "륙": 6,
    "칠": 7,
    "팔": 8,
    "구": 9,
}

SINO_MULTS: dict[str, int] = {"십": 10, "백": 100, "천": 1000, "만": 10000}

NATIVE_NUMBERS: dict[str, int] = {
    "한": 1,
    "하나": 1,
    "두": 2,
    "둘": 2,
    "세": 3,
    "셋": 3,
    "네": 4,
    "넷": 4,
    "다섯": 5,
    "여섯": 6,
    "일곱": 7,
    "여덟": 8,
    "아홉": 9,
    "열": 10,
}

# Keywords allowing unit-free spoken numeric entries like "질량 0.48", "온도 60", "속도 500"
METRIC_HINT_KEYWORDS: dict[str, str] = {
    "질량": "g",
    "무게": "g",
    "투입량": "g",
    "정량": "g",
    "부피": "mL",
    "용량": "mL",
    "온도": "°C",
    "속도": "rpm",
    "교반": "rpm",
    "압력": "bar",
    "농도": "ppm",
}


def _sino_int_to_number(text: str) -> float | None:
    """Parse Sino-Korean integer expression like '이십오', '오백', '사팔'."""
    clean = re.sub(r"\s+", "", text)
    if not clean:
        return None
    if not all(ch in SINO_DIGITS or ch in SINO_MULTS for ch in clean):
        return None
    # Digit-by-digit reading (no multipliers, e.g. '사팔' -> 48)
    if all(ch in SINO_DIGITS for ch in clean):
        return float("".join(str(SINO_DIGITS[ch]) for ch in clean))

    total = 0
    current = 0
    for ch in clean:
        if ch in SINO_DIGITS:
            current = SINO_DIGITS[ch]
        else:
            mult = SINO_MULTS[ch]
            total += (current if current > 0 else 1) * mult
            current = 0
    total += current
    return float(total)


def normalize_korean_numbers(text: str) -> str:
    """Convert Korean spoken decimals, signed temps, and integers into Arabic numerals.

    Examples:
      '영점 사팔 그램' -> '0.48 그램'
      '영하 이십 도' -> '-20 도'
      '일점 오 밀리리터' -> '1.5 밀리리터'
      '다섯 밀리리터' -> '5 밀리리터'
      '오백 알피엠' -> '500 알피엠'
    """
    out = re.sub(r"\b(마이너스|영하)\s*", "-", text)

    # 1) Spoken decimal: "<int_part> 점 <frac_digits>"
    def repl_decimal(match: re.Match[str]) -> str:
        sign = match.group(1) or ""
        int_raw = match.group(2)
        frac_raw = re.sub(r"\s+", "", match.group(3))
        if int_raw.isdigit():
            int_val = int_raw
        else:
            parsed = _sino_int_to_number(int_raw)
            if parsed is None:
                return match.group(0)
            int_val = str(int(parsed))

        if frac_raw.isdigit():
            frac_val = frac_raw
        elif all(ch in SINO_DIGITS for ch in frac_raw):
            frac_val = "".join(str(SINO_DIGITS[ch]) for ch in frac_raw)
        else:
            return match.group(0)
        return f"{sign}{int_val}.{frac_val}"

    sino_chars = r"[영공일이삼사오육륙칠팔구십백천만\d]+"
    frac_chars = r"[영공일이삼사오육륙칠팔구\d](?:\s*[영공일이삼사오육륙칠팔구\d])*"
    out = re.sub(rf"(-?)({sino_chars})\s*점\s*({frac_chars})", repl_decimal, out)

    unit_pattern = "|".join(sorted((re.escape(u) for u in UNIT_ALIASES), key=len, reverse=True))
    # Prevent matching Korean unit inside a longer verb/noun stem (e.g., '네 바꿨어요', '한 분주')
    unit_boundary = r"(?=$|\s|[.,!?\)]|(?:을|를|이|가|은|는|로|으로|에|에서|까지|정도|쯤|짜리|씩|만|간)(?=$|\s|[.,!?]))"
    native_pattern = "|".join(sorted((re.escape(k) for k in NATIVE_NUMBERS), key=len, reverse=True))

    # 2) Native Korean numbers right before a unit (e.g., '다섯 밀리리터', '세 분')
    def repl_native(match: re.Match[str]) -> str:
        val = NATIVE_NUMBERS.get(match.group(1))
        return f"{val} {match.group(2)}" if val is not None else match.group(0)

    out = re.sub(
        rf"(?<![가-힣])({native_pattern})\s*({unit_pattern}){unit_boundary}",
        repl_native,
        out,
        flags=re.IGNORECASE,
    )

    # 3) Spoken Sino-Korean integer preceding a known unit or after a metric hint keyword
    def repl_int_before_unit(match: re.Match[str]) -> str:
        sign = match.group(1) or ""
        num_raw = match.group(2)
        unit_raw = match.group(3)
        if re.fullmatch(r"\d+(?:\.\d+)?", num_raw):
            return match.group(0)
        parsed = _sino_int_to_number(num_raw)
        if parsed is None:
            return match.group(0)
        num_str = str(int(parsed)) if parsed.is_integer() else str(parsed)
        return f"{sign}{num_str} {unit_raw}"

    out = re.sub(
        rf"(-?)([영공일이삼사오육륙칠팔구십백천만]+)\s*({unit_pattern}){unit_boundary}",
        repl_int_before_unit,
        out,
        flags=re.IGNORECASE,
    )

    # 4) Sino-Korean integer right after explicit lab metric keyword (e.g., '온도 육십', '속도 오백')
    kw_pattern = "|".join(METRIC_HINT_KEYWORDS.keys())

    def repl_after_kw(match: re.Match[str]) -> str:
        kw = match.group(1)
        sign = match.group(2) or ""
        num_raw = match.group(3)
        parsed = _sino_int_to_number(num_raw)
        if parsed is None:
            return match.group(0)
        num_str = str(int(parsed)) if parsed.is_integer() else str(parsed)
        return f"{kw} {sign}{num_str}"

    out = re.sub(rf"({kw_pattern})\s+(-?)([영공일이삼사오육륙칠팔구십백천만]+)(?=$|\s)", repl_after_kw, out)
    return out


class KoreanRuleParser:
    """Fast on-device rule parser for Korean lab numbers, intents, memos, and Q&A routing."""

    QUESTION_PATTERNS = (
        r"\?$",
        r"(왜|어떻게|뭐야|무엇|몇\s*(도|분|그램|밀리|번)|핀\s*번호|어디\s*꽂|주의|지난번|이전|알려\s*줘|설명)",
    )
    MEMO_PREFIX = re.compile(r"^(메모|관찰|특이사항|노트)\s*[:：]?\s*(.+)$")
    STEP_NEXT_PATTERNS = (
        r"(다음\s*단계|다음으로|넘어갈게|넘어가자|시작할게)",
    )
    STEP_DONE_PATTERNS = (
        r"(끝났어|끝냈어|완료|마쳤어|다\s*했어|꺼냈어|배치했어|꽂았어|연결했어|배선\s*끝|확인했어|끝$)",
    )
    CONFIRM_YES_PATTERNS = (
        r"^(네|예|응|어|맞아|맞아요|바꿨어|바꿨어요|바꾸는\s*거야|바꾸는\s*거예요|변경했어|변경했어요|건너뛰었어|건너뛰었어요)",
    )
    CONFIRM_NO_PATTERNS = (
        r"^(아니|아니요|아뇨|안\s*바꿨어|아직|실수|취소|안\s*끝났어)",
    )

    def __init__(self) -> None:
        units_sorted = sorted((re.escape(u) for u in UNIT_ALIASES), key=len, reverse=True)
        unit_boundary = r"(?=$|\s|[.,!?\)]|(?:을|를|이|가|은|는|로|으로|에|에서|까지|정도|쯤|짜리|씩|만|간)(?=$|\s|[.,!?]))"
        self._metric_regex = re.compile(
            rf"(?<![\d\.])(-?\d+(?:\.\d+)?)\s*({ '|'.join(units_sorted) }){unit_boundary}",
            flags=re.IGNORECASE,
        )
        kw_pattern = "|".join(METRIC_HINT_KEYWORDS.keys())
        self._kw_bare_num_regex = re.compile(rf"({kw_pattern})\s+(-?\d+(?:\.\d+)?)(?=$|\s|[,.])")

    def parse(
        self,
        raw_text: str,
        ts: float,
        sop: SOPGraph | None = None,
        current_step: SOPStep | None = None,
        stt_latency_ms: float = 0.0,
    ) -> VoiceEvent:
        text = raw_text.strip()
        if not text:
            return VoiceEvent(ts=ts, raw_text="", intent=VoiceIntent.OTHER, stt_latency_ms=stt_latency_ms)

        # 1) Explicit memo
        memo_match = self.MEMO_PREFIX.match(text)
        if memo_match:
            return VoiceEvent(
                ts=ts,
                raw_text=text,
                intent=VoiceIntent.MEMO,
                memo_text=memo_match.group(2).strip(),
                stt_latency_ms=stt_latency_ms,
            )

        # 2) Question intent -> Tier 3 Voice Q&A
        if any(re.search(pat, text) for pat in self.QUESTION_PATTERNS):
            return VoiceEvent(ts=ts, raw_text=text, intent=VoiceIntent.QUESTION, stt_latency_ms=stt_latency_ms)

        # 3) Numeric value + unit extraction (normalize Korean numbers first)
        normalized = normalize_korean_numbers(text)
        metric_match = self._metric_regex.search(normalized)
        if metric_match:
            val = float(metric_match.group(1))
            raw_unit = metric_match.group(2).lower()
            unit = UNIT_ALIASES.get(raw_unit, metric_match.group(2))
            metric_key, metric_label = self._match_metric_spec(text, unit, current_step)
            return VoiceEvent(
                ts=ts,
                raw_text=text,
                intent=VoiceIntent.METRIC,
                metric_key=metric_key,
                metric_label=metric_label,
                metric_value=val,
                metric_unit=unit,
                stt_latency_ms=stt_latency_ms,
            )

        # 3b) Keyword-guided bare number without spoken unit (e.g., "질량 영점 사팔", "온도 60")
        kw_match = self._kw_bare_num_regex.search(normalized)
        if kw_match:
            kw = kw_match.group(1)
            val = float(kw_match.group(2))
            inferred_unit = METRIC_HINT_KEYWORDS[kw]
            metric_key, metric_label = self._match_metric_spec(text, inferred_unit, current_step)
            return VoiceEvent(
                ts=ts,
                raw_text=text,
                intent=VoiceIntent.METRIC,
                metric_key=metric_key,
                metric_label=metric_label,
                metric_value=val,
                metric_unit=inferred_unit,
                stt_latency_ms=stt_latency_ms,
            )

        # 4) Step hint detection from SOP step names
        step_hint = self._match_step_hint(text, sop)

        # 5) Confirmation responses (before general step done so '네 바꿨어요' hits CONFIRM_YES)
        if any(re.search(pat, text) for pat in self.CONFIRM_YES_PATTERNS):
            return VoiceEvent(
                ts=ts, raw_text=text, intent=VoiceIntent.CONFIRM_YES, step_hint=step_hint, stt_latency_ms=stt_latency_ms
            )
        if any(re.search(pat, text) for pat in self.CONFIRM_NO_PATTERNS):
            return VoiceEvent(
                ts=ts, raw_text=text, intent=VoiceIntent.CONFIRM_NO, step_hint=step_hint, stt_latency_ms=stt_latency_ms
            )

        # 6) Explicit step transitions
        if any(re.search(pat, text) for pat in self.STEP_NEXT_PATTERNS):
            return VoiceEvent(
                ts=ts, raw_text=text, intent=VoiceIntent.NEXT_STEP, step_hint=step_hint, stt_latency_ms=stt_latency_ms
            )
        if any(re.search(pat, text) for pat in self.STEP_DONE_PATTERNS):
            return VoiceEvent(
                ts=ts, raw_text=text, intent=VoiceIntent.STEP_DONE, step_hint=step_hint, stt_latency_ms=stt_latency_ms
            )
        # Do NOT emit NEXT_STEP just because casual speech mentions a step keyword (e.g. "이제 점퍼선 연결").
        # Require an explicit transition command (STEP_NEXT_PATTERNS or STEP_DONE_PATTERNS).
        return VoiceEvent(
            ts=ts, raw_text=text, intent=VoiceIntent.OTHER, step_hint=step_hint, stt_latency_ms=stt_latency_ms
        )

    def _match_metric_spec(
        self,
        text: str,
        unit: str,
        current_step: SOPStep | None,
    ) -> tuple[str, str]:
        if current_step and current_step.required_metrics:
            for spec in current_step.required_metrics:
                if spec.label and any(tok in text for tok in spec.label.split() if len(tok) >= 2):
                    return spec.key, spec.label
            for spec in current_step.required_metrics:
                if spec.unit.lower() == unit.lower():
                    return spec.key, spec.label
            if len(current_step.required_metrics) == 1:
                spec = current_step.required_metrics[0]
                return spec.key, spec.label
        return f"voice_metric_{unit.lower()}", f"기록 수치({unit})"

    def _match_step_hint(self, text: str, sop: SOPGraph | None) -> str | None:
        if sop is None:
            return None
        for step in sop.steps:
            if step.name and step.name in text:
                return step.id
            for tok in step.name.split():
                clean_tok = tok.strip("()[]")
                if len(clean_tok) >= 2 and clean_tok in text:
                    return step.id
        return None


class LocalWhisperSTT:
    """Local streaming faster-whisper engine seeded with SOP domain vocabulary (CUDA + CPU fallback)."""

    def __init__(
        self,
        model_size: str = "small",
        device: str = "auto",
        compute_type: str = "auto",
        language: str = "ko",
        vad_filter: bool = True,
    ) -> None:
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self.language = language
        self.vad_filter = vad_filter
        self.parser = KoreanRuleParser()
        self._model: Any = None
        self._available: bool | None = None
        self.active_device: str = "uninitialized"
        self._initial_prompt: str = "정량, 분주, 교반, 열처리, 스패튀라, 피펫, 비커, 영점, 그램, 밀리리터, 다음 단계, 완료"

    def configure_for_sop(self, sop: SOPGraph) -> str:
        vocab: list[str] = []
        for step in sop.steps:
            vocab.append(step.name)
            for tool in step.target_tools:
                vocab.append(tool.ko_name)
            for m in step.required_metrics:
                vocab.append(m.label)
                vocab.append(m.unit)
        vocab.extend(["다음 단계", "완료", "메모", "바꿨어요", "건너뛰었어요", "그램", "밀리리터", "도", "알피엠"])
        dedup = list(dict.fromkeys(v for v in vocab if v))
        self._initial_prompt = ", ".join(dedup[:60])
        return self._initial_prompt

    def _ensure_model(self) -> bool:
        if self._available is not None:
            return self._available
        try:
            from faster_whisper import WhisperModel
        except ImportError:
            self._available = False
            self.active_device = "unavailable"
            return False

        candidates: list[tuple[str, str]]
        if self.device == "auto":
            candidates = [("cuda", "float16"), ("cuda", "int8_float16"), ("cpu", "int8")]
        else:
            ctype = "float16" if (self.device == "cuda" and self.compute_type == "auto") else (
                "int8" if self.compute_type == "auto" else self.compute_type
            )
            candidates = [(self.device, ctype), ("cpu", "int8")]

        for dev, ctype in candidates:
            try:
                kwargs: dict[str, Any] = {"device": dev, "compute_type": ctype}
                if dev == "cpu":
                    kwargs["cpu_threads"] = 8
                model = WhisperModel(self.model_size, **kwargs)
                # Warmup 0.1s silence chunk to catch lazy CUDA library errors (e.g., libcublas.so.12 on CUDA 13)
                segs, _ = model.transcribe(
                    np.zeros(1600, dtype=np.float32),
                    language=self.language,
                    vad_filter=False,
                    beam_size=1,
                )
                for _ in segs:
                    pass
                self._model = model
                self._available = True
                self.active_device = f"{dev}:{ctype}"
                return True
            except Exception as exc:
                print(f"[LocalWhisperSTT] Failed init/warmup ({dev}/{ctype}): {exc}")

        self._model = None
        self._available = False
        self.active_device = "unavailable"
        return False

    def transcribe_chunk(
        self,
        pcm_float32: np.ndarray,
        ts: float,
        sop: SOPGraph | None = None,
        current_step: SOPStep | None = None,
    ) -> VoiceEvent | None:
        if not self._ensure_model() or self._model is None:
            return None
        t0 = time.perf_counter()
        segments, _ = self._model.transcribe(
            pcm_float32,
            language=self.language,
            vad_filter=self.vad_filter,
            initial_prompt=self._initial_prompt,
            beam_size=1,
            condition_on_previous_text=False,
            no_speech_threshold=0.6,
            compression_ratio_threshold=2.2,
        )
        text = " ".join(seg.text.strip() for seg in segments).strip()
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if not text:
            return None
        return self.parser.parse(text, ts=ts, sop=sop, current_step=current_step, stt_latency_ms=latency_ms)
