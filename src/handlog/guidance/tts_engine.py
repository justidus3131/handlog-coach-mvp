"""100% local Supertonic ONNX TTS engine with Korean electronics/lab pronunciation normalizer."""

from __future__ import annotations

import io
import re
import threading
import time
import wave
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

# Korean technical/electronics/lab pronunciation dictionary.
# Applied ONLY to TTS input — on-screen captions remain clean ("LED", "GND", "D13").
_ASCII_TOKEN_REPLACEMENTS: list[tuple[re.Pattern[str], str]] = [
    # Multi-token / compound terms first
    (re.compile(r"(?<![A-Za-z])Wi-?Fi(?![A-Za-z])", re.IGNORECASE), "와이파이"),
    (re.compile(r"(?<![A-Za-z0-9])HC-?SR04(?![A-Za-z0-9])", re.IGNORECASE), "초음파 센서"),
    (re.compile(r"(?<![A-Za-z0-9])3\.3V(?![A-Za-z0-9])", re.IGNORECASE), "삼점삼 볼트"),
    (re.compile(r"(?<![A-Za-z0-9])3V3(?![A-Za-z0-9])", re.IGNORECASE), "삼점삼 볼트"),
    (re.compile(r"(?<![A-Za-z0-9])5V(?![A-Za-z0-9])", re.IGNORECASE), "오 볼트"),
    # Core electronics & HandLog acronyms (ASCII lookaround so "LED를", "GND핀" match cleanly!)
    (re.compile(r"(?<![A-Za-z])LED(?![A-Za-z])", re.IGNORECASE), "엘이디"),
    (re.compile(r"(?<![A-Za-z])RGB(?![A-Za-z])", re.IGNORECASE), "알지비"),
    (re.compile(r"(?<![A-Za-z])GND(?![A-Za-z])", re.IGNORECASE), "그라운드"),
    (re.compile(r"(?<![A-Za-z])VCC(?![A-Za-z])", re.IGNORECASE), "브이씨씨"),
    (re.compile(r"(?<![A-Za-z])VIN(?![A-Za-z])", re.IGNORECASE), "브이인"),
    (re.compile(r"(?<![A-Za-z])USB(?![A-Za-z])", re.IGNORECASE), "유에스비"),
    (re.compile(r"(?<![A-Za-z])UNO(?![A-Za-z])", re.IGNORECASE), "우노"),
    (re.compile(r"(?<![A-Za-z])PCB(?![A-Za-z])", re.IGNORECASE), "피씨비"),
    (re.compile(r"(?<![A-Za-z])PWM(?![A-Za-z])", re.IGNORECASE), "피더블유엠"),
    (re.compile(r"(?<![A-Za-z])GPIO(?![A-Za-z])", re.IGNORECASE), "지피아이오"),
    (re.compile(r"(?<![A-Za-z])SDA(?![A-Za-z])", re.IGNORECASE), "에스디에이"),
    (re.compile(r"(?<![A-Za-z])SCL(?![A-Za-z])", re.IGNORECASE), "에스씨엘"),
    (re.compile(r"(?<![A-Za-z])MCU(?![A-Za-z])", re.IGNORECASE), "엠씨유"),
    (re.compile(r"(?<![A-Za-z])VLM(?![A-Za-z])", re.IGNORECASE), "브이엘엠"),
    (re.compile(r"(?<![A-Za-z])SOP(?![A-Za-z])", re.IGNORECASE), "에스오피"),
    (re.compile(r"(?<![A-Za-z])ROI(?![A-Za-z])", re.IGNORECASE), "알오아이"),
    (re.compile(r"(?<![A-Za-z])MVP(?![A-Za-z])", re.IGNORECASE), "엠브이피"),
    (re.compile(r"(?<![A-Za-z])TTS(?![A-Za-z])", re.IGNORECASE), "티티에스"),
    (re.compile(r"(?<![A-Za-z])STT(?![A-Za-z])", re.IGNORECASE), "에스티티"),
    (re.compile(r"(?<![A-Za-z])FPS(?![A-Za-z])", re.IGNORECASE), "프레임"),
    (re.compile(r"(?<![A-Za-z])OK(?![A-Za-z])", re.IGNORECASE), "오케이"),
    # Units
    (re.compile(r"(?<=[0-9])\s*kΩ"), " 킬로옴"),
    (re.compile(r"(?<=[0-9])\s*Ω"), " 옴"),
    (re.compile(r"(?<=[0-9])\s*mA(?![A-Za-z])"), " 밀리암페어"),
    (re.compile(r"(?<=[0-9])\s*mL(?![A-Za-z])", re.IGNORECASE), " 밀리리터"),
    (re.compile(r"(?<=[0-9])\s*mg(?![A-Za-z])", re.IGNORECASE), " 밀리그램"),
    (re.compile(r"(?<=[0-9])\s*g(?![A-Za-z])"), " 그램"),
    (re.compile(r"(?<=[0-9])\s*℃"), " 도"),
    (re.compile(r"(?<=[0-9])\s*°C", re.IGNORECASE), " 도"),
]

# Arduino digital/analog pins: D13 -> "디 십삼", A0 -> "에이 영"
_PIN_D_RE = re.compile(r"(?<![A-Za-z0-9])D(\d{1,2})(?![A-Za-z0-9])")
_PIN_A_RE = re.compile(r"(?<![A-Za-z0-9])A(\d{1,2})(?![A-Za-z0-9])")
_SINO_NUMS = [
    "영", "일", "이", "삼", "사", "오", "육", "칠", "팔", "구",
    "십", "십일", "십이", "십삼", "십사", "십오", "십육", "십칠", "십팔", "십구", "이십",
]


def _pin_num_ko(num_str: str) -> str:
    n = int(num_str)
    if 0 <= n < len(_SINO_NUMS):
        return _SINO_NUMS[n]
    return num_str


# Strip UI emojis & status icons that confuse TTS prosody
_ICON_STRIP_RE = re.compile(r"[✓✔⚠🔒🔓🎯⚡🔍➜👍👎🎤🔴🟢🔵🟡✅❌⚙⏳🤖📌•]+")

# Polarity & arrow symbols
_SYMBOL_REPLACEMENTS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\(\s*\+\s*/\s*-\s*\)"), " 플러스 마이너스 "),
    (re.compile(r"\(\s*\+\s*극\s*\)"), " 플러스 극 "),
    (re.compile(r"\(\s*-\s*극\s*\)"), " 마이너스 극 "),
    (re.compile(r"\(\s*\+\s*\)"), " 플러스 "),
    (re.compile(r"\(\s*-\s*\)"), " 마이너스 "),
    (re.compile(r"\+극"), "플러스 극"),
    (re.compile(r"-극"), "마이너스 극"),
    (re.compile(r"\s*→\s*"), "에서 "),
    (re.compile(r"\s*↔\s*"), "와 "),
    (re.compile(r"\s*·\s*"), " "),
    (re.compile(r"(?<=\S)/(?=\S)"), " "),
]


def normalize_korean_tts_text(text: str) -> str:
    """Normalize electronics/lab acronyms and symbols into natural Korean spoken text."""
    s = (text or "").strip()
    if not s:
        return ""
    s = _ICON_STRIP_RE.sub(" ", s)
    for pat, repl in _SYMBOL_REPLACEMENTS:
        s = pat.sub(repl, s)
    s = _PIN_D_RE.sub(lambda m: f"디 {_pin_num_ko(m.group(1))}", s)
    s = _PIN_A_RE.sub(lambda m: f"에이 {_pin_num_ko(m.group(1))}", s)
    for pat, repl in _ASCII_TOKEN_REPLACEMENTS:
        s = pat.sub(repl, s)
    # Remove empty parentheses left over and collapse whitespace
    s = re.sub(r"\(\s*\)", "", s)
    s = re.sub(r"\s{2,}", " ", s).strip()
    return s


def _moving_avg(arr: np.ndarray, win: int) -> np.ndarray:
    """O(N) centered moving average using prefix sums (handles 44.1kHz audio in ~1ms)."""
    n = arr.size
    if n == 0 or win <= 1:
        return arr.copy()
    w = min(win, n)
    pad_l = w // 2
    pad_r = w - 1 - pad_l
    padded = np.pad(arr, (pad_l, pad_r), mode="edge")
    cs = np.empty(padded.size + 1, dtype=np.float64)
    cs[0] = 0.0
    np.cumsum(padded, dtype=np.float64, out=cs[1:])
    return ((cs[w:] - cs[:-w]) / float(w)).astype(np.float32)


def _polish_speech_audio(wav: np.ndarray, sample_rate: int) -> np.ndarray:
    """Eliminate Supertonic dead-air silence dips & level soft syllables cleanly."""
    a = np.asarray(wav, dtype=np.float32).reshape(-1)
    if a.size == 0:
        return a

    sr = max(8000, int(sample_rate))
    win = max(1, int(sr * 0.015))  # 15ms analysis frames
    n_frames = a.size // win

    if n_frames > 4:
        rms = np.sqrt(np.mean(a[: n_frames * win].reshape(n_frames, win) ** 2, axis=1))
        thresh = max(0.006, float(np.max(rms)) * 0.04)
        active = np.where(rms >= thresh)[0]
        if active.size > 0:
            # 1) Trim excessive leading/trailing silence (keep 35ms lead, 60ms tail)
            s_idx = max(0, int(active[0]) * win - int(sr * 0.035))
            e_idx = min(a.size, (int(active[-1]) + 1) * win + int(sr * 0.060))
            a = a[s_idx:e_idx]

        # 2) Clamp overly long internal silences (>165ms -> ~110ms) with 12ms smooth crossfade
        n_frames = a.size // win
        if n_frames > 12:
            rms = np.sqrt(np.mean(a[: n_frames * win].reshape(n_frames, win) ** 2, axis=1))
            quiet = rms < thresh
            trigger_frames = max(2, int(0.165 / 0.015))
            keep_half = max(1, int(0.055 / 0.015))
            xf = min(int(sr * 0.012), win)
            segs: list[np.ndarray] = []
            i = 0
            while i < n_frames:
                if not quiet[i]:
                    j = i
                    while j < n_frames and not quiet[j]:
                        j += 1
                    segs.append(a[i * win : j * win])
                    i = j
                else:
                    j = i
                    while j < n_frames and quiet[j]:
                        j += 1
                    run = j - i
                    if run > trigger_frames and i > 0 and j < n_frames:
                        segs.append(a[i * win : (i + keep_half) * win])
                        segs.append(a[(j - keep_half) * win : j * win])
                    else:
                        segs.append(a[i * win : j * win])
                    i = j
            if n_frames * win < a.size:
                segs.append(a[n_frames * win :])
            if len(segs) > 1:
                out = segs[0]
                for seg in segs[1:]:
                    if out.size > xf and seg.size > xf:
                        fade = np.linspace(0.0, 1.0, xf, dtype=np.float32)
                        blended = out[-xf:] * (1.0 - fade) + seg[:xf] * fade
                        out = np.concatenate([out[:-xf], blended, seg[xf:]])
                    else:
                        out = np.concatenate([out, seg])
                a = out

    # 3) Gentle slow-envelope RMS leveling so quiet mid-sentence syllables stay clear
    env = np.sqrt(_moving_avg(a * a, max(1, int(sr * 0.12))) + 1e-8)
    target_rms = 0.095
    desired_gain = np.where(env > 0.008, np.clip((target_rms / env) ** 0.45, 0.7, 2.4), 1.0).astype(np.float32)
    smooth_gain = _moving_avg(desired_gain, max(1, int(sr * 0.08)))
    a = a * smooth_gain

    peak = float(np.max(np.abs(a))) if a.size else 0.0
    if peak > 1e-4:
        a = np.tanh(a / max(peak, 0.35) * 1.15) * 0.88
    return a.astype(np.float32)


def _pcm16_wav_bytes(wav: np.ndarray, sample_rate: int) -> tuple[bytes, int]:
    """Polish speech audio, downsample 44.1kHz -> 22.05kHz (2x smaller HTTP transfer), and encode PCM-16 WAV."""
    arr = _polish_speech_audio(wav, sample_rate)
    out_sr = int(sample_rate)
    if arr.size == 0:
        return b"", out_sr
    if out_sr >= 40000 and arr.size >= 4:
        even_len = (arr.size // 2) * 2
        arr = 0.5 * (arr[0:even_len:2] + arr[1:even_len:2])
        out_sr = out_sr // 2
    peak = float(np.max(np.abs(arr)))
    if peak > 1.0:
        arr = arr / peak
    pcm16 = np.clip(arr * 32767.0, -32768.0, 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(out_sr)
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue(), out_sr


@dataclass
class TTSSynthesisResult:
    wav_bytes: bytes
    sample_rate: int
    spoken_text: str
    voice: str
    latency_ms: float
    cached: bool = False


class SupertonicLocalTTS:
    """Thread-safe 100% local Supertonic-3 ONNX TTS engine (CPU, 0 VRAM, LRU-cached)."""

    SUPPORTED_VOICES = ("F1", "F2", "F3", "F4", "F5", "M1", "M2", "M3", "M4", "M5")

    def __init__(
        self,
        model: str = "supertonic-3",
        default_voice: str = "F1",
        total_steps: int = 5,
        default_speed: float = 1.28,
        model_dir: str | Path | None = None,
        auto_download: bool = False,
        cache_size: int = 128,
    ) -> None:
        self.model_name = model
        self.default_voice = default_voice if default_voice in self.SUPPORTED_VOICES else "F1"
        self.total_steps = max(4, min(12, int(total_steps)))
        self.default_speed = float(default_speed)
        self.model_dir = Path(model_dir) if model_dir else None
        self.auto_download = auto_download
        self.cache_size = max(16, int(cache_size))

        self._lock = threading.Lock()
        self._tts: Any | None = None
        self._styles: dict[str, Any] = {}
        self._cache: OrderedDict[tuple[str, str, float], tuple[bytes, int]] = OrderedDict()
        self._load_error: str | None = None

    def _ensure_loaded(self) -> bool:
        if self._tts is not None:
            return True
        if self._load_error is not None:
            return False
        try:
            from supertonic import TTS

            kwargs: dict[str, Any] = {
                "model": self.model_name,
                "auto_download": self.auto_download,
            }
            if self.model_dir is not None:
                kwargs["model_dir"] = self.model_dir
            self._tts = TTS(**kwargs)
            return True
        except Exception as exc:
            self._load_error = str(exc)
            print(f"[SupertonicLocalTTS] Unavailable (browser TTS fallback will be used): {exc}")
            return False

    def preload(self) -> bool:
        """Warm up local ONNX models & default voice style at startup (0 network when cached)."""
        with self._lock:
            if not self._ensure_loaded():
                return False
            try:
                self._get_style_locked(self.default_voice)
                return True
            except Exception as exc:
                self._load_error = str(exc)
                return False

    def _get_style_locked(self, voice_name: str) -> Any:
        v = voice_name if voice_name in self.SUPPORTED_VOICES else self.default_voice
        if v not in self._styles:
            assert self._tts is not None
            self._styles[v] = self._tts.get_voice_style(v)
        return self._styles[v]

    @property
    def status(self) -> dict[str, Any]:
        return {
            "engine": "supertonic-3",
            "local_only": not self.auto_download,
            "loaded": self._tts is not None,
            "error": self._load_error,
            "default_voice": self.default_voice,
            "voices": list(self.SUPPORTED_VOICES),
            "cache_entries": len(self._cache),
        }

    def prewarm_texts(
        self,
        texts: list[str],
        voice: str | None = None,
        speed: float | None = None,
    ) -> int:
        """Pre-synthesize and cache fixed SOP phrases in background for instant ~0ms playback."""
        warmed = 0
        for raw in texts:
            s = (raw or "").strip()
            if not s:
                continue
            try:
                res = self.synthesize(s, voice=voice, speed=speed)
                if not res.cached:
                    warmed += 1
            except Exception:
                break
        return warmed

    def synthesize(
        self,
        text: str,
        voice: str | None = None,
        speed: float | None = None,
    ) -> TTSSynthesisResult:
        """Normalize Korean text and synthesize PCM-16 WAV bytes locally on CPU."""
        spoken = normalize_korean_tts_text(text)
        if not spoken:
            raise ValueError("Empty text after TTS normalization")

        v = voice if (voice and voice in self.SUPPORTED_VOICES) else self.default_voice
        spd = round(max(0.75, min(1.6, float(speed if speed is not None else self.default_speed))), 2)
        cache_key = (spoken, v, spd)

        t0 = time.perf_counter()
        with self._lock:
            cached = self._cache.get(cache_key)
            if cached is not None:
                self._cache.move_to_end(cache_key)
                wav_bytes, sr = cached
                return TTSSynthesisResult(
                    wav_bytes=wav_bytes,
                    sample_rate=sr,
                    spoken_text=spoken,
                    voice=v,
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                    cached=True,
                )

            if not self._ensure_loaded() or self._tts is None:
                raise RuntimeError(self._load_error or "Supertonic TTS model not loaded")

            style = self._get_style_locked(v)
            wav, _dur = self._tts.synthesize(
                text=spoken,
                voice_style=style,
                total_steps=self.total_steps,
                speed=spd,
                silence_duration=0.10,
                lang="ko",
                verbose=False,
            )
            raw_sr = int(getattr(self._tts, "sample_rate", 44100))
            wav_bytes, sr = _pcm16_wav_bytes(wav, raw_sr)

            self._cache[cache_key] = (wav_bytes, sr)
            if len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)

        return TTSSynthesisResult(
            wav_bytes=wav_bytes,
            sample_rate=sr,
            spoken_text=spoken,
            voice=v,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
            cached=False,
        )
