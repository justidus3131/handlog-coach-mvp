"""Tests for 100% local Supertonic TTS engine, Korean pronunciation dictionary, and /api/tts endpoint."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from handlog.app import create_app
from handlog.guidance.tts_engine import SupertonicLocalTTS, _polish_speech_audio, normalize_korean_tts_text


def test_polish_speech_trims_dead_air_and_clamps_mid_silence() -> None:
    import numpy as np

    sr = 16000
    tone = (0.12 * np.sin(2.0 * np.pi * 440.0 * np.arange(int(sr * 0.4)) / sr)).astype(np.float32)
    lead_sil = np.zeros(int(sr * 0.5), dtype=np.float32)
    mid_sil = np.zeros(int(sr * 0.6), dtype=np.float32)
    tail_sil = np.zeros(int(sr * 0.5), dtype=np.float32)
    raw = np.concatenate([lead_sil, tone, mid_sil, tone, tail_sil])  # 2.4s total

    polished = _polish_speech_audio(raw, sr)
    # 0.8s speech + ~0.10s lead/tail + ~0.11s clamped mid pause -> well under 1.3s!
    assert polished.size / sr < 1.35
    assert polished.size / sr > 0.85
    assert float(np.max(np.abs(polished))) <= 0.95


def test_korean_tts_pronunciation_dictionary() -> None:
    assert "엘이디" in normalize_korean_tts_text("녹색 LED를 브레드보드에 꽂아 주세요.")
    assert "LED" not in normalize_korean_tts_text("녹색 LED를 브레드보드에 꽂아 주세요.")
    # Must NOT mangle English words containing "led" (e.g. "enabled")
    assert "enabled" in normalize_korean_tts_text("enabled 상태")

    gnd_out = normalize_korean_tts_text("GND 점퍼선 연결 (아두이노 GND → LED 짧은 다리)")
    assert "그라운드" in gnd_out
    assert "엘이디" in gnd_out
    assert "→" not in gnd_out

    d13_out = normalize_korean_tts_text("아두이노 D13 핀과 LED 긴 다리(+극) 행을 연결")
    assert "디 십삼" in d13_out
    assert "플러스 극" in d13_out

    misc_out = normalize_korean_tts_text("✓ 220Ω 저항, 5V/3.3V USB, VLM 점검 완료")
    assert "220 옴" in misc_out
    assert "오 볼트" in misc_out
    assert "삼점삼 볼트" in misc_out
    assert "유에스비" in misc_out
    assert "브이엘엠" in misc_out
    assert "✓" not in misc_out


def test_supertonic_local_tts_api_and_cache(tmp_path: Path) -> None:
    app = create_app(data_dir=tmp_path)
    client = TestClient(app)

    st = client.get("/api/tts/status")
    assert st.status_code == 200
    body = st.json()
    assert body["engine"] == "supertonic-3"
    assert body["local_only"] is True

    # Empty text rejected
    bad = client.post("/api/tts", json={"text": "   "})
    assert bad.status_code == 400

    # Local offline synthesis returns valid RIFF/WAVE audio and caches on second call
    r1 = client.post("/api/tts", json={"text": "녹색 LED를 꽂아 주세요.", "voice": "F1", "speed": 1.08})
    assert r1.status_code == 200
    assert r1.headers["content-type"].startswith("audio/wav")
    assert r1.content[:4] == b"RIFF"
    assert r1.content[8:12] == b"WAVE"
    assert len(r1.content) > 10000

    r2 = client.post("/api/tts", json={"text": "녹색 LED를 꽂아 주세요.", "voice": "F1", "speed": 1.08})
    assert r2.status_code == 200
    assert r2.headers.get("x-tts-cached") == "1"
    assert r2.content == r1.content
