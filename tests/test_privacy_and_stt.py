"""Unit tests for PrivacyGuard (0-byte external media proof) and KoreanRuleParser (>=95% accuracy)."""

from __future__ import annotations

import pytest

from handlog.core.privacy_guard import PrivacyGuard, PrivacyViolationError, is_local_or_private_host
from handlog.core.schemas import VoiceIntent
from handlog.perception.stt_parser import KoreanRuleParser, normalize_korean_numbers
from handlog.sop.converter import create_sample_wetlab_sop


def test_privacy_guard_blocks_external_media_and_proves_zero_bytes(tmp_path) -> None:
    guard = PrivacyGuard(allow_external_media=False, allow_external_text=False)

    # Local hub calls succeed
    rec_local = guard.check_and_record("http://127.0.0.1:11434/v1/chat/completions", "IMAGE", 120_000)
    assert rec_local.is_local is True
    assert rec_local.blocked is False

    rec_lan = guard.check_and_record("http://192.168.1.50:8001/v1/chat/completions", "IMAGE", 80_000)
    assert rec_lan.is_local is True
    assert rec_lan.blocked is False

    # External commercial API calls MUST be blocked for IMAGE, AUDIO, VIDEO, and TEXT (when disallowed)
    for ptype in ("IMAGE", "VIDEO", "AUDIO", "TEXT"):
        with pytest.raises(PrivacyViolationError):
            guard.check_and_record("https://api.openai.com/v1/chat/completions", ptype, 50_000)

    summary = guard.summary()
    assert summary["external_media_bytes"] == 0
    assert summary["external_text_bytes"] == 0
    assert summary["local_bytes"] == 200_000
    assert summary["blocked_attempts"] == 4
    assert summary["zero_external_media_verified"] is True

    audit_file = guard.export_audit(tmp_path / "audit.json")
    assert audit_file.exists()


def test_private_host_detection() -> None:
    assert is_local_or_private_host("localhost") is True
    assert is_local_or_private_host("127.0.0.1") is True
    assert is_local_or_private_host("10.0.0.15") is True
    assert is_local_or_private_host("192.168.0.10") is True
    assert is_local_or_private_host("api.openai.com") is False
    assert is_local_or_private_host("8.8.8.8") is False


@pytest.mark.parametrize(
    "utterance,expected_val,expected_unit",
    [
        ("0.48g", 0.48, "g"),
        ("0.52 그램", 0.52, "g"),
        ("영점 사팔 그램", 0.48, "g"),
        ("시약 A 영점 오이 그램 넣었어요", 0.52, "g"),
        ("일점 오 밀리리터", 1.5, "mL"),
        ("증류수 10mL 분주", 10.0, "mL"),
        ("오백 알피엠", 500.0, "rpm"),
        ("60도", 60.0, "°C"),
        ("육십 도", 60.0, "°C"),
        ("이십오 도씨", 25.0, "°C"),
        ("250 mg", 250.0, "mg"),
        ("1.2 bar", 1.2, "bar"),
        ("0.5 ppm", 0.5, "ppm"),
        ("100 uL", 100.0, "uL"),
        ("영하 20도", -20.0, "°C"),
        ("영하 이십 도", -20.0, "°C"),
        ("마이너스 15.5 도", -15.5, "°C"),
        ("다섯 밀리리터", 5.0, "mL"),
        ("세 분", 3.0, "min"),
        ("열 밀리리터 분주했어요", 10.0, "mL"),
        ("질량 영점 사팔", 0.48, "g"),
        ("온도 육십", 60.0, "°C"),
        ("속도 오백", 500.0, "rpm"),
        ("투입량 0.51", 0.51, "g"),
        ("산소 농도 0.3 ppm", 0.3, "ppm"),
        ("0.1 몰농도", 0.1, "M"),
        ("101.3 kPa", 101.3, "kPa"),
    ],
)
def test_korean_numeric_rule_parser_accuracy(utterance: str, expected_val: float, expected_unit: str) -> None:
    sop = create_sample_wetlab_sop()
    parser = KoreanRuleParser()
    evt = parser.parse(utterance, ts=10.0, sop=sop, current_step=sop.steps[0])
    assert evt.intent == VoiceIntent.METRIC, f"Failed on {utterance} (norm={normalize_korean_numbers(utterance)})"
    assert evt.metric_value == pytest.approx(expected_val, rel=1e-4)
    assert evt.metric_unit == expected_unit


def test_vad_endpointing_buffer_segments_speech_and_drops_short_knocks() -> None:
    import numpy as np
    from handlog.ingest.audio_source import PCMChunkBuffer

    buf = PCMChunkBuffer(sample_rate=16000, energy_threshold=0.015, silence_hangover_sec=0.5, min_speech_sec=0.3)
    silence = np.zeros(1600, dtype=np.float32)  # 100ms
    voiced = np.full(1600, 0.08, dtype=np.float32)  # 100ms loud speech

    # 1) Short 100ms bench knock followed by silence -> must be dropped!
    assert buf.push_float32(silence, 0.1) is None
    assert buf.push_float32(voiced, 0.2) is None
    for i in range(6):
        assert buf.push_float32(silence, 0.3 + i * 0.1) is None

    # 2) Real 500ms utterance followed by 500ms silence -> emits 1 complete chunk with pre-roll!
    for i in range(5):
        assert buf.push_float32(voiced, 1.0 + i * 0.1) is None
    chunk = None
    for i in range(6):
        out = buf.push_float32(silence, 1.5 + i * 0.1)
        if out is not None:
            chunk = out
            break
    assert chunk is not None
    assert len(chunk.pcm_float32) >= int(16000 * 0.8)  # pre-roll + speech + hangover


def test_korean_intent_routing() -> None:
    sop = create_sample_wetlab_sop()
    parser = KoreanRuleParser()

    assert parser.parse("이거 왜 해?", ts=1.0, sop=sop, current_step=sop.steps[0]).intent == VoiceIntent.QUESTION
    assert parser.parse("지난번엔 몇 그램 넣었어", ts=1.0, sop=sop, current_step=sop.steps[0]).intent == VoiceIntent.QUESTION
    assert parser.parse("메모: 침전이 조금 생김", ts=1.0, sop=sop).intent == VoiceIntent.MEMO
    assert parser.parse("네 바꿨어요", ts=1.0, sop=sop).intent == VoiceIntent.CONFIRM_YES
    assert parser.parse("아니요 실수예요", ts=1.0, sop=sop).intent == VoiceIntent.CONFIRM_NO
    assert parser.parse("다음 단계", ts=1.0, sop=sop).intent == VoiceIntent.NEXT_STEP
    assert parser.parse("한 번 분주해 볼게요", ts=1.0, sop=sop).intent != VoiceIntent.METRIC
    evt_done = parser.parse("정량 끝났어요", ts=1.0, sop=sop)
    assert evt_done.intent == VoiceIntent.STEP_DONE
    assert evt_done.step_hint == "step_1"
