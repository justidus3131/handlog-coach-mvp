"""Audio ingestion: VAD endpointing 16kHz PCM segmenter and offline WAV replay."""

from __future__ import annotations

import wave
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np


@dataclass
class AudioChunk:
    ts: float
    sample_rate: int
    pcm_float32: np.ndarray  # mono float32 in [-1.0, 1.0]


class PCMChunkBuffer:
    """Energy-based VAD endpointing buffer for 16kHz mono int16 PCM streams.

    Avoids mid-word cuts by keeping a 0.35s pre-roll, detecting speech onset,
    and emitting a complete utterance after `silence_hangover_sec` of silence
    (or at `max_utterance_sec`). Ultra-short bench knocks (< `min_speech_sec`)
    are dropped before reaching Whisper.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        chunk_sec: float = 2.0,
        energy_threshold: float = 0.012,
        silence_hangover_sec: float = 0.65,
        min_speech_sec: float = 0.25,
        max_utterance_sec: float = 6.0,
        pre_roll_sec: float = 0.35,
    ) -> None:
        self.sample_rate = sample_rate
        self.chunk_sec = chunk_sec
        self.energy_threshold = energy_threshold
        self.silence_hangover_samples = int(sample_rate * silence_hangover_sec)
        self.min_speech_samples = int(sample_rate * min_speech_sec)
        self.max_utterance_samples = int(sample_rate * max_utterance_sec)
        self._frame_len = max(160, int(sample_rate * 0.1))  # 100ms VAD sub-frames
        self._pre_roll: deque[np.ndarray] = deque(maxlen=max(1, int(round(pre_roll_sec / 0.1))))

        self._residual = np.zeros(0, dtype=np.float32)
        self._in_speech = False
        self._speech_frames: list[np.ndarray] = []
        self._speech_samples = 0
        self._voiced_samples = 0
        self._silence_samples = 0

    def push_int16_bytes(self, pcm_bytes: bytes, ts: float) -> AudioChunk | None:
        if not pcm_bytes:
            return None
        arr = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        return self.push_float32(arr, ts)

    def push_float32(self, samples: np.ndarray, ts: float) -> AudioChunk | None:
        if samples.size == 0:
            return None
        buf = np.concatenate([self._residual, samples.astype(np.float32, copy=False)])
        offset = 0
        emitted: AudioChunk | None = None

        while offset + self._frame_len <= len(buf):
            frame = buf[offset : offset + self._frame_len]
            offset += self._frame_len
            rms = float(np.sqrt(np.mean(frame * frame)))
            is_voiced = rms >= self.energy_threshold

            if not self._in_speech:
                if is_voiced:
                    self._in_speech = True
                    self._speech_frames = list(self._pre_roll) + [frame]
                    self._speech_samples = sum(len(f) for f in self._speech_frames)
                    self._voiced_samples = len(frame)
                    self._silence_samples = 0
                    self._pre_roll.clear()
                else:
                    self._pre_roll.append(frame)
            else:
                self._speech_frames.append(frame)
                self._speech_samples += len(frame)
                if is_voiced:
                    self._voiced_samples += len(frame)
                    self._silence_samples = 0
                else:
                    self._silence_samples += len(frame)

                if (
                    self._silence_samples >= self.silence_hangover_samples
                    or self._speech_samples >= self.max_utterance_samples
                ):
                    cand = self._finalize_utterance(ts)
                    if cand is not None:
                        emitted = cand

        self._residual = buf[offset:]
        return emitted

    def _finalize_utterance(self, ts: float) -> AudioChunk | None:
        if not self._speech_frames:
            self._reset_speech()
            return None
        voiced = self._voiced_samples
        joined = np.concatenate(self._speech_frames)
        self._reset_speech()
        if voiced < self.min_speech_samples:
            return None
        return AudioChunk(ts=ts, sample_rate=self.sample_rate, pcm_float32=joined)

    def _reset_speech(self) -> None:
        self._in_speech = False
        self._speech_frames = []
        self._speech_samples = 0
        self._voiced_samples = 0
        self._silence_samples = 0

    def flush(self, ts: float) -> AudioChunk | None:
        if self._in_speech and self._speech_frames:
            return self._finalize_utterance(ts)
        return None


class FileAudioSource:
    """Reads a 16kHz mono WAV file using VAD endpointing aligned to timestamps."""

    def __init__(self, wav_path: str | Path, chunk_sec: float = 2.0, use_vad: bool = True) -> None:
        self.wav_path = Path(wav_path)
        self.chunk_sec = chunk_sec
        self.use_vad = use_vad
        if not self.wav_path.exists():
            raise FileNotFoundError(f"WAV file not found: {self.wav_path}")

    def chunks(self) -> Iterator[AudioChunk]:
        with wave.open(str(self.wav_path), "rb") as wf:
            sr = wf.getframerate()
            channels = wf.getnchannels()
            if not self.use_vad:
                frames_per_chunk = max(1, int(sr * self.chunk_sec))
                cursor_frames = 0
                while True:
                    raw = wf.readframes(frames_per_chunk)
                    if not raw:
                        break
                    pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
                    if channels > 1:
                        pcm = pcm.reshape(-1, channels).mean(axis=1)
                    ts = cursor_frames / float(sr)
                    yield AudioChunk(ts=ts, sample_rate=sr, pcm_float32=pcm)
                    cursor_frames += len(pcm)
                return

            vad = PCMChunkBuffer(sample_rate=sr)
            step_frames = max(160, int(sr * 0.2))
            cursor_frames = 0
            while True:
                raw = wf.readframes(step_frames)
                if not raw:
                    break
                pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
                if channels > 1:
                    pcm = pcm.reshape(-1, channels).mean(axis=1)
                cursor_frames += len(pcm)
                out = vad.push_float32(pcm, ts=cursor_frames / float(sr))
                if out is not None:
                    yield out
            tail = vad.flush(ts=cursor_frames / float(sr))
            if tail is not None:
                yield tail
