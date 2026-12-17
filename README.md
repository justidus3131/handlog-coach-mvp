# HandLog Coach MVP

100% 로컬(외부 미디어·텍스트 전송 `0 byte`) 환경에서 선언형 SOP만으로 학습 없이 동작하는 **실시간 1인칭 AR 작업 코파일럿 및 자동 실험노트 엔진**입니다.

## 핵심 아키텍처 (Unified 2-Tier)

| 계층 | 모델 / 구성 | 역할 | 실측 성능 (RTX PRO 5000 48GB) |
|---|---|---|---|
| **Tier 1 (실시간 AR 추적)** | `SAM 2.1 Tiny` (`sam2.1_t.pt`, 1024px) + OpenCV KLT<br>*(폴백: `YOLOE-11s-seg` Visual Prompt)* | 물체별 독립 슬롯 메모리 기반 픽셀 밀착 AR 폴리곤 윤곽 추적 + 모션 정지 트리거 | p50 **25.0 ms (40.0 FPS)**, 추가 VRAM 520 MiB |
| **Tier 2 (고수준 판정 · Q&A)** | `nvidia/Qwen3.6-35B-A3B-NVFP4` (로컬 `vLLM`) | 2D 목표 탐색, 자동 확대 크롭(Auto-Zoom) 기반 세부 체크리스트(`sub_checks`) 판정, 근거 Q&A | p50 **434 ms** / p95 **620 ms** (VRAM 20.4 GiB) |
| **로컬 음성 (STT / TTS)** | `faster-whisper` (STT) + `Supertonic-3` ONNX (TTS) | 한국어 수치·완료·질문 의도 파싱, 전자/실험 발음사전, 사전 캐싱(`cached=1`) 기반 음성 코칭 | TTS 미캐시 **381 ms** (CPU 0 VRAM), 단계 전환 캐시 히트 즉시 응답 |
| **기록 · 프라이버시 감사** | `PrivacyGuard` + `NotebookExporter` | 외부 전송 원천 차단(`0 byte` 감사 로그 `audit.json`), `notebook.md`·`notebook.xlsx` 자동 생성 | 85/85 세션 · 1,123건 요청 전수 **외부 전송 `0 byte`** |

---

## 디렉터리 구조 (소스 코드)

```text
├── configs/                  # 기본 설정 및 티어별 프로파일 (unified, hub, phone, upper)
├── data/sops/                # 선언형 JSON SOP 절차 정의 7종
├── scripts/                  # 로컬 vLLM 서버 실행 스크립트, 호환 심, 벤치마크 도구
├── src/handlog/
│   ├── app.py                # FastAPI 서버 및 이중 WebSocket (/ws/ingest, /ws/dashboard)
│   ├── core/                 # 파이프라인, 스키마, 이벤트 버스, PrivacyGuard
│   ├── perception/           # SAM 2.1 추적기, YOLOE 폴백, 통합 모션/KLT, STT 파서
│   ├── tracker/              # Viterbi SOP 단계 추적기, 에스컬레이션 제어
│   ├── vlm/                  # 로컬 OpenAI-호환 VLM 어댑터, 경계 검증, 음성 Q&A
│   ├── guidance/             # 가이딩 엔진/정책, Supertonic-3 로컬 TTS + 발음사전
│   ├── sop/                  # SOP 저장소 및 변환기
│   └── addons/               # 실험노트(.md/.xlsx) 내보내기, 실행 비교(diff), 키프레임
├── tests/                    # 단위·통합 회귀 테스트 6개 스위트 (66 tests)
└── web/                      # 스마트 글래스 풀스크린 AR HUD, /phone, /sop, /review UI
```

---

## 빠른 실행

### 1. 의존성 설치 및 테스트 검증
```bash
uv sync --extra all
uv run --no-sync pytest -q
# 66 passed
```

### 2. 로컬 Tier 2 VLM 서버 실행 (`:8001`)
```bash
# Qwen3.6-35B-A3B-NVFP4 (로컬 체크포인트 경로 지정)
bash scripts/vllm_qwen36_server.sh /path/to/Qwen3.6-35B-A3B-NVFP4 8001 0.78
```

### 3. HandLog Coach 웹 서버 실행 (`:8000`)
```bash
uv run uvicorn handlog.app:create_app --factory --host 0.0.0.0 --port 8000
```

- 메인 AR 코치 워크벤치: `http://localhost:8000`
- 원격 1인칭 스마트폰 카메라 송신: `http://localhost:8000/phone`
- SOP 변환·검토: `http://localhost:8000/sop`
- 사후 실험노트 검토·내보내기: `http://localhost:8000/review`
