"""TTS 래퍼 — Google Cloud TTS → edge-tts → gTTS 순으로 폴백.

우선순위:
    1. Google Cloud TTS (인증·네트워크가 가능하면)  — 품질 최상
    2. edge-tts (무료·무인증, 인터넷 필요)            — 폴백
    3. gTTS (Google Translate TTS, 무료·인터넷 필요)  — 최후 폴백
    (프런트엔드는 위가 모두 실패하면 브라우저 기본 TTS로 한 번 더 폴백한다.)

호출부(analyze.py 등)는 `generate_tts(text, cache_dir, speed, filename) -> Path`
시그니처와 16kHz mono PCM16 WAV 반환 규약을 그대로 사용한다. 세 엔진 모두 동일
포맷으로 캐시에 기록하므로 다운스트림(파셀마우스 F0 추출, 프런트 재생) 변경이 없다.

Google 인증 (가능할 때만):
    gcloud auth application-default login
    또는  export GOOGLE_APPLICATION_CREDENTIALS=/path/to/service-account.json
인증이 없으면 조용히 edge-tts → gTTS로 폴백한다.

의존성:
    google-cloud-texttospeech (선택) — Google Cloud 합성
    edge-tts                          — 2순위 합성 (mp3)
    gtts                              — 3순위 합성 (mp3)
    librosa / soundfile               — mp3 디코딩 + PCM16 WAV 기록
"""
from __future__ import annotations

import asyncio
import concurrent.futures
import hashlib
import logging
from pathlib import Path

import librosa
import soundfile as sf

SAMPLE_RATE = 16000
_GOOGLE_VOICE = "ko-KR-Neural2-A"   # Neural2 > Wavenet > Standard
_EDGE_VOICE = "ko-KR-SunHiNeural"   # 여성. 남성은 ko-KR-InJoonNeural

log = logging.getLogger(__name__)


def _speed_to_edge_rate(speed: float) -> str:
    """발화 속도 배율(1.0=기본) → edge-tts rate 문자열("+0%", "-10%" 등)."""
    return f"{round((speed - 1.0) * 100):+d}%"


def _synthesize_google(text: str, voice: str, speed: float, out_path: Path) -> None:
    """Google Cloud TTS → 16kHz mono PCM16 WAV. 인증/네트워크 실패 시 예외를 던진다."""
    from google.cloud import texttospeech

    client = texttospeech.TextToSpeechClient()
    response = client.synthesize_speech(
        input=texttospeech.SynthesisInput(text=text),
        voice=texttospeech.VoiceSelectionParams(language_code="ko-KR", name=voice),
        audio_config=texttospeech.AudioConfig(
            audio_encoding=texttospeech.AudioEncoding.LINEAR16,
            sample_rate_hertz=SAMPLE_RATE,
            speaking_rate=speed,
        ),
    )
    # LINEAR16 + sample_rate_hertz → 16kHz mono WAV(헤더 포함) 바이트.
    out_path.write_bytes(response.audio_content)


def _synthesize_edge(text: str, voice: str, speed: float, out_path: Path) -> None:
    """edge-tts(mp3) → 16kHz mono PCM16 WAV. 동기/실행 중 이벤트 루프 양쪽에서
    안전하도록 항상 별도 스레드에서 새 이벤트 루프로 실행한다."""
    import edge_tts

    mp3_path = out_path.with_suffix(".mp3")

    async def _go() -> None:
        communicate = edge_tts.Communicate(text, voice, rate=_speed_to_edge_rate(speed))
        await communicate.save(str(mp3_path))

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            executor.submit(lambda: asyncio.run(_go())).result()
        audio, _ = librosa.load(str(mp3_path), sr=SAMPLE_RATE, mono=True)
        sf.write(str(out_path), audio, SAMPLE_RATE, subtype="PCM_16")
    finally:
        mp3_path.unlink(missing_ok=True)


def _synthesize_gtts(text: str, speed: float, out_path: Path) -> None:
    """gTTS(mp3) → 16kHz mono PCM16 WAV. gTTS는 slow on/off만 지원하므로
    speed<1.0이면 느린 발화로 합성한다."""
    from gtts import gTTS

    mp3_path = out_path.with_suffix(".mp3")
    try:
        gTTS(text=text, lang="ko", slow=(speed < 1.0)).save(str(mp3_path))
        audio, _ = librosa.load(str(mp3_path), sr=SAMPLE_RATE, mono=True)
        sf.write(str(out_path), audio, SAMPLE_RATE, subtype="PCM_16")
    finally:
        mp3_path.unlink(missing_ok=True)


def generate_tts(
    text: str,
    cache_dir: str | Path,
    speed: float = 1.0,
    filename: str | None = None,
) -> Path:
    """텍스트 → WAV(16kHz mono PCM16). 동일 (text, speed)는 캐시 파일 반환.

    Google Cloud TTS를 먼저 시도하고, 어떤 이유로든 실패하면(미인증·네트워크·
    쿼터 등) edge-tts로 폴백한다.

    Args:
        text: 합성할 한국어 텍스트
        cache_dir: WAV 캐시 저장 디렉토리
        speed: 발화 속도 배율 (1.0 = 기본)
        filename: 명시하면 그 이름으로 저장. None이면 해시 키.

    Returns:
        WAV 파일 경로 (16kHz mono PCM16)
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    if filename:
        cache_path = cache_dir / filename
    else:
        key = hashlib.sha256(f"{text}:{speed}".encode()).hexdigest()[:16]
        cache_path = cache_dir / f"{key}.wav"

    if cache_path.exists() and cache_path.stat().st_size > 0:
        return cache_path

    # 1순위: Google Cloud TTS
    try:
        _synthesize_google(text, _GOOGLE_VOICE, speed, cache_path)
        if cache_path.exists() and cache_path.stat().st_size > 0:
            return cache_path
    except Exception as exc:  # 미인증/네트워크/쿼터 등 — 조용히 폴백
        log.warning("Google Cloud TTS unavailable (%s); falling back to edge-tts", exc)
        cache_path.unlink(missing_ok=True)

    # 2순위: edge-tts
    try:
        _synthesize_edge(text, _EDGE_VOICE, speed, cache_path)
        if cache_path.exists() and cache_path.stat().st_size > 0:
            return cache_path
    except Exception as exc:  # 네트워크 등 — gTTS로 폴백
        log.warning("edge-tts unavailable (%s); falling back to gTTS", exc)
        cache_path.unlink(missing_ok=True)

    # 3순위: gTTS
    _synthesize_gtts(text, speed, cache_path)
    return cache_path
