"""듣기 예시용 TTS 엔드포인트.

GET /tts?text=...&speed=... → 16kHz mono WAV 오디오.
core.generate_tts가 Google Cloud TTS를 우선 시도하고 실패 시 edge-tts로
폴백한다. 프런트엔드는 이 오디오 재생이 실패하면 브라우저 기본 TTS로
한 번 더 폴백한다.
"""
import logging
from pathlib import Path

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse

from core.tts import generate_tts

router = APIRouter()
log = logging.getLogger(__name__)

# 억양 분석(native 기준음)과 동일한 캐시를 공유 → 같은 문장은 재합성하지 않음.
_CACHE_DIR = Path("artifacts/tts_cache")


@router.get("/tts")
def tts(
    text: str = Query(..., min_length=1, max_length=200),
    speed: float = Query(1.0, ge=0.5, le=2.0),
):
    try:
        path = generate_tts(text, cache_dir=_CACHE_DIR, speed=speed)
    except Exception:  # 모든 엔진 실패 → 프런트가 브라우저 TTS로 폴백
        log.exception("TTS synthesis failed")
        raise HTTPException(
            status_code=503,
            detail={"code": "TTS_UNAVAILABLE", "message": "TTS를 사용할 수 없어요."},
        )

    return FileResponse(
        str(path),
        media_type="audio/wav",
        headers={"Cache-Control": "public, max-age=86400"},
    )
