import tempfile
import os
import logging
from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from app.services.analysis_service import analyze_phoneme, analyze_full
from app.adapters.prosody_adapter import run_prosody_analysis

router = APIRouter()
log = logging.getLogger(__name__)

# 인증 없는 공개 터널로도 노출되므로 업로드 본문 크기를 제한한다(메모리/디스크
# 고갈 방지). 발음 1~2문장 녹음은 수백 KB 수준이라 15MB면 충분히 여유롭다.
MAX_UPLOAD_BYTES = 15 * 1024 * 1024
_CHUNK = 1024 * 1024


async def _save_upload_to_temp(audio: UploadFile) -> str:
    """업로드 오디오를 크기 상한을 지키며 임시 파일로 저장하고 경로를 돌려준다.

    상한을 넘으면 부분 저장 파일을 지우고 413을 던진다. 파일명 확장자는
    suffix로만 쓰이며 NamedTemporaryFile이 랜덤 파일명을 생성한다.
    """
    suffix = os.path.splitext(audio.filename or "")[-1] or ".wav"
    written = 0
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp_path = tmp.name
            while chunk := await audio.read(_CHUNK):
                written += len(chunk)
                if written > MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail={"code": "FILE_TOO_LARGE",
                                "message": "업로드 파일이 너무 커요."},
                    )
                tmp.write(chunk)
        return tmp_path
    except Exception:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


@router.post("/phoneme")
async def phoneme(
    audio: UploadFile = File(...),
    reference_text: str = Form(...),
    profile: str = Form(default="ru"),
    save_artifacts: bool = Form(default=True)
):
    tmp_path = None
    try:
        tmp_path = await _save_upload_to_temp(audio)
        result = analyze_phoneme(tmp_path, reference_text, profile, save_artifacts)
        return result
    except HTTPException:
        raise
    except Exception:
        log.exception("phoneme analysis failed")
        raise HTTPException(status_code=500, detail={"code": "PIPELINE_ERROR", "message": "분석에 실패했어요."})
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)

@router.post("/prosody")
async def prosody(body: dict):
    try:
        prosody_input = body.get("prosody_input", {})
        result = run_prosody_analysis(prosody_input)
        return result
    except Exception:
        log.exception("prosody analysis failed")
        raise HTTPException(status_code=500, detail={"code": "PIPELINE_ERROR", "message": "분석에 실패했어요."})

@router.post("/full")
async def full(
    audio: UploadFile = File(...),
    reference_text: str = Form(...),
    profile: str = Form(default="ru"),
    save_artifacts: bool = Form(default=True)
):
    tmp_path = None
    try:
        tmp_path = await _save_upload_to_temp(audio)
        result = analyze_full(tmp_path, reference_text, profile, save_artifacts)
        return result
    except HTTPException:
        raise
    except Exception:
        log.exception("full analysis failed")
        raise HTTPException(status_code=500, detail={"code": "PIPELINE_ERROR", "message": "분석에 실패했어요."})
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)
