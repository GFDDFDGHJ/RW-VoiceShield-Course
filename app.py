"""RW-VoiceShield FastAPI Web Service (Local & Huawei Cloud Ready)."""

import argparse
import io
import json
from pathlib import Path
from typing import Optional

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from engine import BASE_DIR, VoiceShieldService, read_audio_16k

app = FastAPI(title="RW-VoiceShield 语音防克隆主动防御系统", version="1.0.0")
service: Optional[VoiceShieldService] = None


def get_service() -> VoiceShieldService:
    global service
    if service is None:
        service = VoiceShieldService()
    return service


@app.get("/")
def index():
    return FileResponse(BASE_DIR / "static" / "index.html")


@app.get("/api/health")
def health():
    svc = get_service()
    presets_path = BASE_DIR / "samples" / "presets.json"
    presets = json.loads(presets_path.read_text(encoding="utf-8")) if presets_path.is_file() else []
    return {
        "status": "ok",
        "device": str(svc.device),
        "models": svc.available_models(),
        "presets": presets,
        "channels": [
            {"id": "clean", "name": "无损 PCM16 (原论文条件)"},
            {"id": "mp3", "name": "MP3 有损压缩 (社交/音乐平台)"},
            {"id": "opus", "name": "OGG/Opus 压缩 (微信/语音社交)"},
            {"id": "resample_8k", "name": "8 kHz 电话信道重采样"},
            {"id": "lowpass_3k4", "name": "3.4 kHz 语音频带低通滤波"},
            {"id": "awgn_20db", "name": "20 dB 环境高斯白噪声"},
            {"id": "spectral_gate", "name": "谱门控实时降噪 (会议/社交语音增强)"},
        ],
    }


@app.post("/api/protect")
async def protect_endpoint(
    model_id: str = Form("pcs_w"),
    snr_db: float = Form(20.0),
    channel: str = Form("clean"),
    run_vc: bool = Form(True),
    preset_id: Optional[str] = Form(None),
    protected_file: Optional[UploadFile] = File(None),
    content_file: Optional[UploadFile] = File(None),
    alternate_file: Optional[UploadFile] = File(None),
):
    svc = get_service()
    presets_path = BASE_DIR / "samples" / "presets.json"
    presets = {p["id"]: p for p in json.loads(presets_path.read_text(encoding="utf-8"))} if presets_path.is_file() else {}
    preset = presets.get(preset_id) if preset_id else (next(iter(presets.values())) if presets else None)

    async def load_input(upload: Optional[UploadFile], fallback_key: str):
        if upload is not None and upload.filename:
            raw = await upload.read()
            if raw:
                return read_audio_16k(io.BytesIO(raw))
        if preset is not None:
            return read_audio_16k(BASE_DIR / preset[fallback_key])
        raise HTTPException(status_code=400, detail=f"请上传 {fallback_key} 音频或选择内置示例")

    try:
        prot_wav = await load_input(protected_file, "protected")
        cont_wav = await load_input(content_file, "content")
        alt_wav = await load_input(alternate_file, "alternate")
        result = svc.run_full_demo(
            model_id=model_id,
            protected_wav=prot_wav,
            content_wav=cont_wav,
            alternate_wav=alt_wav,
            snr_db=float(snr_db),
            channel=channel,
            run_vc=bool(run_vc),
        )
        return JSONResponse(result)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=f"模型权重缺失：{exc}")
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")


def main():
    parser = argparse.ArgumentParser(description="Start RW-VoiceShield Web Frontend")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    global service
    service = VoiceShieldService(None if args.device == "auto" else args.device)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
