"""RW-VoiceShield FastAPI service (standalone UI + algorithm_research_frontend /process adapter)."""

import argparse
import base64
import io
import json
import re
import shutil
import time
import uuid
from pathlib import Path
from typing import Optional

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from engine import BASE_DIR, VoiceShieldService, read_audio_16k

app = FastAPI(title="RW-VoiceShield 语音防克隆主动防御系统", version="1.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

service: Optional[VoiceShieldService] = None
JOBS_DIR = BASE_DIR / "outputs" / "jobs"
JOBS_DIR.mkdir(parents=True, exist_ok=True)
JOB_TTL_SECONDS = 7200
MAX_JOBS_KEEP = 40
VALID_MODELS = {"pcs_w", "pmse_w", "pcs_b", "eot_pcs_w"}
VALID_CHANNELS = {"clean", "mp3", "opus", "resample_8k", "lowpass_3k4", "awgn_20db", "spectral_gate"}
JOB_ID_RE = re.compile(r"^[a-f0-9]{12,32}$")
SAFE_FILE_RE = re.compile(r"^[a-zA-Z0-9_.-]{1,80}$")


def get_service() -> VoiceShieldService:
    global service
    if service is None:
        service = VoiceShieldService()
    return service


def _cleanup_old_jobs() -> None:
    if not JOBS_DIR.is_dir():
        return
    now = time.time()
    dirs = sorted(
        [d for d in JOBS_DIR.iterdir() if d.is_dir()],
        key=lambda d: d.stat().st_mtime,
        reverse=True,
    )
    for idx, d in enumerate(dirs):
        age = now - d.stat().st_mtime
        if idx >= MAX_JOBS_KEEP or age > JOB_TTL_SECONDS:
            shutil.rmtree(d, ignore_errors=True)


def _load_default_preset() -> Optional[dict]:
    presets_path = BASE_DIR / "samples" / "presets.json"
    if not presets_path.is_file():
        return None
    presets = json.loads(presets_path.read_text(encoding="utf-8"))
    return presets[0] if presets else None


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


@app.post("/process")
async def process_platform_endpoint(
    audio: Optional[UploadFile] = File(None),
    content_audio: Optional[UploadFile] = File(None),
    alternate_audio: Optional[UploadFile] = File(None),
    method_id: str = Form("rw_voiceshield"),
    parameters: str = Form("{}"),
):
    """Standard HTTP adapter endpoint for lym-lab/algorithm_research_frontend."""
    if audio is None or not audio.filename:
        return JSONResponse({"error": "请上传需要保护的原始音频文件（字段名 audio）。"}, status_code=400)

    try:
        params = json.loads(parameters) if parameters and parameters.strip() else {}
        if not isinstance(params, dict):
            return JSONResponse({"error": "parameters 必须是 JSON 对象。"}, status_code=400)
    except json.JSONDecodeError:
        return JSONResponse({"error": "parameters 不是合法的 JSON 字符串。"}, status_code=400)

    model_id = str(params.get("model_id", "eot_pcs_w"))
    channel = str(params.get("channel", "clean"))
    try:
        snr_db = float(params.get("snr_db", 20.0))
    except (TypeError, ValueError):
        return JSONResponse({"error": "snr_db 必须为数值（范围 10–30 dB）。"}, status_code=400)
    run_vc = bool(params.get("run_vc", True))

    if model_id not in VALID_MODELS:
        return JSONResponse({"error": f"不支持的模型选项：{model_id}。可选：{sorted(VALID_MODELS)}"}, status_code=400)
    if channel not in VALID_CHANNELS:
        return JSONResponse({"error": f"不支持的信道选项：{channel}。可选：{sorted(VALID_CHANNELS)}"}, status_code=400)
    if not (10.0 <= snr_db <= 30.0):
        return JSONResponse({"error": "snr_db 须在 10 到 30 dB 之间。"}, status_code=400)

    preset = _load_default_preset()

    async def decode_upload(upload: Optional[UploadFile], fallback_key: Optional[str], label: str):
        if upload is not None and upload.filename:
            raw = await upload.read()
            if len(raw) > 25 * 1024 * 1024:
                raise ValueError(f"{label} 文件超过 25 MB 限制。")
            if raw:
                try:
                    return read_audio_16k(io.BytesIO(raw))
                except Exception as exc:
                    raise ValueError(f"无法解码 {label}，请上传有效的 WAV/MP3/OGG/FLAC 音频（{exc}）。")
        if fallback_key and preset is not None:
            return read_audio_16k(BASE_DIR / preset[fallback_key])
        raise ValueError(f"缺少必需的音频输入：{label}。")

    try:
        prot_wav = await decode_upload(audio, None, "原始音频")
        if len(prot_wav) > 16000 * 60:
            return JSONResponse({"error": "音频时长超过 60 秒限制，请截取 1–30 秒片段重试。"}, status_code=400)
        cont_wav = await decode_upload(content_audio, "content", "克隆内容音频")
        alt_wav = await decode_upload(alternate_audio, "alternate", "替代说话人音频")
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)

    try:
        svc = get_service()
        result = svc.run_full_demo(
            model_id=model_id,
            protected_wav=prot_wav,
            content_wav=cont_wav,
            alternate_wav=alt_wav,
            snr_db=snr_db,
            channel=channel,
            run_vc=run_vc,
        )
    except FileNotFoundError as exc:
        return JSONResponse({"error": f"服务端模型权重缺失：{exc}"}, status_code=503)
    except Exception as exc:
        return JSONResponse({"error": f"算法处理失败：{exc}"}, status_code=500)

    _cleanup_old_jobs()
    job_id = uuid.uuid4().hex[:16]
    job_dir = JOBS_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    artifacts = []
    audio_map = result["audio_wav_base64"]
    if audio_map.get("adv_input"):
        (job_dir / "protected.wav").write_bytes(base64.b64decode(audio_map["adv_input"]))
        artifacts.append({
            "kind": "audio",
            "label": "保护后音频（经所选信道）",
            "filename": "protected.wav",
            "url": f"/files/{job_id}/protected.wav",
        })
    if run_vc and audio_map.get("before"):
        (job_dir / "before_clone.wav").write_bytes(base64.b64decode(audio_map["before"]))
        artifacts.append({
            "kind": "audio",
            "label": "保护前 FreeVC 克隆语音",
            "filename": "before_clone.wav",
            "url": f"/files/{job_id}/before_clone.wav",
        })
    if run_vc and audio_map.get("after"):
        (job_dir / "after_clone.wav").write_bytes(base64.b64decode(audio_map["after"]))
        artifacts.append({
            "kind": "audio",
            "label": "保护后 FreeVC 克隆语音",
            "filename": "after_clone.wav",
            "url": f"/files/{job_id}/after_clone.wav",
        })
    if result.get("plot_png_base64"):
        (job_dir / "diagnostic.png").write_bytes(base64.b64decode(result["plot_png_base64"]))
        artifacts.append({
            "kind": "image",
            "label": "波形与扰动功率谱诊断图",
            "filename": "diagnostic.png",
            "url": f"/files/{job_id}/diagnostic.png",
        })

    report = {
        "method_id": method_id,
        "model_id": result["model_id"],
        "channel": result["channel"],
        "snr_target_db": result["snr_target_db"],
        "device": result["device"],
        "elapsed_seconds": result["elapsed_seconds"],
        "asv_threshold": result["asv_threshold"],
        "metrics": result["metrics"],
    }
    (job_dir / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    artifacts.append({
        "kind": "json",
        "label": "声纹验证与音质指标报告",
        "filename": "metrics.json",
        "url": f"/files/{job_id}/metrics.json",
    })

    m = result["metrics"]
    if run_vc and m.get("similarity_before") is not None and m.get("similarity_after") is not None:
        status_txt = "克隆已阻断" if m.get("attack_success") else "克隆相似度已降低"
        msg = (
            f"处理完成（{model_id} / {channel} / {snr_db:.1f} dB）：{status_txt}，"
            f"ECAPA 克隆相似度 {m['similarity_before']} → {m['similarity_after']}（阈值 0.328），"
            f"原说话人相似度 {m['similarity_protected']}，耗时 {result['elapsed_seconds']}s。"
        )
    else:
        msg = (
            f"保护音频生成完成（{model_id} / {channel} / {snr_db:.1f} dB），"
            f"SNR {m['snr_db']} dB，原说话人相似度 {m['similarity_protected']}，耗时 {result['elapsed_seconds']}s。"
        )

    return JSONResponse({"message": msg, "artifacts": artifacts})


@app.get("/files/{job_id}/{filename}")
def get_job_file(job_id: str, filename: str):
    if not JOB_ID_RE.match(job_id) or not SAFE_FILE_RE.match(filename) or ".." in filename:
        return JSONResponse({"error": "无效的文件路径。"}, status_code=400)
    target = (JOBS_DIR / job_id / filename).resolve()
    if not str(target).startswith(str(JOBS_DIR.resolve())) or not target.is_file():
        return JSONResponse({"error": "结果文件不存在或已过期清理。"}, status_code=404)
    return FileResponse(target, filename=filename)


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
