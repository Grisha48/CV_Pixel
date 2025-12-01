# service.py
# -----------------------------------------------------------
# FastAPI сервис с двумя эндпоинтами и "multipart/mixed" выдачей.
# 1) POST /jobs        — приём видео, постановка в очередь
# 2) GET  /jobs/{id}/poll — опрос:
#       - если не готово: JSON {"processed": false}
#       - если готово: multipart/mixed из трёх частей:
#           part1: application/json  -> {"processed": true}
#           part2: video/mp4         -> output.mp4
#           part3: application/json  -> metrics.json
#
# Запуск (в screen):  uvicorn service:app --host 0.0.0.0 --port 8080
# Требуется: fastapi, uvicorn, pydantic. Пайплайн — из pipeline.py (твой код).
# -----------------------------------------------------------

import os
import io
import json
import time
import shutil
import hashlib
import asyncio
import traceback
import secrets
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional, Dict, Any

from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Header, Query
from fastapi.responses import JSONResponse, Response, FileResponse
from pydantic import BaseModel, Field
from enum import Enum

from pipeline import GazeTrackingPipeline  # твой класс из предоставленного кода

# ------------ Константы и конфигурация (env-переменные поддерживаются) ------------
JOBS_DIR = Path(os.getenv("JOBS_DIR", "/srv/pipeline/jobs"))
JOBS_DIR.mkdir(parents=True, exist_ok=True)

API_TOKEN = os.getenv("API_TOKEN", "")              # если пусто — авторизация выключена
MAX_QUEUE = int(os.getenv("MAX_QUEUE", "32"))       # максимальная длина очереди
GPU_CONCURRENCY = int(os.getenv("GPU_CONCURRENCY", "1"))  # 1 GPU = 1 job

# ------------------------------- Модели состояния ---------------------------------
class JobStatus(str, Enum):
    queued = "queued"
    running = "running"
    done   = "done"
    error  = "error"
    canceled = "canceled"

@dataclass
class Job:
    job_id: str
    created_at: float
    updated_at: float
    status: JobStatus
    message: str = ""
    input_path: Path = field(default_factory=Path)
    output_path: Path = field(default_factory=Path)
    metrics_path: Path = field(default_factory=Path)
    error_path: Path = field(default_factory=Path)
    workdir: Path = field(default_factory=Path)
    options: Dict[str, Any] = field(default_factory=dict)
    sha256: Optional[str] = None
    # поля прогресса (заполняем позже, если добавишь колбэк)
    frames_total: Optional[int] = None
    frames_done: Optional[int] = None

jobs: Dict[str, Job] = {}
queue: "asyncio.Queue[str]" = asyncio.Queue()
gpu_sema = asyncio.Semaphore(GPU_CONCURRENCY)

app = FastAPI(title="GazeTracking Job Service (2 endpoints)")

# --------------------------------- Утилиты ----------------------------------------
def now() -> float:
    return time.time()

def norm_job_id(s: str) -> str:
    clean = "".join(c for c in s if (c.isalnum() or c in "-_"))
    if not clean:
        raise ValueError("Invalid job_id")
    return clean[:64]

def write_json(path: Path, data: Dict[str, Any]) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2))

def read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text())

def calc_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def assert_token(authorization: Optional[str]) -> None:
    if not API_TOKEN:
        return
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing/invalid Authorization header")
    token = authorization.split(" ", 1)[1].strip()
    if token != API_TOKEN:
        raise HTTPException(status_code=403, detail="Forbidden")

# ------------------------------- Воркер очереди -----------------------------------
async def worker_loop():
    while True:
        job_id = await queue.get()
        job = jobs.get(job_id)
        if job is None:
            queue.task_done()
            continue

        async with gpu_sema:
            try:
                job.status = JobStatus.running
                job.updated_at = now()
                write_json(job.workdir / "status.json", {
                    "status": job.status, "updated_at": job.updated_at, "message": "starting"
                })

                # Запуск пайплайна (без tqdm)
                pipeline = GazeTrackingPipeline(
                    face_model_path=job.options.get("face_model"),
                    device=job.options.get("device", "cuda"),
                    batch_size=int(job.options.get("batch_size", 8)),
                    yaw_threshold=float(job.options.get("yaw_threshold", 15.0)),
                    pitch_threshold=float(job.options.get("pitch_threshold", 10.0)),
                    enable_attributes=bool(job.options.get("enable_attributes", True)),
                    attr_stride=int(job.options.get("attr_stride", 6)),
                    attr_smooth_alpha=float(job.options.get("attr_alpha", 0.5)),
                    min_face_size=int(job.options.get("min_face", 80)),
                    deepface_backend=str(job.options.get("df_backend", "skip")),
                )

                metrics = pipeline.process_video(
                    input_path=str(job.input_path),
                    output_path=str(job.output_path),
                    save_visualization=True,
                    show_progress=False,
                )
                pipeline.save_metrics(metrics, str(job.metrics_path))

                job.status = JobStatus.done
                job.message = "ok"
                job.updated_at = now()
                write_json(job.workdir / "status.json", {
                    "status": job.status, "updated_at": job.updated_at, "message": job.message
                })

            except Exception as e:
                job.status = JobStatus.error
                job.message = str(e)
                job.updated_at = now()
                err = {
                    "status": "error",
                    "message": job.message,
                    "traceback": traceback.format_exc(),
                    "updated_at": job.updated_at
                }
                write_json(job.error_path, err)
                write_json(job.workdir / "status.json", err)

            finally:
                queue.task_done()

@app.on_event("startup")
async def _startup():
    asyncio.create_task(worker_loop())

# ------------------------------ Модель опций --------------------------------------
class OptionsModel(BaseModel):
    device: str = Field(default="cuda")
    batch_size: int = Field(default=8)
    yaw_threshold: float = Field(default=15.0)
    pitch_threshold: float = Field(default=10.0)
    enable_attributes: bool = Field(default=True)
    attr_stride: int = Field(default=6)
    attr_alpha: float = Field(default=0.5)
    min_face: int = Field(default=80)
    df_backend: str = Field(default="skip")
    face_model: Optional[str] = Field(default=None)

# -------------------------------- Эндпоинты ---------------------------------------

@app.post("/jobs")
async def create_job(
    file: UploadFile = File(...),
    job_id: Optional[str] = Form(None),
    options: Optional[str] = Form(None),
    authorization: Optional[str] = Header(None),
):
    """
    Принять видео и создать задачу.
    multipart/form-data:
      - file: видео
      - job_id: опционально (строка)
      - options: опционально (JSON-строка с параметрами пайплайна)
    Ответ: { "job_id": "...", "status": "queued" }
    """
    assert_token(authorization)

    if queue.qsize() >= MAX_QUEUE:
        raise HTTPException(status_code=429, detail="Queue is full")

    if job_id:
        try:
            job_id = norm_job_id(job_id)
        except Exception:
            raise HTTPException(status_code=400, detail="Invalid job_id")
        if job_id in jobs:
            raise HTTPException(status_code=409, detail="job_id already exists")
    else:
        job_id = f"{int(time.time())}_{secrets.token_hex(4)}"

    workdir = JOBS_DIR / job_id
    workdir.mkdir(parents=True, exist_ok=False)

    input_path = workdir / "input.mp4"
    output_path = workdir / "output.mp4"
    metrics_path = workdir / "metrics.json"
    error_path = workdir / "error.json"

    opts_dict: Dict[str, Any] = {}
    if options:
        try:
            opts_dict = json.loads(options)
        except Exception:
            shutil.rmtree(workdir, ignore_errors=True)
            raise HTTPException(status_code=400, detail="options is not valid JSON")

    try:
        with input_path.open("wb") as f:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                f.write(chunk)
    finally:
        await file.close()

    sha = calc_sha256(input_path)

    job = Job(
        job_id=job_id,
        created_at=now(),
        updated_at=now(),
        status=JobStatus.queued,
        message="queued",
        workdir=workdir,
        input_path=input_path,
        output_path=output_path,
        metrics_path=metrics_path,
        error_path=error_path,
        options=opts_dict,
        sha256=sha,
    )
    jobs[job_id] = job

    write_json(workdir / "job.json", {
        "job_id": job_id,
        "created_at": job.created_at,
        "options": opts_dict,
        "sha256": sha,
        "input_path": str(input_path)
    })
    write_json(workdir / "status.json", {
        "status": job.status, "updated_at": job.updated_at, "message": job.message
    })

    await queue.put(job_id)
    return JSONResponse({"job_id": job_id, "status": job.status})

def _build_multipart_response(parts: Dict[str, Dict[str, Any]]) -> Response:
    """
    Собрать multipart/mixed вручную.
    parts — словарь:
      key -> {
        "content_type": "application/json" | "video/mp4" | ...,
        "filename": "output.mp4" | "metrics.json" | None,
        "data": bytes
      }
    """
    boundary = "----GazeBoundary" + secrets.token_hex(8)
    buf = io.BytesIO()

    for name, spec in parts.items():
        content_type = spec["content_type"]
        filename = spec.get("filename")
        data = spec["data"]

        buf.write(("--" + boundary + "\r\n").encode("utf-8"))

        cd = f'Content-Disposition: form-data; name="{name}"'
        if filename:
            cd += f'; filename="{filename}"'
        buf.write((cd + "\r\n").encode("utf-8"))
        buf.write((f"Content-Type: {content_type}\r\n").encode("utf-8"))
        buf.write(b"\r\n")
        buf.write(data)
        buf.write(b"\r\n")

    buf.write(("--" + boundary + "--\r\n").encode("utf-8"))
    body = buf.getvalue()

    headers = {
        "Content-Type": f'multipart/mixed; boundary="{boundary}"',
        "Content-Length": str(len(body)),
        "Cache-Control": "no-store"
    }
    return Response(content=body, status_code=200, headers=headers)

@app.get("/jobs/{job_id}/poll")
async def poll_job(
    job_id: str,
    authorization: Optional[str] = Header(None),
):
    """
    Опрос результата единым эндпоинтом:
      - если ещё не готово: возвращает JSON {"processed": false}
      - если готово: возвращает multipart/mixed из 3 частей:
          part "meta":    {"processed": true}
          part "video":   файл output.mp4 (video/mp4)
          part "metrics": JSON метрик (application/json)
    """
    assert_token(authorization)

    job = jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="job not found")

    # Терминальные состояния
    if job.status == JobStatus.error:
        err = {}
        if job.error_path.exists():
            err = read_json(job.error_path)
        return JSONResponse({"processed": False, "error": err, "status": "error"}, status_code=200)

    if job.status != JobStatus.done:
        # queued / running
        return JSONResponse({"processed": False}, status_code=200)

    # DONE — готовим multipart из трёх частей
    if not job.output_path.exists():
        raise HTTPException(status_code=500, detail="output video missing")
    if not job.metrics_path.exists():
        raise HTTPException(status_code=500, detail="metrics missing")

    meta_json = json.dumps({"processed": True}, ensure_ascii=False).encode("utf-8")
    video_bytes = job.output_path.read_bytes()
    metrics_json_bytes = job.metrics_path.read_bytes()

    return _build_multipart_response({
        "meta":    {"content_type": "application/json", "filename": None,           "data": meta_json},
        "video":   {"content_type": "video/mp4",        "filename": "output.mp4",   "data": video_bytes},
        "metrics": {"content_type": "application/json", "filename": "metrics.json", "data": metrics_json_bytes},
    })

@app.get("/health")
async def health():
    return {"status": "ok", "queue_size": queue.qsize(), "gpu_slots_free": gpu_sema._value}
