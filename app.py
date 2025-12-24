import os
import re
import sys
import json
import uuid
import glob
import shutil
import time
import signal
import threading
import subprocess
from dataclasses import dataclass, field
from concurrent.futures import ThreadPoolExecutor

from fastapi import FastAPI, Request, UploadFile, File, Form
from fastapi.responses import HTMLResponse, RedirectResponse, FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi import Response
import requests

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
RUNS_DIR = os.path.join(BASE_DIR, "runs", "web")
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(RUNS_DIR, exist_ok=True)

app = FastAPI()
templates = Jinja2Templates(directory=os.path.join(BASE_DIR, "templates"))
app.mount("/runs", StaticFiles(directory=os.path.join(BASE_DIR, "runs")), name="runs")

executor = ThreadPoolExecutor(max_workers=1)

@dataclass
class Job:
    job_id: str
    status: str = "queued"   # queued|running|done|error|stopped
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    error: str | None = None
    stop_requested: bool = False

    source_path: str | None = None
    prompt: str = ""
    weights: str = "yoloe-11s-seg.pt"
    tracker: str = "botsort.yaml"
    conf: float = 0.25
    iou: float = 0.5
    imgsz: int = 640

    save_txt: bool = False
    export_jsonl: bool = True
    include_masks: bool = False

    job_dir: str | None = None
    log_path: str | None = None

    out_video_abs: str | None = None
    out_video_rel: str | None = None

    tracks_jsonl_abs: str | None = None
    tracks_jsonl_rel: str | None = None

    labels_zip_abs: str | None = None
    labels_zip_rel: str | None = None

JOBS: dict[str, Job] = {}
JOBS_LOCK = threading.Lock()

PROCS: dict[str, subprocess.Popen] = {}
PROCS_LOCK = threading.Lock()

def _download_to_file(url: str, dst_path: str):
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(dst_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)

def _find_output_video(job_dir: str) -> str | None:
    for ext in ("mp4", "avi", "mov", "mkv"):
        vids = glob.glob(os.path.join(job_dir, f"*.{ext}"))
        if vids:
            return vids[0]
    return None

def _ffmpeg_exists() -> bool:
    try:
        subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True, check=True)
        return True
    except Exception:
        return False

def _convert_to_mp4(src_path: str, dst_path: str, log_path: str):
    cmd = [
        "ffmpeg", "-y",
        "-i", src_path,
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-preset", "veryfast",
        "-movflags", "+faststart",
        "-an",
        dst_path
    ]
    with open(log_path, "a", encoding="utf-8", errors="ignore") as f:
        f.write(f"[post] ffmpeg: {' '.join(cmd)}\n")

    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        with open(log_path, "a", encoding="utf-8", errors="ignore") as f:
            f.write("[post] ffmpeg failed\n")
            f.write(p.stderr[-4000:] + "\n")
        raise RuntimeError("ffmpeg conversion failed")

    with open(log_path, "a", encoding="utf-8", errors="ignore") as f:
        f.write("[post] mp4 ready\n")

def _zip_labels_if_exist(job_dir: str) -> str | None:
    labels_dir = os.path.join(job_dir, "labels")
    if not os.path.isdir(labels_dir):
        return None
    zip_base = os.path.join(job_dir, "labels")  # -> labels.zip
    zip_path = shutil.make_archive(zip_base, "zip", labels_dir)
    return zip_path

def run_job(job_id: str):
    with JOBS_LOCK:
        job = JOBS[job_id]
        job.status = "running"
        job.started_at = time.time()

    job_dir = os.path.join(RUNS_DIR, job_id)
    os.makedirs(job_dir, exist_ok=True)
    log_path = os.path.join(job_dir, "log.txt")
    cfg_path = os.path.join(job_dir, "config.json")

    with JOBS_LOCK:
        job.job_dir = job_dir
        job.log_path = log_path

    cfg = {
        "source": job.source_path,
        "prompt": job.prompt,
        "weights": job.weights,
        "tracker": job.tracker,
        "conf": job.conf,
        "iou": job.iou,
        "imgsz": job.imgsz,
        "project": RUNS_DIR,
        "name": job_id,
        "save_txt": job.save_txt,
        "export_jsonl": job.export_jsonl,
        "include_masks": job.include_masks,
    }
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)

    # запускаем runner.py в отдельном процессе, чтобы можно было Stop
    runner_path = os.path.join(BASE_DIR, "runner.py")

    creationflags = 0
    if os.name == "nt":
        # чтобы можно было CTRL_BREAK_EVENT (иногда надёжнее, чем terminate)
        creationflags = subprocess.CREATE_NEW_PROCESS_GROUP

    try:
        with open(log_path, "a", encoding="utf-8", errors="ignore") as lf:
            lf.write(f"[job] starting subprocess\n[job] cfg={cfg_path}\n")

        with open(log_path, "ab") as lf_bin:
            proc = subprocess.Popen(
                [sys.executable, runner_path, cfg_path],
                stdout=lf_bin,
                stderr=subprocess.STDOUT,
                cwd=BASE_DIR,
                creationflags=creationflags,
            )

        with PROCS_LOCK:
            PROCS[job_id] = proc

        rc = proc.wait()

        with PROCS_LOCK:
            PROCS.pop(job_id, None)

        with open(log_path, "a", encoding="utf-8", errors="ignore") as lf:
            lf.write(f"[job] subprocess rc={rc}\n")

        with JOBS_LOCK:
            stop_req = job.stop_requested

        if stop_req:
            with JOBS_LOCK:
                job.status = "stopped"
                job.finished_at = time.time()
            return

        if rc != 0:
            raise RuntimeError(f"runner subprocess failed with code {rc}")

        # outputs (video, tracks.jsonl, labels)
        out_video = _find_output_video(job_dir)
        if not out_video:
            raise RuntimeError("Output video not found in job dir")

        final_video = out_video
        ext = os.path.splitext(out_video)[1].lower()
        if ext != ".mp4" and _ffmpeg_exists():
            mp4_path = os.path.join(job_dir, "result.mp4")
            _convert_to_mp4(out_video, mp4_path, log_path)
            final_video = mp4_path

        # tracks.jsonl (если включён export_jsonl)
        tracks_jsonl = os.path.join(job_dir, "tracks.jsonl")
        if os.path.exists(tracks_jsonl):
            job.tracks_jsonl_abs = tracks_jsonl
            job.tracks_jsonl_rel = os.path.relpath(tracks_jsonl, os.path.join(BASE_DIR, "runs")).replace("\\", "/")

        # labels.zip (если save_txt)
        labels_zip = _zip_labels_if_exist(job_dir)
        if labels_zip and os.path.exists(labels_zip):
            job.labels_zip_abs = labels_zip
            job.labels_zip_rel = os.path.relpath(labels_zip, os.path.join(BASE_DIR, "runs")).replace("\\", "/")

        rel_video = os.path.relpath(final_video, os.path.join(BASE_DIR, "runs")).replace("\\", "/")

        with JOBS_LOCK:
            job.out_video_abs = final_video
            job.out_video_rel = rel_video
            job.status = "done"
            job.finished_at = time.time()

    except Exception as e:
        with PROCS_LOCK:
            PROCS.pop(job_id, None)
        with JOBS_LOCK:
            job.status = "error"
            job.error = str(e)
            job.finished_at = time.time()
        if log_path:
            with open(log_path, "a", encoding="utf-8", errors="ignore") as lf:
                lf.write(f"[job] ERROR: {e}\n")

@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/run")
async def run(
    request: Request,
    prompt: str = Form(...),
    model: str = Form("yoloe-11s-seg.pt"),
    tracker: str = Form("botsort.yaml"),
    conf: float = Form(0.25),
    iou: float = Form(0.5),
    imgsz: int = Form(640),
    save_txt: bool = Form(False),
    export_jsonl: bool = Form(True),
    include_masks: bool = Form(False),
    video_url: str = Form(""),
    video_file: UploadFile | None = File(None),
):
    job_id = str(uuid.uuid4())

    source_path = None
    if video_file is not None and video_file.filename:
        ext = os.path.splitext(video_file.filename)[1] or ".mp4"
        source_path = os.path.join(UPLOAD_DIR, f"{job_id}{ext}")
        with open(source_path, "wb") as f:
            shutil.copyfileobj(video_file.file, f)
    elif video_url.strip():
        source_path = os.path.join(UPLOAD_DIR, f"{job_id}.mp4")
        _download_to_file(video_url.strip(), source_path)
    else:
        return templates.TemplateResponse(
            "job.html",
            {"request": request, "job_id": None, "error": "Нужно загрузить видео или указать URL."},
            status_code=400,
        )

    job = Job(
        job_id=job_id,
        source_path=source_path,
        prompt=prompt,
        weights=model,
        tracker=tracker,
        conf=float(conf),
        iou=float(iou),
        imgsz=int(imgsz),
        save_txt=bool(save_txt),
        export_jsonl=bool(export_jsonl),
        include_masks=bool(include_masks),
    )

    with JOBS_LOCK:
        JOBS[job_id] = job

    executor.submit(run_job, job_id)
    return RedirectResponse(url=f"/job/{job_id}", status_code=303)

@app.get("/job/{job_id}", response_class=HTMLResponse)
def job_page(request: Request, job_id: str):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
    if not job:
        return templates.TemplateResponse("job.html", {"request": request, "job_id": job_id, "error": "Job not found"}, status_code=404)
    return templates.TemplateResponse("job.html", {"request": request, "job_id": job_id, "error": None})

@app.post("/stop/{job_id}")
def stop_job(job_id: str):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            return JSONResponse({"error": "not found"}, status_code=404)
        if job.status not in ("queued", "running"):
            return {"ok": True, "status": job.status}
        job.stop_requested = True

    with PROCS_LOCK:
        proc = PROCS.get(job_id)

    if proc is None:
        return {"ok": True, "status": "stopping"}  # мог уже завершиться

    try:
        if os.name == "nt":
            # сначала пробуем мягко
            try:
                proc.send_signal(signal.CTRL_BREAK_EVENT)
            except Exception:
                proc.terminate()
        else:
            proc.terminate()

        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)

    return {"ok": True}

@app.get("/api/job/{job_id}")
def job_status(job_id: str):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
    if not job:
        return JSONResponse({"error": "not found"}, status_code=404)

    progress = None
    if job.log_path and os.path.exists(job.log_path):
        try:
            with open(job.log_path, "rb") as f:
                f.seek(max(0, os.path.getsize(job.log_path) - 16000))
                tail = f.read().decode("utf-8", errors="ignore")
            m = re.findall(r"frame\s+(\d+)\s*/\s*(\d+)", tail)
            if m:
                x, y = map(int, m[-1])
                if y > 0:
                    progress = max(0.0, min(1.0, x / y))
        except Exception:
            pass

    video_url = f"/runs/{job.out_video_rel}" if job.out_video_rel else None
    tracks_url = f"/download/tracks/{job.job_id}" if job.tracks_jsonl_abs else None
    labels_url = f"/download/labels/{job.job_id}" if job.labels_zip_abs else None

    return {
        "job_id": job.job_id,
        "status": job.status,
        "error": job.error,
        "progress": progress,
        "video_url": video_url,
        "download_url": f"/download/{job.job_id}" if job.out_video_abs else None,
        "tracks_url": tracks_url,
        "labels_url": labels_url,
        "created_at": job.created_at,
        "started_at": job.started_at,
        "finished_at": job.finished_at,
        "stop_requested": job.stop_requested,
    }

@app.get("/api/logs/{job_id}")
def job_logs(job_id: str, pos: int = 0):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
    if not job or not job.log_path:
        return JSONResponse({"error": "not found"}, status_code=404)

    path = job.log_path
    if not os.path.exists(path):
        return {"pos": 0, "text": ""}

    size = os.path.getsize(path)
    pos = max(0, min(pos, size))

    max_bytes = 64 * 1024
    with open(path, "rb") as f:
        f.seek(pos)
        chunk = f.read(max_bytes)

    new_pos = pos + len(chunk)
    text = chunk.decode("utf-8", errors="ignore")
    return {"pos": new_pos, "text": text, "eof": new_pos >= size}

@app.get("/download/{job_id}")
def download(job_id: str):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
    if not job or not job.out_video_abs or not os.path.exists(job.out_video_abs):
        return HTMLResponse("Not found", status_code=404)
    return FileResponse(job.out_video_abs, filename=os.path.basename(job.out_video_abs))


@app.get("/download/tracks/{job_id}")
def download_tracks(job_id: str):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
    if not job or not job.tracks_jsonl_abs or not os.path.exists(job.tracks_jsonl_abs):
        return HTMLResponse("Not found", status_code=404)

    filename = f"tracks_{job_id}.jsonl"
    return FileResponse(
        job.tracks_jsonl_abs,
        filename=filename,
        media_type="application/x-ndjson",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'}
    )

@app.get("/download/labels/{job_id}")
def download_labels(job_id: str):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
    if not job or not job.labels_zip_abs or not os.path.exists(job.labels_zip_abs):
        return HTMLResponse("Not found", status_code=404)

    filename = f"labels_{job_id}.zip"
    return FileResponse(
        job.labels_zip_abs,
        filename=filename,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'}
    )
