# SPDX-License-Identifier: GPL-3.0-or-later
"""FastAPI + WebSocket local Sidecar server powering the Flutter M3E GeoRelief Desktop app."""

from __future__ import annotations

import asyncio
import ctypes
import json
import os
import platform
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import asdict, fields
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional

# Ensure GeoRelief engine root and bundled Apache-2.0 vendor packages are always importable,
# even under Windows Embeddable Python (whose python311._pth ignores PYTHONPATH and cwd).
_ENGINE_ROOT = str(Path(__file__).resolve().parent.parent)
if _ENGINE_ROOT not in sys.path:
    sys.path.insert(0, _ENGINE_ROOT)
_VENDOR_DIR = Path(_ENGINE_ROOT) / "vendor"
if _VENDOR_DIR.is_dir() and str(_VENDOR_DIR) not in sys.path:
    sys.path.insert(0, str(_VENDOR_DIR))

import numpy as np
from fastapi import FastAPI, HTTPException, Response, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from fastapi.responses import StreamingResponse

from kv_slam import __version__
from kv_slam.backbones.registry import (
    MODEL_CATALOG,
    clear_backbone_cache,
    delete_model,
    download_model,
    get_hf_cache_dir,
    list_all_models,
)
from kv_slam.config import KVSlamConfig

if TYPE_CHECKING:
    from kv_slam.pipeline import KVSlamPipeline, PipelineProgress, PipelineResult

app = FastAPI(title="GeoRelief Desktop KV-SLAM Engine", version=__version__)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class InspectRequest(BaseModel):
    path: str
    slam_capture_name: Optional[str] = None


class StartJobRequest(BaseModel):
    source_path: str
    slam_capture_name: Optional[str] = None
    backbone: str = "da3-base"
    device: str = "auto"  # auto | cuda | rocm | cpu
    pixel_budget: int = 308
    target_fps: float = 10.0
    max_frames: int = 0
    refine_poses: bool = True
    cache_frames: int = Field(default=0, ge=0, le=24)
    video_rotation_deg: int = 0  # 0 (auto) | 90 | 180 | 270 CW
    enable_map_reuse: bool = True
    enable_loop_closure: bool = True
    vpr_backend: str = "dinov2-gem"
    enable_georef: bool = True
    enable_tsdf_mesh: bool = True
    enable_auto_bake: bool = True
    bake_method: str = "tsdf"  # tsdf | neural_sdf
    bake_texture_size: int = 2048
    bake_target_triangles: int = 260_000
    dem_cell_size_m: float = 0.25
    hf_endpoint: Optional[str] = None
    allow_noncommercial_models: bool = False
    enable_loop_vggt: bool = False
    loop_vggt_k: int = 0


class BakeJobRequest(BaseModel):
    method: str = "tsdf"  # tsdf | neural_sdf
    texture_size: int = 2048
    target_triangles: int = 260_000


class DownloadModelRequest(BaseModel):
    model_id: str
    hf_endpoint: Optional[str] = None
    allow_noncommercial: bool = False


class ExportRequest(BaseModel):
    output_dir: str
    formats: List[str] = ["ply", "asc", "geojson", "tum", "kvmap"]


class RewindRequest(BaseModel):
    target_kf_id: int
    skip_frames: int = Field(default=0, ge=0)
    dense_seconds: int = Field(default=0, ge=0, le=20)


class JobState:
    def __init__(self, job_id: str, cfg: KVSlamConfig, source_path: str) -> None:
        from kv_slam.pipeline import KVSlamPipeline

        self.job_id = job_id
        self.cfg = cfg
        self.source_path = source_path
        self.pipeline: "KVSlamPipeline" = KVSlamPipeline(cfg)
        self.status: str = "queued"
        self.latest_progress: Optional[dict] = None
        self.result: Optional["PipelineResult"] = None
        self.error: Optional[str] = None
        self.bake_status: str = "idle"      # idle | baking | done | error
        self.bake_progress: float = 0.0
        self.bake_message: str = ""
        self.bake_error: Optional[str] = None
        self.subscribers: List[asyncio.Queue] = []


_JOBS: Dict[str, JobState] = {}
_JOB_ORDER: List[str] = []
_JOB_EXEC_LOCK = threading.Lock()
_DOWNLOAD_STATE: Dict[str, dict] = {}
_EVENT_LOOP: Optional[asyncio.AbstractEventLoop] = None


@app.on_event("startup")
async def _on_startup() -> None:
    global _EVENT_LOOP
    _EVENT_LOOP = asyncio.get_running_loop()


def _detect_gpu_info() -> dict:
    info: dict = {
        "os": platform.platform(),
        "python": sys.version.split()[0],
        "cpu_name": platform.processor() or "CPU",
        "cpu_cores": os.cpu_count() or 1,
        "torch_installed": False,
        "cuda_available": False,
        "gpu_name": "CPU",
        "rocm_available": False,
        "gpu_backend": "cpu",
        "vram_total_gb": 0.0,
        "da3_installed": False,
        "open3d_installed": False,
        "models_dir": str(get_hf_cache_dir()),
    }
    try:
        import torch

        info["torch_installed"] = True
        info["torch_version"] = torch.__version__
        from kv_slam.compute import probe
        info.update(probe())
    except Exception as exc:
        info["gpu_error"] = str(exc)[:300]
    try:
        import depth_anything_3  # noqa: F401
        info["da3_installed"] = True
    except Exception:
        pass
    try:
        import open3d  # noqa: F401
        info["open3d_installed"] = True
    except Exception:
        pass
    return info


@app.get("/api/health")
def api_health() -> dict:
    return {"status": "ok", "version": __version__, "license": "GPL-3.0-or-later"}


@app.get("/api/system/info")
def api_system_info() -> dict:
    return _detect_gpu_info()


@app.get("/api/models")
def api_list_models() -> dict:
    return {"models": list_all_models(), "downloads": _DOWNLOAD_STATE}


@app.post("/api/models/download")
def api_download_model(req: DownloadModelRequest) -> dict:
    if req.model_id not in MODEL_CATALOG:
        raise HTTPException(status_code=404, detail=f"未知模型: {req.model_id}")
    spec = MODEL_CATALOG[req.model_id]
    if not spec.commercial_ok and not req.allow_noncommercial:
        raise HTTPException(
            status_code=403,
            detail=f"{spec.display_name} 权重遵循 {spec.license} 非商用协议，需勾选同意后再下载。",
        )
    if _DOWNLOAD_STATE.get(req.model_id, {}).get("status") == "downloading":
        return {"status": "downloading", "model_id": req.model_id}

    _DOWNLOAD_STATE[req.model_id] = {"status": "downloading", "progress": 0.05, "message": "准备下载..."}

    def _worker():
        try:
            def _cb(p: float, msg: str):
                _DOWNLOAD_STATE[req.model_id] = {"status": "downloading", "progress": p, "message": msg}

            download_model(
                model_id=req.model_id,
                hf_endpoint=req.hf_endpoint,
                allow_noncommercial=req.allow_noncommercial,
                progress_cb=_cb,
            )
            _DOWNLOAD_STATE[req.model_id] = {"status": "done", "progress": 1.0, "message": "下载完成"}
        except Exception as exc:
            _DOWNLOAD_STATE[req.model_id] = {"status": "error", "progress": 0.0, "message": str(exc)}

    threading.Thread(target=_worker, daemon=True).start()
    return {"status": "started", "model_id": req.model_id}


@app.delete("/api/models/{model_id}")
def api_delete_model(model_id: str) -> dict:
    ok = delete_model(model_id)
    _DOWNLOAD_STATE.pop(model_id, None)
    return {"deleted": ok, "model_id": model_id}


@app.post("/api/models/unload")
def api_unload_models() -> dict:
    """Explicitly unload the cached GPU backbone and release VRAM."""
    with _JOB_EXEC_LOCK:
        for old_job in _JOBS.values():
            old_job.pipeline.backbone = None
        clear_backbone_cache()
    return {"status": "unloaded"}


@app.post("/api/inspect")
def api_inspect_input(req: InspectRequest) -> dict:
    from kv_slam.georef import inspect_and_load_input

    try:
        info = inspect_and_load_input(req.path, slam_capture_name=req.slam_capture_name)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "source_path": info.source_path,
        "source_type": info.source_type,
        "session_name": info.session_name,
        "video_path": info.video_path,
        "slam_captures": info.slam_captures,
        "point_count": info.point_count,
        "photo_count": info.photo_count,
        "telemetry_count": info.telemetry_count,
        "has_gnss_anchor": info.has_gnss_anchor,
        "origin_lat": info.origin_lat,
        "origin_lon": info.origin_lon,
        "video_width": info.video_width,
        "video_height": info.video_height,
        "video_pixel_aspect": info.video_pixel_aspect or 1.0,
        "video_fps": info.video_fps,
        "video_frame_count": info.video_frame_count,
        "video_rotation_override_deg": info.video_rotation_override_deg,
        "preview_jpeg_b64": info.preview_jpeg_b64,
        "has_intrinsics": info.intrinsics is not None,
    }


def _is_critical_ws_payload(item: dict) -> bool:
    t = item.get("type")
    if t in ("completed", "error", "bake_progress", "bake_completed", "bake_error"):
        return True
    return bool(
        item.get("point_batch_xyz")
        or item.get("replace_cloud")
        or item.get("keyframe_pose")
        or item.get("is_paused")
        or item.get("stage") not in (None, "tracking")
    )


def _broadcast(job: JobState, payload: dict) -> None:
    job.latest_progress = payload
    loop = _EVENT_LOOP
    if loop is None:
        return

    critical = _is_critical_ws_payload(payload)

    def _enqueue(q: asyncio.Queue, item: dict) -> None:
        try:
            if q.full():
                if not critical:
                    # Drop redundant tracking-only frame instead of evicting queued keyframe clouds!
                    return
                # Evict one non-critical item if possible; otherwise evict oldest
                kept: List[dict] = []
                evicted = False
                while not q.empty():
                    old = q.get_nowait()
                    if not evicted and not _is_critical_ws_payload(old):
                        evicted = True
                        continue
                    kept.append(old)
                if not evicted and kept:
                    kept.pop(0)
                for old in kept:
                    q.put_nowait(old)
            q.put_nowait(item)
        except Exception:
            pass

    for q in list(job.subscribers):
        try:
            loop.call_soon_threadsafe(_enqueue, q, payload)
        except Exception:
            pass


@app.post("/api/jobs/start")
def api_start_job(req: StartJobRequest) -> dict:
    dev = (req.device or "auto").strip().lower()
    from kv_slam.compute import resolve_compute_device
    try:
        resolve_compute_device(dev)
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    cfg = KVSlamConfig(
        backbone=req.backbone,  # type: ignore[arg-type]
        device=dev,  # type: ignore[arg-type]
        pixel_budget=req.pixel_budget,
        target_fps=req.target_fps,
        max_frames=req.max_frames,
        refine_poses=req.refine_poses,
        cache_frames=req.cache_frames,
        video_rotation_deg=int(req.video_rotation_deg or 0) % 360,
        enable_map_reuse=req.enable_map_reuse,
        enable_loop_closure=req.enable_loop_closure,
        vpr_backend=req.vpr_backend,
        enable_georef=req.enable_georef,
        enable_tsdf_mesh=req.enable_tsdf_mesh,
        enable_auto_bake=req.enable_auto_bake,
        bake_method=(req.bake_method or "tsdf"),
        bake_texture_size=int(req.bake_texture_size or 2048),
        bake_target_triangles=int(req.bake_target_triangles or 260_000),
        dem_cell_size_m=req.dem_cell_size_m,
        hf_endpoint=req.hf_endpoint,
        allow_noncommercial_models=req.allow_noncommercial_models,
        enable_loop_vggt=bool(req.enable_loop_vggt),
        loop_vggt_k=int(req.loop_vggt_k or 0),
    )
    job_id = uuid.uuid4().hex[:12]
    job = JobState(job_id=job_id, cfg=cfg, source_path=req.source_path)

    # Request cancellation of any still-running prior job so two models NEVER share 8 GB VRAM at once,
    # and release heavy RAM from older completed jobs (keeping the latest 2 finished results for export).
    for old_id, old_job in list(_JOBS.items()):
        if old_job.status in ("queued", "running"):
            old_job.pipeline.request_cancel()
    _JOBS[job_id] = job
    _JOB_ORDER.append(job_id)
    finished_ids = [jid for jid in _JOB_ORDER if jid != job_id and jid in _JOBS and _JOBS[jid].status in ("done", "cancelled", "error")]
    for stale_id in finished_ids[:-2]:
        stale_job = _JOBS.get(stale_id)
        if stale_job is not None:
            stale_job.pipeline.backbone = None
            stale_job.result = None

    def _run_worker():
        from kv_slam.georef import inspect_and_load_input

        with _JOB_EXEC_LOCK:
            job.status = "running"
            try:
                info = inspect_and_load_input(req.source_path, slam_capture_name=req.slam_capture_name)

                def _on_prog(p: "PipelineProgress"):
                    # Shallow dataclass -> dict (avoids dataclasses.asdict recursive deepcopy on 24k-element point lists!)
                    payload = {"type": "progress", "job_id": job_id}
                    for f in fields(p):
                        payload[f.name] = getattr(p, f.name)
                    _broadcast(job, payload)

                res = job.pipeline.run(info, progress_cb=_on_prog)
                job.result = res
                job.status = "cancelled" if job.pipeline._cancel_requested else "done"
                auto_bake_pending = bool(
                    cfg.enable_auto_bake
                    and job.status == "done"
                    and len(res.points_xyz) >= 64
                )
                if auto_bake_pending:
                    job.bake_status = "baking"
                    job.bake_progress = 0.02
                    job.bake_message = "重建完成，正在启动自动烘焙..."
                _broadcast(job, {
                    "type": "completed",
                    "job_id": job_id,
                    "status": job.status,
                    "auto_bake_pending": auto_bake_pending,
                    "summary": _summarize_result(res),
                })

                if auto_bake_pending:
                    _execute_bake_for_job(
                        job,
                        texture_size=cfg.bake_texture_size,
                        target_triangles=cfg.bake_target_triangles,
                        method=cfg.bake_method,
                    )
            except Exception as exc:
                job.error = str(exc)
                job.status = "error"
                _broadcast(job, {"type": "error", "job_id": job_id, "message": str(exc)})
            finally:
                # Never keep a strong reference to the cached backbone on JobState!
                job.pipeline.backbone = None

    threading.Thread(target=_run_worker, daemon=True).start()
    return {"job_id": job_id, "status": "started"}


def _execute_bake_for_job(
    job: JobState,
    texture_size: int = 2048,
    target_triangles: int = 260_000,
    method: str = "tsdf",
) -> None:
    """Run UV-unwrapped multi-view textured mesh baking for a completed job and broadcast progress."""
    from kv_slam.baker import bake_textured_mesh

    res = job.result
    if res is None or len(res.points_xyz) < 64:
        job.bake_status = "error"
        job.bake_error = "暂无足够点云可用于烘焙"
        _broadcast(job, {"type": "bake_error", "job_id": job.job_id, "message": job.bake_error})
        return

    job.bake_status = "baking"
    job.bake_progress = 0.05
    job.bake_message = "正在准备自动烘焙三维贴图模型..."
    job.bake_error = None
    _broadcast(job, {
        "type": "bake_progress",
        "job_id": job.job_id,
        "progress": job.bake_progress,
        "message": job.bake_message,
    })

    try:
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

        def _on_bake_prog(frac: float, msg: str) -> None:
            job.bake_progress = float(frac)
            job.bake_message = msg
            _broadcast(job, {
                "type": "bake_progress",
                "job_id": job.job_id,
                "progress": round(float(frac), 3),
                "message": msg,
            })

        baked = bake_textured_mesh(
            points_xyz=res.points_xyz,
            colors_rgb=res.colors_rgb,
            keyframes=res.keyframes,
            keyframe_poses_world=res.keyframe_poses_world,
            image_size=res.image_size,
            georef_aligned=res.georef.aligned,
            texture_size=texture_size,
            target_triangles=target_triangles,
            poisson_depth=9,
            method=method,
            projection=getattr(res, "projection", "pinhole"),
            source_video_path=res.source_video_path,
            source_image_paths=res.source_image_paths,
            video_rotation_deg=res.effective_video_rotation_deg,
            video_frame_times_ms=res.video_frame_times_ms,
            video_stride=res.video_stride,
            video_auto_orientation=res.video_auto_orientation,
            progress_cb=_on_bake_prog,
        )
        res.baked_mesh = baked
        job.bake_status = "done"
        job.bake_progress = 1.0
        geom_tag = (
            f" · 几何套合 {baked.snapped_planes}平面/{baked.snapped_cylinders}柱体"
            if (baked.snapped_planes or baked.snapped_cylinders)
            else ""
        )
        algorithm = {"tsdf": "TSDF", "neural_sdf": "神经 SDF", "poisson_hi": "泊松"}.get(baked.method, baked.method)
        if method != baked.method:
            algorithm = f"已回退至 {algorithm}"
        job.bake_message = (
            f"烘焙完成：{algorithm} · {baked.triangle_count:,} 面 · {baked.tex_size}² 贴图"
            f"{geom_tag}（耗时 {baked.elapsed_sec:.1f}s）"
        )
        _broadcast(job, {
            "type": "bake_completed",
            "job_id": job.job_id,
            "bake_summary": baked.summary_dict(),
            "message": job.bake_message,
        })
    except Exception as exc:
        job.bake_status = "error"
        job.bake_error = str(exc)
        job.bake_message = f"自动烘焙失败: {exc}"
        _broadcast(job, {
            "type": "bake_error",
            "job_id": job.job_id,
            "message": str(exc),
        })


def _summarize_result(res: "PipelineResult") -> dict:
    return {
        "session_name": res.session_name,
        "image_size": list(res.image_size),
        "total_frames_processed": res.total_frames_processed,
        "elapsed_sec": round(res.elapsed_sec, 2),
        "avg_fps": round(res.avg_fps, 2),
        "keyframe_count": res.keyframe_count,
        "map_reuse_count": res.map_reuse_count,
        "loop_closure_count": res.loop_closure_count,
        "point_count": int(len(res.points_xyz)),
        "projection": getattr(res, "projection", "pinhole"),
        "refinement": res.refinement_stats,
        "raw_point_count": res.raw_point_count,
        "valid_point_count": res.valid_point_count,
        "dense_extra_frames": res.dense_extra_frames,
        "cache_limit": res.cache_limit,
        "compute_device": res.compute_device,
        "georef": {
            "aligned": res.georef.aligned,
            "scale_m_per_unit": round(res.georef.scale_m_per_unit, 4),
            "rmse_m": round(res.georef.rmse_m, 3),
            "inlier_count": res.georef.inlier_count,
            "total_pairs": res.georef.total_pairs,
            "origin_lat": res.georef.origin_lat,
            "origin_lon": res.georef.origin_lon,
            "message": res.georef.message,
        },
        "has_dem": res.dem is not None,
        "has_baked_mesh": res.baked_mesh is not None,
        "bake_summary": res.baked_mesh.summary_dict() if res.baked_mesh is not None else None,
    }


@app.post("/api/jobs/{job_id}/stop")
def api_stop_job(job_id: str) -> dict:
    job = _JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="任务不存在")
    job.pipeline.request_cancel()
    return {"job_id": job_id, "cancelling": True}


@app.post("/api/jobs/{job_id}/pause")
def api_pause_job(job_id: str) -> dict:
    job = _JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="任务不存在")
    job.pipeline.request_pause()
    return {"job_id": job_id, "paused": True}


@app.post("/api/jobs/{job_id}/resume")
def api_resume_job(job_id: str) -> dict:
    job = _JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="任务不存在")
    job.pipeline.request_resume()
    return {"job_id": job_id, "paused": False}


@app.post("/api/jobs/{job_id}/rewind")
def api_rewind_job(job_id: str, req: RewindRequest) -> dict:
    job = _JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="任务不存在")
    if job.result is not None or not any(c["kf_id"] == req.target_kf_id for c in job.pipeline.get_checkpoints()):
        raise HTTPException(status_code=409, detail="检查点已失效，请刷新后重新选择。")
    job.pipeline.request_rewind(req.target_kf_id, skip_frames=req.skip_frames, dense_seconds=req.dense_seconds)
    return {"job_id": job_id, "rewinding": True, "target_kf_id": req.target_kf_id, "skip_frames": req.skip_frames, "dense_seconds": req.dense_seconds}


@app.get("/api/jobs/{job_id}/checkpoints")
def api_job_checkpoints(job_id: str) -> dict:
    job = _JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="任务不存在")
    return {
        "job_id": job_id,
        "paused": job.pipeline.is_paused,
        "checkpoints": job.pipeline.get_checkpoints(),
    }


@app.get("/api/jobs")
def api_list_jobs() -> dict:
    items = []
    for jid in reversed(_JOB_ORDER[-10:]):
        job = _JOBS.get(jid)
        if not job:
            continue
        lp = job.latest_progress or {}
        items.append({
            "job_id": jid,
            "status": job.status,
            "source_path": job.source_path,
            "frame_idx": lp.get("frame_idx"),
            "total_frames": lp.get("total_frames"),
            "keyframe_count": lp.get("keyframe_count"),
            "fps": lp.get("fps"),
            "tracking_status": lp.get("tracking_status"),
            "message": lp.get("message"),
        })
    return {"jobs": items}


@app.get("/api/jobs/{job_id}")
def api_get_job(job_id: str) -> dict:
    job = _JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="任务不存在")
    return {
        "job_id": job_id,
        "status": job.status,
        "error": job.error,
        "latest_progress": job.latest_progress,
        "summary": _summarize_result(job.result) if job.result else None,
    }


@app.get("/api/jobs/{job_id}/pointcloud")
def api_get_pointcloud(job_id: str, max_points: int = 120_000) -> dict:
    from kv_slam.pipeline import _pose_to_mat12
    from kv_slam.postprocess import sample_cloud_uniformly

    job = _JOBS.get(job_id)
    if not job or not job.result:
        raise HTTPException(status_code=404, detail="暂无重建结果")
    res = job.result
    pts = res.points_xyz
    cols = res.colors_rgb
    pts_sub, cols_sub = sample_cloud_uniformly(pts, cols, max_points)
    traj = [T[:3, 3].tolist() for T in res.frame_poses_world]
    sorted_kfs = sorted(res.keyframe_poses_world.keys())
    kf_pos = [res.keyframe_poses_world[k][:3, 3].tolist() for k in sorted_kfs]
    kf_mats = [_pose_to_mat12(res.keyframe_poses_world[k]) for k in sorted_kfs]
    latest_mat = _pose_to_mat12(res.frame_poses_world[-1]) if res.frame_poses_world else (kf_mats[-1] if kf_mats else None)
    return {
        "point_count": int(len(pts_sub)),
        "total_point_count": int(len(pts)),
        "georef_aligned": res.georef.aligned,
        "xyz": np.round(pts_sub, 4).reshape(-1).tolist(),
        "rgb": cols_sub.reshape(-1).tolist(),
        "trajectory": traj,
        "keyframes": kf_pos,
        "keyframe_mats": kf_mats,
        "latest_pose_mat": latest_mat,
        "survey_points": res.survey_points_enu if res.georef.aligned else [],
    }


@app.get("/api/jobs/{job_id}/pointcloud_bin")
def api_get_pointcloud_bin(job_id: str, max_points: int = 0) -> Response:
    """Full binary XYZ/RGB by default. A positive limit explicitly requests a preview."""
    import struct
    from kv_slam.pipeline import _pose_to_mat12
    from kv_slam.postprocess import sample_cloud_uniformly

    job = _JOBS.get(job_id)
    if not job or not job.result:
        raise HTTPException(status_code=404, detail="暂无重建结果")
    res = job.result
    pts = res.points_xyz
    cols = res.colors_rgb
    if max_points < 0:
        raise HTTPException(status_code=422, detail="max_points 必须为非负数，0 表示全部点。")
    pts_sub, cols_sub = sample_cloud_uniformly(pts, cols, max_points) if max_points else (pts, cols)
    pts_f32 = np.ascontiguousarray(pts_sub, dtype="<f4")
    cols_u8 = np.ascontiguousarray(cols_sub, dtype=np.uint8)

    traj = [[round(float(x), 4) for x in T[:3, 3]] for T in res.frame_poses_world]
    sorted_kfs = sorted(res.keyframe_poses_world.keys())
    kf_pos = [[round(float(x), 4) for x in res.keyframe_poses_world[k][:3, 3]] for k in sorted_kfs]
    kf_mats = [_pose_to_mat12(res.keyframe_poses_world[k]) for k in sorted_kfs]
    latest_mat = _pose_to_mat12(res.frame_poses_world[-1]) if res.frame_poses_world else (kf_mats[-1] if kf_mats else None)

    meta = {
        "point_count": int(len(pts_f32)),
        "total_point_count": int(len(pts)),
        "georef_aligned": bool(res.georef.aligned),
        "trajectory": traj,
        "keyframes": kf_pos,
        "keyframe_mats": kf_mats,
        "latest_pose_mat": latest_mat,
        "survey_points": res.survey_points_enu if res.georef.aligned else [],
    }
    meta_bytes = json.dumps(meta, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    pad_len = (4 - (len(meta_bytes) % 4)) % 4
    header = b"GRPC" + struct.pack("<I", len(meta_bytes)) + meta_bytes + b"\x00" * pad_len

    def iter_cloud():
        yield header
        for arr in (pts_f32, cols_u8):
            if arr.size:
                data = memoryview(arr).cast("B")
                for i in range(0, len(data), 2**20):
                    yield data[i:i+2**20].tobytes()

    length = len(header) + pts_f32.nbytes + cols_u8.nbytes
    return StreamingResponse(iter_cloud(), media_type="application/octet-stream",
                             headers={"Content-Length": str(length)})


@app.get("/api/jobs/{job_id}/dem")
def api_get_dem(job_id: str) -> dict:
    job = _JOBS.get(job_id)
    if not job or not job.result or not job.result.dem:
        raise HTTPException(status_code=404, detail="暂无 DEM 网格")
    dem = job.result.dem
    grid = np.where(np.isfinite(dem.elev), np.round(dem.elev, 3), None).tolist()
    return {
        "cols": dem.cols,
        "rows": dem.rows,
        "xllcorner": round(dem.xllcorner, 3),
        "yllcorner": round(dem.yllcorner, 3),
        "cell_size": round(dem.cell_size, 3),
        "min_elev": round(dem.min_elev, 3),
        "max_elev": round(dem.max_elev, 3),
        "grid": grid,
    }


@app.post("/api/jobs/{job_id}/bake")
def api_trigger_bake(job_id: str, req: BakeJobRequest) -> dict:
    job = _JOBS.get(job_id)
    if not job or not job.result:
        raise HTTPException(status_code=404, detail="暂无可烘焙的重建结果")
    if job.bake_status == "baking":
        return {"job_id": job_id, "status": "baking", "progress": job.bake_progress, "message": job.bake_message}

    job.bake_status = "baking"
    job.bake_progress = 0.02
    job.bake_message = "正在启动自动烘焙..."

    def _bg():
        with _JOB_EXEC_LOCK:
            _execute_bake_for_job(
                job,
                texture_size=int(req.texture_size or 2048),
                target_triangles=int(req.target_triangles or 260_000),
                method=(req.method or job.cfg.bake_method or "tsdf"),
            )

    threading.Thread(target=_bg, daemon=True).start()
    return {"job_id": job_id, "status": "baking"}


@app.get("/api/jobs/{job_id}/bake/status")
def api_bake_status(job_id: str) -> dict:
    job = _JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="任务不存在")
    baked = job.result.baked_mesh if job.result else None
    return {
        "job_id": job_id,
        "status": job.bake_status,
        "progress": round(float(job.bake_progress), 3),
        "message": job.bake_message,
        "error": job.bake_error,
        "has_baked_mesh": baked is not None,
        "bake_summary": baked.summary_dict() if baked is not None else None,
    }


@app.get("/api/jobs/{job_id}/baked_mesh")
def api_get_baked_mesh(job_id: str) -> Response:
    from kv_slam.baker import serialize_baked_mesh_binary

    job = _JOBS.get(job_id)
    if not job or not job.result or job.result.baked_mesh is None:
        raise HTTPException(status_code=404, detail="暂无已烘焙的三维贴图模型")
    payload = serialize_baked_mesh_binary(job.result.baked_mesh)
    return Response(content=payload, media_type="application/octet-stream")


@app.post("/api/jobs/{job_id}/export")
def api_export_job(job_id: str, req: ExportRequest) -> dict:
    from kv_slam.postprocess import (
        export_colmap_sparse,
        export_esri_asc_dem,
        export_mesh_obj_glb,
        export_ply,
        export_raw_ply,
        export_trajectory_geojson,
        export_trajectory_tum,
        export_xyz,
        save_kvmap_archive,
    )

    job = _JOBS.get(job_id)
    if not job or not job.result:
        raise HTTPException(status_code=404, detail="暂无可导出的重建结果")
    res = job.result
    out_dir = Path(req.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    safe = "".join(c if c.isalnum() or c in ("-", "_", ".") else "_" for c in res.session_name) or "georelief"
    files: Dict[str, str] = {}

    fmts = {f.lower() for f in req.formats}
    if fmts.intersection({"glb", "obj"}):
        if job.bake_status == "baking":
            raise HTTPException(status_code=409, detail="正在烘焙，请在完成后导出最新模型。")
        if job.bake_status == "error":
            raise HTTPException(status_code=409, detail=job.bake_error or "烘焙失败，请重新烘焙后导出。")
    if "raw_ply" in fmts:
        files["raw_ply"] = str(export_raw_ply(out_dir / f"{safe}_keyframes_raw.ply", res))
    if "ply" in fmts:
        files["ply"] = str(export_ply(out_dir / f"{safe}_cloud.ply", res.points_xyz, res.colors_rgb))
    if "xyz" in fmts:
        files["xyz"] = str(export_xyz(out_dir / f"{safe}_cloud.xyz", res.points_xyz, res.colors_rgb))
    if "obj" in fmts or "glb" in fmts:
        from kv_slam.baker import bake_textured_mesh, export_baked_glb, export_baked_obj

        baked = res.baked_mesh
        if baked is None and len(res.points_xyz) >= 64:
            try:
                baked = bake_textured_mesh(
                    points_xyz=res.points_xyz,
                    colors_rgb=res.colors_rgb,
                    keyframes=res.keyframes,
                    keyframe_poses_world=res.keyframe_poses_world,
                    image_size=res.image_size,
                    georef_aligned=res.georef.aligned,
                    texture_size=job.cfg.bake_texture_size,
                    target_triangles=job.cfg.bake_target_triangles,
                    method=job.cfg.bake_method,
                    projection=getattr(res, "projection", "pinhole"),
                    source_video_path=res.source_video_path,
                    source_image_paths=res.source_image_paths,
                    video_rotation_deg=res.effective_video_rotation_deg,
                    video_frame_times_ms=res.video_frame_times_ms,
                    video_stride=res.video_stride,
                    video_auto_orientation=res.video_auto_orientation,
                )
                res.baked_mesh = baked
            except Exception as exc:
                raise HTTPException(status_code=500, detail=f"贴图烘焙失败，未生成模型。{exc}") from exc

        if baked is not None:
            if "glb" in fmts:
                files["glb"] = str(export_baked_glb(baked, out_dir / f"{safe}_baked.glb"))
            if "obj" in fmts:
                files.update(export_baked_obj(baked, out_dir / f"{safe}_baked.obj"))
        else:
            mesh_out = export_mesh_obj_glb(
                res.points_xyz,
                res.colors_rgb,
                out_obj=(out_dir / f"{safe}_mesh.obj") if "obj" in fmts else None,
                out_glb=(out_dir / f"{safe}_mesh.glb") if "glb" in fmts else None,
            )
            files.update(mesh_out)
    if "asc" in fmts and res.dem is not None:
        files["asc"] = str(
            export_esri_asc_dem(
                out_dir / f"{safe}_dem.asc",
                res.dem,
                origin_lat=res.georef.origin_lat,
                origin_lon=res.georef.origin_lon,
            )
        )
    if "tum" in fmts:
        ts_sec = [t / 1000.0 for t in res.frame_timestamps_ms]
        files["tum"] = str(export_trajectory_tum(out_dir / f"{safe}_trajectory.tum", ts_sec, res.frame_poses_world))
    if "geojson" in fmts:
        files["geojson"] = str(
            export_trajectory_geojson(out_dir / f"{safe}_trajectory.geojson", res.session_name, res.frame_poses_world, res.georef)
        )
    if "colmap" in fmts:
        kf_ids = sorted(res.keyframes.keys())
        kf_intr = {k: res.keyframes[k].intrinsic for k in kf_ids}
        files["colmap"] = str(
            export_colmap_sparse(
                out_dir / f"{safe}_colmap",
                kf_ids,
                res.keyframe_poses_world,
                kf_intr,
                res.image_size,
                res.points_xyz,
                res.colors_rgb,
                projection=getattr(res, "projection", "pinhole"),
            )
        )
    if "kvmap" in fmts:
        files["kvmap"] = str(
            save_kvmap_archive(
                out_dir / f"{safe}.kvmap",
                metadata=_summarize_result(res),
                kf_poses=res.keyframe_poses_world,
                points_xyz=res.points_xyz,
                colors_rgb=res.colors_rgb,
            )
        )

    return {"output_dir": str(out_dir), "files": files}


@app.websocket("/ws/jobs/{job_id}")
async def ws_job_stream(websocket: WebSocket, job_id: str) -> None:
    await websocket.accept()
    job = _JOBS.get(job_id)
    if not job:
        await websocket.send_json({"type": "error", "message": "任务不存在"})
        await websocket.close()
        return

    q: asyncio.Queue = asyncio.Queue(maxsize=64)
    job.subscribers.append(q)
    try:
        if job.latest_progress:
            await websocket.send_json(job.latest_progress)
        while True:
            msg = await q.get()
            await websocket.send_json(msg)
            mtype = msg.get("type")
            if mtype in ("error", "bake_completed", "bake_error"):
                break
            if mtype == "completed" and not msg.get("auto_bake_pending"):
                break
    except WebSocketDisconnect:
        pass
    finally:
        if q in job.subscribers:
            job.subscribers.remove(q)


def _start_parent_watchdog(parent_pid: int) -> None:
    """Exit cleanly as soon as the parent Flutter desktop app exits (zero orphaned Python processes)."""
    if parent_pid <= 0:
        return

    def _watch() -> None:
        if os.name == "nt":
            SYNCHRONIZE = 0x00100000
            INFINITE = 0xFFFFFFFF
            kernel32 = ctypes.windll.kernel32
            from ctypes import wintypes
            kernel32.OpenProcess.restype = wintypes.HANDLE
            handle = kernel32.OpenProcess(SYNCHRONIZE, False, parent_pid)
            if not handle:
                return  # os.kill(pid, 0) is not a safe liveness probe on Windows.
            try:
                signalled = kernel32.WaitForSingleObject(wintypes.HANDLE(handle), INFINITE) == 0
            finally:
                kernel32.CloseHandle(wintypes.HANDLE(handle))
            if signalled:
                os._exit(0)
            return
        while True:
            time.sleep(2.0)
            try:
                os.kill(parent_pid, 0)
            except OSError:
                os._exit(0)

    threading.Thread(target=_watch, daemon=True, name="parent-pid-watchdog").start()


def main() -> None:
    import argparse
    import uvicorn

    parser = argparse.ArgumentParser(description="GeoRelief Desktop KV-SLAM Engine Server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18765)
    parser.add_argument("--parent-pid", type=int, default=0)
    args = parser.parse_args()
    if args.parent_pid > 0:
        _start_parent_watchdog(args.parent_pid)
        # Flutter may own a Windows venv launcher. A runtime switch closes only
        # the launcher while the desktop process itself remains alive.
        if os.name == "nt" and os.getppid() != args.parent_pid:
            _start_parent_watchdog(os.getppid())
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
