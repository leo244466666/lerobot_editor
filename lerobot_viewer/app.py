# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import re
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .catalog import Catalog, Database, Missing
from .export import ExportJobs
from .formats import DatasetError
from .media import optical_flow_available
from .preview import Previews
from .projects import Conflict, Editing, Projects

Version = Literal["v2.1", "v3.0"]


class OpenFolder(BaseModel):
    path: str = Field(min_length=1)


class OpenProject(BaseModel):
    dataset: str = Field(min_length=1, max_length=80)
    episode: int = Field(ge=0)


class Operation(BaseModel):
    revision: int = Field(ge=0)
    request_id: str = Field(min_length=1, max_length=80)
    op: dict


class ExportRequest(BaseModel):
    revision: int = Field(ge=0)
    name: str = Field(min_length=1, max_length=160)
    output_dir: str | None = Field(None, min_length=1)
    version: Version | None = None
    training: Literal["mask", "standard"] = "mask"
    smoothing_actions: Literal["absolute", "next_state", "delta_state", "mask"] | None = None
    smoothing_state_field: str = Field("observation.state", min_length=1, max_length=256)
    history_offsets: list[int] = Field(default_factory=lambda: [0], min_length=1, max_length=4096)
    action_offsets: list[int] = Field(default_factory=lambda: [0], min_length=1, max_length=4096)


def create_app(*, roots: list[Path], state_dir: Path, export_dir: Path, dist: Path,
               profiles: dict, official_readers: dict[str, Path], profiles_dir: Path | None = None) -> FastAPI:
    db = Database(state_dir / "workbench.sqlite3")
    catalog = Catalog(db, roots)
    editing = Editing(catalog, profiles, profiles_dir)
    projects = Projects(db, editing)
    previews = Previews(editing, state_dir / "recordings")
    exports = ExportJobs(db, editing, export_dir, official_readers)

    @asynccontextmanager
    async def lifespan(app):
        yield
        with exports.lock:
            for flag in exports.cancelled.values():
                flag.set()
        catalog.workers.shutdown(wait=False, cancel_futures=True)
        exports.pool.shutdown(wait=False, cancel_futures=True)

    app = FastAPI(title="LeRobot Viewer", lifespan=lifespan, docs_url=None, redoc_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])

    @app.middleware("http")
    async def local_session(request: Request, call_next):
        if request.method != "GET" and request.url.path.startswith("/api/"):
            origin = request.headers.get("origin")
            if origin and urlsplit(origin).netloc.lower() != request.headers.get("host", "").lower():
                return JSONResponse({"detail": "请在本地工作台页面中操作"}, status_code=403)
            if request.headers.get("sec-fetch-site") == "cross-site":
                return JSONResponse({"detail": "该操作需要来自本地工作台"}, status_code=403)
        return await call_next(request)

    @app.exception_handler(DatasetError)
    async def format_error(request: Request, exc: DatasetError):
        return JSONResponse({"detail": str(exc)}, status_code=409 if isinstance(exc, Conflict) else 422)

    @app.exception_handler(Missing)
    async def missing_item(request: Request, exc: Missing):
        return JSONResponse({"detail": str(exc)}, status_code=404)

    @app.get("/api/config")
    def config():
        initial_root = catalog.root_info(catalog.initial_root) if catalog.initial_root else None
        return {"initialRoot": initial_root,
                "workspace": str(catalog.workspace), "exportDir": str(exports.output),
                "officialReaders": sorted(official_readers), "opticalFlow": optical_flow_available()}

    @app.get("/api/workspace/folders")
    def workspace_folders(parent: str = "", offset: int = Query(0, ge=0),
                          limit: int = Query(100, ge=1, le=250)):
        return catalog.workspace_children(parent, offset, limit)

    @app.post("/api/roots/open", status_code=202)
    def open_folder(request: OpenFolder):
        return catalog.open_folder(request.path)

    @app.get("/api/roots/{root}")
    def root_info(root: str):
        return catalog.root_info(root)

    @app.post("/api/roots/{root}/scan", status_code=202)
    def scan(root: str):
        return catalog.scan(root)

    @app.get("/api/roots/{root}/tree")
    def tree(root: str, parent: str = "", offset: int = Query(0, ge=0), limit: int = Query(100, ge=1, le=250)):
        return catalog.children(root, parent, offset, limit)

    @app.get("/api/roots/{root}/find")
    def find(root: str, q: str = Query(min_length=1, max_length=256),
             offset: int = Query(0, ge=0), limit: int = Query(100, ge=1, le=250)):
        return catalog.find(root, q.strip(), offset, limit)

    @app.get("/api/datasets/{dataset}")
    def dataset_info(dataset: str):
        return catalog.dataset(dataset)

    @app.get("/api/datasets/{dataset}/episodes")
    def episodes(dataset: str, offset: int = Query(0, ge=0), limit: int = Query(100, ge=1, le=250),
                 issues: bool = False):
        return catalog.episode_page(dataset, offset, limit, issues)

    @app.get("/api/datasets/{dataset}/episodes/{episode}/issues")
    def episode_issues(dataset: str, episode: int):
        return catalog.episode_issues(dataset, episode)

    @app.post("/api/projects/open")
    def open_project(request: OpenProject):
        return projects.open(request.dataset, request.episode)

    @app.get("/api/projects/{project}")
    def project_state(project: str):
        return projects.get(project)

    @app.post("/api/projects/{project}/operations")
    def apply_operation(project: str, request: Operation):
        return projects.apply(project, request.revision, request.request_id, request.op)

    @app.get("/api/projects/{project}/stationary-ranges")
    def stationary_ranges(project: str, rev: int = Query(ge=0),
                          tolerance: float = Query(0.0, ge=0, allow_inf_nan=False)):
        state = projects.get(project)
        if state["revision"] != rev:
            raise Conflict("工程已更新，请重新检测静帧")
        return {"revision": rev, "tolerance": tolerance,
                "ranges": editing.stationary_ranges(state["document"], tolerance)}

    @app.get("/api/projects/{project}/recording")
    def preview(project: str, rev: int = Query(ge=0), view: Literal["source", "edited"] = "edited"):
        return previews.recording(projects.get(project), rev, view)

    @app.get("/api/projects/{project}/window", include_in_schema=False)
    def legacy_preview(project: str, rev: int = Query(ge=0), frame: int = Query(ge=0),
                       view: Literal["source", "edited"] = "edited"):
        result = previews.recording(projects.get(project), rev, view)
        if frame >= result["length"]:
            raise DatasetError("帧号超出可播放范围")
        return {**result, "start": 0, "end": result["length"]}

    @app.get("/api/projects/{project}/seams/{key}")
    def seam(project: str, key: str, rev: int = Query(ge=0)):
        state = projects.get(project)
        if state["revision"] != rev:
            raise Conflict("工程版本已变化")
        return editing.assessment(state["document"], key)

    @app.get("/api/projects/{project}/pose-reconstruction")
    def pose_reconstruction(project: str, rev: int = Query(ge=0), key: str | None = None):
        state = projects.get(project)
        if state["revision"] != rev:
            raise Conflict("工程版本已变化")
        return editing.pose_reconstruction(state["document"], key)

    @app.get("/api/projects/{project}/frames/{frame}/image")
    def still(project: str, frame: int, rev: int = Query(ge=0), channel: str = Query(min_length=1)):
        contents = previews.still(projects.get(project), rev, frame, channel)
        return Response(contents, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.get("/api/recordings/{key}.{extension}")
    def recording(key: str, extension: Literal["rrd", "jpg"]):
        if not re.fullmatch(r"[0-9a-f]{32}", key):
            raise Missing("找不到录制")
        path = previews.cache / f"{key}.{extension}"
        if not path.is_file():
            raise Missing("预览已过期")
        content_type = "image/jpeg" if extension == "jpg" else "application/octet-stream"
        return FileResponse(path, media_type=content_type, headers={"Cache-Control": "private, max-age=300"})

    @app.get("/api/projects/{project}/exports")
    def list_exports(project: str):
        projects.get(project)
        return exports.project_jobs(project)

    @app.post("/api/projects/{project}/exports", status_code=202)
    def start_export(project: str, request: ExportRequest):
        state = projects.get(project)
        if state["revision"] != request.revision:
            raise Conflict("工程版本已变化，请重新打开导出窗口")
        if request.smoothing_actions is None and any(
            cut["smoothing"] and cut["smoothing"]["enabled"] for cut in state["seams"]
        ):
            raise DatasetError("含合成帧的工程须选择导出动作语义")
        data = request.model_dump()
        if data["version"] is None:
            data["version"] = catalog.dataset(state["dataset"])["version"]
        return exports.start(state, data)

    @app.get("/api/exports/{job}")
    def export_state(job: str):
        return exports.get(job)

    @app.post("/api/exports/{job}/cancel", status_code=202)
    def cancel_export(job: str):
        return exports.cancel(job)

    @app.get("/", include_in_schema=False)
    def index():
        path = dist / "index.html"
        if not path.is_file():
            raise HTTPException(503, "网页资源尚未构建，可在前端开发服务中访问工作台")
        return FileResponse(path)

    for name in ("assets", "rerun"):
        app.mount("/" + name, StaticFiles(directory=dist / name, check_dir=False), name=name)
    return app
