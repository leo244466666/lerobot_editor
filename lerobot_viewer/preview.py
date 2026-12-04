# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import json
import os
import re
import threading
import time
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

import av
import numpy as np
import rerun as rr
import rerun.blueprint as rrb
from PIL import Image, ImageOps

from .export import VideoWriter
from .formats import DatasetError, digest, image_keys, video_keys
from .media import depth_feature, issue_runs, preview_bytes, preview_image, preview_jpeg, samples
from .projects import Conflict, Editing, locate, runs, total

TIMELINE = "edit_frame"


def safe_entity(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", name) + "_" + digest(name)[:6]


class Filmstrip:
    cell_width = 112
    cell_height = 64

    def __init__(self, length: int):
        self.step = max(1, (length + 159) // 160)
        self.count = (length + self.step - 1) // self.step
        self.columns = min(10, self.count)
        self.rows = (self.count + self.columns - 1) // self.columns
        self.image = Image.new("RGB", (self.columns * self.cell_width, self.rows * self.cell_height), "#18212c")
        self.filled: set[int] = set()

    def add(self, frame: int, image: Image.Image) -> None:
        cell = frame // self.step
        if cell not in self.filled:
            thumbnail = ImageOps.pad(image, (self.cell_width, self.cell_height), color="#18212c")
            self.image.paste(thumbnail, (cell % self.columns * self.cell_width, cell // self.columns * self.cell_height))
            self.filled.add(cell)

    def descriptor(self, key: str, channel: str) -> dict:
        return {"url": f"/api/recordings/{key}.jpg", "channel": channel, "step": self.step,
                "count": self.count, "columns": self.columns, "rows": self.rows,
                "cellWidth": self.cell_width, "cellHeight": self.cell_height}


class Previews:
    def __init__(self, editing: Editing, cache: Path):
        self.editing = editing
        self.cache = cache
        cache.mkdir(parents=True, exist_ok=True)
        self.slots = threading.Semaphore(2)
        self.locks = [threading.Lock() for _ in range(32)]

    def document(self, project: dict, view: str) -> dict:
        if view == "edited":
            return project["document"]
        clip = self.editing.clip(project["dataset"], project["episode"], 0, None)
        clip["id"] = digest(project["id"], "source")
        return {"clips": [clip], "patches": {}, "approvals": {}}

    def recording(self, project: dict, revision: int, view: str) -> dict:
        if project["revision"] != revision:
            raise Conflict("工程版本已变化")
        document = self.document(project, view)
        length = total(document)
        if not length:
            raise DatasetError("时间轴为空")
        sections = list(runs(document, 0, length))
        loaded = self.editing.episodes(document["clips"])
        base = next(iter(loaded.values()))
        cameras = video_keys(base.source.info) + image_keys(base.source.info)
        compressed = "libx264" in av.codecs_available
        # Field edits and seam decisions do not change the observation recording.
        layout = [(clip["dataset"], clip["episode"], clip["start"], clip["end"], clip["stamp"])
                  for clip in document["clips"]]
        key = digest("observation-v1", project["id"], layout, compressed)
        metadata, output, thumbnail = (self.cache / f"{key}.{ext}" for ext in ("json", "rrd", "jpg"))
        lock = self.locks[int(key[:4], 16) % len(self.locks)]
        with lock:
            cached = json.loads(metadata.read_text(encoding="utf-8")) if output.is_file() and metadata.is_file() else None
            if cached is None or (cached["filmstrip"] and not thumbnail.is_file()):
                with self.slots:
                    cached = self._render(project["id"], key, length, sections, loaded, cameras, base.source.fps, compressed)
                self._evict()

        field_specs = self.editing.field_specs(base)
        frames = []
        for section in sections:
            episode = loaded[section.clip["dataset"], section.clip["episode"]]
            for ordinal in range(section.start, section.end):
                item = self.editing.frame(document, section, episode, ordinal, field_specs)
                item["media"] = cached["media"][item["frame"]]
                frames.append(item)
        return {"key": key, "url": f"/api/recordings/{key}.rrd", "timeline": TIMELINE, "view": view,
                "revision": revision, "length": length, "fps": base.source.fps, "fields": field_specs,
                "cameras": cameras, "frames": frames, "filmstrip": cached["filmstrip"], "hasIssues": cached["hasIssues"]}

    def _evict(self) -> None:
        files = []
        for path in self.cache.glob("*.rrd"):
            try:
                files.append((path.stat().st_mtime, path))
            except FileNotFoundError:
                continue
        for modified, path in sorted(files)[:-16]:
            if modified < time.time() - 600:
                path.unlink(missing_ok=True)
                path.with_suffix(".json").unlink(missing_ok=True)
                path.with_suffix(".jpg").unlink(missing_ok=True)

    def _render(self, project_id, key, length, sections, loaded, cameras, fps, compressed) -> dict:
        camera_paths = {name: "/observation/" + safe_entity(name) for name in cameras}
        if cameras:
            views = [rrb.Spatial2DView(origin=path, contents=[path], name=name.removeprefix("observation.images."))
                     for name, path in camera_paths.items()]
            observation = rrb.Grid(*views, grid_columns=min(2, len(views)), name="Observation")
        else:
            observation = rrb.TextLogView(origin="/observation", name="Observation")
        blueprint = rrb.Blueprint(
            observation, rrb.TopPanel(state="hidden"), rrb.BlueprintPanel(state="hidden"),
            rrb.SelectionPanel(state="hidden"),
            rrb.TimePanel(state="hidden", timeline=TIMELINE, fps=fps, play_state="paused", loop_mode="off"),
        )

        alignments: list[dict] = [{} for _ in range(length)]
        strip = Filmstrip(length) if cameras else None
        filmstrip = None
        has_issues = False
        rate = Fraction(str(fps)).limit_denominator(1_000_000)
        with TemporaryDirectory(dir=self.cache, prefix=f"{key}-") as directory:
            temp = Path(directory)
            rrd = temp / "observation.rrd"
            with rr.RecordingStream(f"LeRobot Viewer/{project_id}", recording_id=key) as rec:
                rec.save(rrd, default_blueprint=blueprint)
                if not cameras:
                    rec.set_time(TIMELINE, sequence=0)
                    rec.log("/observation", rr.TextLog("此示教没有 Observation 相机"))
                for name in cameras:
                    movie = VideoWriter(temp / "camera.mp4", rate, False) if compressed else None
                    camera_issues = self._camera(rec, name, camera_paths[name], sections, loaded, alignments, movie, strip)
                    has_issues = has_issues or camera_issues
                    if strip is not None and strip.filled:
                        strip.image.save(temp / "filmstrip.jpg", "JPEG", quality=82)
                        filmstrip = strip.descriptor(key, name)
                        strip = None
                # Preserve every output frame on the sequence, including missing media.
                sequence = np.arange(length, dtype=np.int64)
                rec.send_columns("/output_frames", [rr.TimeColumn(TIMELINE, sequence=sequence)],
                                 rr.Scalars.columns(scalars=sequence))
                rec.flush()
                rec.disconnect()
            result = {"media": alignments, "filmstrip": filmstrip, "hasIssues": has_issues}
            manifest = temp / "manifest.json"
            manifest.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False), encoding="utf-8")
            os.replace(rrd, self.cache / f"{key}.rrd")
            if filmstrip:
                os.replace(temp / "filmstrip.jpg", self.cache / f"{key}.jpg")
            os.replace(manifest, self.cache / f"{key}.json")
            return result

    def _camera(self, rec, name, path, sections, loaded, alignments, movie, strip) -> bool:
        visible_frames = []
        size = None
        has_issues = False
        try:
            for section in sections:
                episode = loaded[section.clip["dataset"], section.clip["episode"]]
                ref = episode.spec.videos.get(name)
                file = ref.file if ref else None
                errors = []
                depth = depth_feature(episode.source.info["features"][name])
                for match in samples(episode, name, section.start, section.end):
                    frame = section.output + match.ordinal - section.start
                    image = None
                    if match.image is not None:
                        try:
                            image = preview_image(match, depth)
                        except (av.error.FFmpegError, ValueError, OSError, RuntimeError) as exc:
                            match.kind, match.message = "display", str(exc)
                    if image is not None:
                        if strip is not None:
                            strip.add(frame, image)
                        if movie is not None:
                            if size is None:
                                size = (max(2, image.width - image.width % 2), max(2, image.height - image.height % 2))
                            movie.add(av.VideoFrame.from_image(ImageOps.pad(image, size)), first=not visible_frames)
                            visible_frames.append(frame)
                        else:
                            rec.set_time(TIMELINE, sequence=frame)
                            rec.log(path, rr.EncodedImage(contents=preview_jpeg(image), media_type="image/jpeg"))
                    if match.kind:
                        rec.set_time(TIMELINE, sequence=frame)
                        rec.log(path, rr.Clear(recursive=False))
                        errors.append(match)
                    alignments[frame][name] = {
                        "file": file, "time": match.time, "pts": str(match.pts) if match.pts is not None else None,
                        "timeBase": str(match.time_base) if match.time_base is not None else None,
                        "status": match.kind or "ok", "message": match.message,
                        "deltaMs": 1000 * (match.time - float(episode.times[match.ordinal]) - ref.start)
                        if match.time is not None and ref is not None else None,
                    }
                if errors:
                    has_issues = True
                    self.editing.catalog.record_issues(episode.source.id, episode.spec.index, episode.stamp,
                                                       issue_runs(errors, name, file))
        finally:
            if movie is not None:
                movie.close()
        if movie is not None and visible_frames:
            asset = rr.AssetVideo(path=movie.path)
            timestamps = asset.read_frame_timestamps_nanos()
            if len(timestamps) != len(visible_frames):
                raise DatasetError(f"Observation 相机 {name} 的预览帧无法对齐")
            rec.log(path, asset, static=True)
            rec.send_columns(path, [rr.TimeColumn(TIMELINE, sequence=visible_frames)],
                             rr.VideoFrameReference.columns_nanos(timestamps))
            movie.path.unlink()
        return has_issues

    def still(self, project: dict, revision: int, frame: int, channel: str) -> bytes:
        if project["revision"] != revision:
            raise Conflict("工程版本已变化")
        selection = locate(project["document"], frame)
        clip = selection.clip
        episode = self.editing.episodes([clip])[clip["dataset"], clip["episode"]]
        if channel not in video_keys(episode.source.info) + image_keys(episode.source.info):
            raise DatasetError("找不到该相机")
        match = next(samples(episode, channel, selection.start, selection.end))
        if match.image is None:
            raise DatasetError(match.message or "该画面无法解码")
        return preview_bytes(match, depth_feature(episode.source.info["features"][channel]))
