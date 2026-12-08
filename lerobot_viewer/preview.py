# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import json
import math
import os
import re
import threading
import time
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import av
import numpy as np
import rerun as rr
import rerun.blueprint as rrb
from PIL import Image, ImageOps

from .export import VideoWriter
from .formats import DatasetError, Episode, digest, dimensions, encode_value, image_keys, video_keys
from .media import blend_samples, depth_feature, issue_runs, load_opencv, preview_bytes, preview_image, preview_jpeg, samples
from .projects import Blend, Conflict, Editing, Run, blend_endpoints, span_at, timeline

TIMELINE = "edit_frame"
JOINT_ANGLES = "/observation/joint_angles"


def safe_entity(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", name) + "_" + digest(name)[:6]


@dataclass(frozen=True)
class JointCurve:
    path: str
    label: str
    values: np.ndarray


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
        sections = list(timeline(document))
        length = sum(section.length for section in sections)
        if not length:
            raise DatasetError("时间轴为空")
        loaded = self.editing.episodes(document["clips"])
        base = next(iter(loaded.values()))
        cameras = video_keys(base.source.info) + image_keys(base.source.info)
        compressed = "libx264" in av.codecs_available
        field_specs = self.editing.field_specs(base)
        frames = []
        for section in sections:
            if isinstance(section, Blend):
                frames.extend(self._blend_frames(document, section, loaded, field_specs))
            else:
                episode = loaded[section.clip["dataset"], section.clip["episode"]]
                for ordinal in range(section.start, section.end):
                    frames.append(self.editing.frame(document, section, episode, ordinal, field_specs))
        curves, joint_message = self._joint_curves(base, frames)
        layout = [(clip["dataset"], clip["episode"], clip["start"], clip["end"], clip["stamp"])
                  for clip in document["clips"]]
        curve_signature = [(curve.path, curve.label, sha256(curve.values.tobytes()).hexdigest()) for curve in curves]
        transitions = [(section.key, section.length, section.video) for section in sections if isinstance(section, Blend)]
        signature = ["observation-v3", project["id"], layout, transitions, compressed, curve_signature, joint_message]
        if any(mode == "morph" for _, _, mode in transitions) and any(
            not depth_feature(base.source.info["features"][name]) for name in cameras
        ):
            # OpenCV 5 changed interpolation in remap, so reuse only matching morph renders.
            signature.append(load_opencv().__version__)
        key = digest(*signature)
        metadata, output, thumbnail = (self.cache / f"{key}.{ext}" for ext in ("json", "rrd", "jpg"))
        lock = self.locks[int(key[:4], 16) % len(self.locks)]
        with lock:
            cached = json.loads(metadata.read_text(encoding="utf-8")) if output.is_file() and metadata.is_file() else None
            if cached is None or (cached["filmstrip"] and not thumbnail.is_file()):
                with self.slots:
                    cached = self._render(project["id"], key, length, sections, loaded, cameras, base.source.fps,
                                          compressed, curves, joint_message)
                self._evict()

        for frame in frames:
            frame["media"] = cached["media"][frame["frame"]]
        return {"key": key, "url": f"/api/recordings/{key}.rrd", "timeline": TIMELINE, "view": view,
                "revision": revision, "length": length, "fps": base.source.fps, "fields": field_specs,
                "cameras": cameras, "frames": frames, "filmstrip": cached["filmstrip"], "hasIssues": cached["hasIssues"]}

    def _blend_frames(self, document: dict, section: Blend, loaded, specs: list[dict]):
        before, after, left, right = blend_endpoints(section, loaded)
        a = self.editing.frame(document, Run(section.left, section.output - 1, left, left + 1), before, left, [])
        b = self.editing.frame(document, Run(section.right, section.output + section.length, right, right + 1),
                               after, right, [])
        names = [spec["name"] for spec in specs]
        for index, values in enumerate(self.editing.blend_rows(document, section, loaded, names)):
            yield {"frame": section.output + index, "clip": section.left["id"], "source": a["source"],
                   "task": a["task"], "media": {},
                   "synthetic": {"key": section.key, "index": index, "count": section.length, "video": section.video,
                                 "left": a["source"], "right": b["source"]},
                   "fields": {name: {"raw": None, "value": encode_value(value), "changed": False}
                              for name, value in values.items()}}

    def _joint_curves(self, episode: Episode, frames: list[dict]) -> tuple[list[JointCurve], str]:
        try:
            columns = self.editing.joint_columns(episode)
        except DatasetError as exc:
            return [], str(exc)

        profile = self.editing.profile(episode.source)
        aliases = {(mapping.get("field", "observation.state"), mapping["index"]): name
                   for name, mapping in (profile.get("joints") or {}).items()}
        curves = []
        for field, indices in columns:
            rows = [frame["fields"].get(field, {}).get("value") for frame in frames]
            feature = episode.source.info["features"].get(field, {})
            shape = feature.get("shape")
            first = next((row for row in rows if row is not None), [])
            count = math.prod(shape) if shape else np.asarray(first, dtype=object).size
            axes = np.asarray([i for i in (range(count) if indices is None else indices) if i < count], dtype=np.int64)
            if not axes.size:
                continue
            values = np.full((axes.size, len(frames)), np.nan)
            for frame, row in enumerate(rows):
                if row is None:
                    continue
                try:
                    sample = np.asarray(row, dtype=np.float64).reshape(-1)
                except (TypeError, ValueError, OverflowError):
                    continue
                present = axes < sample.size
                values[present, frame] = sample[axes[present]]
            labels = dimensions(feature, count, profile.get("fields", {}).get(field, {}))
            for index, series in zip(axes.tolist(), values, strict=True):
                if np.isfinite(series).any():
                    dimension = labels[index]
                    name = aliases.get((field, index), dimension["name"])
                    if name == str(index):
                        name = f"{field.removeprefix('observation.')}[{index}]"
                    label = f"{name} ({dimension['unit']})" if dimension["unit"] else name
                    curves.append(JointCurve(f"{JOINT_ANGLES}/{safe_entity(field)}/{index}", label, series))
        return curves, "" if curves else "此时间轴没有可绘制的关节角数值"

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

    def _render(self, project_id, key, length, sections, loaded, cameras, fps, compressed, curves, joint_message) -> dict:
        camera_paths = {name: "/observation/" + safe_entity(name) for name in cameras}
        camera_views = [rrb.Spatial2DView(origin=path, contents=[path], name=name.removeprefix("observation.images."))
                        for name, path in camera_paths.items()]
        empty_cameras = [f"/observation/empty_camera/{slot}" for slot in range(len(camera_views), 3)]
        if len(camera_views) > 3:
            camera_tiles = [*camera_views[:2], rrb.Tabs(*camera_views[2:], name="相机")]
        else:
            camera_tiles = [*camera_views, *(rrb.TextLogView(origin=path, name=f"相机 {slot}")
                                             for slot, path in enumerate(empty_cameras, start=len(camera_views) + 1))]
        if curves:
            joint_view = rrb.TimeSeriesView(
                origin=JOINT_ANGLES, name="关节角曲线", plot_legend=rrb.PlotLegend(visible=True),
                time_ranges=[rrb.VisibleTimeRange(
                    TIMELINE, start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite(),
                )],
            )
        else:
            joint_view = rrb.TextLogView(origin=JOINT_ANGLES, name="关节角曲线")
        blueprint = rrb.Blueprint(
            rrb.Grid(*camera_tiles, joint_view, grid_columns=2, name="Observation"),
            rrb.TopPanel(state="hidden"), rrb.BlueprintPanel(state="hidden"),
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
                rec.set_time(TIMELINE, sequence=0)
                for path in empty_cameras:
                    rec.log(path, rr.TextLog("此示教没有对应相机"))
                if joint_message:
                    rec.log(JOINT_ANGLES, rr.TextLog(joint_message))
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
                for curve in curves:
                    rec.log(curve.path, rr.SeriesLines(names=curve.label), static=True)
                    finite = np.isfinite(curve.values)
                    rec.send_columns(curve.path, [rr.TimeColumn(TIMELINE, sequence=sequence[finite])],
                                     rr.Scalars.columns(scalars=curve.values[finite]))
                    for gap in np.flatnonzero(finite[:-1] & ~finite[1:]) + 1:
                        rec.set_time(TIMELINE, sequence=int(gap))
                        rec.log(curve.path, rr.Clear(recursive=False))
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
                synthetic = isinstance(section, Blend)
                if isinstance(section, Blend):
                    episode, after, left, right = blend_endpoints(section, loaded)
                    stream = blend_samples(episode, after, left, right, name, section.length, section.video)
                    ref, start = None, 0
                else:
                    episode = loaded[section.clip["dataset"], section.clip["episode"]]
                    stream = samples(episode, name, section.start, section.end)
                    ref, start = episode.spec.videos.get(name), section.start
                file = ref.file if ref else None
                errors = []
                depth = depth_feature(episode.source.info["features"][name])
                for match in stream:
                    frame = section.output + match.ordinal - start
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
                        "status": match.kind or ("synthetic" if synthetic else "ok"), "message": match.message,
                        "deltaMs": 1000 * (match.time - float(episode.times[match.ordinal]) - ref.start)
                        if match.time is not None and ref is not None else None,
                    }
                if errors:
                    has_issues = True
                    if not synthetic:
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
        selection = span_at(project["document"], frame)
        clips = [selection.left, selection.right] if isinstance(selection, Blend) else [selection.clip]
        loaded = self.editing.episodes(clips)
        episode = next(iter(loaded.values()))
        if channel not in video_keys(episode.source.info) + image_keys(episode.source.info):
            raise DatasetError("找不到该相机")
        if isinstance(selection, Blend):
            before, after, left, right = blend_endpoints(selection, loaded)
            index = frame - selection.output
            match = next(blend_samples(before, after, left, right, channel, selection.length, selection.video,
                                       range(index, index + 1)))
        else:
            ordinal = selection.start + frame - selection.output
            match = next(samples(episode, channel, ordinal, ordinal + 1))
        if match.image is None:
            raise DatasetError(match.message or "该画面无法解码")
        return preview_bytes(match, depth_feature(episode.source.info["features"][channel]))
