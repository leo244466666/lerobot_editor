# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import json
import math
import os
import re
import threading
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import rerun as rr
import rerun.blueprint as rrb
from rerun.urdf import UrdfTree

from .formats import DatasetError, Episode, digest, image_keys, video_keys
from .media import depth_feature, issue_runs, preview_bytes, samples
from .projects import Conflict, Editing, locate, runs, total

TIMELINE = "edit_frame"
WINDOW_SIZE = 120


def safe_entity(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", name) + "_" + digest(name)[:6]


def vector(value) -> np.ndarray | None:
    try:
        array = np.asarray(value, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        return None
    if not array.size or not np.isfinite(array).all():
        return None
    return array


@lru_cache(maxsize=4)
def robot_model(path: str) -> UrdfTree:
    return UrdfTree.from_file_path(Path(path).expanduser(), entity_path_prefix="/world/robot")


def log_robot(rec: rr.RecordingStream, frame: dict, profile: dict, model: UrdfTree | None) -> None:
    def field(name: str) -> np.ndarray | None:
        return vector(frame["fields"].get(name, {}).get("value"))

    for label, pose in profile.get("poses", {}).items():
        values = field(pose["field"])
        position_indices = pose.get("xyz", [0, 1, 2])
        rotation_indices = pose.get("xyzw", [])
        if values is None or any(not 0 <= i < len(values) for i in [*position_indices, *rotation_indices]):
            continue
        position = values[position_indices] * pose.get("scale_to_meters", 1.0)
        if len(position) != 3:
            continue
        path = "/world/poses/" + safe_entity(label)
        if len(rotation_indices) == 4:
            quaternion = values[rotation_indices]
            norm = np.linalg.norm(quaternion)
            if norm > 0:
                rec.log(path, rr.Transform3D(translation=position, quaternion=rr.Quaternion(xyzw=quaternion / norm)))
                continue
        rec.log(path, rr.Transform3D(translation=position))

    if model is None:
        return
    positions: dict[str, float] = {}
    for name, mapping in profile.get("joints", {}).items():
        values = field(mapping.get("field", "observation.state"))
        index = mapping["index"]
        if values is not None and 0 <= index < len(values):
            positions[name] = float(values[index]) * mapping.get("scale", 1.0) + mapping.get("offset", 0.0)
    for joint in model.joints():
        value = positions.get(joint.name)
        mimic = joint.mimic
        if mimic is not None and mimic.joint in positions:
            value = positions[mimic.joint] * mimic.multiplier + mimic.offset
        if value is not None and math.isfinite(value):
            # The URDF loader puts static geometry under /world/robot and logs a frame graph.
            rec.log("/world/joints/" + safe_entity(joint.name), joint.compute_transform(value, clamp=False))


class Previews:
    def __init__(self, editing: Editing, cache: Path):
        self.editing = editing
        self.cache = cache
        cache.mkdir(parents=True, exist_ok=True)
        # Bound concurrent transcoding independently of the HTTP thread pool.
        self.slots = threading.Semaphore(2)
        self.locks = [threading.Lock() for _ in range(32)]

    def document(self, project: dict, view: str) -> dict:
        if view == "edited":
            return project["document"]
        clip = self.editing.clip(project["dataset"], project["episode"], 0, None)
        clip["id"] = digest(project["id"], "source")
        return {"clips": [clip], "patches": {}, "approvals": {}}

    def window(self, project: dict, revision: int, view: str, frame: int) -> dict:
        if project["revision"] != revision:
            raise Conflict("工程版本已变化")
        document = self.document(project, view)
        length = total(document)
        if not 0 <= frame < length:
            raise DatasetError("帧号超出可播放范围")
        start = frame // WINDOW_SIZE * WINDOW_SIZE
        end = min(length, start + WINDOW_SIZE)
        sections = list(runs(document, start, end))
        loaded = self.editing.episodes([section.clip for section in sections])
        profile = self.editing.profile(next(iter(loaded.values())).source)
        key = digest(project["id"], revision, view, start, length, document, profile)
        metadata = self.cache / f"{key}.json"
        path = self.cache / f"{key}.rrd"
        lock = self.locks[int(key[:4], 16) % len(self.locks)]
        with lock:
            if metadata.is_file() and path.is_file():
                return json.loads(metadata.read_text(encoding="utf-8"))
            with self.slots:
                result = self._create(project, document, view, revision, key, start, end, length, sections, loaded)
            self._evict()
            return result

    def _evict(self) -> None:
        files = []
        for path in self.cache.glob("*.rrd"):
            try:
                files.append((path.stat().st_mtime, path))
            except FileNotFoundError:
                continue
        for modified, path in sorted(files)[:-64]:
            if modified < time.time() - 600:
                path.unlink(missing_ok=True)
                path.with_suffix(".json").unlink(missing_ok=True)

    def _create(self, project, document, view, revision, key, start, end, length, sections, loaded) -> dict:
        base: Episode = next(iter(loaded.values()))
        field_specs = self.editing.field_specs(base)
        cameras = [*video_keys(base.source.info), *image_keys(base.source.info)]
        camera_paths = {name: "/cameras/" + safe_entity(name) for name in cameras}
        field_paths = {item["name"]: "/signals/" + safe_entity(item["name"]) for item in field_specs}
        profile = self.editing.profile(base.source)
        poses = profile.get("poses", {})
        model = robot_model(profile["urdf"]) if profile.get("urdf") else None
        panels = []
        if cameras:
            panels.append(rrb.Grid(*(rrb.Spatial2DView(origin=camera_paths[name], name=name) for name in cameras),
                                   grid_columns=min(2, len(cameras)), name="Cameras"))
        if poses or model is not None:
            panels.append(rrb.Spatial3DView(origin="/world", name="Robot"))
        panels.append(rrb.TimeSeriesView(origin="/signals", name="Signals"))
        blueprint = rrb.Blueprint(
            rrb.Vertical(*panels),
            rrb.TimePanel(timeline=TIMELINE, fps=base.source.fps, play_state="paused"),
        )

        frames: list[dict] = []
        output = self.cache / f"{key}.rrd"
        temp = self.cache / f"{key}.working.rrd"
        temp_json = self.cache / f"{key}.working.json"
        try:
            with rr.RecordingStream(f"LeRobot Viewer/{project['id']}", recording_id=key) as rec:
                rec.save(temp, default_blueprint=blueprint)
                if model is not None:
                    model.log_to_recording(rec)
                for label in poses:
                    path = "/world/poses/" + safe_entity(label)
                    rec.log(path + "/origin", rr.Points3D([[0, 0, 0]], radii=0.012), static=True)
                for item in field_specs:
                    names = [d["name"] for d in item["dimensions"]]
                    if names:
                        rec.log(field_paths[item["name"]], rr.SeriesLines(names=names), static=True)
                for section in sections:
                    episode = loaded[section.clip["dataset"], section.clip["episode"]]
                    offset = len(frames)
                    for ordinal in range(section.start, section.end):
                        item = self.editing.frame(document, section, episode, ordinal, field_specs)
                        frames.append(item)
                        rec.set_time(TIMELINE, sequence=item["frame"])
                        rec.log("/source", rr.TextLog(
                            f"{item['source']['label']} · episode {episode.spec.index} · frame {episode.frames[ordinal]}"
                        ))
                        for name, element in item["fields"].items():
                            value = vector(element["value"]) if element["value"] is not None else None
                            if value is not None and len(value) <= 2048:
                                rec.log(field_paths[name], rr.Scalars(value))
                        log_robot(rec, item, profile, model)
                    for name in cameras:
                        ref = episode.spec.videos.get(name)
                        file = ref.file if ref else None
                        errors = []
                        deep = depth_feature(episode.source.info["features"][name])
                        for match in samples(episode, name, section.start, section.end):
                            index = offset + match.ordinal - section.start
                            item = frames[index]
                            rec.set_time(TIMELINE, sequence=item["frame"])
                            if match.image is not None:
                                try:
                                    contents = preview_bytes(match, deep)
                                except (ValueError, OSError, RuntimeError) as exc:
                                    match.kind, match.message = "display", str(exc)
                                else:
                                    rec.log(camera_paths[name], rr.EncodedImage(contents=contents, media_type="image/jpeg"))
                            if match.kind:
                                rec.log(camera_paths[name], rr.Clear(recursive=False))
                                errors.append(match)
                            item["media"][name] = {
                                "file": file, "time": match.time, "pts": str(match.pts) if match.pts is not None else None,
                                "timeBase": str(match.time_base) if match.time_base is not None else None,
                                "status": match.kind or "ok", "message": match.message,
                                "deltaMs": 1000 * (match.time - float(episode.times[match.ordinal]) - ref.start)
                                if match.time is not None and ref is not None else None,
                            }
                        if errors:
                            self.editing.catalog.record_issues(episode.source.id, episode.spec.index, episode.stamp,
                                                               issue_runs(errors, name, file))
                self._trajectories(rec, frames, poses, start)
                rec.flush()
                rec.disconnect()
            result = {"key": key, "url": f"/api/recordings/{key}.rrd", "timeline": TIMELINE, "view": view,
                      "revision": revision, "start": start, "end": end, "length": length, "fps": base.source.fps,
                      "fields": field_specs, "cameras": cameras, "frames": frames}
            temp_json.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False), encoding="utf-8")
            os.replace(temp, output)
            os.replace(temp_json, output.with_suffix(".json"))
            return result
        finally:
            temp.unlink(missing_ok=True)
            temp_json.unlink(missing_ok=True)

    @staticmethod
    def _trajectories(rec, frames: list[dict], poses: dict, start: int) -> None:
        rec.set_time(TIMELINE, sequence=start)
        for label, pose in poses.items():
            segments: list[list[list[float]]] = []
            last_clip = None
            for frame in frames:
                sample = vector(frame["fields"].get(pose["field"], {}).get("value"))
                ids = pose.get("xyz", [0, 1, 2])
                if sample is None or len(ids) != 3 or any(not 0 <= index < len(sample) for index in ids):
                    last_clip = None
                    continue
                if frame["clip"] != last_clip:
                    last_clip = frame["clip"]
                    segments.append([])
                segments[-1].append((sample[ids] * pose.get("scale_to_meters", 1.0)).tolist())
            segments = [line for line in segments if len(line) > 1]
            if segments:
                rec.log("/world/trajectories/" + safe_entity(label), rr.LineStrips3D(segments))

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
