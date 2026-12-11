# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import copy
import json
import math
import uuid
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np
import pyarrow as pa

from .catalog import Catalog, Database, Missing
from .formats import (
    INDEX_FIELDS, DatasetError, Episode, Source, digest, dimensions, encode_value,
    field_group, image_keys, load_episode, numeric_leaf, typed_array, video_keys,
)
from .kinematics import PoseSolver, prepare_pose_solver
from .media import load_opencv
from .smoothing import blend_value, component_indices, frame_count, pose_fields, required_frames, settings, vector, video_mode, weight

SCHEMA = """
CREATE TABLE IF NOT EXISTS projects (
    id TEXT PRIMARY KEY, dataset_id TEXT NOT NULL, episode INTEGER NOT NULL,
    revision INTEGER NOT NULL, head INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS project_history (
    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    slot INTEGER NOT NULL, document TEXT NOT NULL, PRIMARY KEY (project_id, slot)
);
CREATE TABLE IF NOT EXISTS project_operations (
    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    request_id TEXT NOT NULL, PRIMARY KEY (project_id, request_id)
);
"""

JOINT_FIELDS = {"joint_angle", "joint_angles", "joint_pos", "joint_positions", "joint_position", "qpos"}


class Conflict(DatasetError):
    pass


def size(clip: dict) -> int:
    return clip["end"] - clip["start"]


def total(document: dict) -> int:
    return sum(section.length for section in timeline(document))


def int_arg(value: object, label: str) -> int:
    if type(value) is not int:
        raise DatasetError(f"{label} 必须是整数")
    return value


def joint_span(bounds: list[tuple[int | float, int | float]], sample: tuple[int | float, ...],
               tolerance: float) -> list[tuple[int | float, int | float]] | None:
    extended = [(min(low, value), max(high, value)) for (low, high), value in zip(bounds, sample, strict=True)]
    return extended if all(high - low <= tolerance for low, high in extended) else None


def new_clip(dataset: str, episode: int, start: int, end: int, length: int, stamp: str, label: str) -> dict:
    if not 0 <= start < end <= length:
        raise DatasetError("片段范围超出源 episode")
    return {"id": uuid.uuid4().hex, "dataset": dataset, "episode": episode, "start": start, "end": end,
            "sourceLength": length, "stamp": stamp, "label": label}


@dataclass(frozen=True)
class Run:
    clip: dict
    output: int
    start: int
    end: int

    @property
    def length(self) -> int:
        return self.end - self.start


@dataclass(frozen=True)
class Blend:
    left: dict
    right: dict
    output: int
    length: int
    video: str
    reconstruct_pose: bool = False

    @property
    def key(self) -> str:
        return seam_key(self.left, self.right)


def timeline(document: dict) -> Iterator[Run | Blend]:
    clips = document["clips"]
    smoothing = document.get("smoothing", {})
    offset = 0
    for index, clip in enumerate(clips):
        section = Run(clip, offset, clip["start"], clip["end"])
        yield section
        offset += section.length
        if index + 1 < len(clips):
            right = clips[index + 1]
            transition = smoothing.get(seam_key(clip, right))
            if transition and transition["enabled"]:
                yield Blend(clip, right, offset, transition["frames"], transition["video"],
                            transition.get("reconstructPose", False))
                offset += transition["frames"]


def runs(document: dict, start: int, end: int) -> Iterator[Run]:
    for section in timeline(document):
        if section.output >= end:
            break
        if isinstance(section, Blend):
            continue
        offset, clip = section.output, section.clip
        left, right = max(offset, start), min(offset + section.length, end)
        if left < right:
            yield Run(clip, left, clip["start"] + left - offset, clip["start"] + right - offset)


def locate(document: dict, frame: int) -> Run:
    section = span_at(document, frame)
    if isinstance(section, Blend):
        raise DatasetError("请在接头设置中调整该合成帧")
    ordinal = section.start + frame - section.output
    return Run(section.clip, frame, ordinal, ordinal + 1)


def span_at(document: dict, frame: int) -> Run | Blend:
    for section in timeline(document):
        if section.output <= frame < section.output + section.length:
            return section
    raise DatasetError("帧号超出时间轴")


def seam_key(left: dict, right: dict) -> str:
    return f'{left["id"]}:{left["end"]}:{right["id"]}:{right["start"]}'


def natural_join(left: dict, right: dict) -> bool:
    return (left["dataset"], left["episode"], left["stamp"], left["end"]) == (
        right["dataset"], right["episode"], right["stamp"], right["start"]
    )


def seams(document: dict) -> list[dict]:
    result = []
    offset = 0
    clips = document["clips"]
    for left, right in zip(clips, clips[1:]):
        offset += size(left)
        key = seam_key(left, right)
        transition = document.get("smoothing", {}).get(key)
        count = transition["frames"] if transition and transition["enabled"] else 0
        natural = natural_join(left, right)
        result.append({"key": key, "frame": offset, "leftFrame": offset - 1, "rightFrame": offset + count,
                       "natural": natural, "approved": natural or bool(document["approvals"].get(key)),
                       "smoothing": transition})
        offset += count
    return result


def cut_pair(document: dict, key: str) -> tuple[dict, dict]:
    clips = document["clips"]
    for left, right in zip(clips, clips[1:]):
        if seam_key(left, right) == key:
            return left, right
    raise DatasetError("接头已变化，请重新选择")


def blend_endpoints(section: Blend, loaded) -> tuple[Episode, Episode, int, int]:
    return cut_endpoints(section.left, section.right, loaded)


def cut_endpoints(left: dict, right: dict, loaded) -> tuple[Episode, Episode, int, int]:
    before = loaded[left["dataset"], left["episode"]]
    after = loaded[right["dataset"], right["episode"]]
    return before, after, left["end"] - 1, right["start"]


def patched(document: dict, clip: dict, ordinal: int, field: str, original):
    return document["patches"].get(clip["id"], {}).get(str(ordinal), {}).get(field, original)


def compatible(base: Source, other: Source) -> None:
    keys = ("dtype", "shape", "names", "unit", "units", "frame", "coordinate_system")

    def contract(source: Source) -> dict:
        return {name: [spec.get(key) for key in keys] for name, spec in source.info["features"].items()}

    if base.fps != other.fps or contract(base) != contract(other):
        raise DatasetError("拼接需要相同的帧率、字段、维数、单位和摄像头声明")
    if base.id != other.id and (
        not base.info.get("robot_type") or base.info.get("robot_type") != other.info.get("robot_type")
    ):
        raise DatasetError("跨数据集合成需要一致的 robot_type")
    for key in ("calibration", "camera_calibration", "coordinate_system"):
        if base.info.get(key) != other.info.get(key):
            raise DatasetError(f"数据集的 {key} 声明不一致")


class Editing:
    def __init__(self, catalog: Catalog, profiles: dict, profiles_dir: Path | None = None):
        self.catalog = catalog
        self.profiles = profiles
        self.profiles_dir = profiles_dir or Path.cwd()

    def profile(self, source: Source) -> dict:
        return self.profiles.get(str(source.root), self.profiles.get(source.info.get("robot_type"), {}))

    def clip(self, dataset: str, episode: int, start: int, end: int | None) -> dict:
        source, episodes = self.catalog.records(dataset, [episode])
        spec = episodes[episode]
        if not spec.data_file:
            raise DatasetError(f"episode {episode} 没有可打开的数据表")
        return new_clip(dataset, episode, start, spec.length if end is None else end, spec.length,
                        source.stamp(spec), source.root.name)

    def episodes(self, clips: list[dict]) -> dict[tuple[str, int], Episode]:
        indices: dict[str, list[int]] = defaultdict(list)
        for clip in clips:
            indices[clip["dataset"]].append(clip["episode"])
        result = {}
        expected = {(clip["dataset"], clip["episode"]): clip["stamp"] for clip in clips}
        for dataset, ids in indices.items():
            source, records = self.catalog.records(dataset, ids)
            for episode, record in records.items():
                stamp = source.stamp(record)
                if any(clip["stamp"] != stamp for clip in clips
                       if (clip["dataset"], clip["episode"]) == (dataset, episode)):
                    raise Conflict(f"{source.root.name} · episode {episode} 的源文件已经变化")
                try:
                    result[dataset, episode] = load_episode(source, record, expected[dataset, episode])
                except DatasetError as exc:
                    self.catalog.record_issues(dataset, episode, stamp, [
                        {"channel": "Parquet", "kind": "data", "start": 0, "end": record.length,
                         "message": str(exc), "file": record.data_file},
                    ])
                    raise
        return result

    def joint_columns(self, episode: Episode) -> tuple[tuple[str, tuple[int, ...] | None], ...]:
        profile = self.profile(episode.source)
        numeric = set()
        for field in episode.table.schema:
            leaf = numeric_leaf(field.type)
            if pa.types.is_integer(leaf) or pa.types.is_floating(leaf):
                numeric.add(field.name)
        joints = profile.get("joints")
        selected: dict[str, tuple[int, ...] | None] = {}
        if joints:
            if not isinstance(joints, dict):
                raise DatasetError("机器人配置的 joints 必须是对象")
            indices: dict[str, set[int]] = defaultdict(set)
            for name, mapping in joints.items():
                if not isinstance(mapping, dict):
                    raise DatasetError(f"关节 {name} 的映射必须是对象")
                field, index = mapping.get("field", "observation.state"), mapping.get("index")
                if not isinstance(field, str) or type(index) is not int or index < 0:
                    raise DatasetError(f"关节 {name} 的字段或分量索引无效")
                indices[field].add(index)
            selected = {field: tuple(sorted(items)) for field, items in indices.items()}
        else:
            selected = {name: None for name in numeric if name.startswith("observation.")
                        and name.rsplit(".", 1)[-1] in JOINT_FIELDS}
            state = profile.get("fields", {}).get("observation.state", {})
            if not selected and "observation.state" in numeric and state.get("group") != "pose":
                selected = {"observation.state": None}
        if not selected or selected.keys() - numeric:
            raise DatasetError(f"无法读取 {episode.source.root.name} 的关节角，请在机器人配置的 joints 中指定字段和分量")
        return tuple(sorted(selected.items()))

    def joint_endpoints(self, document: dict, left: dict, right: dict, loaded) -> dict[
        str, tuple[tuple[int, ...] | None, np.ndarray, np.ndarray]
    ]:
        before, after, i, j = cut_endpoints(left, right, loaded)
        layout = self.joint_columns(before)
        if layout != self.joint_columns(after):
            raise DatasetError("接头两侧的关节字段或分量配置不一致")
        result = {}
        for name, indices in layout:
            a = np.asarray(patched(document, left, i, name, before.table[name][i].as_py()), dtype=object)
            b = np.asarray(patched(document, right, j, name, after.table[name][j].as_py()), dtype=object)
            if a.shape != b.shape or (indices is not None and indices[-1] >= a.size):
                raise DatasetError(f"接头两侧的关节字段 {name} 形状或索引不一致")
            if indices is not None:
                a, b = a.reshape(-1)[list(indices)], b.reshape(-1)[list(indices)]
            start, end = vector(a), vector(b)
            if start is None or end is None:
                raise DatasetError(f"接头两侧的关节字段 {name} 需要有效的数值")
            result[name] = indices, start, end
        return result

    def pose_solver(self, sources: Iterable[Source]) -> PoseSolver:
        unique = {source.id: source for source in sources}
        solver = None
        for source in unique.values():
            candidate = prepare_pose_solver(source, self.profile(source), self.profiles_dir)
            if solver is not None and solver != candidate:
                raise DatasetError("末端位姿解算需要接头两侧使用同一 URDF 和字段映射")
            solver = candidate
        if solver is None:
            raise DatasetError("时间轴没有可解算末端位姿的片段")
        return solver

    def pose_reconstruction(self, document: dict, key: str | None) -> dict:
        clips = cut_pair(document, key) if key is not None else document["clips"]
        try:
            self.pose_solver(self.catalog.records(dataset, [])[0] for dataset in {clip["dataset"] for clip in clips})
        except (DatasetError, Missing) as exc:
            return {"available": False, "reason": str(exc)}
        return {"available": True, "reason": None}

    def stationary_ranges(self, document: dict, tolerance: float = 0.0) -> list[dict]:
        if not math.isfinite(tolerance) or tolerance < 0:
            raise DatasetError("静帧容差必须是非负有限数值")
        length = total(document)
        if length < 3:
            return []
        loaded = self.episodes(document["clips"])
        result: list[dict] = []
        start = 0
        previous_layout = None
        previous_sample = ()
        bounds = []
        has_values = False
        for run in timeline(document):
            if isinstance(run, Blend):
                if previous_layout is not None and run.output - start >= 3:
                    result.append({"start": start, "end": run.output})
                start, previous_layout, previous_sample, bounds = run.output + run.length, None, (), []
                continue
            episode = loaded[run.clip["dataset"], run.clip["episode"]]
            joints = self.joint_columns(episode)
            columns = [(name, episode.table[name], indices) for name, indices in joints]
            for ordinal in range(run.start, run.end):
                frame = run.output + ordinal - run.start
                values = []
                for name, column, indices in columns:
                    value = patched(document, run.clip, ordinal, name, column[ordinal].as_py())
                    parts = np.asarray(value, dtype=object).reshape(-1).tolist()
                    if indices is not None:
                        parts = [parts[index] for index in indices] if indices[-1] < len(parts) else []
                    if not parts or any(type(part) not in (int, float) or
                                        (type(part) is float and not math.isfinite(part)) for part in parts):
                        break
                    values.append(tuple(parts))
                layout = (joints, tuple(map(len, values))) if len(values) == len(columns) else None
                sample = tuple(value for group in values for value in group) if layout is not None else ()
                has_values = has_values or layout is not None
                same_layout = layout is not None and layout == previous_layout
                extended = joint_span(bounds, sample, tolerance) if same_layout else None
                if extended is not None:
                    bounds, previous_sample = extended, sample
                    continue

                next_bounds = [(value, value) for value in sample]
                if previous_layout is not None and frame - start >= 3:
                    result.append({"start": start, "end": frame})
                elif same_layout:
                    # Keep a matching two-frame suffix when a short run cannot be marked.
                    suffix = joint_span(next_bounds, previous_sample, tolerance)
                    if suffix is not None:
                        start, bounds, previous_sample = frame - 1, suffix, sample
                        continue
                start, bounds, previous_layout, previous_sample = frame, next_bounds, layout, sample
        if previous_layout is not None and length - start >= 3:
            result.append({"start": start, "end": length})
        if not has_values:
            raise DatasetError("没有读到完整的关节角数据，请检查关节字段、分量索引及缺失值")
        return result

    def field_specs(self, episode: Episode) -> list[dict]:
        fields = []
        profile = self.profile(episode.source).get("fields", {})
        skip = INDEX_FIELDS | set(video_keys(episode.source.info)) | set(image_keys(episode.source.info))
        for field in episode.table.schema:
            if field.name in skip:
                continue
            feature = episode.source.info["features"].get(field.name, {})
            rules = profile.get(field.name, {})
            scalar = numeric_leaf(field.type)
            editable = not rules.get("read_only", False) and (
                pa.types.is_integer(scalar) or pa.types.is_floating(scalar) or pa.types.is_boolean(scalar)
            )
            value = episode.table[field.name][0].as_py()
            shape = tuple(feature.get("shape") or ())
            count = math.prod(shape) if shape else (len(value) if isinstance(value, list) else 1)
            fields.append({
                "name": field.name, "type": str(scalar), "group": rules.get("group", field_group(field.name)),
                "dimensions": dimensions(feature, count, rules) if editable and count <= 2048 else [],
                "shape": list(shape), "editable": editable and count <= 2048,
                "coordinate": rules.get("frame", feature.get("frame") or feature.get("coordinate_system")),
            })
        return fields

    def frame(self, document: dict, run: Run, episode: Episode, ordinal: int, specs: list[dict]) -> dict:
        values = {}
        for field in specs:
            name = field["name"]
            raw = episode.table[name][ordinal].as_py()
            value = patched(document, run.clip, ordinal, name, raw)
            values[name] = {"raw": encode_value(raw), "value": encode_value(value), "changed": name in
                            document["patches"].get(run.clip["id"], {}).get(str(ordinal), {})}
        try:
            task = episode.task(ordinal)
        except (DatasetError, TypeError, ValueError):
            task = None
        return {"frame": run.output + ordinal - run.start, "clip": run.clip["id"],
                "source": {"dataset": episode.source.id, "label": episode.source.root.name,
                           "episode": episode.spec.index, "ordinal": ordinal, "frame": episode.frames[ordinal],
                           "time": float(episode.times[ordinal])}, "task": task,
                "fields": values, "media": {}}

    def motion(self, document: dict, left: dict, right: dict, loaded) -> dict:
        before, after, i, j = cut_endpoints(left, right, loaded)
        a = pose_fields(before.source, self.profile(before.source))
        b = pose_fields(after.source, self.profile(after.source))
        if not a or [(pose.name, pose.coordinate) for pose in a] != [(pose.name, pose.coordinate) for pose in b]:
            raise DatasetError("接头两侧缺少可比较的末端位姿，请在机器人配置的 poses 中指定字段和坐标系")
        positions, angles = [], []
        for p, q in zip(a, b, strict=True):
            if p.field not in before.table.column_names or q.field not in after.table.column_names:
                raise DatasetError("接头端点的 Parquet 缺少末端位姿字段")
            xyz0, rot0 = p.read(patched(document, left, i, p.field, before.table[p.field][i].as_py()))
            xyz1, rot1 = q.read(patched(document, right, j, q.field, after.table[q.field][j].as_py()))
            distance = math.dist(xyz0, xyz1)
            if not math.isfinite(distance):
                raise DatasetError(f"{p.name} 的末端位移超出数值范围")
            positions.append(distance)
            if (rot0 is None) != (rot1 is None):
                raise DatasetError("接头两侧的末端旋转表示不一致")
            if rot0 is not None and rot1 is not None:
                angles.append(math.degrees(2 * math.acos(min(1, abs(float(np.dot(rot0, rot1)))))))
        return {"position": max(positions), "rotation": max(angles) if angles else None,
                "fps": before.source.fps, "poses": [pose.name for pose in a]}

    def set_smoothing(self, document: dict, op: dict) -> None:
        key = op.get("key")
        left, right = cut_pair(document, key)
        enabled, reconstruct = op.get("enabled"), op.get("reconstructPose", False)
        if type(enabled) is not bool or type(reconstruct) is not bool:
            raise DatasetError("请选择是否启用平滑及末端位姿解算")
        video = video_mode(op.get("video"))
        count = frame_count(op.get("frames"))
        if enabled:
            loaded = self.episodes([left, right])
            self.joint_endpoints(document, left, right, loaded)
            if video == "morph":
                load_opencv()
            if reconstruct:
                self.pose_solver(episode.source for episode in loaded.values())
        document.setdefault("smoothing", {})[key] = {"enabled": enabled, "method": "fixed", "frames": count,
                                                    "video": video, "automatic": False,
                                                    "reconstructPose": reconstruct}

    def auto_smoothing(self, document: dict, limits: dict) -> None:
        clips = document["clips"]
        if len(clips) < 2:
            raise DatasetError("时间轴上还没有拼接点")
        if limits["video"] == "morph":
            load_opencv()
        loaded = self.episodes(clips)
        if limits["reconstructPose"]:
            self.pose_solver(episode.source for episode in loaded.values())
        smoothing = document.setdefault("smoothing", {})
        applied, reasons = 0, []
        for left, right in zip(clips, clips[1:]):
            key = seam_key(left, right)
            current = smoothing.get(key)
            if current and current["enabled"] and not current["automatic"]:
                continue
            try:
                motion = self.motion(document, left, right, loaded)
                if (motion["position"] <= limits["positionThreshold"]
                        and (motion["rotation"] or 0) <= limits["rotationThreshold"]):
                    continue
                count = required_frames(motion, motion["fps"], limits)
                if limits["reconstructPose"]:
                    self.joint_endpoints(document, left, right, loaded)
            except DatasetError as exc:
                reasons.append(str(exc))
                continue
            smoothing[key] = {"enabled": True, "method": "auto", "frames": count, "video": limits["video"],
                              "automatic": True, "settings": limits, "reconstructPose": limits["reconstructPose"]}
            applied += 1
        if not applied:
            detail = "。".join(dict.fromkeys(reasons[:3]))
            raise DatasetError(detail or "没有待处理的接头超过位姿差异阈值")

    def blend_rows(self, document: dict, section: Blend, loaded, names: list[str],
                   absolute_actions: bool = False) -> Iterator[dict]:
        before, after, i, j = blend_endpoints(section, loaded)
        profile = self.profile(before.source)
        rotations = {}
        motion_fields = set()
        try:
            for pose in pose_fields(before.source, profile):
                motion_fields.add(pose.field)
                if pose.xyzw:
                    rotations.setdefault(pose.field, []).append(pose.xyzw)
        except DatasetError:
            pass
        try:
            joints = self.joint_endpoints(document, section.left, section.right, loaded)
        except DatasetError:
            # Earlier projects may contain blends saved without usable joint data.
            joints = {}
        motion_fields.update(joints)
        columns = []
        for name in names:
            field = before.table.schema.field(name)
            scalar = numeric_leaf(field.type)
            integral = pa.types.is_integer(scalar)
            floating = pa.types.is_floating(scalar)
            left = patched(document, section.left, i, name, before.table[name][i].as_py())
            right = patched(document, section.right, j, name, after.table[name][j].as_py())
            motion = floating and name.startswith("observation.") or name in motion_fields and (integral or floating)
            if absolute_actions and name == "action":
                if (not (integral or floating) or vector(left) is None or vector(right) is None
                        or np.shape(left) != np.shape(right)):
                    raise DatasetError("绝对目标插值需要两端形状一致且有效的数值型 action")
            interpolate = motion or absolute_actions and name == "action"
            quaternion = profile.get("fields", {}).get(name, {}).get("quaternion_indices")
            axes = rotations.get(name, [])
            if interpolate and not axes and quaternion:
                axes = [component_indices(quaternion, 4, name + ".quaternion_indices")]
            columns.append((name, left, right, interpolate, integral, axes))
        for index in range(section.length):
            t = weight(index, section.length)
            row = {}
            for name, left, right, interpolate, integral, axes in columns:
                value = blend_value(left, right, t, integral=integral, rotations=axes) if interpolate else (
                    left if t < 0.5 else right
                )
                if name in joints:
                    indices, start, end = joints[name]
                    if indices is not None:
                        shaped = np.array(value, dtype=object)
                        samples = (1 - t) * start + t * end
                        shaped.reshape(-1)[list(indices)] = [round(float(item)) for item in samples] if integral else samples
                        value = shaped.tolist()
                row[name] = value
            yield row

    def coerce_value(self, episode: Episode, ordinal: int, name: str, flat: list):
        if name not in episode.table.column_names or name in INDEX_FIELDS:
            raise DatasetError("该字段不能修改")
        spec = next((item for item in self.field_specs(episode) if item["name"] == name), None)
        if spec is None or not spec["editable"]:
            raise DatasetError("该字段只能查看")
        current = episode.table[name][ordinal].as_py()
        if current is None:
            raise DatasetError("该帧缺少此字段的数值")
        dtype = episode.table.schema.field(name).type
        leaf = numeric_leaf(dtype)
        shape = np.asarray(current).shape
        if not isinstance(flat, list) or len(flat) != math.prod(shape):
            raise DatasetError("输入分量数与源字段不符")
        rules = self.profile(episode.source).get("fields", {}).get(name, {})
        result = []
        for index, item in enumerate(flat):
            if pa.types.is_boolean(leaf):
                if type(item) is not bool:
                    raise DatasetError("布尔字段需要 true 或 false")
                result.append(item)
                continue
            if pa.types.is_integer(leaf):
                if type(item) is int:
                    number = item
                elif isinstance(item, str) and item.lstrip("-").isdecimal():
                    number = int(item)
                else:
                    raise DatasetError("整数字段需要整数输入")
            else:
                if type(item) not in (int, float) or not math.isfinite(item):
                    raise DatasetError("输入必须是有限数值")
                number = float(item)
            for limit, predicate in (("min", lambda x: number < x), ("max", lambda x: number > x)):
                bound = rules.get(limit)
                if isinstance(bound, list):
                    bound = bound[index] if index < len(bound) else None
                if bound is not None and predicate(bound):
                    raise DatasetError(f"{name}[{index}] 超出声明的范围")
            result.append(number)
        quaternion = rules.get("quaternion_indices")
        if quaternion:
            if len(quaternion) != 4 or abs(math.hypot(*(result[i] for i in quaternion)) - 1) > 0.002:
                raise DatasetError("四元数应由四个分量组成，且范数应接近 1")
        value = np.asarray(result).reshape(shape).tolist() if shape else result[0]
        try:
            value = typed_array([value], dtype)[0].as_py()
        except (ValueError, OverflowError, pa.ArrowException) as exc:
            raise DatasetError(f"该值无法用原字段类型保存：{exc}") from exc
        if pa.types.is_floating(leaf) and not np.isfinite(np.asarray(value, dtype=np.float64)).all():
            raise DatasetError("该值超出源浮点类型范围")
        return value

    def assessment(self, document: dict, key: str) -> dict:
        left, right = cut_pair(document, key)
        loaded = self.episodes([left, right])
        before = loaded[left["dataset"], left["episode"]]
        after = loaded[right["dataset"], right["episode"]]
        previous, following = left["end"] - 1, right["start"]
        profile = self.profile(before.source)
        reasons = []
        deltas = []
        try:
            compatible(before.source, after.source)
        except DatasetError as exc:
            reasons.append(str(exc))
        if before.task(previous) != after.task(following):
            reasons.append("接头两边的任务不同")
        if ("action" in before.table.column_names and profile.get("action_alignment") != "same_frame"
                or any(name.startswith("next.") for name in before.table.column_names)):
            reasons.append("动作或 next.* 依赖后继帧，需拆成独立训练片段")
        limits = profile.get("seam_limits", {})
        if not limits and any(name.startswith(("observation.state", "observation.pose")) for name in before.table.column_names):
            reasons.append("机器人配置尚未声明接头允许的状态变化")
        for field, limit in limits.items():
            try:
                a = np.asarray(patched(document, left, previous, field, before.table[field][previous].as_py()), dtype=float)
                b = np.asarray(patched(document, right, following, field, after.table[field][following].as_py()), dtype=float)
                delta = np.abs(a - b)
                allowed = np.asarray(limit, dtype=float)
                passed = bool(np.isfinite(delta).all() and np.all(delta <= allowed))
                metric = float(delta.max()) if delta.size else 0.0
                deltas.append({"field": field, "maxDelta": metric if math.isfinite(metric) else None, "passed": passed})
                if not passed:
                    reasons.append(f"{field} 的变化超过配置范围")
            except (KeyError, ValueError, TypeError) as exc:
                reasons.append(f"无法检查 {field}：{exc}")
        return {"key": key, "canApprove": not reasons, "reasons": reasons, "deltas": deltas,
                "leftFrame": before.frames[previous], "rightFrame": after.frames[following]}

    @staticmethod
    def _part(document: dict, clip: dict, start: int, end: int, clone: bool) -> dict:
        part = {**clip, "start": start, "end": end}
        if clone:
            part["id"] = uuid.uuid4().hex
            document["patches"][part["id"]] = {
                key: value for key, value in document["patches"].get(clip["id"], {}).items()
                if start <= int(key) < end
            }
            if end == clip["end"]:
                smoothing = document.get("smoothing", {})
                prefix = f'{clip["id"]}:{end}:'
                for key in tuple(smoothing):
                    if key.startswith(prefix):
                        suffix = key[len(prefix):]
                        smoothing[f'{part["id"]}:{end}:{suffix}'] = smoothing.pop(key)
        return part

    def command(self, state: dict, op: dict) -> dict:
        document = copy.deepcopy(state["document"])
        clips = document["clips"]
        kind = op.get("kind")
        if kind == "append":
            dataset = op.get("dataset")
            if not isinstance(dataset, str):
                raise DatasetError("缺少源数据集")
            source, _ = self.catalog.records(dataset, [])
            anchor, _ = self.catalog.records(state["dataset"], [])
            compatible(anchor, source)
            clip = self.clip(dataset, int_arg(op.get("episode"), "episode"),
                             int_arg(op.get("start"), "起始帧"), int_arg(op.get("end"), "结束帧"))
            if clips:
                base = clips[0]
                items = self.episodes([base, clip])
                a = items[base["dataset"], base["episode"]].table.schema
                b = items[clip["dataset"], clip["episode"]].table.schema
                if set(a.names) != set(b.names) or any(a.field(name).type != b.field(name).type for name in a.names):
                    raise DatasetError("拼接片段的帧数据类型不一致")
            before = op.get("before")
            target = next((index for index, item in enumerate(clips) if item["id"] == before), len(clips))
            clips.insert(target, clip)
        elif kind in ("delete", "split"):
            start = int_arg(op.get("frame") if kind == "split" else op.get("start"), "起始帧")
            end = start if kind == "split" else int_arg(op.get("end"), "结束帧")
            if not 0 <= start <= end <= total(document) or (kind == "delete" and start == end):
                raise DatasetError("选区超出时间轴或为空")
            output = []
            for section in list(timeline(document)):
                offset, tail = section.output, section.output + section.length
                if isinstance(section, Blend):
                    if kind == "split" and offset < start < tail:
                        raise DatasetError("请在接头设置中更改平滑插帧数")
                    if kind == "delete" and offset < end and start < tail:
                        if start > offset or end < tail:
                            raise DatasetError("删除选区须包含整段平滑过渡。也可在接头设置中关闭或缩短过渡")
                        document["smoothing"].pop(section.key)
                    continue
                clip = section.clip
                if tail <= start or offset >= end:
                    output.append(clip)
                else:
                    if offset < start:
                        output.append(self._part(document, clip, clip["start"], clip["start"] + start - offset, False))
                    if tail > end:
                        output.append(self._part(document, clip, clip["start"] + end - offset, clip["end"], offset < start))
            document["clips"] = output
        elif kind in ("trim", "move", "remove"):
            index = next((i for i, clip in enumerate(clips) if clip["id"] == op.get("clip")), None)
            if index is None:
                raise DatasetError("找不到片段")
            clip = clips[index]
            if kind == "trim":
                start, end = int_arg(op.get("start"), "入点"), int_arg(op.get("end"), "出点")
                if not 0 <= start < end <= clip["sourceLength"]:
                    raise DatasetError("入点或出点超出源片段")
                clips[index] = self._part(document, clip, start, end, False)
            elif kind == "remove":
                clips.pop(index)
            elif clip["id"] != op.get("before"):
                clips.pop(index)
                target = next((i for i, value in enumerate(clips) if value["id"] == op.get("before")), len(clips))
                clips.insert(target, clip)
        elif kind in ("setField", "resetField"):
            run = locate(document, int_arg(op.get("frame"), "帧号"))
            clip = run.clip
            name = op.get("field")
            if not isinstance(name, str):
                raise DatasetError("缺少字段名称")
            values = document["patches"].setdefault(clip["id"], {}).setdefault(str(run.start), {})
            episode = self.episodes([clip])[clip["dataset"], clip["episode"]]
            if kind == "resetField":
                values.pop(name, None)
            else:
                value = self.coerce_value(episode, run.start, name, op.get("values"))
                if encode_value(value) == encode_value(episode.table[name][run.start].as_py()):
                    values.pop(name, None)
                else:
                    values[name] = value
            if not values:
                document["patches"][clip["id"]].pop(str(run.start), None)
            if run.start in (clip["start"], clip["end"] - 1):
                document["approvals"] = {key: value for key, value in document["approvals"].items()
                                         if clip["id"] not in key.split(":")}
        elif kind == "join":
            key = op.get("key")
            result = self.assessment(document, key)
            if op.get("approved") is True:
                if not result["canApprove"]:
                    raise DatasetError("。".join(result["reasons"]))
                document["approvals"][key] = True
            else:
                document["approvals"].pop(key, None)
        elif kind == "setSmoothing":
            self.set_smoothing(document, op)
        elif kind == "autoSmoothing":
            self.auto_smoothing(document, settings(op.get("settings")))
        else:
            raise DatasetError("未知的编辑操作")
        keys = {clip["id"] for clip in document["clips"]}
        document["patches"] = {key: value for key, value in document["patches"].items() if key in keys and value}
        valid_seams = {entry["key"] for entry in seams(document)}
        document["approvals"] = {key: value for key, value in document["approvals"].items() if key in valid_seams}
        if "smoothing" in document:
            document["smoothing"] = {key: value for key, value in document["smoothing"].items() if key in valid_seams}
        return document


class Projects:
    def __init__(self, db: Database, editing: Editing):
        self.db = db
        self.editing = editing
        with db.connect() as conn:
            conn.executescript(SCHEMA)

    @staticmethod
    def _read(db, project: str) -> dict:
        row = db.execute(
            """SELECT p.*, h.document, EXISTS(SELECT 1 FROM project_history other
            WHERE other.project_id=p.id AND other.slot>p.head) AS has_redo
            FROM projects p JOIN project_history h ON h.project_id=p.id AND h.slot=p.head WHERE p.id=?""",
            (project,),
        ).fetchone()
        if row is None:
            raise Missing("找不到剪辑工程")
        document = json.loads(row["document"])
        return {"id": row["id"], "dataset": row["dataset_id"], "episode": row["episode"],
                "revision": row["revision"], "head": row["head"], "document": document,
                "length": total(document), "undo": row["head"] > 0, "redo": bool(row["has_redo"]), "seams": seams(document),
                "clipStarts": {section.clip["id"]: section.output
                               for section in timeline(document) if isinstance(section, Run)}}

    def open(self, dataset: str, episode: int) -> dict:
        project = digest(dataset, episode)
        with self.db.connect() as db:
            existing = db.execute("SELECT 1 FROM projects WHERE id=?", (project,)).fetchone()
            if existing:
                return self._read(db, project)
        clip = self.editing.clip(dataset, episode, 0, None)
        document = json.dumps({"clips": [clip], "patches": {}, "approvals": {}})
        with self.db.connect() as db:
            cursor = db.execute("INSERT OR IGNORE INTO projects VALUES (?,?,?,?,?)", (project, dataset, episode, 0, 0))
            if cursor.rowcount:
                db.execute("INSERT INTO project_history VALUES (?,?,?)", (project, 0, document))
            return self._read(db, project)

    def get(self, project: str) -> dict:
        with self.db.connect() as db:
            return self._read(db, project)

    def apply(self, project: str, revision: int, request_id: str, op: dict) -> dict:
        # Run frame reads and seam evaluation outside the write transaction.
        with self.db.connect() as db:
            state = self._read(db, project)
            if db.execute("SELECT 1 FROM project_operations WHERE project_id=? AND request_id=?",
                          (project, request_id)).fetchone():
                return state
        if state["revision"] != revision:
            raise Conflict("工程已更新，请重试本次操作")
        kind = op.get("kind")
        document = self.editing.command(state, op) if kind not in ("undo", "redo") else None
        with self.db.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            current = self._read(db, project)
            if db.execute("SELECT 1 FROM project_operations WHERE project_id=? AND request_id=?",
                          (project, request_id)).fetchone():
                return current
            if current["revision"] != revision:
                raise Conflict("工程已更新，请重试本次操作")
            head = current["head"]
            if kind == "undo" and current["undo"]:
                head -= 1
            elif kind == "redo" and current["redo"]:
                head += 1
            elif document is not None and document != current["document"]:
                db.execute("DELETE FROM project_history WHERE project_id=? AND slot>?", (project, head))
                head += 1
                db.execute("INSERT INTO project_history VALUES (?,?,?)", (project, head, json.dumps(document)))
            if head != current["head"] or (document is not None and document != current["document"]):
                db.execute("UPDATE projects SET revision=revision+1, head=? WHERE id=?", (head, project))
            db.execute("INSERT INTO project_operations VALUES (?,?)", (project, request_id))
            return self._read(db, project)
