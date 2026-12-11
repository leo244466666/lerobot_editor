# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import copy
import json
import math
import os
import re
import shutil
import subprocess
import threading
import uuid
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from fractions import Fraction
from io import BytesIO
from pathlib import Path
from typing import Callable, Iterator

import av
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .catalog import Database, Missing
from .formats import (
    SUPPORTED, V21_DATA, V21_VIDEO, V30_DATA, V30_EPISODES, V30_VIDEO,
    DatasetError, Episode, encode_value, image_keys, numeric_leaf, typed_array, video_keys,
)
from .kinematics import PoseSolver
from .media import blend_samples, blend_video_mode, depth_feature, embedded_image, issue_runs, samples
from .projects import Blend, Editing, Run, blend_endpoints, compatible, natural_join, patched, runs, seam_key, timeline, total
from .smoothing import ACTION_MODES, pose_fields, vector, weight

QUANTILES = {"q01": 0.01, "q10": 0.1, "q50": 0.5, "q90": 0.9, "q99": 0.99}
JOB_SCHEMA = """
CREATE TABLE IF NOT EXISTS exports (
    id TEXT PRIMARY KEY, project_id TEXT NOT NULL, revision INTEGER NOT NULL,
    name TEXT NOT NULL, version TEXT NOT NULL, state TEXT NOT NULL, stage TEXT NOT NULL,
    current INTEGER NOT NULL, total INTEGER NOT NULL, message TEXT, result TEXT
);
"""


class Cancelled(Exception):
    pass


def write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def line(file, row: dict) -> None:
    file.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def write_table(path: Path, table: pa.Table) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)


def basic_stats(data: np.ndarray, count: int, v3: bool, pixels: bool = False) -> dict:
    data = data.astype(np.float64, copy=False)
    if not np.isfinite(data).all():
        raise DatasetError("选中数据含非有限值，无法计算归一化统计")

    def shaped(values) -> list:
        values = np.atleast_1d(values)
        return (values.reshape(-1, 1, 1) if pixels else values).tolist()

    result = {key: shaped(reduce(data, axis=0)) for key, reduce in
              (("min", np.min), ("max", np.max), ("mean", np.mean), ("std", np.std))}
    result["count"] = [count]
    if v3:
        for key, value in QUANTILES.items():
            result[key] = shaped(np.quantile(data, value, axis=0))
    return result


def combine_stats(items: list[dict]) -> dict:
    counts = np.asarray([item["count"][0] for item in items], dtype=np.float64)
    means = np.asarray([item["mean"] for item in items])
    weights = counts.reshape((-1,) + (1,) * (means.ndim - 1)) / counts.sum()
    mean = (means * weights).sum(axis=0)
    variance = ((np.square(np.asarray([item["std"] for item in items])) + np.square(means - mean)) * weights).sum(axis=0)
    result = {
        "count": [int(counts.sum())], "mean": mean.tolist(), "std": np.sqrt(variance).tolist(),
        "min": np.min([item["min"] for item in items], axis=0).tolist(),
        "max": np.max([item["max"] for item in items], axis=0).tolist(),
    }
    for key in QUANTILES.keys() & items[0].keys():
        result[key] = (np.asarray([item[key] for item in items]) * weights).sum(axis=0).tolist()
    return result


def table_stats(table: pa.Table, v3: bool) -> dict:
    result = {}
    for field in table.schema:
        leaf = numeric_leaf(field.type)
        if not (pa.types.is_integer(leaf) or pa.types.is_floating(leaf) or pa.types.is_boolean(leaf)):
            continue
        try:
            values = np.asarray(table[field.name].to_pylist(), dtype=np.float64)
            if values.size:
                result[field.name] = basic_stats(values, len(table), v3)
        except (ValueError, TypeError) as exc:
            raise DatasetError(f"{field.name}：{exc}") from exc
    return result


def sample_ordinals(length: int, maximum: int = 64) -> set[int]:
    return set(np.linspace(0, length - 1, min(length, maximum), dtype=int).tolist())


def pixel_values(image, depth: bool) -> np.ndarray:
    if depth:
        if isinstance(image, av.VideoFrame):
            return image.to_ndarray()[::8, ::8].reshape(-1, 1).astype(np.float64) / 4095
        return np.asarray(image, dtype=np.float64)[::8, ::8].reshape(-1, 1)
    arr = image.to_ndarray(format="rgb24") if isinstance(image, av.VideoFrame) else np.asarray(image.convert("RGB"))
    return arr[::8, ::8].reshape(-1, 3).astype(np.float64) / 255


class VideoWriter:
    def __init__(self, path: Path, fps: Fraction, depth: bool):
        self.path = path
        self.fps = fps
        self.depth = depth
        self.container = None
        self.stream = None
        self.count = 0

    def add(self, frame: av.VideoFrame, first: bool) -> None:
        if self.stream is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.container = av.open(str(self.path), "w", format="mp4", options={"movflags": "+faststart"})
            if self.depth:
                encoder, pixel_format = "libx265", "gray12le"
                options = {"preset": "fast", "x265-params": "lossless=1:bframes=0:repeat-headers=1"}
            else:
                encoder = "libx264"
                pixel_format = "yuv420p" if frame.width % 2 == frame.height % 2 == 0 else "yuv444p"
                options = {"preset": "fast", "crf": "17", "bf": "0"}
            self.stream = self.container.add_stream(encoder, rate=self.fps, options=options)
            self.stream.width = frame.width
            self.stream.height = frame.height
            self.stream.pix_fmt = pixel_format
            self.stream.codec_context.max_b_frames = 0
            self.stream.codec_context.gop_size = max(1, round(float(self.fps)))
            self.stream.codec_context.time_base = 1 / self.fps
            self.stream.time_base = 1 / self.fps
        if (frame.width, frame.height) != (self.stream.width, self.stream.height):
            raise DatasetError(f"{self.path.name} 中同一路相机的分辨率不一致")
        if self.depth and frame.format.name not in ("gray12le", "gray12be"):
            raise DatasetError("深度视频需要 12 位单通道，才能在重新编码时保持原始深度码")
        frame = frame.reformat(format=self.stream.pix_fmt)
        frame.pts = self.count
        frame.time_base = 1 / self.fps
        frame.pict_type = av.video.frame.PictureType.I if first else av.video.frame.PictureType.NONE
        for packet in self.stream.encode(frame):
            self.container.mux(packet)
        self.count += 1

    def close(self) -> None:
        if self.container is None:
            return
        container, self.container = self.container, None
        try:
            if self.stream is not None:
                for packet in self.stream.encode(None):
                    container.mux(packet)
        finally:
            container.close()

    def readback(self, lengths: list[int], v3: bool, cancel: Callable[[], None]) -> tuple[dict, list[dict]]:
        results = []
        index = 0
        with av.open(str(self.path)) as reader:
            stream = reader.streams.video[0]
            decoded = iter(reader.decode(stream))
            # Container time-base rounding may differ from the encoder's time base.
            tolerance = max(1e-6, float(stream.time_base) * 1.01)
            for length in lengths:
                wanted = sample_ordinals(length)
                pixels = []
                for ordinal in range(length):
                    if ordinal % 64 == 0:
                        cancel()
                    frame = next(decoded, None)
                    if frame is None or frame.is_corrupt or frame.pts is None:
                        raise DatasetError(f"{self.path.name} 导出后缺少可解码的第 {index} 帧")
                    actual = float(frame.pts * (frame.time_base or stream.time_base))
                    if abs(actual - float(index / self.fps)) > tolerance:
                        raise DatasetError(f"{self.path.name} 导出后第 {index} 帧的 PTS 无法对齐")
                    if self.depth and frame.format.name not in ("gray12le", "gray12be"):
                        raise DatasetError("导出后的深度视频位深发生变化")
                    if ordinal in wanted:
                        pixels.append(pixel_values(frame, self.depth))
                    index += 1
                results.append(basic_stats(np.concatenate(pixels), len(pixels), v3, pixels=True))
            if next(decoded, None) is not None:
                raise DatasetError(f"{self.path.name} 的视频帧数超出预期")
            info = {"video.codec": stream.codec_context.name, "video.pix_fmt": stream.codec_context.format.name,
                    "video.height": stream.height, "video.width": stream.width, "video.fps": float(self.fps),
                    "video.channels": 1 if self.depth else 3, "video.is_depth_map": self.depth, "has_audio": False}
        return info, results


@dataclass(frozen=True)
class OutputEpisode:
    runs: list[Run | Blend]
    task: str
    invalid_actions: frozenset[int]
    synthetic: frozenset[int]

    @property
    def length(self) -> int:
        return sum(item.length for item in self.runs)


def episode_at(loaded, run: Run) -> Episode:
    return loaded[run.clip["dataset"], run.clip["episode"]]


def partitions(editing: Editing, doc: dict, loaded, action_mode: str | None) -> list[OutputEpisode]:
    groups: list[list[Run | Blend]] = []
    transitions = {section.key: section for section in timeline(doc) if isinstance(section, Blend)}
    for run in runs(doc, 0, total(doc)):
        ep = episode_at(loaded, run)
        if not groups:
            groups.append([])
        elif groups[-1]:
            previous = groups[-1][-1]
            assert isinstance(previous, Run)
            before = episode_at(loaded, previous)
            adjacent = (
                natural_join(previous.clip, run.clip)
                and before.frames[previous.end - 1] + 1 == ep.frames[run.start]
                and abs(ep.times[run.start] - before.times[previous.end - 1] - 1 / ep.source.fps) <= 0.05 / ep.source.fps
            )
            key = seam_key(previous.clip, run.clip)
            bridge = transitions.get(key)
            if bridge:
                groups[-1].append(bridge)
            approved = not bridge and key in doc["approvals"] and editing.assessment(doc, key)["canApprove"]
            if (not adjacent and not approved and not bridge) or before.task(previous.end - 1) != ep.task(run.start):
                groups.append([])
        beginning = run.start
        for ordinal in range(run.start + 1, run.end):
            expected = 1 / ep.source.fps
            discontinuity = (ep.frames[ordinal] != ep.frames[ordinal - 1] + 1
                             or abs(ep.times[ordinal] - ep.times[ordinal - 1] - expected) > 0.05 * expected)
            if discontinuity or ep.task(ordinal) != ep.task(ordinal - 1):
                groups[-1].append(Run(run.clip, run.output + beginning - run.start, beginning, ordinal))
                groups.append([])
                beginning = ordinal
        groups[-1].append(Run(run.clip, run.output + beginning - run.start, beginning, run.end))

    episodes = []
    for group in groups:
        first = group[0]
        assert isinstance(first, Run)
        last = next(section for section in reversed(group) if isinstance(section, Run))
        ep, tail = episode_at(loaded, first), episode_at(loaded, last)
        columns = set(tail.table.column_names)
        alignment = editing.profile(tail.source).get("action_alignment", "unknown")
        length = sum(item.length for item in group)
        invalid, synthetic = set(), set()
        has_transition = any(name.startswith("next.") for name in columns) or ("action" in columns and alignment != "same_frame")
        if has_transition and (last.end != tail.spec.length or alignment == "next_frame"):
            invalid.add(length - 1)
        start = first.output
        for section in group:
            if isinstance(section, Blend):
                offset = section.output - start
                synthetic.update(range(offset, offset + section.length))
                if action_mode == "mask":
                    invalid.update(range(offset - 1, offset + section.length))
                if offset + section.length == length and (
                    action_mode in ("next_state", "delta_state") or any(name.startswith("next.") for name in columns)
                ):
                    invalid.add(length - 1)
            elif has_transition:
                for ordinal, fields in doc["patches"].get(section.clip["id"], {}).items():
                    i = int(ordinal)
                    if section.start <= i < section.end and any(name.startswith("observation.") for name in fields):
                        offset = section.output + i - section.start - start
                        if offset > 0:
                            invalid.add(offset - 1)
        episodes.append(OutputEpisode(group, ep.task(first.start), frozenset(invalid), frozenset(synthetic)))
    return episodes


def materialize(editing: Editing, loaded, doc: dict, output: OutputEpisode, number: int, global_start: int, task: int,
                fps: Fraction, request: dict, pose_solvers: dict[str, PoseSolver],
                cancel: Callable[[], None]) -> tuple[pa.Table, list[dict]]:
    tables = []
    provenance = []
    offset = 0
    for section in output.runs:
        if isinstance(section, Blend):
            ep, after, left, right = blend_endpoints(section, loaded)
        else:
            ep = episode_at(loaded, section)
        length = section.length
        fields = ep.table.schema
        portion = range(offset, offset + length)
        rewritten = {
            "frame_index": list(portion), "index": [global_start + i for i in portion],
            "episode_index": [number] * length, "task_index": [task] * length,
            "timestamp": [float(i / fps) for i in portion],
        }
        images = image_keys(ep.source.info)
        if isinstance(section, Blend):
            names = [name for name in fields.names if name not in rewritten and name not in images]
            rows = list(editing.blend_rows(doc, section, loaded, names, request.get("smoothing_actions") == "absolute"))
            values = {name: [row[name] for row in rows] for name in names}
            for channel in images:
                payloads = []
                for match in blend_samples(ep, after, left, right, channel, length, section.video):
                    if match.ordinal % 32 == 0:
                        cancel()
                    if match.image is None:
                        raise DatasetError(match.message or f"{channel} 的平滑画面缺失")
                    buffer = BytesIO()
                    match.image.save(buffer, "PNG")
                    payloads.append({"bytes": buffer.getvalue(), "path": None})
                values[channel] = payloads
            columns = values | rewritten
            arrays = [typed_array(columns[field.name], field.type) for field in fields]
        else:
            source = ep.table.slice(section.start, length)
            changed = doc["patches"].get(section.clip["id"], {})
            arrays = []
            for field in fields:
                name = field.name
                effective = source[name]
                if name in rewritten:
                    effective = typed_array(rewritten[name], field.type)
                elif name in images:
                    effective = typed_array([embedded_image(ep, name, i) for i in range(section.start, section.end)],
                                            field.type)
                elif any(name in changed.get(str(i), {}) for i in range(section.start, section.end)):
                    raw = effective.to_pylist()
                    values = [patched(doc, section.clip, i, name, raw[i - section.start])
                              for i in range(section.start, section.end)]
                    effective = typed_array(values, field.type)
                arrays.append(effective)
        table = pa.Table.from_arrays(arrays, schema=fields)
        solver = pose_solvers.get(section.key) if isinstance(section, Blend) else None
        if solver is not None:
            try:
                # Use the joint coordinates after conversion to the exported column type.
                table = solver.fill(table, cancel)
            except (ValueError, TypeError, OverflowError, pa.ArrowException, RuntimeError) as exc:
                raise DatasetError(f"时间轴第 {section.output} 帧开始的接头位姿解算失败：{exc}") from exc
        if tables:
            original = tables[0].schema
            if set(original.names) != set(table.column_names):
                raise DatasetError("拼接片段的 Parquet 列不一致")
            table = table.select(original.names)
            if not table.schema.equals(original, check_metadata=False):
                raise DatasetError("拼接片段的 Parquet 列类型不一致")
            table = table.replace_schema_metadata(original.metadata)
        tables.append(table)
        if isinstance(section, Blend):
            for ordinal, position in enumerate(portion):
                provenance.append({
                    "episode_index": number, "index": global_start + position, "frame_index": position,
                    "timeline_frame": section.output + ordinal, "synthetic": True, "invalid_action": position in output.invalid_actions,
                    "transition": {"key": section.key, "step": ordinal + 1, "frames": length, "weight": weight(ordinal, length),
                                   "video": section.video, "pose_fields": list(solver.fields) if solver else [],
                                   "left": source_trace(ep, left, section.left["id"]),
                                   "right": source_trace(after, right, section.right["id"])},
                    "cameras": {}, "edits": {},
                })
            offset += length
            continue
        for position, i in enumerate(range(section.start, section.end), offset):
            fields_changed = changed.get(str(i), {})
            provenance.append({
                "episode_index": number, "index": global_start + position, "frame_index": position,
                **source_trace(ep, i, section.clip["id"]), "timeline_frame": section.output + i - section.start,
                "synthetic": False, "invalid_action": position in output.invalid_actions, "cameras": {},
                "edits": {name: {"from": encode_value(ep.table[name][i].as_py()), "to": encode_value(value)}
                          for name, value in fields_changed.items()},
            })
        offset += length
    table = pa.concat_tables(tables)
    if output.synthetic and request.get("smoothing_actions") != "mask":
        table = transition_targets(table, output, request)
    return table, provenance


def source_trace(ep: Episode, ordinal: int, clip: str) -> dict:
    return {"source_dataset": ep.source.id, "source_name": ep.source.root.name, "source_version": ep.source.version,
            "source_fingerprint": ep.stamp, "source_episode": ep.spec.index, "source_frame": ep.frames[ordinal],
            "source_row": ordinal, "source_timestamp": float(ep.times[ordinal]), "source_data": ep.spec.data_file,
            "clip_id": clip}


def transition_targets(table: pa.Table, output: OutputEpisode, request: dict) -> pa.Table:
    affected = sorted((output.synthetic | {index - 1 for index in output.synthetic}) - output.invalid_actions)
    editable = [index for index in affected if index + 1 < len(table)]
    columns = table.column_names
    mode = request.get("smoothing_actions")
    if mode in ("next_state", "delta_state") and editable:
        field = request["smoothing_state_field"]
        if field not in columns or not field.startswith("observation.") or "action" not in columns:
            raise DatasetError("生成后继动作需要有效的 observation 状态字段和 action")
        values, actions = table[field], table["action"].to_pylist()
        action = table.schema.field("action")
        leaf = numeric_leaf(action.type)
        integral = pa.types.is_integer(leaf)
        if not integral and not pa.types.is_floating(leaf):
            raise DatasetError("生成后继动作需要数值型 action")
        for index in editable:
            current, following = values[index].as_py(), values[index + 1].as_py()
            a, b = vector(current), vector(following)
            if a is None or b is None or np.shape(current) != np.shape(actions[index]) or np.shape(current) != np.shape(following):
                raise DatasetError("指定状态字段与 action 的形状不同，或相邻帧含缺失和非有限数值")
            result = b if mode == "next_state" else b - a
            if not np.isfinite(result).all() or (integral and np.any(np.rint(result) != result)):
                raise DatasetError("生成的后继动作无法用原 action 数值类型保存")
            array = np.asarray([int(value) for value in result], dtype=object) if integral else result
            actions[index] = array.reshape(np.shape(current)).tolist()
        table = table.set_column(columns.index("action"), action, typed_array(actions, action.type))
    elif mode == "absolute" and "action" in columns:
        if any(vector(table["action"][index].as_py()) is None for index in output.synthetic):
            raise DatasetError("合成帧的绝对动作含缺失或非有限数值")

    for name in columns:
        if not name.startswith("next.") or not editable:
            continue
        field = name[len("next."):]
        if field not in columns or table.schema.field(name).type != table.schema.field(field).type:
            raise DatasetError(f"合成过渡无法推导 {name}，请为该数据选择屏蔽过渡动作")
        result = table[name].to_pylist()
        values = table[field]
        for index in editable:
            result[index] = values[index + 1].as_py()
        table = table.set_column(columns.index(name), table.schema.field(name), typed_array(result, table.schema.field(name).type))
    return table


def apply_media(editing, loaded, section: Run | Blend, name: str, provenance: list[dict], offset: int,
                writer: VideoWriter | None, wanted: set[int], cancel: Callable[[], None]) -> list:
    if isinstance(section, Blend):
        ep, after, left, right = blend_endpoints(section, loaded)
        stream = blend_samples(ep, after, left, right, name, section.length, section.video)
        ref, start = None, 0
    else:
        ep = episode_at(loaded, section)
        ref, start = ep.spec.videos.get(name), section.start
        stream = samples(ep, name, section.start, section.end)
    stats = []
    deep = depth_feature(ep.source.info["features"][name])
    for match in stream:
        local = offset + match.ordinal - start
        if local % 32 == 0:
            cancel()
        if match.image is None:
            if isinstance(section, Blend):
                raise DatasetError(f"{name} 的合成画面缺失：{match.message}")
            editing.catalog.record_issues(ep.source.id, ep.spec.index, ep.stamp,
                                         issue_runs([match], name, ref.file if ref else None))
            raise DatasetError(f"episode {ep.spec.index} · {name} · 源帧 {ep.frames[match.ordinal]}：{match.message}")
        if isinstance(section, Blend):
            mode = blend_video_mode(ep.source.info["features"][name], section.video)
            provenance[local]["cameras"][name] = {"synthetic": True, "method": mode}
        else:
            provenance[local]["cameras"][name] = {
                "file": ref.file if ref else ep.spec.data_file, "pts": match.pts,
                "time_base": str(match.time_base) if match.time_base is not None else None,
                "presentation_time": match.time,
            }
        if writer is not None:
            writer.add(match.image, first=local == 0)
        elif local in wanted:
            stats.append(pixel_values(match.image, deep))
    return stats


def groups_for_export(items: list[OutputEpisode], v3: bool) -> Iterator[list[tuple[int, OutputEpisode]]]:
    group = []
    frames = 0
    for index, item in enumerate(items):
        if group and (not v3 or frames + item.length > 9000 or len(group) >= 32):
            yield group
            group, frames = [], 0
        group.append((index, item))
        frames += item.length
    if group:
        yield group


def write_tasks(root: Path, version: str, tasks: dict[str, int]) -> None:
    if version == "v3.0":
        frame = pd.DataFrame({"task_index": list(tasks.values())}, index=pd.Index(list(tasks), name="task"))
        write_table(root / "meta/tasks.parquet", pa.Table.from_pandas(frame, preserve_index=True))
    else:
        with (root / "meta/tasks.jsonl").open("w", encoding="utf-8") as file:
            for label, index in tasks.items():
                line(file, {"task": label, "task_index": index})


def offsets_valid(length: int, start: int, offsets: list[int]) -> bool:
    return all(0 <= start + offset < length for offset in offsets)


def write_dataset(root: Path, editing: Editing, state: dict, request: dict, on_progress, cancel) -> dict:
    doc = state["document"]
    if not doc["clips"]:
        raise DatasetError("时间轴为空")
    loaded = editing.episodes(doc["clips"])
    anchor, _ = editing.catalog.records(state["dataset"], [])
    for ep in loaded.values():
        compatible(anchor, ep.source)
        required = set(ep.source.info["features"]) - set(video_keys(ep.source.info))
        if missing := required - set(ep.table.column_names):
            raise DatasetError("Parquet 缺少声明的字段：" + ", ".join(sorted(missing)))
    action_mode = request.get("smoothing_actions")
    blends = [section for section in timeline(doc) if isinstance(section, Blend)]
    if blends and action_mode not in ACTION_MODES:
        raise DatasetError("导出含合成帧的工程时，请先选择动作语义")
    if blends and action_mode == "delta_state":
        field = request.get("smoothing_state_field", "observation.state")
        for ep in loaded.values():
            profile = editing.profile(ep.source)
            if (profile.get("fields", {}).get(field, {}).get("quaternion_indices")
                    or any(pose.field == field and pose.xyzw for pose in pose_fields(ep.source, profile))):
                raise DatasetError("逐分量差值模式只适用于线性坐标，四元数动作请使用绝对目标")
    pose_solvers: dict[str, PoseSolver] = {}
    models: dict[tuple[str, ...], PoseSolver] = {}
    for section in blends:
        if section.reconstruct_pose:
            cancel()
            before, after, _, _ = blend_endpoints(section, loaded)
            pair = tuple(sorted({before.source.id, after.source.id}))
            if pair not in models:
                try:
                    models[pair] = editing.pose_solver((before.source, after.source))
                except DatasetError as exc:
                    raise DatasetError(f"时间轴第 {section.output} 帧开始的接头无法解算末端位姿：{exc}") from exc
            pose_solvers[section.key] = models[pair]
    output = partitions(editing, doc, loaded, action_mode)
    invalid_actions = sum(len(item.invalid_actions) for item in output)
    synthetic_frames = sum(len(item.synthetic) for item in output)
    if invalid_actions and request["training"] == "standard":
        raise DatasetError("剪辑中存在无法保留原动作语义的转移。请使用带训练索引的导出方式")
    fps = Fraction(str(anchor.info["fps"])).limit_denominator(1_000_000)
    version = request["version"]
    v3 = version == "v3.0"
    data_path, video_path = (V30_DATA, V30_VIDEO) if v3 else (V21_DATA, V21_VIDEO)
    info = copy.deepcopy(anchor.info)
    videos, images = video_keys(info), image_keys(info)
    task_ids = {label: i for i, label in enumerate(dict.fromkeys(item.task for item in output))}
    feature_stats = defaultdict(list)
    rows: list[dict] = []
    video_info = {}
    global_start = 0
    valid_count = 0
    reserved = root / "viewer"
    reserved.mkdir(parents=True)
    (root / "meta").mkdir()
    valid_path = reserved / "valid_starts.parquet"
    valid_schema = pa.schema([("episode_index", pa.int64()), ("frame_index", pa.int64()),
                              ("index", pa.int64()), ("valid", pa.bool_()), ("invalid_action", pa.bool_()),
                              ("synthetic", pa.bool_())])
    with ExitStack() as files:
        history = files.enter_context((reserved / "provenance.jsonl").open("w", encoding="utf-8"))
        valid_writer = files.enter_context(pq.ParquetWriter(valid_path, valid_schema))
        for part, group in enumerate(groups_for_export(output, v3)):
            cancel()
            chunk, file = divmod(part, 1000) if v3 else (part // 1000, part)
            path_keys = {"episode_chunk": chunk, "episode_index": group[0][0], "chunk_index": chunk, "file_index": file}
            table_path = root / data_path.format(**path_keys)
            table_path.parent.mkdir(parents=True, exist_ok=True)
            shard = {}
            members = []
            with ExitStack() as writers:
                for camera in videos:
                    path = root / video_path.format(video_key=camera, **path_keys)
                    sink = VideoWriter(path, fps, depth_feature(info["features"][camera]))
                    writers.callback(sink.close)
                    shard[camera] = sink
                table_writer = None
                group_frame = 0
                for number, item in group:
                    cancel()
                    on_progress("write", number, len(output), f"正在导出 episode {number}")
                    table, trace = materialize(editing, loaded, doc, item, number, global_start,
                                               task_ids[item.task], fps, request, pose_solvers, cancel)
                    data_stats = table_stats(table, v3)
                    for camera in videos + images:
                        count = 0
                        pixels = []
                        chosen = sample_ordinals(item.length)
                        for section in item.runs:
                            pixels.extend(apply_media(editing, loaded, section, camera, trace, count,
                                                      shard.get(camera), chosen, cancel))
                            count += section.length
                        if camera in images:
                            data_stats[camera] = basic_stats(np.concatenate(pixels), len(pixels), v3, pixels=True)
                    if table_writer is None:
                        table_writer = writers.enter_context(pq.ParquetWriter(table_path, table.schema))
                    elif not table.schema.equals(table_writer.schema, check_metadata=False):
                        raise DatasetError("同一个数据分片中的 Parquet schema 不一致")
                    table_writer.write_table(table)
                    valid_rows = []
                    for index, record in enumerate(trace):
                        valid = (
                            offsets_valid(item.length, index, request["history_offsets"])
                            and offsets_valid(item.length, index, request["action_offsets"])
                            and not any(index + offset in item.invalid_actions for offset in request["action_offsets"])
                            and (action_mode != "mask" or (
                                index not in item.synthetic
                                and not any(index + offset in item.synthetic for offset in request["history_offsets"])
                            ))
                        )
                        valid_count += valid
                        valid_rows.append({name: record[name] for name in (
                            "episode_index", "frame_index", "index", "invalid_action", "synthetic",
                        )}
                                          | {"valid": valid})
                        line(history, record)
                    valid_writer.write_table(pa.Table.from_pylist(valid_rows, schema=valid_schema))
                    row = {"episode_index": number, "length": item.length, "tasks": [item.task]}
                    if v3:
                        row.update({"data/chunk_index": chunk, "data/file_index": file,
                                    "dataset_from_index": global_start, "dataset_to_index": global_start + item.length,
                                    "meta/episodes/chunk_index": number // 1_000_000,
                                    "meta/episodes/file_index": (number // 1000) % 1000})
                        for camera in videos:
                            prefix = f"videos/{camera}/"
                            row.update({prefix + "chunk_index": chunk, prefix + "file_index": file,
                                        prefix + "from_timestamp": float(group_frame / fps),
                                        prefix + "to_timestamp": float((group_frame + item.length) / fps)})
                    members.append((row, data_stats))
                    global_start += item.length
                    group_frame += item.length
            if pq.ParquetFile(table_path).metadata.num_rows != group_frame:
                raise DatasetError("导出后 Parquet 行数与视频范围不符")
            for camera, sink in shard.items():
                on_progress("readback", group[0][0], len(output), f"读取导出的 {camera} 视频")
                encoded_info, stats = sink.readback([item.length for _, item in group], v3, cancel)
                if camera in video_info and video_info[camera] != encoded_info:
                    raise DatasetError(f"{camera} 的视频分片编码参数不一致")
                video_info[camera] = encoded_info
                for (_, values), feature_stat in zip(members, stats, strict=True):
                    values[camera] = feature_stat
            for row, stats in members:
                rows.append({"episode": row, "stats": stats})
                for name, value in stats.items():
                    feature_stats[name].append(value)

    write_tasks(root, version, task_ids)
    stats = {name: combine_stats(values) for name, values in feature_stats.items()}
    write_json(root / "meta/stats.json", stats)
    if v3:
        for index in range(0, len(rows), 1000):
            batch = []
            for item in rows[index:index + 1000]:
                entries = {f"stats/{name}/{measure}": value for name, stats in item["stats"].items()
                           for measure, value in stats.items()}
                batch.append(item["episode"] | entries)
            file = index // 1000
            path = V30_EPISODES.format(chunk_index=file // 1000, file_index=file % 1000)
            write_table(root / path, pa.Table.from_pylist(batch))
    else:
        with (root / "meta/episodes.jsonl").open("w", encoding="utf-8") as episodes, \
             (root / "meta/episodes_stats.jsonl").open("w", encoding="utf-8") as statistics:
            for item in rows:
                line(episodes, item["episode"])
                line(statistics, {"episode_index": item["episode"]["episode_index"], "stats": item["stats"]})
    for name, actual in video_info.items():
        info["features"][name]["info"] = (info["features"][name].get("info") or {}) | actual
    info.update({"codebase_version": version, "total_episodes": len(output), "total_frames": global_start,
                 "total_tasks": len(task_ids), "data_path": data_path, "video_path": video_path if videos else None,
                 "chunks_size": 1000, "splits": {"train": f"0:{len(output)}"}})
    if v3:
        info.pop("total_chunks", None)
        info.pop("total_videos", None)
        info.setdefault("data_files_size_in_mb", 100)
        info.setdefault("video_files_size_in_mb", 500)
    else:
        info["total_chunks"] = math.ceil(len(output) / 1000)
        info["total_videos"] = len(output) * len(videos)
        info.pop("data_files_size_in_mb", None)
        info.pop("video_files_size_in_mb", None)
    write_json(root / "meta/info.json", info)
    captured = defaultdict(list)
    for episode in loaded.values():
        captured[episode.source.id].append(episode.spec.index)
    for dataset, indices in captured.items():
        cancel()
        source, specs = editing.catalog.records(dataset, indices)
        for index, spec in specs.items():
            if source.stamp(spec) != loaded[dataset, index].stamp:
                raise DatasetError("导出过程中源文件发生变化")
    result = {
        "project": state["id"], "revision": state["revision"], "version": version,
        "episodes": len(output), "frames": global_start, "invalidActions": invalid_actions, "syntheticFrames": synthetic_frames,
        "reconstructedPoseFrames": sum(section.length for section in blends if section.key in pose_solvers),
        "validStarts": valid_count, "historyOffsets": request["history_offsets"],
        "actionOffsets": request["action_offsets"], "training": request["training"],
        "smoothingActions": action_mode, "smoothingStateField": request.get("smoothing_state_field"),
    }
    return result


class ExportJobs:
    def __init__(self, db: Database, editing: Editing, output: Path, readers: dict[str, Path]):
        self.db = db
        self.editing = editing
        self.output = output.expanduser().resolve()
        self.readers = readers
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="export")
        self.lock = threading.Lock()
        self.cancelled: dict[str, threading.Event] = {}
        self.reserved: set[Path] = set()
        self.output.mkdir(parents=True, exist_ok=True)
        with self.db.connect() as conn:
            conn.executescript(JOB_SCHEMA)
            conn.execute("UPDATE exports SET state='interrupted',message='上次服务已退出' WHERE state IN ('queued','running')")

    def get(self, job: str) -> dict:
        with self.db.connect() as conn:
            row = conn.execute("SELECT * FROM exports WHERE id=?", (job,)).fetchone()
        if row is None:
            raise Missing("找不到导出任务")
        data = dict(row)
        data["result"] = json.loads(data["result"]) if data["result"] else None
        return data

    def project_jobs(self, project: str) -> list[dict]:
        with self.db.connect() as conn:
            ids = conn.execute("SELECT id FROM exports WHERE project_id=? ORDER BY rowid DESC LIMIT 16", (project,)).fetchall()
        return [self.get(row["id"]) for row in ids]

    def start(self, state: dict, request: dict) -> dict:
        name = request["name"].strip()
        if name in ("", ".", "..") or name.startswith(".") or len(name.encode("utf-8")) > 160 or re.search(r'[/\\:\x00-\x1f]', name):
            raise DatasetError("请输入有效的单层输出目录名称")
        if request["version"] not in SUPPORTED:
            raise DatasetError("未知导出格式")
        directory = self.editing.catalog.workspace_folder(request.get("output_dir") or str(self.output))
        destination = directory / name
        for dataset in {state["dataset"], *(clip["dataset"] for clip in state["document"]["clips"])}:
            source, _ = self.editing.catalog.records(dataset, [])
            if destination.is_relative_to(source.root):
                raise DatasetError("输出目录需要位于源数据集目录之外")
        if not os.access(directory, os.W_OK | os.X_OK):
            raise DatasetError("导出目录不可写，请选择有写入权限的文件夹")
        job = uuid.uuid4().hex
        with self.lock:
            if destination in self.reserved or os.path.lexists(destination):
                raise DatasetError("输出目录已存在，请使用新名称")
            self.reserved.add(destination)
            flag = self.cancelled[job] = threading.Event()
        try:
            with self.db.connect() as conn:
                conn.execute("INSERT INTO exports VALUES (?,?,?,?,?,'queued','prepare',0,0,NULL,NULL)",
                             (job, state["id"], state["revision"], name, request["version"]))
            self.pool.submit(self._run, job, destination, state, request, flag)
        except Exception:
            with self.lock:
                self.cancelled.pop(job, None)
                self.reserved.discard(destination)
            raise
        return self.get(job)

    def cancel(self, job: str) -> dict:
        with self.lock:
            flag = self.cancelled.get(job)
            if flag:
                flag.set()
        return self.get(job)

    def _run(self, job: str, destination: Path, state: dict, request: dict, flag: threading.Event) -> None:
        staging = destination.parent / f".lerobot-export-{job}"
        staged = False

        def cancel():
            if flag.is_set():
                raise Cancelled()

        def progress(stage, current, total, message):
            cancel()
            with self.db.connect() as conn:
                conn.execute("UPDATE exports SET state='running',stage=?,current=?,total=?,message=? WHERE id=?",
                             (stage, current, total, message, job))

        try:
            progress("prepare", 0, 0, "准备导出目录")
            staging.mkdir()
            staged = True
            result = write_dataset(staging, self.editing, state, request, progress, cancel)
            interpreter = self.readers.get(request["version"])
            if interpreter:
                progress("official", result["episodes"], result["episodes"], "正在使用官方 LeRobot 读取器回读")
                official_reader(interpreter, staging, result, cancel)
            result["officialReadback"] = bool(interpreter)
            result["path"] = str(destination)
            write_json(staging / "viewer/manifest.json", result)
            with self.lock:
                cancel()
                if os.path.lexists(destination):
                    raise DatasetError("输出目录已被占用")
                staging.rename(destination)
                staged = False
                self.cancelled.pop(job, None)
            with self.db.connect() as conn:
                conn.execute("""UPDATE exports SET state='done',stage='done',current=total,message=?,result=? WHERE id=?""",
                             ("已另存 LeRobot 数据集", json.dumps(result), job))
        except Cancelled:
            with self.db.connect() as conn:
                conn.execute("UPDATE exports SET state='cancelled',message='已取消' WHERE id=?", (job,))
        except Exception as exc:
            with self.db.connect() as conn:
                conn.execute("UPDATE exports SET state='failed',message=? WHERE id=?", (str(exc), job))
        finally:
            if staged:
                shutil.rmtree(staging, ignore_errors=True)
            with self.lock:
                self.cancelled.pop(job, None)
                self.reserved.discard(destination)


def official_reader(interpreter: Path, root: Path, result: dict, cancel) -> None:
    report = root / "viewer/official-readback.log"
    env = os.environ.copy()
    env.update({"HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1"})
    with report.open("w", encoding="utf-8") as log:
        with subprocess.Popen(
            [str(interpreter), str(Path(__file__).with_name("readback.py")), str(root), result["version"],
             str(result["episodes"]), str(result["frames"])], stdout=log, stderr=subprocess.STDOUT, env=env,
        ) as process:
            try:
                while True:
                    cancel()
                    try:
                        code = process.wait(timeout=0.5)
                        break
                    except subprocess.TimeoutExpired:
                        continue
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait()
    if code:
        raise DatasetError("官方 LeRobot 回读失败：" + report.read_text(encoding="utf-8", errors="replace")[-2500:])
