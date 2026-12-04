# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

SUPPORTED = {"v2.1", "v3.0"}
INDEX_FIELDS = {"index", "episode_index", "frame_index", "timestamp", "task_index"}
V21_DATA = "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
V21_VIDEO = "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"
V30_DATA = "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"
V30_VIDEO = "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"
V30_EPISODES = "meta/episodes/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"


class DatasetError(ValueError):
    pass


def digest(*items: object) -> str:
    return hashlib.sha256(json.dumps(items, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:32]


def file_stamp(path: Path) -> tuple[int, int, int, int] | None:
    try:
        stat = path.stat()
        return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns
    except OSError:
        return None


def inside(root: Path, relative: str | Path) -> Path:
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise DatasetError(f"路径位于数据集之外：{relative}")
    return path


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def json_lines(path: Path, warnings: list[str]) -> Iterator[dict]:
    with path.open(encoding="utf-8") as reader:
        for line_no, line in enumerate(reader, 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
                if not isinstance(item, dict):
                    raise ValueError("需要 JSON 对象")
                yield item
            except (ValueError, TypeError) as exc:
                warnings.append(f"{path.name} 第 {line_no} 行：{exc}")


def looks_like_dataset(root: Path, names: set[str]) -> bool:
    if "meta" not in names:
        return False
    meta = root / "meta"
    if meta.is_symlink():
        return False
    if ((meta / "episodes.jsonl").is_file() or (meta / "episodes").is_dir()) and (
        bool({"data", "videos"} & names) or (meta / "tasks.jsonl").is_file() or (meta / "tasks.parquet").is_file()
    ):
        return True
    info_path = meta / "info.json"
    if not info_path.is_file() or info_path.is_symlink():
        return False
    try:
        info = read_json(info_path)
        return isinstance(info, dict) and (
            "codebase_version" in info and bool({"features", "data_path", "fps"} & info.keys())
        )
    except (OSError, ValueError):
        return "data" in names or "videos" in names


def declared_version(info: dict) -> str:
    value = str(info.get("codebase_version") or "").removeprefix("v")
    return f"v{value}" if value else ""


def load_info(root: Path) -> dict:
    info = read_json(inside(root, "meta/info.json"))
    if not isinstance(info, dict):
        raise DatasetError("meta/info.json 应为 JSON 对象")
    return info


def check_info(info: dict) -> None:
    fps = float(info.get("fps", 0))
    if not math.isfinite(fps) or fps <= 0:
        raise DatasetError("meta/info.json 中的 fps 无效")
    if not isinstance(info.get("features"), dict) or not info["features"]:
        raise DatasetError("meta/info.json 缺少 features")
    if any(not isinstance(item, dict) for item in info["features"].values()):
        raise DatasetError("features 中的字段声明无效")
    if not isinstance(info.get("data_path"), str) or not info["data_path"]:
        raise DatasetError("meta/info.json 缺少 data_path")
    if video_keys(info) and (not isinstance(info.get("video_path"), str) or not info["video_path"]):
        raise DatasetError("声明了视频特征但缺少 video_path")
    if int(info.get("chunks_size", 1000)) <= 0:
        raise DatasetError("chunks_size 必须为正整数")


def feature_keys(info: dict, dtype: str) -> list[str]:
    return [name for name, feature in info.get("features", {}).items() if feature.get("dtype") == dtype]


def video_keys(info: dict) -> list[str]:
    return feature_keys(info, "video")


def image_keys(info: dict) -> list[str]:
    return feature_keys(info, "image")


@dataclass(frozen=True)
class MediaRef:
    file: str
    start: float
    end: float
    shared: bool


@dataclass(frozen=True)
class EpisodeSpec:
    index: int
    length: int
    tasks: list[str]
    data_file: str
    global_start: int | None
    global_end: int | None
    videos: dict[str, MediaRef]
    issues: list[str]

    def public(self) -> dict:
        return asdict(self)

    @classmethod
    def from_json(cls, data: dict) -> EpisodeSpec:
        return cls(**{**data, "videos": {key: MediaRef(**value) for key, value in data["videos"].items()}})


def mirror_name(root: Path, template: str, **fields: str | int) -> str:
    path = template.format(**fields)
    return inside(root, path).relative_to(root).as_posix()


def episode_metadata_paths(root: Path, version: str) -> list[Path]:
    if version == "v2.1":
        return [inside(root, "meta/episodes.jsonl")]
    directory = inside(root, "meta/episodes")
    return sorted(inside(root, path) for path in directory.glob("chunk-*/*.parquet"))


def meta_rows(paths: list[Path], version: str, warnings: list[str]) -> Iterator[dict]:
    if not paths:
        warnings.append("缺少 meta/episodes 下的 Parquet 分片")
    for path in paths:
        try:
            if version == "v2.1":
                yield from json_lines(path, warnings)
            else:
                parquet = pq.ParquetFile(path)
                columns = [name for name in parquet.schema_arrow.names if not name.startswith("stats/")]
                for batch in parquet.iter_batches(columns=columns, batch_size=512):
                    yield from batch.to_pylist()
        except (OSError, ValueError, pa.ArrowException) as exc:
            warnings.append(f"{path.name}：{exc}")


def load_tasks(root: Path, version: str, warnings: list[str]) -> dict[int, str]:
    tasks: dict[int, str] = {}
    filename = "meta/tasks.jsonl" if version == "v2.1" else "meta/tasks.parquet"
    try:
        path = inside(root, filename)
        if version == "v2.1":
            for row in json_lines(path, warnings):
                tasks[int(row["task_index"])] = str(row["task"])
        else:
            frame = pq.read_table(path).to_pandas()
            labels = frame["task"] if "task" in frame.columns else frame.index
            for index, label in zip(frame["task_index"], labels, strict=True):
                if not isinstance(label, str):
                    raise DatasetError("tasks.parquet 缺少任务文本索引")
                tasks[int(index)] = label
    except (OSError, ValueError, KeyError, TypeError, pa.ArrowException) as exc:
        warnings.append(f"{filename}：{exc}")
    return tasks


def inspect_episodes(root: Path, version: str, info: dict, warnings: list[str]) -> Iterator[EpisodeSpec]:
    files: dict[str, bool] = {}

    def available(path: str) -> bool:
        if path not in files:
            absolute = root / path
            stamp = file_stamp(absolute)
            files[path] = stamp is not None and stamp[2] > 0 and absolute.is_file()
        return files[path]

    count = 0
    total_rows = 0
    seen: set[int] = set()
    is_v3 = version == "v3.0"
    chunk_size = int(info.get("chunks_size", 1000))
    fps = float(info["fps"])
    for row in meta_rows(episode_metadata_paths(root, version), version, warnings):
        try:
            index, length = int(row["episode_index"]), int(row["length"])
            if index in seen or min(index, length) < 0:
                raise DatasetError(f"episode 编号重复或长度无效：{index}")
            seen.add(index)
        except (KeyError, ValueError, TypeError) as exc:
            warnings.append(f"episode 元数据无效：{exc}")
            continue
        count += 1
        total_rows += length
        issues: list[str] = []
        global_start = global_end = None
        table_file = ""
        videos: dict[str, MediaRef] = {}
        if not length:
            issues.append("episode 没有帧")
        try:
            keys = {
                "episode_chunk": index // chunk_size,
                "episode_index": index,
                "chunk_index": int(row["data/chunk_index"]) if is_v3 else index // chunk_size,
                "file_index": int(row["data/file_index"]) if is_v3 else index,
            }
            table_file = mirror_name(root, info["data_path"], **keys)
            if not available(table_file):
                issues.append(f"数据文件缺失或为空：{table_file}")
            if is_v3:
                global_start, global_end = int(row["dataset_from_index"]), int(row["dataset_to_index"])
                if global_start < 0 or global_end - global_start != length:
                    issues.append("共享 Parquet 的行范围与 episode 长度不符")
        except (OSError, RuntimeError, KeyError, ValueError, TypeError) as exc:
            issues.append(f"数据路径或行范围无效：{exc}")
        for camera in video_keys(info):
            try:
                keys = {
                    "episode_chunk": index // chunk_size,
                    "episode_index": index,
                    "video_key": camera,
                    "chunk_index": index // chunk_size,
                    "file_index": index,
                }
                start, end = 0.0, length / fps
                if is_v3:
                    prefix = f"videos/{camera}/"
                    keys["chunk_index"] = int(row[prefix + "chunk_index"])
                    keys["file_index"] = int(row[prefix + "file_index"])
                    start, end = float(row[prefix + "from_timestamp"]), float(row[prefix + "to_timestamp"])
                    if not math.isfinite(start) or not math.isfinite(end) or not 0 <= start < end:
                        raise DatasetError("视频时间范围无效")
                path = mirror_name(root, info["video_path"], **keys)
                videos[camera] = MediaRef(path, start, end, is_v3)
                if not available(path):
                    issues.append(f"{camera} 视频缺失或为空：{path}")
            except (OSError, RuntimeError, KeyError, ValueError, TypeError) as exc:
                issues.append(f"{camera} 视频引用无效：{exc}")
        tasks = row.get("tasks") or []
        tasks = [str(task) for task in (tasks if isinstance(tasks, list) else [tasks])]
        yield EpisodeSpec(index, length, tasks, table_file, global_start, global_end, videos, issues)
    for key, actual in (("total_episodes", count), ("total_frames", total_rows)):
        declared = info.get(key)
        if declared is not None and declared != actual:
            warnings.append(f"{key} 声明为 {declared}，episode 清单合计为 {actual}")


@dataclass(frozen=True)
class Source:
    id: str
    root: Path
    version: str
    info: dict
    tasks: dict[int, str]
    header_stamp: str

    @property
    def fps(self) -> float:
        return float(self.info["fps"])

    def stamp(self, ep: EpisodeSpec) -> str:
        paths = [ep.data_file, *(media.file for media in ep.videos.values())]
        return digest(self.header_stamp, ep.public(), [
            (name, file_stamp(inside(self.root, name))) for name in paths if name
        ])


@lru_cache(maxsize=6)
def read_table(path: Path, version: str, episode: int, stamp: str) -> pa.Table:
    filters = [("episode_index", "=", episode)] if version == "v3.0" else None
    try:
        return pq.read_table(path, filters=filters)
    except (OSError, ValueError, pa.ArrowException) as exc:
        raise DatasetError(f"无法读取 episode {episode} 的 Parquet：{exc}") from exc


@dataclass(frozen=True)
class Episode:
    source: Source
    spec: EpisodeSpec
    stamp: str
    table: pa.Table
    times: np.ndarray
    frames: list[int]

    def task(self, ordinal: int) -> str:
        index = int(self.table["task_index"][ordinal].as_py())
        label = self.source.tasks.get(index)
        if label is None and len(self.spec.tasks) == 1:
            label = self.spec.tasks[0]
        if label is None:
            raise DatasetError(f"episode {self.spec.index} 的 task_index {index} 未定义")
        return label


def load_episode(source: Source, spec: EpisodeSpec, stamp: str) -> Episode:
    if not spec.data_file or not spec.length:
        raise DatasetError(f"episode {spec.index} 缺少可读取的数据")
    table = read_table(inside(source.root, spec.data_file), source.version, spec.index, stamp)
    if len(table) != spec.length or INDEX_FIELDS - set(table.column_names):
        raise DatasetError(f"episode {spec.index} 的 Parquet 行数或索引列与元数据不符")
    frames = table["frame_index"].to_pylist()
    if any(not isinstance(value, int) for value in frames) or any(a >= b for a, b in zip(frames, frames[1:])):
        raise DatasetError("frame_index 缺失、重复或未递增")
    if any(value != spec.index for value in table["episode_index"].to_pylist()):
        raise DatasetError("数据分片中的 episode_index 与元数据不符")
    if source.version == "v3.0" and (
        spec.global_start is None or spec.global_end is None
        or table["index"].to_pylist() != list(range(spec.global_start, spec.global_end))
    ):
        raise DatasetError("共享分片中的全局索引与 episode 元数据不符")
    times = np.asarray(table["timestamp"].to_numpy(), dtype=np.float64)
    if not np.isfinite(times).all() or (np.diff(times) <= 0).any():
        raise DatasetError("timestamp 缺失、重复或未递增")
    if any(name not in table.column_names for name in image_keys(source.info)):
        raise DatasetError("Parquet 缺少声明的图像列")
    return Episode(source, spec, stamp, table, times, frames)


def numeric_leaf(dtype: pa.DataType) -> pa.DataType:
    while True:
        if isinstance(dtype, pa.BaseExtensionType):
            dtype = dtype.storage_type
        elif pa.types.is_list(dtype) or pa.types.is_large_list(dtype) or pa.types.is_fixed_size_list(dtype):
            dtype = dtype.value_type
        else:
            return dtype


def typed_array(values: list, dtype: pa.DataType) -> pa.Array:
    if isinstance(dtype, pa.BaseExtensionType):
        return pa.ExtensionArray.from_storage(dtype, typed_array(values, dtype.storage_type))
    return pa.array(values, type=dtype)


def field_group(name: str) -> str:
    label = name.lower()
    if "action" in label or "command" in label:
        return "action"
    if any(part in label for part in ("pose", "position", "rotation", "quaternion", "transform")):
        return "pose"
    if "gripper" in label:
        return "gripper"
    return "state" if name.startswith("observation") else "other"


def dimensions(feature: dict, size: int, profile: dict) -> list[dict]:
    names = profile.get("names") or feature.get("names") or []
    if isinstance(names, dict):
        names = next((value for value in names.values() if isinstance(value, list) and len(value) == size), [])
    if not isinstance(names, list):
        names = []
    units = profile.get("units", profile.get("unit", feature.get("units", feature.get("unit"))))
    return [
        {
            "name": str(names[index]) if index < len(names) else str(index),
            "unit": (units[index] if index < len(units) else None) if isinstance(units, list) else units,
        }
        for index in range(size)
    ]


def encode_value(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return encode_value(value.tolist())
    if isinstance(value, np.generic):
        return encode_value(value.item())
    if isinstance(value, (float, np.floating)) and not math.isfinite(value):
        return None
    if isinstance(value, int) and abs(value) > 2**53 - 1:
        return str(value)
    if isinstance(value, (list, tuple)):
        return [encode_value(item) for item in value]
    if isinstance(value, dict):
        return {key: encode_value(item) for key, item in value.items()}
    if isinstance(value, (str, bool, int, float, type(None))):
        return value
    if isinstance(value, bytes):
        return f"<{len(value)} bytes>"
    return str(value)
