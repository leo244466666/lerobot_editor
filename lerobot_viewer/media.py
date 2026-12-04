# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass
from fractions import Fraction
from io import BytesIO
from typing import Iterator

import av
import numpy as np
from PIL import Image

from .formats import DatasetError, Episode, MediaRef, inside


@dataclass
class Sample:
    ordinal: int
    image: av.VideoFrame | Image.Image | None
    time: float | None = None
    pts: int | None = None
    time_base: Fraction | None = None
    kind: str | None = None
    message: str | None = None


def depth_feature(feature: dict) -> bool:
    info = feature.get("info") or {}
    return bool(feature.get("is_depth") or info.get("video.is_depth_map") or info.get("is_depth_map")
                or info.get("depth_unit") or info.get("depth_min") is not None)


def embedded_image(episode: Episode, feature: str, ordinal: int) -> dict:
    value = episode.table[feature][ordinal].as_py()
    if not isinstance(value, dict):
        if isinstance(value, (bytes, str)):
            value = {"bytes": value} if isinstance(value, bytes) else {"path": value}
        else:
            raise DatasetError(f"图像 {feature} 缺失")
    payload = value.get("bytes")
    path = value.get("path")
    if not payload and path:
        payload = inside(episode.source.root, path).read_bytes()
    if not payload:
        raise DatasetError(f"图像 {feature} 没有可读取的内容")
    return {"bytes": payload, "path": None}


def presentation_frames(episode: Episode, ref: MediaRef, seek: float) -> Iterator[tuple[float, object]]:
    path = inside(episode.source.root, ref.file)
    with av.open(str(path)) as container:
        if not container.streams.video:
            raise DatasetError("文件中没有视频流")
        stream = container.streams.video[0]
        if stream.time_base is None:
            raise DatasetError("视频缺少 time_base")
        stream.codec_context.options = {**stream.codec_context.options, "err_detect": "explode"}
        time_base = Fraction(stream.time_base)
        origin = Fraction(stream.start_time) * time_base if stream.start_time is not None else None
        if origin is None:
            first = next(container.decode(stream), None)
            if first is None or first.pts is None:
                raise DatasetError("无法确定视频首帧 PTS")
            origin = Fraction(first.pts) * Fraction(first.time_base or time_base)
            # Reset the demuxer after probing the first presentation timestamp.
            container.seek(int(origin / time_base), stream=stream, backward=True, any_frame=False)
        if seek > 0:
            container.seek(int((origin + Fraction(str(seek))) / time_base),
                           stream=stream, backward=True, any_frame=False)
        last = float("-inf")
        for frame in container.decode(stream):
            if frame.pts is None:
                raise DatasetError("解码帧缺少 PTS")
            timestamp = float(Fraction(frame.pts) * Fraction(frame.time_base or time_base) - origin)
            if timestamp <= last:
                raise DatasetError("视频展示时间戳重复或回退")
            last = timestamp
            yield timestamp, frame


def video_samples(episode: Episode, channel: str, start: int, end: int) -> Iterator[Sample]:
    ref = episode.spec.videos.get(channel)
    if ref is None:
        yield from (Sample(i, None, kind="missing", message="缺少视频路径或 episode 时间范围") for i in range(start, end))
        return
    if not inside(episode.source.root, ref.file).is_file():
        yield from (Sample(i, None, kind="missing", message="找不到相机视频") for i in range(start, end))
        return
    # LeRobot's timestamps are episode-relative. v3 adds an offset into a shared MP4.
    targets = episode.times[start:end] + ref.start
    tolerance = 0.49 / episode.source.fps
    epsilon = min(1e-6, tolerance / 8)
    decoded = presentation_frames(episode, ref, max(ref.start, float(targets[0]) - tolerance))
    previous = pending = None
    used = float("-inf")
    exhausted = False
    failure = None

    def advance():
        nonlocal exhausted, failure
        try:
            item = next(decoded, None)
            if item is None or (ref.shared and item[0] >= ref.end - epsilon):
                exhausted = True
                return None
            return item
        except (av.error.FFmpegError, DatasetError, OSError, ValueError) as exc:
            failure, exhausted = str(exc), True
            return None

    try:
        pending = advance()
        for ordinal, target in enumerate(targets, start):
            while pending is not None and pending[0] < target - epsilon:
                previous, pending = pending, advance()
            eligible = [
                item for item in (previous, pending) if item is not None
                and item[0] > used and item[0] >= ref.start - tolerance
                and abs(item[0] - target) <= tolerance
            ]
            if not eligible:
                if failure:
                    yield Sample(ordinal, None, kind="decode", message=f"视频解码中断：{failure}")
                else:
                    message = "视频提前结束" if exhausted and not previous else "这一数据行没有匹配的视频帧"
                    yield Sample(ordinal, None, kind="alignment", message=message)
                continue
            timestamp, frame = min(eligible, key=lambda item: abs(item[0] - target))
            used = timestamp
            time_base = Fraction(frame.time_base) if frame.time_base is not None else None
            if frame.is_corrupt:
                yield Sample(ordinal, None, timestamp, frame.pts, time_base, "decode", "解码器标记该帧为损坏")
            else:
                yield Sample(ordinal, frame, timestamp, frame.pts, time_base)
    finally:
        decoded.close()


def samples(episode: Episode, channel: str, start: int, end: int) -> Iterator[Sample]:
    if start >= end:
        return
    if episode.source.info["features"][channel]["dtype"] == "video":
        yield from video_samples(episode, channel, start, end)
        return
    for ordinal in range(start, end):
        try:
            value = embedded_image(episode, channel, ordinal)
            with Image.open(BytesIO(value["bytes"])) as decoded:
                image = decoded.copy()
            yield Sample(ordinal, image)
        except (DatasetError, OSError, ValueError) as exc:
            yield Sample(ordinal, None, kind="decode", message=f"图像无法解码：{exc}")


def preview_image(sample: Sample, depth: bool) -> Image.Image:
    image = sample.image
    if isinstance(image, av.VideoFrame):
        if depth and image.format.name.startswith("gray"):
            array = image.to_ndarray()
            maximum = 4095 if "12" in image.format.name else max(1, int(array.max()))
            image = Image.fromarray(np.uint8(np.clip(array / maximum, 0, 1) * 255))
        else:
            image = image.to_image()
    if not isinstance(image, Image.Image):
        raise DatasetError("缺少可显示的图像")
    if depth and image.mode.startswith(("I", "F")):
        array = np.asarray(image, dtype=np.float64)
        maximum = max(1.0, float(np.nan_to_num(array).max()))
        image = Image.fromarray(np.uint8(np.clip(np.nan_to_num(array) / maximum, 0, 1) * 255))
    image = image.convert("RGB")
    image.thumbnail((960, 720))
    return image


def preview_jpeg(image: Image.Image) -> bytes:
    output = BytesIO()
    image.save(output, "JPEG", quality=84)
    return output.getvalue()


def preview_bytes(sample: Sample, depth: bool) -> bytes:
    return preview_jpeg(preview_image(sample, depth))


def issue_runs(items: list[Sample], channel: str, file: str | None) -> list[dict]:
    ranges: list[dict] = []
    for sample in items:
        if not sample.kind:
            continue
        message = sample.message or sample.kind
        if ranges and (ranges[-1]["end"], ranges[-1]["kind"], ranges[-1]["message"]) == (
            sample.ordinal, sample.kind, message
        ):
            ranges[-1]["end"] += 1
        else:
            ranges.append({"channel": channel, "file": file, "kind": sample.kind, "start": sample.ordinal,
                           "end": sample.ordinal + 1, "message": message})
    return ranges
