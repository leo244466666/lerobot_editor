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
from .smoothing import weight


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


def blend_video_mode(feature: dict, mode: str) -> str:
    if depth_feature(feature) and mode in ("crossfade", "morph"):
        return "hold_nearest"
    return mode


def load_opencv():
    install_help = (
        "光流变形需要可用的 OpenCV 4.10+（4.x）或 5.x。"
        "请在工作台的 Python 环境中从 viewer 目录运行 python -m pip install -e '.[optical-flow]'"
    )
    try:
        import cv2

        major, minor = map(int, cv2.__version__.split(".")[:2])
        functions = ("cvtColor", "calcOpticalFlowFarneback", "remap")
        constants = ("COLOR_RGB2GRAY", "INTER_LINEAR", "BORDER_REPLICATE")
        if ((4, 10) <= (major, minor) < (6, 0)
                and all(callable(getattr(cv2, name, None)) for name in functions)
                and all(hasattr(cv2, name) for name in constants)):
            return cv2
    except Exception as exc:
        # An optional native module can fail to load when its binary dependencies are incompatible.
        raise DatasetError(install_help) from exc
    raise DatasetError(install_help)


def optical_flow_available() -> bool:
    try:
        load_opencv()
    except DatasetError:
        return False
    return True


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


def blend_samples(before: Episode, after: Episode, left: int, right: int, channel: str, count: int,
                  mode: str, indices: range | None = None) -> Iterator[Sample]:
    mode = blend_video_mode(before.source.info["features"][channel], mode)
    indices = range(count) if indices is None else indices
    a = None if mode == "hold_right" else next(samples(before, channel, left, left + 1))
    b = None if mode == "hold_left" else next(samples(after, channel, right, right + 1))
    failure = next((item for item in (a, b) if item is not None and item.image is None), None)
    if failure is not None:
        yield from (Sample(index, None, kind=failure.kind or "missing",
                           message=f"过渡端点画面无法读取：{failure.message or channel}") for index in indices)
        return

    if a is None or b is None or mode == "hold_nearest":
        for index in indices:
            selected = (a if b is None or (a is not None and weight(index, count) < 0.5) else b)
            yield Sample(index, selected.image)
        return

    def rgb(image) -> np.ndarray:
        return image.to_ndarray(format="rgb24") if isinstance(image, av.VideoFrame) else np.asarray(image.convert("RGB"))

    pixels0, pixels1 = rgb(a.image), rgb(b.image)
    if pixels0.shape != pixels1.shape:
        yield from (Sample(index, None, kind="display", message="过渡两端的相机分辨率不同") for index in indices)
        return
    if mode == "morph":
        cv2 = load_opencv()
        gray0, gray1 = (cv2.cvtColor(pixels, cv2.COLOR_RGB2GRAY) for pixels in (pixels0, pixels1))
        forward, backward = (
            cv2.calcOpticalFlowFarneback(src, dst, None, 0.5, 3, 15, 3, 5, 1.1, 0)
            for src, dst in ((gray0, gray1), (gray1, gray0))
        )
        y, x = np.indices(pixels0.shape[:2], dtype=np.float32)
        grid = np.stack([x, y], axis=-1)
    image_mode = isinstance(a.image, Image.Image)
    for index in indices:
        t = weight(index, count)
        if mode == "morph":
            flow0 = grid - (1 - t) * t * forward + t * t * backward
            flow1 = grid + (1 - t) ** 2 * forward - t * (1 - t) * backward
            warped0, warped1 = (
                cv2.remap(pixels, flow.astype(np.float32), None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                for pixels, flow in ((pixels0, flow0), (pixels1, flow1))
            )
        else:
            warped0, warped1 = pixels0, pixels1
        mixed = np.rint((1 - t) * warped0 + t * warped1).astype(np.uint8)
        image = Image.fromarray(mixed) if image_mode else av.VideoFrame.from_ndarray(mixed, format="rgb24")
        yield Sample(index, image)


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
