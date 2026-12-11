# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .formats import DatasetError, Source, dimensions

VIDEO_MODES = ("hold_left", "hold_right", "crossfade", "morph")
ACTION_MODES = ("absolute", "next_state", "delta_state", "mask")
MAX_INSERTED_FRAMES = 3000
PEAK_SLOPE = 1.875
DEFAULT_SETTINGS = {
    "positionThreshold": 0.005, "rotationThreshold": 3.0,
    "maxLinearSpeed": 0.15, "maxAngularSpeed": 60.0,
    "maxFrames": 300, "video": "hold_left", "reconstructPose": False,
}
POSE_FIELDS = {"ee_pose", "eef_pose", "end_effector_pose", "tcp_pose", "tool_pose"}
POSITION_UNITS = {"m": 1.0, "cm": 0.01, "mm": 0.001}


def settings(value: object) -> dict:
    if not isinstance(value, dict):
        raise DatasetError("缺少平滑设置")
    result = DEFAULT_SETTINGS | value
    for key in ("positionThreshold", "rotationThreshold", "maxLinearSpeed", "maxAngularSpeed"):
        number = result[key]
        if type(number) not in (int, float) or not math.isfinite(number) or number < 0:
            raise DatasetError("差异阈值和速度必须是有限数值")
        if key.startswith("max") and number == 0:
            raise DatasetError("速度上限必须大于 0")
    frame_count(result["maxFrames"])
    video_mode(result["video"])
    if type(result["reconstructPose"]) is not bool:
        raise DatasetError("请选择导出时是否解算末端位姿")
    return {key: result[key] for key in DEFAULT_SETTINGS}


def frame_count(value: object) -> int:
    if type(value) is not int or not 1 <= value <= MAX_INSERTED_FRAMES:
        raise DatasetError(f"插帧数必须是 1 到 {MAX_INSERTED_FRAMES} 的整数")
    return value


def video_mode(value: object) -> str:
    if value not in VIDEO_MODES:
        raise DatasetError("不支持所选画面过渡方式")
    return value


def weight(index: int, count: int) -> float:
    u = (index + 1) / (count + 1)
    return u**3 * (10 + u * (-15 + 6 * u))


def required_frames(motion: dict, fps: float, limits: dict) -> int:
    duration = PEAK_SLOPE * max(motion["position"] / limits["maxLinearSpeed"],
                                (motion["rotation"] or 0) / limits["maxAngularSpeed"])
    intervals = duration * fps
    if not math.isfinite(intervals) or intervals > limits["maxFrames"] + 1:
        raise DatasetError("按速度上限计算的插帧数超过设置中的最大帧数")
    return max(1, math.ceil(intervals) - 1)


def vector(value) -> np.ndarray | None:
    try:
        sample = np.asarray(value, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError, OverflowError):
        return None
    return sample if sample.size and np.isfinite(sample).all() else None


def quaternion(value: np.ndarray) -> np.ndarray:
    length = math.hypot(*value)
    if not math.isfinite(length) or length < 1e-12:
        raise DatasetError("末端位姿的四元数无效")
    return value / length


def slerp(left: np.ndarray, right: np.ndarray, t: float) -> np.ndarray:
    a, b = quaternion(left), quaternion(right)
    dot = float(np.dot(a, b))
    if dot < 0:
        b, dot = -b, -dot
    if dot > 1 - 1e-12:
        return quaternion((1 - t) * a + t * b)
    angle = math.acos(min(1.0, dot))
    return quaternion((math.sin((1 - t) * angle) * a + math.sin(t * angle) * b) / math.sin(angle))


@dataclass(frozen=True)
class Pose:
    name: str
    field: str
    xyz: tuple[int, ...]
    xyzw: tuple[int, ...]
    meters: tuple[float, ...]
    coordinate: str | None
    shape: tuple[int, ...]

    def read(self, value) -> tuple[np.ndarray, np.ndarray | None]:
        try:
            sample = np.asarray(value, dtype=np.float64).reshape(-1)
            xyz = sample[list(self.xyz)] * self.meters
            rotation = quaternion(sample[list(self.xyzw)]) if self.xyzw else None
        except (IndexError, TypeError, ValueError, OverflowError) as exc:
            raise DatasetError(f"{self.name} 的位姿分量缺失或无效") from exc
        if not np.isfinite(xyz).all():
            raise DatasetError(f"{self.name} 的末端位置含非有限数值")
        return xyz, rotation


def component_indices(value, size: int, label: str) -> tuple[int, ...]:
    if (not isinstance(value, (list, tuple)) or len(value) != size
            or any(type(index) is not int or index < 0 for index in value) or len(set(value)) != size):
        raise DatasetError(f"机器人配置的 {label} 分量索引无效")
    return tuple(value)


def pose_fields(source: Source, profile: dict) -> list[Pose]:
    features = source.info["features"]
    field_rules = profile.get("fields") or {}
    if not isinstance(field_rules, dict):
        raise DatasetError("机器人配置的 fields 必须为对象")
    configured = profile.get("poses") or {}
    if not isinstance(configured, dict):
        raise DatasetError("机器人配置的 poses 必须为对象")
    candidates = configured or {
        name: {"field": name} for name, feature in features.items()
        if name.startswith("observation.") and name.rsplit(".", 1)[-1] in POSE_FIELDS
        and feature.get("shape") in ([3], [7], (3,), (7,))
    }
    result = []
    for name, rule in candidates.items():
        if not isinstance(rule, dict) or not isinstance(rule.get("field"), str) or rule["field"] not in features:
            raise DatasetError(f"机器人配置的 {name} 缺少有效位姿字段")
        field = rule["field"]
        feature, metadata = features[field], field_rules.get(field, {})
        if not isinstance(metadata, dict):
            raise DatasetError(f"机器人配置的 fields.{field} 必须为对象")
        shape = feature.get("shape") or [7]
        if not isinstance(shape, (list, tuple)) or any(type(size) is not int or size < 1 for size in shape):
            raise DatasetError(f"{name} 的位姿字段维数无效")
        count = math.prod(shape)
        axes = dimensions(feature, count, metadata)
        axis_names = [item["name"].lower().replace(".", "_") for item in axes]
        position_names = tuple((axis, "pos_" + axis, "position_" + axis) for axis in "xyz")
        known_position = [next((axis_names.index(alias) for alias in aliases if alias in axis_names), None)
                          for aliases in position_names]
        default_xyz = known_position if all(index is not None for index in known_position) else [0, 1, 2]
        xyz = component_indices(rule.get("xyz", default_xyz), 3, name + ".xyz")
        rotation = rule.get("xyzw", metadata.get("quaternion_indices"))
        if rotation is None:
            names = tuple(("q" + axis, "quat_" + axis, "rotation_" + axis) for axis in "xyzw")
            known = [next((axis_names.index(alias) for alias in aliases if alias in axis_names), None) for aliases in names]
            if all(index is not None for index in known):
                rotation = known
            else:
                rotation = [3, 4, 5, 6] if count == 7 and not configured else []
        xyzw = component_indices(rotation, 4, name + ".xyzw") if rotation else ()
        if set(xyz) & set(xyzw) or any(index >= count for index in xyz + xyzw):
            raise DatasetError(f"{name} 的位姿分量超出字段维数或相互重叠")
        if "scale_to_meters" in rule:
            scale = rule["scale_to_meters"]
            if type(scale) not in (int, float) or not math.isfinite(scale) or scale <= 0:
                raise DatasetError(f"{name} 的位置单位换算无效")
            meters = (scale,) * 3
        else:
            units = [str(axes[index]["unit"] or "m").lower() for index in xyz]
            if any(unit not in POSITION_UNITS for unit in units):
                raise DatasetError(f"{name} 的位置单位不明确，请配置 scale_to_meters")
            meters = tuple(POSITION_UNITS[unit] for unit in units)
        coordinate = metadata.get("frame") or feature.get("frame") or feature.get("coordinate_system")
        result.append(Pose(name, field, xyz, xyzw, meters, coordinate, tuple(shape)))
    return sorted(result, key=lambda pose: pose.name)


def blend_value(left, right, t: float, *, integral: bool = False, rotations=()):
    held = left if t < 0.5 else right
    a, b = vector(left), vector(right)
    if a is None or b is None or a.shape != b.shape or np.shape(left) != np.shape(right):
        return held
    value = (1 - t) * a + t * b
    if not np.isfinite(value).all():
        return held
    for xyzw in rotations:
        if max(xyzw) >= a.size:
            continue
        ids = list(xyzw)
        try:
            value[ids] = slerp(a[ids], b[ids], t)
        except DatasetError:
            value[ids] = a[ids] if t < 0.5 else b[ids]
    shaped = value.reshape(np.shape(left))
    if integral:
        if shaped.ndim == 0:
            return round(float(shaped))
        return np.asarray([round(float(item)) for item in shaped.flat], dtype=object).reshape(shaped.shape).tolist()
    return shaped.tolist()
