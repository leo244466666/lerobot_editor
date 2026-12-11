# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pyarrow as pa

from .formats import INDEX_FIELDS, DatasetError, Source, file_stamp, numeric_leaf, typed_array
from .smoothing import Pose, pose_fields, quaternion, vector


@lru_cache(maxsize=1)
def load_pinocchio():
    help_text = "末端位姿解算需要 Pinocchio 3.9 或更新的 3.x / 4.x，请在工作台环境安装 .[kinematics]，详见 README"
    try:
        import pinocchio

        major, minor = map(int, pinocchio.__version__.split(".")[:2])
        required = ("buildModelFromUrdf", "framesForwardKinematics", "neutral", "Quaternion")
        if ((3, 9) <= (major, minor) < (5, 0) and hasattr(pinocchio.FrameType, "BODY")
                and all(callable(getattr(pinocchio, name, None)) for name in required)):
            return pinocchio
    except Exception as exc:
        raise DatasetError(help_text) from exc
    raise DatasetError(help_text)


@lru_cache(maxsize=8)
def urdf_model(path: Path, stamp: tuple[int, int, int, int]):
    pin = load_pinocchio()
    try:
        model = pin.buildModelFromUrdf(str(path), mimic=True)
    except Exception as exc:
        raise DatasetError(f"无法加载 URDF 模型 {path.name}：{exc}") from exc
    if file_stamp(path) != stamp:
        raise DatasetError(f"URDF 模型 {path.name} 在读取时发生变化，请重试")
    return model


@dataclass(frozen=True)
class JointInput:
    name: str
    field: str
    index: int
    scale: float
    offset: float
    start: int
    size: int


@dataclass(frozen=True)
class LinkPose:
    pose: Pose
    base: int
    link: int


@dataclass(frozen=True)
class PoseSolver:
    path: Path
    stamp: tuple[int, int, int, int]
    model: Any = field(compare=False, repr=False)
    joints: tuple[JointInput, ...]
    targets: tuple[LinkPose, ...]

    @property
    def fields(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(target.pose.field for target in self.targets))

    def fill(self, table: pa.Table, cancel: Callable[[], None]) -> pa.Table:
        pin = load_pinocchio()
        data = self.model.createData()
        q = pin.neutral(self.model)
        joint_columns = {}
        for name in dict.fromkeys(joint.field for joint in self.joints):
            if name not in table.column_names:
                raise DatasetError(f"合成帧缺少关节字段 {name}")
            dtype = numeric_leaf(table.schema.field(name).type)
            if not (pa.types.is_integer(dtype) or pa.types.is_floating(dtype)):
                raise DatasetError(f"关节字段 {name} 需要数值型 Parquet 列")
            joint_columns[name] = table[name].to_pylist()
        poses = {}
        for name in self.fields:
            if name not in table.column_names or not pa.types.is_floating(numeric_leaf(table.schema.field(name).type)):
                raise DatasetError(f"末端位姿字段 {name} 需要已有的浮点数 Parquet 列")
            poses[name] = table[name].to_pylist()
        previous_rotations: dict[str, np.ndarray] = {}
        for ordinal in range(len(table)):
            if ordinal % 32 == 0:
                cancel()
            row_joints = {name: np.asarray(values[ordinal], dtype=object).reshape(-1)
                          for name, values in joint_columns.items()}
            for joint in self.joints:
                values = row_joints[joint.field]
                sample = vector(values[joint.index:joint.index + 1])
                if sample is None:
                    raise DatasetError(f"合成帧第 {ordinal + 1} 帧缺少有效的 {joint.name} 关节值")
                position = float(sample[0]) * joint.scale + joint.offset
                if not math.isfinite(position):
                    raise DatasetError(f"关节 {joint.name} 的模型坐标超出数值范围")
                if joint.size == 1:
                    q[joint.start] = position
                else:
                    # Pinocchio encodes a continuous revolute joint on the unit circle.
                    q[joint.start:joint.start + 2] = math.cos(position), math.sin(position)
            pin.framesForwardKinematics(self.model, data, q)
            for target in self.targets:
                pose = target.pose
                base, link = data.oMf[target.base], data.oMf[target.link]
                value = poses[pose.field][ordinal]
                shaped = np.full(pose.shape, None, dtype=object) if value is None else np.array(value, dtype=object)
                if shaped.size != math.prod(pose.shape):
                    raise DatasetError(f"合成帧的 {pose.field} 形状与 LeRobot 声明不符")
                flat = shaped.reshape(-1)
                position = np.asarray(base.rotation.T @ (link.translation - base.translation)).reshape(3) / pose.meters
                if not np.isfinite(position).all():
                    raise DatasetError(f"解算 {pose.name} 的末端位置得到非有限值")
                flat[list(pose.xyz)] = position
                if pose.xyzw:
                    axes = list(pose.xyzw)
                    rotation = quaternion(np.asarray(pin.Quaternion(base.rotation.T @ link.rotation).coeffs()).reshape(4))
                    reference = previous_rotations.get(pose.name)
                    if reference is None:
                        reference = vector(flat[axes])
                    if reference is not None and np.dot(reference, rotation) < 0:
                        rotation = -rotation
                    flat[axes] = rotation
                    previous_rotations[pose.name] = rotation
                poses[pose.field][ordinal] = shaped.tolist()
        for name, values in poses.items():
            column = table.schema.field(name)
            table = table.set_column(table.schema.get_field_index(name), column, typed_array(values, column.type))
        return table


def finite_number(value: object, label: str) -> float:
    try:
        if type(value) in (int, float) and math.isfinite(number := float(value)):
            return number
    except OverflowError:
        pass
    raise DatasetError(f"{label} 必须是有限数值")


def numeric_state_feature(features: dict, name: str, *, floating: bool = False) -> bool:
    if name in INDEX_FIELDS or name == "action" or name.startswith("next."):
        return False
    try:
        dtype = pa.type_for_alias(features.get(name, {}).get("dtype", ""))
    except (TypeError, ValueError):
        return False
    return pa.types.is_floating(dtype) or (not floating and pa.types.is_integer(dtype))


def prepare_pose_solver(source: Source, profile: dict, directory: Path) -> PoseSolver:
    if not isinstance(profile, dict):
        raise DatasetError("机器人配置必须是对象")
    filename = profile.get("urdf")
    if not isinstance(filename, str) or not filename.strip():
        raise DatasetError("当前数据集未配置 URDF 模型，请在 --robot-profiles 对应项填写 urdf")
    try:
        path = (directory / Path(filename).expanduser()).resolve(strict=True)
    except (OSError, RuntimeError, ValueError) as exc:
        raise DatasetError(f"找不到或无法访问 URDF 模型 {filename}") from exc
    stamp = file_stamp(path)
    if stamp is None or not path.is_file():
        raise DatasetError(f"URDF 模型 {filename} 需要是现有文件")
    model = urdf_model(path, stamp)
    pin = load_pinocchio()
    rules = profile.get("poses") or {}
    features = source.info["features"]
    targets = []
    written: dict[str, set[int]] = {}
    required_joints = set()
    mimic = dict(zip(model.mimicking_joints, model.mimicked_joints, strict=True))
    for pose in pose_fields(source, profile):
        rule = rules.get(pose.name, {})
        if "link" not in rule and "base_link" not in rule:
            continue
        if not numeric_state_feature(features, pose.field, floating=True):
            raise DatasetError(f"{pose.name} 的目标需要是现有的浮点数位姿字段")
        ids = []
        for key in ("base_link", "link"):
            name = rule.get(key)
            if not isinstance(name, str) or not model.existBodyName(name):
                raise DatasetError(f"请为 {pose.name} 的 {key} 指定有效的 URDF link 名称")
            ids.append(model.getFrameId(name, pin.FrameType.BODY))
        base, link = ids
        axes = set(pose.xyz + pose.xyzw)
        used = written.setdefault(pose.field, set())
        if used & axes:
            raise DatasetError(f"{pose.field} 中有重叠的末端位姿分量")
        used.update(axes)
        targets.append(LinkPose(pose, base, link))
        # Joint transforms shared by both links cancel in their relative pose.
        base_support = set(model.supports[model.frames[base].parentJoint])
        link_support = set(model.supports[model.frames[link].parentJoint])
        required_joints.update(base_support ^ link_support)
    if not targets:
        raise DatasetError("请在机器人配置的 poses 中填写末端 link 与位姿参考系 base_link")

    joint_rules = profile.get("joints") or {}
    if not isinstance(joint_rules, dict):
        raise DatasetError("机器人配置的 joints 必须是对象")
    drivers = set()
    for joint in required_joints - {0}:
        seen = set()
        while joint in mimic:
            if joint in seen:
                raise DatasetError("URDF 的从动关节引用存在循环")
            seen.add(joint)
            joint = mimic[joint]
        drivers.add(joint)
    joints = []
    for joint in sorted(drivers):
        name = model.names[joint]
        if model.nvs[joint] != 1 or model.nqs[joint] not in (1, 2):
            raise DatasetError(f"末端位姿解算的关节 {name} 需要单自由度关节坐标")
        mapping = joint_rules.get(name)
        if not isinstance(mapping, dict):
            raise DatasetError(f"请在机器人配置的 joints 中映射 URDF 关节 {name}")
        column, index = mapping.get("field", "observation.state"), mapping.get("index")
        if (not isinstance(column, str) or not numeric_state_feature(features, column)
                or type(index) is not int or index < 0):
            raise DatasetError(f"URDF 关节 {name} 的字段或分量索引无效")
        shape = features[column].get("shape") or [1]
        if not isinstance(shape, (list, tuple)) or any(type(size) is not int or size < 1 for size in shape):
            raise DatasetError(f"URDF 关节 {name} 的字段维数无效")
        if index >= math.prod(shape) or index in written.get(column, ()):
            raise DatasetError(f"URDF 关节 {name} 的索引超出范围或与待解算的位姿分量重叠")
        scale = finite_number(mapping.get("scale", 1), f"关节 {name} 的 scale")
        offset = finite_number(mapping.get("offset", 0), f"关节 {name} 的 offset")
        if scale == 0:
            raise DatasetError(f"关节 {name} 的 scale 不能为 0")
        joints.append(JointInput(name, column, index, scale, offset, model.idx_qs[joint], model.nqs[joint]))
    return PoseSolver(path, stamp, model, tuple(joints), tuple(targets))
