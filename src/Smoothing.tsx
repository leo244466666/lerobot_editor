// SPDX-License-Identifier: Apache-2.0
import { useEffect, useId, useState } from "react";
import type { FormEvent } from "react";
import { errorText, projectPath, request } from "./api";
import { Dialog } from "./Dialogs";
import type { PoseReconstruction, Project, Seam, SmoothingDraft, SmoothingSettings, TransitionVideo } from "./types";

const MAX_FRAMES = 3000;
const STORAGE = "lerobot-viewer.smoothing";
const DEFAULT_SETTINGS: SmoothingSettings = {
  positionThreshold: 0.005, rotationThreshold: 3, maxLinearSpeed: 0.15, maxAngularSpeed: 60,
  maxFrames: 300, video: "hold_left", reconstructPose: false,
};
const VIDEO_OPTIONS: Record<TransitionVideo, string> = {
  hold_left: "保持左端帧", hold_right: "保持右端帧", crossfade: "交叉淡化", morph: "平滑变形（光流）",
};

function validSettings(value: SmoothingSettings) {
  return Number.isFinite(value.positionThreshold) && value.positionThreshold >= 0
    && Number.isFinite(value.rotationThreshold) && value.rotationThreshold >= 0
    && Number.isFinite(value.maxLinearSpeed) && value.maxLinearSpeed > 0
    && Number.isFinite(value.maxAngularSpeed) && value.maxAngularSpeed > 0
    && Number.isInteger(value.maxFrames) && value.maxFrames >= 1 && value.maxFrames <= MAX_FRAMES
    && typeof value.reconstructPose === "boolean"
    && Object.hasOwn(VIDEO_OPTIONS, value.video);
}

export function readSmoothingSettings(opticalFlow: boolean): SmoothingSettings {
  try {
    const value: SmoothingSettings = { ...DEFAULT_SETTINGS, ...JSON.parse(window.localStorage.getItem(STORAGE) ?? "{}") };
    if (validSettings(value)) {
      return !opticalFlow && value.video === "morph" ? { ...value, video: DEFAULT_SETTINGS.video } : value;
    }
  } catch { /* Browser storage may be unavailable. */ }
  return DEFAULT_SETTINGS;
}

export function storeSmoothingSettings(value: SmoothingSettings) {
  try { window.localStorage.setItem(STORAGE, JSON.stringify(value)); } catch { /* Keep the session setting. */ }
}

export function requestPoseReconstruction({ id, revision }: Pick<Project, "id" | "revision">, key?: string,
  signal?: AbortSignal) {
  const query = new URLSearchParams({ rev: String(revision) });
  if (key !== undefined) query.set("key", key);
  return request<PoseReconstruction>(projectPath(id) + "/pose-reconstruction?" + query, { signal });
}

function usePoseReconstruction({ id, revision }: Project, key?: string) {
  const [status, setStatus] = useState<PoseReconstruction | null>(null);
  useEffect(() => {
    const controller = new AbortController();
    setStatus(null);
    void requestPoseReconstruction({ id, revision }, key, controller.signal).then((value) => {
      if (!controller.signal.aborted) setStatus(value);
    }, (error) => {
      if (!controller.signal.aborted) setStatus({ available: false, reason: errorText(error) });
    });
    return () => controller.abort();
  }, [id, revision, key]);
  return status;
}

function PoseOption({ status, checked, change }: {
  status: PoseReconstruction | null; checked: boolean; change: (checked: boolean) => void;
}) {
  const hint = useId();
  const unavailable = status?.available !== true;
  const reason = unavailable ? status?.reason ?? "正在检查机器人模型配置" : "";
  return <div className={"pose-reconstruction" + (unavailable ? " unavailable" : "")} title={reason || undefined}>
    <label className="checkbox-row">
      <input type="checkbox" checked={checked} disabled={unavailable && !checked} aria-describedby={reason ? hint : undefined}
        onChange={(event) => change(event.target.checked)} />导出时用模型解算末端位姿
    </label>
    {reason && <small id={hint} className="muted" role="status">{reason}</small>}
  </div>;
}

function VideoSelect({ value, opticalFlow, change }: {
  value: TransitionVideo; opticalFlow: boolean; change: (value: TransitionVideo) => void;
}) {
  const group = useId();
  const tooltip = group + "-opencv";
  return <fieldset className="transition-video">
    <legend>视频画面处理</legend>
    <div className="transition-video-choices">
      {(Object.keys(VIDEO_OPTIONS) as TransitionVideo[]).map((mode) => {
        const unavailable = mode === "morph" && !opticalFlow;
        return <div key={mode} className={unavailable ? "transition-video-option unavailable" : "transition-video-option"}
          tabIndex={unavailable ? 0 : undefined} aria-describedby={unavailable ? tooltip : undefined}>
          <label><input type="radio" name={group} checked={value === mode} disabled={unavailable}
            onChange={() => change(mode)} />{VIDEO_OPTIONS[mode]}</label>
          {unavailable && <span id={tooltip} className="transition-video-tooltip" role="tooltip">
            需安装cv环境，详情见对应文档
          </span>}
        </div>;
      })}
    </div>
  </fieldset>;
}

const NUMBER_FIELDS = [
  { name: "positionThreshold", label: "位移触发阈值（m）", step: "any", min: 0 },
  { name: "rotationThreshold", label: "旋转触发阈值（°）", step: "any", min: 0 },
  { name: "maxLinearSpeed", label: "最大平移速度（m/s）", step: "any", min: 0 },
  { name: "maxAngularSpeed", label: "最大旋转速度（°/s）", step: "any", min: 0 },
  { name: "maxFrames", label: "每个接头的自动插帧上限", step: "1", min: 1 },
] as const;

export function SmoothingSettingsDialog({ project, initial, opticalFlow, close, save }: {
  project: Project; initial: SmoothingSettings; opticalFlow: boolean; close: () => void;
  save: (value: SmoothingSettings) => void;
}) {
  const [draft, setDraft] = useState(initial);
  const reconstruction = usePoseReconstruction(project);
  const valid = validSettings(draft) && (opticalFlow || draft.video !== "morph")
    && (!draft.reconstructPose || reconstruction?.available);
  return <Dialog title="自动平滑设置" close={close}>
    <form className="dialog-form" onSubmit={(event) => { event.preventDefault(); if (valid) save(draft); }}>
      <p className="muted">位移或旋转超过对应阈值时自动启用。插入帧数按两个速度上限计算。</p>
      <div className="form-row">
        {NUMBER_FIELDS.map(({ name, label, step, min }) => <label key={name}>{label}
          <input type="number" required min={min} max={name === "maxFrames" ? MAX_FRAMES : undefined} step={step}
            value={Number.isFinite(draft[name]) ? draft[name] : ""}
            onChange={(event) => {
              const value = event.currentTarget.valueAsNumber;
              setDraft((current) => ({ ...current, [name]: value }));
            }} />
        </label>)}
      </div>
      <VideoSelect value={draft.video} opticalFlow={opticalFlow} change={(video) => setDraft((current) => ({ ...current, video }))} />
      <PoseOption status={reconstruction} checked={draft.reconstructPose}
        change={(reconstructPose) => setDraft((current) => ({ ...current, reconstructPose }))} />
      <div className="dialog-footer">
        <button className="button" type="button" onClick={close}>取消</button>
        <button className="button primary" type="submit" disabled={!valid}>保存</button>
      </div>
    </form>
  </Dialog>;
}

export function SmoothingDialog({ project, seam, defaultVideo, opticalFlow, close, inspect, save }: {
  project: Project; seam: Seam; defaultVideo: TransitionVideo; opticalFlow: boolean;
  close: () => void; inspect: () => void;
  save: (draft: SmoothingDraft, onError: (message: string) => void) => Promise<boolean>;
}) {
  const [enabled, setEnabled] = useState(seam.smoothing?.enabled ?? false);
  const [count, setCount] = useState(seam.smoothing?.frames || 8);
  const [video, setVideo] = useState(seam.smoothing?.video ?? defaultVideo);
  const [reconstructPose, setReconstructPose] = useState(seam.smoothing?.reconstructPose ?? false);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState("");
  const reconstruction = usePoseReconstruction(project, seam.key);
  const countValid = Number.isInteger(count) && count >= 1 && count <= MAX_FRAMES;
  const videoValid = !enabled || opticalFlow || video !== "morph";
  const valid = countValid && videoValid && (!enabled || !reconstructPose || reconstruction?.available);

  async function submit(event: FormEvent) {
    event.preventDefault();
    if (!valid || saving) return;
    setSaving(true);
    setError("");
    if (!await save({ enabled, frames: count, video, reconstructPose }, setError)) {
      setSaving(false);
    }
  }
  return <Dialog title="接头平滑设置" close={() => { if (!saving) close(); }}>
    <form className="dialog-form" onSubmit={submit}>
      <p className="muted">端点 {seam.leftFrame} → {seam.rightFrame} 帧</p>
      {seam.smoothing?.reason && <p className="inline-warning">{seam.smoothing.reason}</p>}
      <label className="checkbox-row"><input type="checkbox" checked={enabled}
        onChange={(event) => setEnabled(event.target.checked)} />启用此接头的平滑</label>
      <label>关节插值帧数<input type="number" min={1} max={MAX_FRAMES} step={1} required
        value={Number.isFinite(count) ? count : ""} onChange={(event) => setCount(event.currentTarget.valueAsNumber)} /></label>
      <VideoSelect value={video} opticalFlow={opticalFlow} change={setVideo} />
      <PoseOption status={reconstruction} checked={reconstructPose} change={setReconstructPose} />
      {error && <p className="inline-error" role="alert">{error}</p>}
      <div className="dialog-footer">
        <button className="text-button" type="button" disabled={saving} onClick={inspect}>查看接头画面</button>
        <button className="button" type="button" disabled={saving} onClick={close}>取消</button>
        <button className="button primary" type="submit" disabled={!valid || saving}>{saving ? "正在保存" : "应用"}</button>
      </div>
    </form>
  </Dialog>;
}
