// SPDX-License-Identifier: Apache-2.0
import { useEffect, useId, useState } from "react";
import type { FormEvent } from "react";
import { errorText, projectPath, request } from "./api";
import { Dialog } from "./Dialogs";
import type { Project, Seam, SmoothingDraft, SmoothingInfo, SmoothingSettings, TransitionVideo } from "./types";

const MAX_FRAMES = 3000;
const STORAGE = "lerobot-viewer.smoothing";
const DEFAULT_SETTINGS: SmoothingSettings = {
  positionThreshold: 0.005, rotationThreshold: 3, maxLinearSpeed: 0.15, maxAngularSpeed: 60,
  maxFrames: 300, video: "hold_left",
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

export function SmoothingSettingsDialog({ initial, opticalFlow, close, save }: {
  initial: SmoothingSettings; opticalFlow: boolean; close: () => void; save: (value: SmoothingSettings) => void;
}) {
  const [draft, setDraft] = useState(initial);
  const valid = validSettings(draft) && (opticalFlow || draft.video !== "morph");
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
      <div className="dialog-footer">
        <button className="button" type="button" onClick={close}>取消</button>
        <button className="button primary" type="submit" disabled={!valid}>保存</button>
      </div>
    </form>
  </Dialog>;
}

export function SmoothingDialog({ project, seam, defaults, opticalFlow, close, inspect, save }: {
  project: Project; seam: Seam; defaults: SmoothingSettings; opticalFlow: boolean;
  close: () => void; inspect: () => void;
  save: (draft: SmoothingDraft, onError: (message: string) => void) => Promise<boolean>;
}) {
  const [enabled, setEnabled] = useState(seam.smoothing?.enabled ?? false);
  const [method, setMethod] = useState<SmoothingDraft["method"]>(seam.smoothing?.method ?? "auto");
  const [count, setCount] = useState(seam.smoothing?.frames || 8);
  const [video, setVideo] = useState(seam.smoothing?.video ?? defaults.video);
  const [info, setInfo] = useState<SmoothingInfo | null>(null);
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState("");
  useEffect(() => {
    const controller = new AbortController();
    const endpoint = projectPath(project.id) + "/seams/" + encodeURIComponent(seam.key) + "/smoothing?rev=" + project.revision;
    void request<SmoothingInfo>(endpoint, { signal: controller.signal }).then(setInfo, (failure) => {
      if (!controller.signal.aborted) setInfo({ motion: null, reason: errorText(failure) });
    }).finally(() => { if (!controller.signal.aborted) setLoading(false); });
    return () => controller.abort();
  }, [project.id, project.revision, seam.key]);
  const motion = info?.motion;
  const suggested = motion ? Math.max(1, Math.ceil(1.875 * motion.fps * Math.max(
    motion.position / defaults.maxLinearSpeed, (motion.rotation ?? 0) / defaults.maxAngularSpeed,
  )) - 1) : null;
  const autoValid = suggested !== null && suggested <= defaults.maxFrames;
  const countValid = Number.isInteger(count) && count >= 1 && count <= MAX_FRAMES;
  const videoValid = !enabled || opticalFlow || video !== "morph";
  const valid = videoValid && (!enabled || method !== "auto" || autoValid) && (method !== "fixed" || countValid);

  async function submit(event: FormEvent) {
    event.preventDefault();
    if (!valid || saving) return;
    setSaving(true);
    setError("");
    if (!await save({ enabled, method, frames: method === "fixed" ? count : 0, video, settings: defaults }, setError)) {
      setSaving(false);
    }
  }
  return <Dialog title="接头平滑设置" close={() => { if (!saving) close(); }}>
    <form className="dialog-form" onSubmit={submit}>
      <p className="muted">端点 {seam.leftFrame} → {seam.rightFrame} 帧</p>
      {loading && <p role="status" className="muted">正在读取两侧末端位姿</p>}
      {motion && <p>末端位移 {motion.position.toPrecision(4)} m
        {motion.rotation === null ? " · 仅有位置数据" : " · 旋转 " + motion.rotation.toPrecision(4) + "°"}</p>}
      {info?.reason && <p className="inline-warning">{info.reason}。仍可设置固定插帧数。</p>}
      {seam.smoothing?.reason && <p className="inline-warning">{seam.smoothing.reason}</p>}
      <label className="checkbox-row"><input type="checkbox" checked={enabled}
        onChange={(event) => setEnabled(event.target.checked)} />启用此接头的平滑</label>
      <div className="form-row">
        <label>插帧数<select value={method} onChange={(event) => setMethod(event.target.value as SmoothingDraft["method"])}>
          <option value="auto">按速度上限自动计算</option><option value="fixed">手动指定</option>
        </select></label>
        {method === "fixed" ? <label>插入帧数<input type="number" min={1} max={MAX_FRAMES} step={1} required
          value={Number.isFinite(count) ? count : ""} onChange={(event) => setCount(event.currentTarget.valueAsNumber)} /></label>
          : <label>预计插入<input value={suggested === null ? "—" : suggested + " 帧"} readOnly /></label>}
      </div>
      {method === "auto" && suggested !== null && !autoValid &&
        <p className="inline-warning">按当前速度需要超过 {defaults.maxFrames} 帧。可在齿轮设置中调整速度或帧数上限。</p>}
      <VideoSelect value={video} opticalFlow={opticalFlow} change={setVideo} />
      {error && <p className="inline-error" role="alert">{error}</p>}
      <div className="dialog-footer">
        <button className="text-button" type="button" disabled={saving} onClick={inspect}>查看接头画面</button>
        <button className="button" type="button" disabled={saving} onClick={close}>取消</button>
        <button className="button primary" type="submit" disabled={!valid || saving}>{saving ? "正在保存" : "应用"}</button>
      </div>
    </form>
  </Dialog>;
}
