// SPDX-License-Identifier: Apache-2.0
export type Version = "v2.1" | "v3.0";
export type ViewMode = "edited" | "source";
export type Scalar = string | number | boolean | null;
export type Json = Scalar | Json[] | { [name: string]: Json };

export interface Root {
  id: string;
  label: string;
  path: string;
  scan: { state: "idle" | "running" | "done" | "partial" | "failed"; datasets: number; issues?: string[] };
}

export interface Configuration {
  initialRoot: Root | null;
  workspace: string;
  exportDir: string;
  officialReaders: Version[];
  opticalFlow: boolean;
}

export interface Dataset {
  id: string;
  rootId: string;
  path: string;
  label: string;
  version: string;
  fps: number | null;
  robot: string | null;
  count: number;
  badCount: number;
  decodeCount: number;
  state: "ok" | "broken" | "unsupported";
  issues: string[];
  videoKeys: string[];
  imageKeys: string[];
}

export interface EpisodeSummary {
  dataset: string;
  index: number;
  length: number;
  tasks: string[];
  issues: string[];
  decodeIssue: boolean;
}

export interface WorkspaceFolder {
  path: string;
  label: string;
}

export interface FolderPage extends Page<WorkspaceFolder> {
  path: string;
  parent: string | null;
}

export interface DirectoryItem {
  kind: "folder" | "dataset";
  path: string;
  label: string;
  dataset: Dataset | null;
}

export type SearchItem =
  | { kind: "dataset"; path: string; label: string; item: Dataset }
  | { kind: "episode"; path: string; label: string; item: EpisodeSummary };

export interface Page<T> {
  items: T[];
  next: number | null;
}

export interface Clip {
  id: string;
  dataset: string;
  episode: number;
  start: number;
  end: number;
  sourceLength: number;
  stamp: string;
  label: string;
}

export interface Seam {
  key: string;
  frame: number;
  leftFrame: number;
  rightFrame: number;
  natural: boolean;
  approved: boolean;
  smoothing: Smoothing | null;
}

export type TransitionVideo = "hold_left" | "hold_right" | "crossfade" | "morph";

export interface SmoothingSettings {
  positionThreshold: number;
  rotationThreshold: number;
  maxLinearSpeed: number;
  maxAngularSpeed: number;
  maxFrames: number;
  video: TransitionVideo;
  reconstructPose: boolean;
}

export interface SmoothingDraft {
  enabled: boolean;
  frames: number;
  video: TransitionVideo;
  reconstructPose: boolean;
}

export interface Smoothing extends Omit<SmoothingDraft, "reconstructPose"> {
  automatic: boolean;
  reconstructPose?: boolean;
  reason?: string;
}

export interface PoseReconstruction {
  available: boolean;
  reason: string | null;
}

export interface Project {
  id: string;
  dataset: string;
  episode: number;
  revision: number;
  length: number;
  undo: boolean;
  redo: boolean;
  document: { clips: Clip[] };
  clipStarts: Record<string, number>;
  seams: Seam[];
}

export interface FrameRange {
  start: number;
  end: number;
}

export interface StationaryScan {
  revision: number;
  tolerance: number;
  ranges: FrameRange[];
}

export type Edit =
  | { kind: "split"; frame: number }
  | { kind: "delete"; start: number; end: number }
  | { kind: "trim"; clip: string; start: number; end: number }
  | { kind: "move"; clip: string; before: string | null }
  | { kind: "remove"; clip: string }
  | { kind: "append"; dataset: string; episode: number; start: number; end: number; before?: string }
  | { kind: "setField"; frame: number; field: string; values: Scalar[] }
  | { kind: "resetField"; frame: number; field: string }
  | { kind: "join"; key: string; approved: boolean }
  | ({ kind: "setSmoothing"; key: string } & SmoothingDraft)
  | { kind: "autoSmoothing"; settings: SmoothingSettings }
  | { kind: "undo" | "redo" };

export interface Alignment {
  file: string | null;
  time: number | null;
  pts: string | null;
  timeBase: string | null;
  status: string;
  deltaMs: number | null;
  message: string | null;
}

export interface SourceFrame {
  dataset: string;
  label: string;
  episode: number;
  ordinal: number;
  frame: number;
  time: number;
}

export interface Frame {
  frame: number;
  clip: string;
  source: SourceFrame;
  synthetic?: { key: string; index: number; count: number; video: TransitionVideo; left: SourceFrame; right: SourceFrame };
  task: string | null;
  fields: Record<string, { raw: Json; value: Json; changed: boolean }>;
  media: Record<string, Alignment>;
}

export interface FieldSpec {
  name: string;
  type: string;
  group: string;
  dimensions: { name: string; unit: string | null }[];
  shape: number[];
  editable: boolean;
  coordinate: string | null;
}

export interface Filmstrip {
  url: string;
  channel: string;
  step: number;
  count: number;
  columns: number;
  rows: number;
  cellWidth: number;
  cellHeight: number;
}

export interface Recording {
  key: string;
  url: string;
  view: ViewMode;
  timeline: string;
  revision: number;
  length: number;
  fps: number;
  fields: FieldSpec[];
  cameras: string[];
  frames: Frame[];
  filmstrip: Filmstrip | null;
  hasIssues: boolean;
}

export interface MediaIssue {
  channel: string;
  file: string | null;
  kind: string;
  start: number;
  end: number;
  message: string;
}

export interface Issues {
  quick: string[];
  media: MediaIssue[];
}

export interface Assessment {
  key: string;
  canApprove: boolean;
  reasons: string[];
  deltas: { field: string; maxDelta: number | null; passed: boolean }[];
  leftFrame: number;
  rightFrame: number;
}

export interface ExportOptions {
  name: string;
  output_dir?: string;
  version: Version;
  training: "mask" | "standard";
  history_offsets: number[];
  action_offsets: number[];
  smoothing_actions?: "absolute" | "next_state" | "delta_state" | "mask";
  smoothing_state_field?: string;
}

export interface ExportJob {
  id: string;
  project_id: string;
  revision: number;
  name: string;
  version: Version;
  state: "queued" | "running" | "done" | "failed" | "cancelled" | "interrupted";
  stage: string;
  current: number;
  total: number;
  message: string | null;
  result: null | {
    path: string;
    episodes: number;
    frames: number;
    invalidActions: number;
    syntheticFrames?: number;
    reconstructedPoseFrames?: number;
    validStarts: number;
    officialReadback: boolean;
  };
}
