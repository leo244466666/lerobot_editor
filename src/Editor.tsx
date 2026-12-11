// SPDX-License-Identifier: Apache-2.0
import { useCallback, useEffect, useRef, useState } from "react";
import { AlertCircle, ChevronRight, Download, FolderOpen, LoaderCircle } from "lucide-react";
import { edit, errorText, isAbort, post, preview, projectPath, request, RequestError, startExport } from "./api";
import { ExportDialog, ExportDirectoryDialog, InsertDialog, IssuesDialog, SeamDialog, StationaryDialog, StationarySettingsDialog } from "./Dialogs";
import { Inspector } from "./Inspector";
import { RerunPanel } from "./RerunPanel";
import type { RerunControls } from "./RerunPanel";
import {
  readSmoothingSettings, requestPoseReconstruction, SmoothingDialog, SmoothingSettingsDialog, storeSmoothingSettings,
} from "./Smoothing";
import { Timeline } from "./Timeline";
import type { Lane } from "./Timeline";
import type {
  Configuration, Dataset, Edit, EpisodeSummary, ExportJob, ExportOptions, Frame, FrameRange, Project, Recording,
  Seam, SmoothingSettings, StationaryScan, ViewMode,
} from "./types";

export interface InsertRequest { episode: EpisodeSummary; before?: string }

interface Props {
  config: Configuration;
  dataset: Dataset;
  episode: EpisodeSummary;
  project: Project;
  insertion: InsertRequest | null;
  outputDirectory: string | null;
  onOutputDirectory: (path: string | null) => void;
  onInsert: (value: InsertRequest | null) => void;
  onProject: (project: Project) => void;
  onDataset: () => void;
  onIssueFound: () => void;
}

type Display = { recording: Recording; frame: Frame };
type Navigation = { project: Project; view: ViewMode; length: number };
type EditFeedback = { onSaved?: (updated: Project) => void; onError?: (message: string) => void };
type RecordingLoad = {
  revision: number; view: ViewMode; controller: AbortController; result: Promise<Recording>;
};

const TOLERANCE_KEY = "lerobot-viewer.stationaryTolerance";

function storedTolerance() {
  try {
    const saved = window.localStorage.getItem(TOLERANCE_KEY);
    const value = Number(saved);
    if (saved !== null && Number.isFinite(value) && value >= 0) return value;
  } catch { /* Browser storage may be unavailable. */ }
  return 0.0001;
}

function projectFrame(project: Project, previous: Frame | null, fallback: number): number {
  const synthetic = previous?.synthetic;
  if (synthetic) {
    const cut = project.seams.find((item) => item.key === synthetic.key);
    if (cut) return cut.smoothing?.enabled
      ? cut.frame + Math.min(synthetic.index, cut.smoothing.frames - 1) : cut.leftFrame;
    previous = null;
  }
  let sourceMatch: number | undefined;
  for (const clip of project.document.clips) {
    if (previous && clip.dataset === previous.source.dataset && clip.episode === previous.source.episode &&
        clip.start <= previous.source.ordinal && previous.source.ordinal < clip.end) {
      const next = project.clipStarts[clip.id] + previous.source.ordinal - clip.start;
      if (clip.id === previous.clip) return next;
      sourceMatch ??= next;
    }
  }
  return Math.max(0, Math.min(project.length - 1, sourceMatch ?? fallback));
}

export function Editor({ config, dataset, episode, project, insertion, outputDirectory, onOutputDirectory,
  onInsert, onProject, onDataset, onIssueFound }: Props) {
  const [view, setView] = useState<ViewMode>("edited");
  const [display, setDisplay] = useState<Display | null>(null);
  const [cursor, setCursor] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [seeking, setSeeking] = useState(false);
  const [mutating, setMutating] = useState(false);
  const [failure, setFailure] = useState("");
  const [selection, setSelection] = useState<FrameRange | null>(null);
  const [selected, setSelected] = useState<string | null>(null);
  const [issues, setIssues] = useState<EpisodeSummary | null>(null);
  const [seam, setSeam] = useState<Seam | null>(null);
  const [cutKey, setCutKey] = useState<string | null>(null);
  const [smoothingSettings, setSmoothingSettings] = useState(false);
  const [smoothing, setSmoothing] = useState(() => readSmoothingSettings(config.opticalFlow));
  const [smoothingBusy, setSmoothingBusy] = useState(false);
  const [smoothingStatus, setSmoothingStatus] = useState("");
  const [stationary, setStationary] = useState<StationaryScan | null>(null);
  const [stationaryTarget, setStationaryTarget] = useState<FrameRange | null>(null);
  const [detectingStationary, setDetectingStationary] = useState(false);
  const [stationaryFailure, setStationaryFailure] = useState("");
  const [stationaryTolerance, setStationaryTolerance] = useState(storedTolerance);
  const [stationarySettings, setStationarySettings] = useState(false);
  const [exporting, setExporting] = useState(false);
  const [choosingDirectory, setChoosingDirectory] = useState(false);
  const [jobs, setJobs] = useState<ExportJob[]>([]);
  const exportDirectory = outputDirectory ?? config.exportDir;

  const viewer = useRef<RerunControls>(null);
  const displayRef = useRef<Display | null>(null);
  const target = useRef(0);
  const seekSerial = useRef(0);
  const changing = useRef(false);
  const fetching = useRef(false);
  const playingRef = useRef(false);
  const inFlight = useRef<RecordingLoad | null>(null);
  const stationaryRequest = useRef<AbortController | null>(null);
  const cache = useRef(new Map<ViewMode, Recording>());
  const mounted = useRef(true);
  const previousMode = useRef<ViewMode>("edited");
  const lastEditedFrame = useRef(0);
  const issueNotifications = useRef(new Set<string>());
  const length = view === "source" ? episode.length : project.length;
  const activeStationary = view === "edited" && stationary?.revision === project.revision
    && stationary.tolerance === stationaryTolerance ? stationary : null;
  const context = useRef<Navigation>({ project, view, length });
  const issueCallback = useRef(onIssueFound);
  issueCallback.current = onIssueFound;
  context.current = { project, view, length };

  function markPlaying(value: boolean) {
    playingRef.current = value;
    setPlaying(value);
  }

  function setActive(recording: Recording, ordinal: number) {
    const item = recording.frames[ordinal];
    if (!item) return;
    const next = { recording, frame: item };
    displayRef.current = next;
    target.current = ordinal;
    setDisplay(next);
    setCursor(ordinal);
    if (recording.view === "edited") lastEditedFrame.current = ordinal;
  }

  function loadRecording(navigation: Navigation) {
    const saved = cache.current.get(navigation.view);
    if (saved?.revision === navigation.project.revision) return Promise.resolve(saved);
    const pending = inFlight.current;
    if (pending?.revision === navigation.project.revision && pending.view === navigation.view) return pending.result;
    pending?.controller.abort();
    const controller = new AbortController();
    const result = preview(navigation.project, navigation.view, controller.signal).then((recording) => {
      if (!controller.signal.aborted) cache.current.set(recording.view, recording);
      return recording;
    }).finally(() => {
      if (inFlight.current?.controller === controller) inFlight.current = null;
    });
    inFlight.current = { controller, result, revision: navigation.project.revision, view: navigation.view };
    return result;
  }

  async function seek(value: number, resume = false) {
    const navigation = context.current;
    if (!navigation.length) return;
    const frame = Math.max(0, Math.min(navigation.length - 1, Math.round(value)));
    if (!Number.isFinite(frame)) return;
    target.current = frame;
    setCursor(frame);
    const serial = ++seekSerial.current;
    const sameRecording = () => mounted.current && context.current.project.id === navigation.project.id
      && context.current.project.revision === navigation.project.revision
      && context.current.view === navigation.view;
    const current = () => serial === seekSerial.current && sameRecording();
    fetching.current = true;
    setSeeking(true);
    setFailure("");
    markPlaying(resume);
    try {
      const recording = await loadRecording(navigation);
      if (!current()) return;
      const shown = await viewer.current?.show(recording, frame, resume, current, sameRecording);
      if (!shown || !current()) return;
      setActive(recording, frame);
      if (recording.hasIssues && !issueNotifications.current.has(recording.key)) {
        issueNotifications.current.add(recording.key);
        issueCallback.current();
      }
    } catch (error) {
      if (current() && !isAbort(error)) {
        displayRef.current = null;
        setDisplay(null);
        setFailure(errorText(error));
        markPlaying(false);
        issueCallback.current();
      }
    } finally {
      if (current()) {
        fetching.current = false;
        setSeeking(false);
      }
    }
  }
  const seekRef = useRef(seek);
  seekRef.current = seek;

  useEffect(() => () => {
    mounted.current = false;
    inFlight.current?.controller.abort();
    stationaryRequest.current?.abort();
  }, []);

  useEffect(() => {
    ++seekSerial.current;
    inFlight.current?.controller.abort();
    inFlight.current = null;
    stationaryRequest.current?.abort();
    stationaryRequest.current = null;
    setDetectingStationary(false);
    setStationaryFailure("");
    setStationaryTarget(null);
    for (const [mode, recording] of cache.current) {
      if (recording.revision !== project.revision) cache.current.delete(mode);
    }
    setSelection(null);
    markPlaying(false);
    if (!length) {
      viewer.current?.hide();
      displayRef.current = null;
      setDisplay(null);
      setCursor(0);
      target.current = 0;
      fetching.current = false;
      setSeeking(false);
      return;
    }
    let frame = target.current;
    if (previousMode.current !== view) {
      const source = displayRef.current?.frame.source;
      if (view === "edited") frame = lastEditedFrame.current;
      else frame = source && source.dataset === episode.dataset && source.episode === episode.index ? source.ordinal : 0;
      previousMode.current = view;
    }
    void seekRef.current(frame);
  }, [project.id, project.revision, view, length, episode.dataset, episode.index]);

  useEffect(() => {
    if (insertion && view === "source") setView("edited");
  }, [insertion, view]);

  function onNativeFrame(ordinal: number, recording: Recording) {
    const displayed = displayRef.current;
    if (fetching.current || changing.current || displayed?.recording !== recording) return;
    const frame = Math.round(ordinal);
    if (frame < 0 || frame >= recording.length) return;
    if (frame !== displayed.frame.frame) setActive(recording, frame);
  }

  function onNativePlay(active: boolean, recording: Recording) {
    if (fetching.current || changing.current || displayRef.current?.recording !== recording) return;
    markPlaying(active);
  }

  function togglePlay() {
    if (!length || changing.current) return;
    const resume = !playingRef.current;
    const frame = resume && target.current >= length - 1 ? 0 : target.current;
    void seek(frame, resume);
  }

  function refreshConflictedProject(error: unknown) {
    if (!(error instanceof RequestError) || error.status !== 409) return;
    void request<Project>(projectPath(project.id)).then((updated) => {
      if (mounted.current && updated.revision > context.current.project.revision) onProject(updated);
    }).catch(() => {});
  }

  async function apply(operation: Edit, { onSaved, onError = setFailure }: EditFeedback = {}): Promise<boolean> {
    if (changing.current || view !== "edited") return false;
    changing.current = true;
    setMutating(true);
    setFailure("");
    setSmoothingStatus("");
    if (playingRef.current) void seek(target.current);
    const previous = displayRef.current?.frame ?? null;
    try {
      const updated = await edit(project, operation);
      if (!mounted.current) return false;
      target.current = projectFrame(updated, previous, target.current);
      if (selected && !updated.document.clips.some((clip) => clip.id === selected)) setSelected(null);
      setSelection(null);
      onSaved?.(updated);
      onProject(updated);
      return true;
    } catch (error) {
      if (mounted.current) {
        onError(errorText(error));
        refreshConflictedProject(error);
      }
      return false;
    } finally {
      changing.current = false;
      if (mounted.current) setMutating(false);
    }
  }

  async function detectStationary() {
    if (view !== "edited" || project.length < 3 || changing.current || stationaryRequest.current) return;
    const controller = new AbortController();
    stationaryRequest.current = controller;
    setDetectingStationary(true);
    setStationary(null);
    setStationaryFailure("");
    try {
      const query = new URLSearchParams({ rev: String(project.revision), tolerance: String(stationaryTolerance) });
      const result = await request<StationaryScan>(projectPath(project.id) + "/stationary-ranges?" + query,
        { cache: "no-store", signal: controller.signal });
      if (!controller.signal.aborted && context.current.project.revision === result.revision
          && context.current.view === "edited") setStationary(result);
    } catch (error) {
      if (!controller.signal.aborted) {
        setStationaryFailure(errorText(error));
        refreshConflictedProject(error);
      }
    } finally {
      if (stationaryRequest.current === controller) {
        stationaryRequest.current = null;
        if (mounted.current) setDetectingStationary(false);
      }
    }
  }

  function saveStationaryTolerance(value: number) {
    if (value !== stationaryTolerance) {
      setStationaryTolerance(value);
      setStationary(null);
      setStationaryFailure("");
      try { window.localStorage.setItem(TOLERANCE_KEY, String(value)); } catch { /* Keep the session setting. */ }
    }
    setStationarySettings(false);
  }

  function finishStationaryRange(range: FrameRange, updated?: Project) {
    const removed = updated ? project.length - updated.length : 0;
    setStationary((current) => {
      if (current?.revision !== project.revision) return current;
      if (updated && removed !== range.end - range.start - 2) return null;
      const ranges = current.ranges.filter((item) => item.start !== range.start).map((item) =>
        removed > 0 && item.start >= range.end ? { start: item.start - removed, end: item.end - removed } : item);
      return { ...current, revision: updated?.revision ?? current.revision, ranges };
    });
    setStationaryTarget(null);
    setStationaryFailure("");
  }

  function removeStationary(range: FrameRange) {
    setStationaryFailure("");
    void apply({ kind: "delete", start: range.start + 1, end: range.end - 1 }, {
      onSaved: (updated) => finishStationaryRange(range, updated), onError: setStationaryFailure,
    });
  }

  function saveSmoothingSettings(value: SmoothingSettings) {
    setSmoothing(value);
    storeSmoothingSettings(value);
    setSmoothingSettings(false);
  }

  async function autoSmoothing() {
    if (changing.current || smoothingBusy || view !== "edited") return;
    setSmoothingBusy(true);
    setSmoothingStatus("");
    try {
      let settings = smoothing;
      if (settings.reconstructPose) {
        const availability = await requestPoseReconstruction(project);
        if (!mounted.current || context.current.project.revision !== project.revision || context.current.view !== "edited") return;
        if (!availability.available) settings = { ...settings, reconstructPose: false };
      }
      await apply({ kind: "autoSmoothing", settings }, { onSaved: (updated) => {
        const active = updated.seams.filter((item) => item.smoothing?.enabled).length;
        const poseUnavailable = smoothing.reconstructPose && !settings.reconstructPose;
        setSmoothingStatus(active + " 处接头已启用平滑" + (poseUnavailable ? " · 末端位姿解算不可用" : ""));
      } });
    } catch (error) {
      if (mounted.current) {
        setFailure(errorText(error));
        refreshConflictedProject(error);
      }
    } finally {
      if (mounted.current) setSmoothingBusy(false);
    }
  }

  useEffect(() => {
    function keys(event: KeyboardEvent) {
      if (event.defaultPrevented || event.repeat && event.key !== "ArrowLeft" && event.key !== "ArrowRight"
          || document.querySelector("dialog[open]")) return;
      const element = event.target as HTMLElement | null;
      if (element?.closest("input, textarea, select, [contenteditable], .tree-scroll, .rerun-host")) return;
      if (changing.current) return;
      const shortcut = event.key.toLowerCase();
      if (view === "edited" && (event.metaKey || event.ctrlKey) && shortcut === "z") {
        event.preventDefault();
        void apply({ kind: event.shiftKey ? "redo" : "undo" });
        return;
      }
      if (!length) return;
      if (event.key === "ArrowLeft" || event.key === "ArrowRight") {
        event.preventDefault(); void seek(target.current + (event.key === "ArrowLeft" ? -1 : 1));
      } else if (event.code === "Space" && !element?.closest("button")) {
        event.preventDefault(); togglePlay();
      } else if (view === "edited") {
        const frame = target.current;
        if (shortcut === "x" && !event.metaKey && !event.ctrlKey) {
          event.preventDefault();
          if (!project.seams.some((item) => item.frame <= frame && frame < item.rightFrame)) {
            void apply({ kind: "split", frame });
          }
        } else if (event.key === "Delete" || event.key === "Backspace") {
          if (selection || selected) event.preventDefault();
          if (selection) void apply({ kind: "delete", ...selection });
          else if (selected) void apply({ kind: "remove", clip: selected });
        } else if (shortcut === "i" || shortcut === "o") {
          if (event.metaKey || event.ctrlKey) return;
          event.preventDefault();
          setSelection((range) => shortcut === "i"
            ? { start: frame, end: Math.max(frame + 1, range?.end ?? frame + 1) }
            : { start: Math.min(frame, range?.start ?? frame), end: frame + 1 });
        }
      }
    }
    window.addEventListener("keydown", keys);
    return () => window.removeEventListener("keydown", keys);
  });

  const syncJobs = useCallback(async (signal?: AbortSignal) => {
    const results = await request<ExportJob[]>(projectPath(project.id) + "/exports", { signal });
    if (!signal?.aborted && mounted.current) setJobs(results);
  }, [project.id]);

  const hasJob = jobs.some((item) => item.state === "queued" || item.state === "running");
  useEffect(() => {
    const controller = new AbortController();
    let timer = 0;
    const poll = async () => {
      try { await syncJobs(controller.signal); }
      catch (error) { if (!isAbort(error) && !controller.signal.aborted) setFailure(errorText(error)); }
      if (hasJob && !controller.signal.aborted) timer = window.setTimeout(poll, 700);
    };
    void poll();
    return () => { controller.abort(); clearTimeout(timer); };
  }, [syncJobs, hasJob]);

  async function submitExport(options: ExportOptions) {
    const job = await startExport(project, { ...options, output_dir: outputDirectory ?? undefined });
    if (mounted.current) setJobs((current) => [job, ...current.filter((entry) => entry.id !== job.id)]);
  }

  async function cancelJob(job: ExportJob) {
    try {
      await post("/exports/" + job.id + "/cancel");
      await syncJobs();
    } catch (error) { setFailure(errorText(error)); }
  }

  const shown = display?.recording;
  const recording = shown?.revision === project.revision && shown.view === view ? shown : undefined;
  const cut = project.seams.find((item) => item.key === cutKey);
  const checking = project.seams.find((item) => item.key === seam?.key);
  const media = recording?.cameras ?? [...dataset.videoKeys, ...dataset.imageKeys];
  const lanes: Lane[] = [];
  if (media.length) lanes.push({ label: "相机 " + media.length, type: "video" });
  if (!recording || recording.fields.some((entry) => entry.group !== "action")) lanes.push({ label: "状态 / 位姿", type: "state" });
  if (!recording || recording.fields.some((entry) => entry.group === "action")) lanes.push({ label: "动作", type: "action" });

  return <main className="editing-workspace">
    <div className="editor-header">
      <div className="editor-location"><button className="text-button" type="button" onClick={onDataset}>{dataset.label}</button>
        <ChevronRight size={14} /><strong>Episode {String(episode.index).padStart(4, "0")}</strong><small className="version-tag">{dataset.version}</small></div>
      <div className="editor-tools">
        <div className="mode-switch" role="group" aria-label="预览模式">
          <button type="button" className={view === "source" ? "active" : ""} onClick={() => setView("source")}>原始</button>
          <button type="button" className={view === "edited" ? "active" : ""} onClick={() => setView("edited")}>剪辑预览</button>
        </div>
        <button className="button" type="button" onClick={() => { void seek(target.current); setExporting(true); }}
          disabled={!project.length || mutating}><Download size={15} />{hasJob ? "导出任务" : "导出"}</button>
        <button className="button" type="button" title={exportDirectory}
          onClick={() => { void seek(target.current); setChoosingDirectory(true); }}>
          <FolderOpen size={15} />导出目录
        </button>
      </div>
    </div>
    {failure && <div className="editor-error" role="alert"><AlertCircle size={16} /><span>{failure}</span>
      <button type="button" className="text-button" onClick={() => void seek(target.current)}>重试定位</button>
      <button type="button" className="text-button" onClick={() => setFailure("")}>关闭</button>
    </div>}
    <div className="editor-content">
      <div className="stage">
        <div className="viewer-stage">
          <RerunPanel ref={viewer} onFrame={onNativeFrame} onPlay={onNativePlay} />
          {seeking && !recording && <div className="stage-progress" role="status">
            <LoaderCircle size={14} className="spin" />正在载入整段 Observation</div>}
          {!length && <div className="viewer-overlay"><span>时间轴为空</span></div>}
        </div>
        <Timeline project={project} fps={recording?.fps || dataset.fps || 30} length={length}
          frame={cursor} playing={playing} view={view} selection={selection} selected={selected}
          filmstrip={recording?.filmstrip ?? null}
          stationaryRanges={activeStationary?.ranges ?? null} detectingStationary={detectingStationary}
          stationaryFailure={stationaryTarget ? "" : stationaryFailure} onDetectStationary={() => void detectStationary()}
          onStationarySettings={() => setStationarySettings(true)}
          smoothingBusy={smoothingBusy} smoothingStatus={smoothingStatus}
          onAutoSmoothing={() => void autoSmoothing()} onSmoothingSettings={() => setSmoothingSettings(true)}
          lanes={lanes} busy={mutating} onSelectClip={setSelected} onSelectRange={setSelection}
          onSeek={(frame) => void seek(frame)} onPlay={togglePlay} onEdit={(operation) => void apply(operation)}
          onInsert={(source, before) => { void seek(target.current); setView("edited"); onInsert({ episode: source, before }); }}
          onSeam={(item) => { void seek(item.leftFrame); setCutKey(item.key); }}
          onStationaryRange={(range) => { setStationaryFailure(""); void seek(range.start); setStationaryTarget(range); }} />
      </div>
      <Inspector frame={recording ? display?.frame ?? null : null} fields={recording?.fields ?? []} waiting={seeking}
        readOnly={view === "source" || playing || seeking || mutating || Boolean(display?.frame.synthetic) ||
          recording?.revision !== project.revision}
        onEdit={(operation) => void apply(operation)} onIssues={() => {
          const source = display?.frame.source;
          if (source) setIssues({ dataset: source.dataset, index: source.episode, length: 0, tasks: [], issues: [], decodeIssue: true });
        }} />
    </div>
    <div className="editor-status"><span>{mutating ? "正在保存修订" : "工程已保存"} · 修订 {project.revision}</span>
      <span>{project.seams.filter((item) => !item.approved && !item.smoothing?.enabled).length} 处接头待确认</span>
      <button type="button" className="text-button" onClick={() => setIssues(episode)}>查看源数据异常</button>
    </div>
    {issues && <IssuesDialog episode={issues} close={() => setIssues(null)} />}
    {stationarySettings && <StationarySettingsDialog tolerance={stationaryTolerance}
      close={() => setStationarySettings(false)} save={saveStationaryTolerance} />}
    {smoothingSettings && <SmoothingSettingsDialog project={project} initial={smoothing} opticalFlow={config.opticalFlow}
      close={() => setSmoothingSettings(false)} save={saveSmoothingSettings} />}
    {cut && <SmoothingDialog key={cut.key + ":" + project.revision} project={project} seam={cut} defaultVideo={smoothing.video}
      opticalFlow={config.opticalFlow}
      close={() => setCutKey(null)} inspect={() => { setCutKey(null); setSeam(cut); }}
      save={(draft, onError) => apply({ kind: "setSmoothing", key: cut.key, ...draft }, {
        onError, onSaved: (updated) => {
          const transition = updated.seams.find((item) => item.key === cut.key);
          if (transition?.smoothing?.enabled) target.current = transition.frame;
          setSmoothingStatus("");
          setCutKey(null);
        },
      })} />}
    {stationaryTarget && activeStationary && <StationaryDialog range={stationaryTarget} tolerance={activeStationary.tolerance}
      busy={mutating} failure={stationaryFailure}
      close={() => { if (!changing.current) { setStationaryTarget(null); setStationaryFailure(""); } }}
      dismiss={() => finishStationaryRange(stationaryTarget)} confirm={() => removeStationary(stationaryTarget)} />}
    {checking && <SeamDialog project={project} seam={checking} cameras={media} close={() => setSeam(null)} decide={async (yes) => {
      const ok = await apply({ kind: "join", key: checking.key, approved: yes }); if (ok) setSeam(null); return ok;
    }} />}
    {insertion && <InsertDialog key={insertion.episode.dataset + ":" + insertion.episode.index}
      episode={insertion.episode} close={() => onInsert(null)} submit={async (start, end) => {
        if (view !== "edited") { setView("edited"); return false; }
        const ok = await apply({ kind: "append", dataset: insertion.episode.dataset, episode: insertion.episode.index,
          start, end, before: insertion.before });
        if (ok) onInsert(null);
        return ok;
      }} />}
    {choosingDirectory && <ExportDirectoryDialog initial={exportDirectory} defaultDirectory={config.exportDir}
      close={() => setChoosingDirectory(false)} choose={(path) => {
        onOutputDirectory(path === config.exportDir ? null : path);
        setChoosingDirectory(false);
      }} />}
    {exporting && <ExportDialog config={config} directory={exportDirectory} project={project} fields={recording?.fields ?? []}
      defaultVersion={dataset.version === "v3.0" ? "v3.0" : "v2.1"}
      close={() => setExporting(false)} submit={submitExport} jobs={jobs} cancel={(job) => void cancelJob(job)} />}
  </main>;
}
