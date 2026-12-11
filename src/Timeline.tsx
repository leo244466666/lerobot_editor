// SPDX-License-Identifier: Apache-2.0
import { useEffect, useLayoutEffect, useRef, useState } from "react";
import type { CSSProperties, DragEvent, PointerEvent } from "react";
import {
  LoaderCircle, Maximize2, Pause, Play, Redo2, ScanLine, Scissors, Settings, SkipBack, SkipForward,
  Spline, Trash2, Undo2, WandSparkles, ZoomIn, ZoomOut,
} from "lucide-react";
import { timecode } from "./api";
import { EPISODE_MIME } from "./Catalog";
import type { Clip, Edit, EpisodeSummary, Filmstrip, FrameRange, Project, Seam, ViewMode } from "./types";

const CLIP_MIME = "application/x-lerobot-clip";
export type Lane = { label: string; type: "video" | "state" | "action" };

interface Props {
  project: Project;
  length: number;
  frame: number;
  fps: number;
  playing: boolean;
  view: ViewMode;
  busy: boolean;
  lanes: Lane[];
  filmstrip: Filmstrip | null;
  selection: FrameRange | null;
  selected: string | null;
  stationaryRanges: FrameRange[] | null;
  detectingStationary: boolean;
  stationaryFailure: string;
  smoothingStatus: string;
  smoothingBusy: boolean;
  onSelectClip: (id: string | null) => void;
  onSelectRange: (range: FrameRange | null) => void;
  onSeek: (frame: number) => void;
  onPlay: () => void;
  onEdit: (edit: Edit) => void;
  onInsert: (episode: EpisodeSummary, before?: string) => void;
  onSeam: (seam: Seam) => void;
  onDetectStationary: () => void;
  onStationarySettings: () => void;
  onStationaryRange: (range: FrameRange) => void;
  onAutoSmoothing: () => void;
  onSmoothingSettings: () => void;
}

interface PositionedClip { clip: Clip; index: number; offset: number; length: number }
type Gesture =
  | { kind: "scrub"; frame: number; anchor: number | null }
  | { kind: "trim"; clip: Clip; offset: number; edge: "start" | "end"; x: number; delta: number };

export function Timeline(props: Props) {
  const { project, length, frame, fps, playing, view, busy, selection, selected, lanes, filmstrip } = props;
  const [zoom, setZoom] = useState(0);
  const [viewport, setViewport] = useState(750);
  const [scroll, setScroll] = useState(0);
  const [gesture, setGesture] = useState<Gesture | null>(null);
  const [drop, setDrop] = useState<string | null>(null);
  const surface = useRef<HTMLDivElement>(null);
  const scrollBox = useRef<HTMLDivElement>(null);
  const gestureRef = useRef<Gesture | null>(null);
  const zoomAnchor = useRef<{ frame: number; x: number } | null>(null);
  const editable = view === "edited" && !busy;
  const stationaryRanges = view === "edited" ? props.stationaryRanges : null;
  const maximumWidth = Math.max(viewport, Math.min(5_000_000, Math.max(viewport * 2, length * 32)));
  const width = viewport * Math.pow(maximumWidth / viewport, zoom / 100);
  const scale = width / Math.max(1, length);
  const clips: PositionedClip[] = [];
  for (const [index, clip] of project.document.clips.entries()) {
    const size = clip.end - clip.start;
    clips.push({ clip, index, offset: project.clipStarts[clip.id], length: size });
  }
  const inTransition = project.seams.some((seam) => seam.frame <= frame && frame < seam.rightFrame);

  useEffect(() => {
    if (!scrollBox.current) return;
    const observer = new ResizeObserver(([entry]) => setViewport(Math.max(1, entry.contentRect.width)));
    observer.observe(scrollBox.current);
    return () => observer.disconnect();
  }, []);

  useLayoutEffect(() => {
    if (!scrollBox.current) return;
    const anchor = zoomAnchor.current;
    if (anchor) {
      scrollBox.current.scrollLeft = anchor.frame * scale - anchor.x;
      zoomAnchor.current = null;
    }
    setScroll(scrollBox.current.scrollLeft);
  }, [scale, zoom]);

  function changeZoom(nextLevel: number) {
    const next = Math.max(0, Math.min(100, nextLevel));
    if (next === zoom || gestureRef.current || !length) return;
    const left = scrollBox.current?.scrollLeft ?? scroll;
    const playheadX = frame * scale - left;
    const x = playheadX >= 0 && playheadX <= viewport ? playheadX : viewport / 2;
    zoomAnchor.current = next === 0 ? { frame: 0, x: 0 } : { frame: (left + x) / scale, x };
    setZoom(next);
  }

  useEffect(() => {
    if (!playing || !scrollBox.current) return;
    const position = frame * scale;
    if (position >= scroll + viewport - 30 || position < scroll) {
      scrollBox.current.scrollTo({ left: Math.max(0, position - viewport * 0.2) });
    }
  }, [frame, scale, playing, viewport, scroll]);

  function setDrag(value: Gesture | null) {
    gestureRef.current = value;
    setGesture(value);
  }

  function frameAt(x: number) {
    const origin = surface.current?.getBoundingClientRect().left ?? 0;
    return Math.max(0, Math.min(Math.max(0, length - 1), Math.round((x - origin) / scale)));
  }

  function beginPointer(event: PointerEvent<HTMLDivElement>) {
    if (busy || !length || event.button !== 0) return;
    event.currentTarget.setPointerCapture(event.pointerId);
    const next = frameAt(event.clientX);
    setDrag({ kind: "scrub", frame: next, anchor: event.shiftKey && editable ? next : null });
  }

  function updatePointer(event: PointerEvent) {
    const previous = gestureRef.current;
    if (!previous) return;
    if (previous.kind === "scrub") setDrag({ ...previous, frame: frameAt(event.clientX) });
    else {
      const { clip, edge } = previous;
      const movement = Math.round((event.clientX - previous.x) / scale);
      const delta = edge === "start" ? Math.max(-clip.start, Math.min(clip.end - clip.start - 1, movement))
        : Math.max(clip.start - clip.end + 1, Math.min(clip.sourceLength - clip.end, movement));
      setDrag({ ...previous, delta });
    }
  }

  function endPointer() {
    const action = gestureRef.current;
    setDrag(null);
    if (!action) return;
    if (action.kind === "trim" && editable && action.delta) {
      props.onEdit({ kind: "trim", clip: action.clip.id,
        start: action.clip.start + (action.edge === "start" ? action.delta : 0),
        end: action.clip.end + (action.edge === "end" ? action.delta : 0) });
    }
    if (action.kind === "scrub") {
      if (action.anchor !== null) props.onSelectRange({
        start: Math.min(action.frame, action.anchor), end: Math.max(action.frame, action.anchor) + 1,
      });
      props.onSeek(action.frame);
    }
  }

  function beginTrim(event: PointerEvent<HTMLButtonElement>, item: PositionedClip, edge: "start" | "end") {
    if (!editable || event.button !== 0) return;
    event.stopPropagation();
    event.preventDefault();
    event.currentTarget.setPointerCapture(event.pointerId);
    props.onSelectClip(item.clip.id);
    setDrag({ kind: "trim", clip: item.clip, offset: item.offset, edge, x: event.clientX, delta: 0 });
  }

  function acceptDrop(event: DragEvent, before?: string) {
    if (!editable || !(event.dataTransfer.types.includes(CLIP_MIME) || event.dataTransfer.types.includes(EPISODE_MIME))) return;
    event.preventDefault();
    event.stopPropagation();
    setDrop(before || "end");
    event.dataTransfer.dropEffect = event.dataTransfer.types.includes(CLIP_MIME) ? "move" : "copy";
  }

  function applyDrop(event: DragEvent, before?: string) {
    event.preventDefault();
    event.stopPropagation();
    setDrop(null);
    if (!editable) return;
    const clip = event.dataTransfer.getData(CLIP_MIME);
    const episode = event.dataTransfer.getData(EPISODE_MIME);
    if (clip) props.onEdit({ kind: "move", clip, before: before ?? null });
    else if (episode) {
      try { props.onInsert(JSON.parse(episode) as EpisodeSummary, before); }
      catch { /* The catalog supplies an application-specific drag payload. */ }
    }
  }

  function cut() {
    if (selection) props.onEdit({ kind: "delete", ...selection });
    else if (selected) props.onEdit({ kind: "remove", clip: selected });
  }

  function setInOrOut(edge: "start" | "end") {
    const value = selection ?? { start: frame, end: frame + 1 };
    props.onSelectRange(edge === "start"
      ? { start: frame, end: Math.max(frame + 1, value.end) }
      : { start: Math.min(frame, value.start), end: frame + 1 });
  }

  const visible = clips.filter((clip) => (clip.offset + clip.length) * scale >= scroll - 80
    && clip.offset * scale < scroll + viewport + 80);
  const visibleStationary = stationaryRanges?.filter((range) => range.end * scale >= scroll - 80
    && range.start * scale < scroll + viewport + 80);
  const tiles: { frame: number; style: CSSProperties }[] = [];
  if (filmstrip) {
    const tileHeight = 32;
    const tileFrames = Math.max(1, Math.ceil(88 / scale));
    const first = Math.max(0, Math.floor((scroll - 88) / scale / tileFrames) * tileFrames);
    const last = Math.min(length, Math.ceil((scroll + viewport + 88) / scale));
    for (let ordinal = first; ordinal < last; ordinal += tileFrames) {
      const tileWidth = Math.min(tileFrames, length - ordinal) * scale;
      const index = Math.min(filmstrip.count - 1, Math.floor(ordinal / filmstrip.step));
      const ratio = Math.max(tileWidth / filmstrip.cellWidth, tileHeight / filmstrip.cellHeight);
      const cellWidth = filmstrip.cellWidth * ratio;
      const cellHeight = filmstrip.cellHeight * ratio;
      const x = (tileWidth - cellWidth) / 2 - (index % filmstrip.columns) * cellWidth;
      const y = (tileHeight - cellHeight) / 2 - Math.floor(index / filmstrip.columns) * cellHeight;
      tiles.push({ frame: ordinal, style: { left: ordinal * scale, width: tileWidth, height: tileHeight,
        backgroundImage: `url(${filmstrip.url})`, backgroundSize: `${filmstrip.columns * cellWidth}px ${filmstrip.rows * cellHeight}px`,
        backgroundPosition: `${x}px ${y}px` } });
    }
  }
  const tickDistance = [1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 1800, 3600, 18000, 36000]
    .find((value) => value * scale >= 65) ?? Math.max(1, Math.ceil(100 / scale));
  const ticks: number[] = [];
  const lastTick = Math.min(length, Math.ceil((scroll + viewport + 75) / scale));
  for (let tick = Math.max(0, Math.floor(scroll / scale / tickDistance) * tickDistance);
    tick <= lastTick; tick += tickDistance) ticks.push(tick);
  const draftRange = gesture?.kind === "scrub" && gesture.anchor !== null
    ? { start: Math.min(gesture.anchor, gesture.frame), end: Math.max(gesture.anchor, gesture.frame) + 1 }
    : selection;
  const playhead = gesture?.kind === "scrub" ? gesture.frame : frame;
  return <section className="timeline panel" aria-label="剪辑时间轴">
    <div className="timeline-stationary-controls">
      <div className="timeline-tool-group">
        <button type="button" className="button" disabled={!editable || length < 3 || props.detectingStationary}
          title={view === "source" ? "在剪辑预览中检测静帧" : "查找连续至少三帧关节角波动在容差内的区间"}
          onClick={props.onDetectStationary}>
          {props.detectingStationary ? <LoaderCircle size={14} className="spin" /> : <ScanLine size={14} />}
          一键删除静帧
        </button>
        <button type="button" className="icon-button" disabled={!editable || props.detectingStationary}
          title="静帧检测设置" aria-label="静帧检测设置" onClick={props.onStationarySettings}><Settings size={15} /></button>
      </div>
      {props.stationaryFailure ? <small className="inline-error" role="alert">{props.stationaryFailure}</small>
        : <small className="muted" role="status">{props.detectingStationary ? "正在检测静帧"
          : stationaryRanges?.length ? `${stationaryRanges.length} 段待处理`
          : stationaryRanges ? "没有待处理的静帧" : ""}</small>}
      <div className="timeline-tool-group">
        <button type="button" className="button" disabled={!editable || !project.seams.length || props.smoothingBusy}
          onClick={props.onAutoSmoothing}>
          {props.smoothingBusy ? <LoaderCircle size={14} className="spin" /> : <WandSparkles size={14} />}一键自动平滑
        </button>
        <button type="button" className="icon-button" disabled={!editable || props.smoothingBusy} onClick={props.onSmoothingSettings}
          title="自动平滑设置" aria-label="自动平滑设置"><Settings size={15} /></button>
      </div>
      {props.smoothingStatus && <small className="muted" role="status">{props.smoothingStatus}</small>}
    </div>
    <div className="timeline-toolbar">
      <div className="timeline-actions">
        <button type="button" className="icon-button" title="上一帧（←）" aria-label="上一帧" disabled={!length || busy}
          onClick={() => props.onSeek(Math.max(0, frame - 1))}><SkipBack size={16} /></button>
        <button type="button" className="icon-button transport" onClick={props.onPlay} aria-label={playing ? "暂停" : "播放"}
          title="播放或暂停（空格）" disabled={!length || busy}>{playing ? <Pause size={16} /> : <Play size={16} />}</button>
        <button type="button" className="icon-button" title="下一帧（→）" aria-label="下一帧" disabled={!length || busy}
          onClick={() => props.onSeek(Math.min(length - 1, frame + 1))}><SkipForward size={16} /></button>
        <span className="toolbar-separator" />
        <button type="button" className="icon-button text-icon" disabled={!editable || !length} title="设入点（I）"
          onClick={() => setInOrOut("start")}>I</button>
        <button type="button" className="icon-button text-icon" disabled={!editable || !length} title="设出点（O）"
          onClick={() => setInOrOut("end")}>O</button>
        <button type="button" className="icon-button" title="切开（X）" aria-label="在播放头切开"
          disabled={!editable || frame === 0 || frame >= length || inTransition}
          onClick={() => props.onEdit({ kind: "split", frame })}><Scissors size={16} /></button>
        <button type="button" className="icon-button" title="删除选区（Delete）" aria-label="删除选区或片段"
          disabled={!editable || (!selection && !selected)} onClick={cut}><Trash2 size={16} /></button>
        <span className="toolbar-separator" />
        <button type="button" className="icon-button" title="撤销" aria-label="撤销" disabled={!editable || !project.undo}
          onClick={() => props.onEdit({ kind: "undo" })}><Undo2 size={16} /></button>
        <button type="button" className="icon-button" title="重做" aria-label="重做" disabled={!editable || !project.redo}
          onClick={() => props.onEdit({ kind: "redo" })}><Redo2 size={16} /></button>
      </div>
      <div className="timeline-clock"><span>{timecode(playhead, fps)}</span><small>{length ? playhead + 1 : 0} / {length}</small></div>
      <div className="timeline-actions zoom" role="group" aria-label="时间轴缩放">
        <button type="button" className="icon-button" title="适应整段" aria-label="适应整段" disabled={!zoom || !length}
          onClick={() => changeZoom(0)}><Maximize2 size={14} /></button>
        <button type="button" className="icon-button" title="缩小时间轴" aria-label="缩小时间轴" disabled={!zoom || !length}
          onClick={() => changeZoom(zoom - 10)}><ZoomOut size={15} /></button>
        <input type="range" aria-label="缩放比例" min={0} max={100} step={1} value={zoom} disabled={!length}
          aria-valuetext={`${Math.round(width / viewport * 100)}%`} onChange={(event) => changeZoom(Number(event.target.value))} />
        <button type="button" className="icon-button" title="放大时间轴" aria-label="放大时间轴" disabled={zoom === 100 || !length}
          onClick={() => changeZoom(zoom + 10)}><ZoomIn size={15} /></button>
      </div>
    </div>
    <div className="timeline-body">
      <div className="lane-names">
        <div className="ruler-label">帧</div>
        <div className="lane-name">片段</div>
        {Boolean(stationaryRanges?.length) && <div className="lane-name stationary"><i />静帧</div>}
        {lanes.map((lane) => <div key={lane.type} className={"lane-name " + lane.type}><i />{lane.label}</div>)}
      </div>
      <div ref={scrollBox} className="timeline-scroll" onScroll={(event) => setScroll(event.currentTarget.scrollLeft)}>
        <div className="timeline-surface" style={{ width }} ref={surface} onDragOver={(event) => acceptDrop(event)}
          onDrop={(event) => applyDrop(event)} onDragLeave={(event) => {
            if (!event.currentTarget.contains(event.relatedTarget as Node | null)) setDrop(null);
          }}>
          <div className="ruler" onPointerDown={beginPointer} onPointerMove={updatePointer}
            onPointerUp={endPointer} onPointerCancel={() => setDrag(null)} title="拖动定位。按住 Shift 拖动选区">
            {ticks.map((tick) => <div key={tick} className="ruler-tick" style={{ left: tick * scale }}>
              <span>{tick.toLocaleString()}</span>
            </div>)}
          </div>
          <div className={"clips-lane" + (drop === "end" ? " end-drop" : "")}>
            {view === "source" && length > 0 && <div className="source-clip" style={{ width }}>源 episode {project.episode}</div>}
            {view === "edited" && visible.map((item) => {
              const { clip } = item;
              const move = gesture?.kind === "trim" && gesture.clip.id === clip.id ? gesture : null;
              const startDelta = move?.edge === "start" ? move.delta : 0;
              const endDelta = move?.edge === "end" ? move.delta : 0;
              return <div className={"timeline-clip color-" + item.index % 4 + (clip.id === selected ? " selected" : "")
                + (clip.id === drop ? " drop-before" : "")}
                style={{ left: (item.offset + startDelta) * scale, width: Math.max(2, (item.length - startDelta + endDelta) * scale) }}
                key={clip.id} onDragOver={(event) => acceptDrop(event, clip.id)} onDrop={(event) => applyDrop(event, clip.id)}>
                <button className="clip-grip start" type="button" title="拖动入点" disabled={!editable}
                  onPointerDown={(event) => beginTrim(event, item, "start")} onPointerMove={updatePointer}
                  onPointerUp={endPointer} onPointerCancel={() => setDrag(null)} aria-label="片段入点" />
                <button type="button" className="clip-label" draggable={editable} title={clip.label + " · Episode " + clip.episode}
                  onClick={() => props.onSelectClip(clip.id)} onDoubleClick={() => props.onSeek(item.offset)}
                  onDragStart={(event) => {
                    event.dataTransfer.setData(CLIP_MIME, clip.id); event.dataTransfer.effectAllowed = "move";
                    props.onSelectClip(clip.id);
                  }} onDragEnd={() => setDrop(null)}>
                  <span>Ep {clip.episode}</span><small>{clip.start}–{clip.end - 1}</small>
                </button>
                <button className="clip-grip end" type="button" title="拖动出点" disabled={!editable}
                  onPointerDown={(event) => beginTrim(event, item, "end")} onPointerMove={updatePointer}
                  onPointerUp={endPointer} onPointerCancel={() => setDrag(null)} aria-label="片段出点" />
              </div>;
            })}
            {!length && <span className="timeline-empty">从目录加入一段示教</span>}
          </div>
          {Boolean(stationaryRanges?.length) && <div className="stationary-lane">
            {visibleStationary?.map((range) => {
              const label = `处理静帧 ${range.start}–${range.end - 1}`;
              return <button type="button" key={range.start} disabled={!editable} aria-label={label} title={label}
                className="stationary-mark" style={{ left: range.start * scale, width: (range.end - range.start) * scale }}
                onClick={() => props.onStationaryRange(range)} />;
            })}
          </div>}
          {lanes.map((lane) => lane.type === "video" && filmstrip ? <div key={lane.type} className="signal-lane video filmstrip"
            title={filmstrip.channel + " · 拖动定位，按住 Shift 选择区间"}
            onPointerDown={beginPointer} onPointerMove={updatePointer} onPointerUp={endPointer} onPointerCancel={() => setDrag(null)}>
            {tiles.map((tile) => <div key={tile.frame} className="filmstrip-tile" style={tile.style} />)}
          </div> : <div key={lane.type} className={"signal-lane " + lane.type}>
            {view === "source" && length > 0 && <div className="signal-segment" style={{ width }} />}
            {view === "edited" && visible.map((item) => <div key={item.clip.id} className="signal-segment"
              style={{ left: item.offset * scale, width: Math.max(1, item.length * scale - 1) }} />)}
          </div>)}
          {view === "edited" && draftRange && <div className="range-highlight"
            style={{ left: draftRange.start * scale, width: (draftRange.end - draftRange.start) * scale }} />}
          {view === "edited" && project.seams.filter((seam) => seam.rightFrame * scale > scroll - 20 &&
            seam.frame * scale < scroll + viewport + 20).map((seam) => {
            const active = Boolean(seam.smoothing?.enabled);
            const size = (seam.rightFrame - seam.frame) * scale;
            const label = active ? "平滑过渡 · " + seam.smoothing?.frames + " 帧" : "接头平滑设置";
            return <button type="button" key={seam.key} title={label} aria-label={label + " · 帧 " + seam.frame}
              disabled={!editable}
              className={"seam-mark" + (active ? " smoothing-active" : seam.approved ? " approved" : "")}
              style={{ left: seam.frame * scale, width: active ? Math.max(18, size) : undefined }}
              onClick={() => props.onSeam(seam)}>
              <Spline size={12} />{active && size >= 55 && <span>{seam.smoothing?.frames} 帧</span>}
            </button>;
          })}
          {length > 0 && <div className="playhead" style={{ left: playhead * scale }}><i /></div>}
        </div>
      </div>
    </div>
  </section>;
}
