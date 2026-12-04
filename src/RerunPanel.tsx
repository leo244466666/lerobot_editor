// SPDX-License-Identifier: Apache-2.0
import { forwardRef, useEffect, useImperativeHandle, useRef, useState } from "react";
import { parseStoreId, WebViewer } from "@rerun-io/web-viewer";
import type { RecordingStoreId } from "@rerun-io/web-viewer";
import { AlertCircle } from "lucide-react";
import { errorText } from "./api";
import type { Recording } from "./types";

type OpenRecording = { store: RecordingStoreId; location: string };

type Session = {
  viewer: WebViewer;
  ready: Promise<void>;
  work: Promise<unknown>;
  recordings: Map<string, OpenRecording>;
  activeUrl: string | undefined;
  visible: Recording | null;
  timeline: string;
  disposed: boolean;
};

export interface RerunControls {
  show: (recording: Recording, frame: number, playing: boolean,
    current: () => boolean, sameRecording: () => boolean) => Promise<boolean>;
  hide: () => void;
}

interface Props {
  onFrame: (frame: number, recording: Recording) => void;
  onPlay: (playing: boolean, recording: Recording) => void;
}

async function openRecording(state: Session, url: string, recording: Recording, current: () => boolean) {
  let complete = false;
  try {
    await state.viewer.open(url, { navigate: false });
    let progress = "";
    let deadline = performance.now() + 60_000;
    while (current() && performance.now() <= deadline) {
      const report = await state.viewer.getState();
      const found = report.recordings.find(({ storeId }) => parseStoreId(storeId).recordingId === recording.key);
      const range = found?.timelines.find((item) => item.name === recording.timeline)?.timeRange;
      if (current() && found && range && Number(range.start) <= 0 && Number(range.end) >= recording.length - 1
          && !report.loading.length) {
        complete = true;
        return { store: found.storeId, location: found.location };
      }
      const nextProgress = JSON.stringify(report.loading) + String(range?.end);
      if (nextProgress !== progress) {
        progress = nextProgress;
        deadline = performance.now() + 60_000;
      }
      await new Promise((resolve) => window.setTimeout(resolve, 100));
    }
    if (!current()) return undefined;
    throw new Error("Rerun 未载入整段 Observation，可重试");
  } catch (error) {
    if (current()) throw error;
  } finally {
    if (!complete && !state.disposed) await state.viewer.close(url).catch(() => {});
  }
}

export const RerunPanel = forwardRef<RerunControls, Props>(function RerunPanel(props, ref) {
  const host = useRef<HTMLDivElement>(null);
  const session = useRef<Session | null>(null);
  const latest = useRef(props);
  const [failure, setFailure] = useState("");
  latest.current = props;

  useEffect(() => {
    if (!host.current) return;
    const viewer = new WebViewer();
    const options = {
      width: "100%", height: "100%", theme: "dark", hideWelcomeScreen: true,
      analytics: "off", checkForUpdatesOnStartup: false,
      baseUrl: new URL("/rerun/", window.location.href).href,
    } as const;
    const state: Session = {
      viewer, ready: viewer.start(null, host.current, options).then(() => {
        for (const panel of ["top", "blueprint", "selection", "time"] as const) viewer.overridePanelState(panel, "hidden");
        viewer.togglePanelOverrides(true);
      }), work: Promise.resolve(),
      recordings: new Map(), activeUrl: undefined, visible: null, timeline: "", disposed: false,
    };
    session.current = state;
    void state.ready.catch((error) => { if (!state.disposed) setFailure(errorText(error)); });
    const active = (id: string) => state.visible?.key === id ? state.visible : null;
    const unsubscribe = [
      viewer.on("time_update", (event) => {
        const recording = active(event.recordingId);
        if (recording && state.timeline === recording.timeline) latest.current.onFrame(event.time, recording);
      }),
      viewer.on("timeline_change", (event) => {
        const recording = active(event.recordingId);
        if (recording) {
          state.timeline = event.timeline;
          if (event.timeline === recording.timeline) latest.current.onFrame(event.time, recording);
        }
      }),
      viewer.on("play", (event) => {
        const recording = active(event.recordingId);
        if (recording && state.timeline === recording.timeline) latest.current.onPlay(true, recording);
      }),
      viewer.on("pause", (event) => {
        const recording = active(event.recordingId);
        if (recording && state.timeline === recording.timeline) latest.current.onPlay(false, recording);
      }),
    ];
    return () => {
      state.disposed = true;
      if (session.current === state) session.current = null;
      unsubscribe.forEach((off) => off());
      viewer.stop();
    };
  }, []);

  useImperativeHandle(ref, () => ({
    show(recording, frame, playing, current, sameRecording) {
      const state = session.current;
      if (!state) return Promise.reject(new Error("Rerun 尚未初始化"));
      const canContinue = () => current() && !state.disposed;
      const task = state.work.catch(() => {}).then(async () => {
        if (!canContinue()) return false;
        await state.ready;
        if (!canContinue()) return false;
        const url = new URL(recording.url, window.location.href).href;
        const opened = state.recordings.get(url) ?? await openRecording(state, url, recording,
          () => sameRecording() && !state.disposed);
        if (!opened) return false;
        state.recordings.set(url, opened);
        if (!canContinue()) return false;
        state.visible = null;
        if (state.activeUrl !== url) {
          await state.viewer.setLocation(opened.location);
          state.activeUrl = url;
        }
        await state.viewer.setTime({ recording: opened.store, timeline: recording.timeline, sequence: frame,
          playState: playing ? "playing" : "paused" });
        if (!canContinue()) return false;
        state.timeline = recording.timeline;
        state.visible = recording;
        const unused = [...state.recordings.keys()].filter((recordingUrl) => recordingUrl !== url);
        if (unused.length) {
          await state.viewer.close(unused).catch(() => {});
          unused.forEach((recordingUrl) => state.recordings.delete(recordingUrl));
        }
        return true;
      });
      state.work = task;
      return task;
    },
    hide() {
      const state = session.current;
      if (!state) return;
      state.visible = null;
      state.work = state.work.catch(() => {}).then(async () => {
        if (state.disposed) return;
        state.activeUrl = undefined;
        state.recordings.clear();
        await state.viewer.close("all").catch(() => {});
      });
    },
  }), []);

  return <div className="rerun-panel">
    <div className="rerun-host" ref={host} />
    {failure && <div className="viewer-overlay"><AlertCircle size={24} /><p>{failure}</p></div>}
  </div>;
});
