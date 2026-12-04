// SPDX-License-Identifier: Apache-2.0
import { forwardRef, useEffect, useImperativeHandle, useRef, useState } from "react";
import { parseStoreId, WebViewer } from "@rerun-io/web-viewer";
import type { RecordingStoreId } from "@rerun-io/web-viewer";
import { AlertCircle } from "lucide-react";
import { errorText } from "./api";
import type { RecordingWindow } from "./types";

type Session = {
  viewer: WebViewer;
  ready: Promise<void>;
  work: Promise<unknown>;
  store: RecordingStoreId | undefined;
  url: string | undefined;
  visible: RecordingWindow | null;
  timeline: string;
  disposed: boolean;
};

export interface RerunControls {
  show: (window: RecordingWindow, frame: number, playing: boolean, current: () => boolean) => Promise<boolean>;
  hide: () => void;
}

interface Props {
  onFrame: (frame: number, window: RecordingWindow) => void;
  onPlay: (playing: boolean, window: RecordingWindow) => void;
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
      analytics: "off", checkForUpdatesOnStartup: false, memoryLimit: "850MB",
      baseUrl: new URL("/rerun/", window.location.href).href,
    } as const;
    const state: Session = {
      viewer, ready: viewer.start(null, host.current, options), work: Promise.resolve(),
      store: undefined, url: undefined, visible: null, timeline: "", disposed: false,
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
    show(recording, frame, playing, current) {
      const state = session.current;
      if (!state) return Promise.reject(new Error("Rerun 尚未初始化"));
      const canContinue = () => current() && !state.disposed;
      const task = state.work.catch(() => {}).then(async () => {
        if (!canContinue()) return false;
        await state.ready;
        if (!canContinue()) return false;
        state.visible = null;
        const url = new URL(recording.url, window.location.href).href;
        if (url !== state.url) {
          if (state.url) await state.viewer.close(state.url).catch(() => {});
          if (!canContinue()) return false;
          state.url = url;
          state.store = undefined;
          await state.viewer.open(url);
        }
        if (!state.store) {
          const deadline = performance.now() + 20000;
          while (canContinue() && performance.now() <= deadline) {
            const report = await state.viewer.getState();
            const found = report.recordings.find(({ storeId }) => parseStoreId(storeId).recordingId === recording.key);
            const range = found?.timelines.find((item) => item.name === recording.timeline)?.timeRange;
            if (found && range && Number(range.start) <= recording.start && Number(range.end) >= recording.end - 1) {
              state.store = found.storeId;
              break;
            }
            await new Promise((resolve) => window.setTimeout(resolve, 80));
          }
        }
        if (!canContinue()) return false;
        if (!state.store) {
          await state.viewer.close(url).catch(() => {});
          state.url = undefined;
          throw new Error("Rerun 未载入当前帧窗口，可重试定位");
        }
        await state.viewer.setTime({ recording: state.store, timeline: recording.timeline, sequence: frame,
          playState: playing ? "playing" : "paused" });
        if (!canContinue()) return false;
        state.timeline = recording.timeline;
        state.visible = recording;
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
        if (state.disposed || !state.url) return;
        const url = state.url;
        state.url = undefined;
        state.store = undefined;
        await state.viewer.close(url).catch(() => {});
      });
    },
  }), []);

  return <div className="rerun-panel">
    <div className="rerun-host" ref={host} />
    {failure && <div className="viewer-overlay"><AlertCircle size={24} /><p>{failure}</p></div>}
  </div>;
});
