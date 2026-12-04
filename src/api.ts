// SPDX-License-Identifier: Apache-2.0
import type { Edit, ExportJob, ExportOptions, Project, RecordingWindow, ViewMode } from "./types";

export class RequestError extends Error {
  constructor(message: string, readonly status: number) {
    super(message);
  }
}

export async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch("/api" + path, init);
  const data = await response.json().catch(() => null);
  if (!response.ok) {
    const detail = data?.detail;
    const message = Array.isArray(detail)
      ? detail.map((entry) => entry.msg).join(" · ")
      : typeof detail === "string" ? detail : "本地服务请求失败（" + response.status + "）";
    throw new RequestError(message, response.status);
  }
  return data as T;
}

export function post<T>(path: string, value?: unknown, signal?: AbortSignal): Promise<T> {
  return request<T>(path, {
    method: "POST",
    signal,
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(value ?? {}),
  });
}

export const projectPath = (id: string) => "/projects/" + id;
export const datasetPath = (id: string) => "/datasets/" + id;
export const rootPath = (id: string) => "/roots/" + id;
export const errorText = (error: unknown) => error instanceof Error ? error.message : String(error);
export const isAbort = (error: unknown) => error instanceof DOMException && error.name === "AbortError";

export function preview(project: Project, frame: number, view: ViewMode, signal?: AbortSignal) {
  const query = new URLSearchParams({ rev: String(project.revision), frame: String(frame), view });
  return request<RecordingWindow>(projectPath(project.id) + "/window?" + query, { signal });
}

export function edit(project: Project, op: Edit) {
  return post<Project>(projectPath(project.id) + "/operations",
    { revision: project.revision, request_id: crypto.randomUUID(), op });
}

export function startExport(project: Project, options: ExportOptions) {
  return post<ExportJob>(projectPath(project.id) + "/exports", { ...options, revision: project.revision });
}

export function timecode(frame: number, fps: number) {
  const time = Math.max(0, Math.round(1000 * frame / fps));
  const minutes = Math.floor(time / 60000);
  const seconds = Math.floor(time / 1000) % 60;
  return String(minutes).padStart(2, "0") + ":" + String(seconds).padStart(2, "0")
    + "." + String(time % 1000).padStart(3, "0");
}
