// SPDX-License-Identifier: Apache-2.0
import { useCallback, useEffect, useRef, useState } from "react";
import type { FormEvent, ReactNode } from "react";
import { AlertTriangle, ArrowUp, ChevronRight, Download, Folder, ImageOff, LoaderCircle, X } from "lucide-react";
import { datasetPath, errorText, isAbort, projectPath, request } from "./api";
import type {
  Assessment, Configuration, EpisodeSummary, ExportJob, ExportOptions, FieldSpec, FolderPage, FrameRange, Issues,
  Project, Seam, Version,
} from "./types";

export function Dialog({ title, close, children, wide = false }: {
  title: string; close: () => void; children: ReactNode; wide?: boolean;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const element = dialog.current;
    element?.showModal();
    return () => element?.close();
  }, []);
  return <dialog ref={dialog} className={"dialog" + (wide ? " wide" : "")}
    onCancel={(event) => { event.preventDefault(); close(); }} aria-label={title}>
    <div className="dialog-heading"><h2>{title}</h2>
      <button className="icon-button" type="button" onClick={close} title="关闭" aria-label="关闭"><X size={18} /></button>
    </div>
    {children}
  </dialog>;
}

export function InsertDialog({ episode, close, submit }: {
  episode: EpisodeSummary; close: () => void; submit: (start: number, end: number) => Promise<boolean>;
}) {
  const [start, setStart] = useState(0);
  const [end, setEnd] = useState(episode.length);
  const [submitting, setSubmitting] = useState(false);
  async function apply(event: FormEvent) {
    event.preventDefault();
    setSubmitting(true);
    if (!await submit(start, end)) setSubmitting(false);
  }
  return <Dialog title={"加入 Episode " + episode.index} close={close}>
    <form className="dialog-form" onSubmit={apply}>
      {episode.tasks[0] && <p className="muted">{episode.tasks[0]}</p>}
      <div className="form-row">
        <label>源起始帧<input required type="number" min={0} max={episode.length - 1} value={start}
          onChange={(event) => setStart(Number(event.target.value))} /></label>
        <label>源结束帧（不含）<input required type="number" min={start + 1} max={episode.length} value={end}
          onChange={(event) => setEnd(Number(event.target.value))} /></label>
      </div>
      <div className="dialog-footer">
        <span className="muted">{Math.max(0, end - start)} 帧</span>
        <button className="button primary" type="submit" disabled={submitting || end <= start || !episode.length}>加入时间轴</button>
      </div>
    </form>
  </Dialog>;
}

export function StationarySettingsDialog({ tolerance, close, save }: {
  tolerance: number; close: () => void; save: (value: number) => void;
}) {
  const [draft, setDraft] = useState(String(tolerance));
  const value = Number(draft);
  const valid = Boolean(draft.trim()) && Number.isFinite(value) && value >= 0;
  return <Dialog title="静帧检测设置" close={close}>
    <form className="dialog-form" onSubmit={(event) => { event.preventDefault(); if (valid) save(value); }}>
      <label>关节角最大波动<input type="number" value={draft} required min={0} step="any"
        onChange={(event) => setDraft(event.target.value)} /></label>
      <p className="muted">按源数据单位比较每个关节在整段内的最大值和最小值。设为 0 时要求关节角完全相同。</p>
      <div className="dialog-footer">
        <button type="button" className="button" onClick={close}>取消</button>
        <button type="submit" className="button primary" disabled={!valid}>保存</button>
      </div>
    </form>
  </Dialog>;
}

export function StationaryDialog({ range, tolerance, busy, failure, close, dismiss, confirm }: {
  range: FrameRange; tolerance: number; busy: boolean; failure: string;
  close: () => void; dismiss: () => void; confirm: () => void;
}) {
  const last = range.end - 1;
  return <Dialog title="删除这段静止帧？" close={close}>
    <div className="dialog-form">
      <p>时间轴第 <strong>{range.start}–{last}</strong> 帧的关节角
        {tolerance === 0 ? "完全相同。" : `波动在 ${tolerance} 的容差内。`}</p>
      <p>保留第 {range.start} 帧和第 {last} 帧，删除中间 {last - range.start - 1} 帧。</p>
      {failure && <p className="inline-error" role="alert">{failure}</p>}
      <div className="dialog-footer">
        <button type="button" className="button" disabled={busy} onClick={dismiss}>取消标注</button>
        <button type="button" className="button primary" disabled={busy} onClick={confirm}>
          {busy ? "正在删除" : "确定删除"}
        </button>
      </div>
    </div>
  </Dialog>;
}

export function IssuesDialog({ episode, close }: { episode: EpisodeSummary; close: () => void }) {
  const [result, setResult] = useState<Issues | null>(null);
  const [failure, setFailure] = useState("");
  useEffect(() => {
    const controller = new AbortController();
    void request<Issues>(datasetPath(episode.dataset) + "/episodes/" + episode.index + "/issues", {
      signal: controller.signal,
    }).then(setResult, (error) => { if (!isAbort(error)) setFailure(errorText(error)); });
    return () => controller.abort();
  }, [episode.dataset, episode.index]);
  return <Dialog title={"Episode " + episode.index + " · 数据异常"} close={close}>
    <div className="dialog-form">
      {failure && <p className="inline-error">{failure}</p>}
      {!result && !failure && <p className="muted">正在读取异常记录</p>}
      {result && !result.quick.length && !result.media.length && <p className="muted">暂无已发现的异常</p>}
      {result?.quick.map((item, i) => <p key={i} className="issue-entry"><AlertTriangle size={14} />{item}</p>)}
      {result?.media.map((item, i) => <article key={i} className="issue-entry media-issue">
        <strong>{item.channel} · 源数据行 {item.start}–{item.end - 1}</strong>
        {item.file && <code>{item.file}</code>}<p>{item.message}</p>
      </article>)}
    </div>
  </Dialog>;
}

function Still({ url, caption }: { url: string; caption: string }) {
  const [failed, setFailed] = useState(false);
  useEffect(() => setFailed(false), [url]);
  return <figure className="seam-image">
    {failed ? <div><ImageOff size={26} /><span>画面无法读取</span></div>
      : <img src={url} alt={caption} onError={() => setFailed(true)} />}
    <figcaption>{caption}</figcaption>
  </figure>;
}

export function SeamDialog({ project, seam, cameras, close, decide }: {
  project: Project; seam: Seam; cameras: string[]; close: () => void; decide: (yes: boolean) => Promise<boolean>;
}) {
  const [camera, setCamera] = useState(cameras[0] ?? "");
  const [result, setResult] = useState<Assessment | null>(null);
  const [failure, setFailure] = useState("");
  const [confirmed, setConfirmed] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const path = projectPath(project.id);
  useEffect(() => {
    const controller = new AbortController();
    void request<Assessment>(path + "/seams/" + encodeURIComponent(seam.key) + "?rev=" + project.revision,
      { signal: controller.signal }).then(setResult, (error) => { if (!isAbort(error)) setFailure(errorText(error)); });
    return () => controller.abort();
  }, [path, project.revision, seam.key]);
  const still = (frame: number) => "/api" + path + "/frames/" + frame + "/image?"
    + new URLSearchParams({ rev: String(project.revision), channel: camera });
  const editableJoin = !seam.natural && !seam.smoothing?.enabled;
  async function apply(yes: boolean) {
    setSubmitting(true);
    if (!await decide(yes)) setSubmitting(false);
  }
  return <Dialog title={"检查接头 · 输出帧 " + seam.frame} close={close} wide>
    <div className="dialog-form">
      {cameras.length > 0 && <label>相机<select value={camera}
        onChange={(event) => setCamera(event.target.value)}>{cameras.map((item) => <option key={item}>{item}</option>)}</select></label>}
      {camera && <div className="seam-images">
        <Still url={still(seam.leftFrame)} caption={"切口前 · 源帧 " + (result?.leftFrame ?? "—")} />
        <Still url={still(seam.rightFrame)} caption={"切口后 · 源帧 " + (result?.rightFrame ?? "—")} />
      </div>}
      {failure && <p className="inline-error">{failure}</p>}
      {result?.deltas.map((item) => <div className="seam-score" key={item.field}><code>{item.field}</code>
        <span className={item.passed ? "muted" : "inline-warning"}>最大变化 {item.maxDelta?.toPrecision(5) ?? "—"}</span></div>)}
      {editableJoin && result?.reasons.map((item) => <p className="inline-warning" key={item}>{item}</p>)}
      {editableJoin && result?.canApprove && !seam.approved && <label className="checkbox-row">
        <input type="checkbox" checked={confirmed} onChange={(event) => setConfirmed(event.target.checked)} />
        相邻画面的物体、夹爪和接触状态允许连续使用
      </label>}
      {editableJoin ? <div className="dialog-footer">
        <button type="button" className="button" onClick={() => void apply(false)} disabled={submitting}>导出时拆段</button>
        <button type="button" className="button primary" onClick={() => void apply(true)}
          disabled={submitting || !result?.canApprove || (!confirmed && !seam.approved)}>
          {seam.approved ? "已确认连续" : "确认连续"}
        </button>
      </div> : <div className="dialog-footer"><button type="button" className="button" onClick={close}>关闭</button></div>}
    </div>
  </Dialog>;
}

const stages: Record<string, string> = {
  queued: "已排队", running: "正在导出", done: "已导出", failed: "导出失败", cancelled: "已取消", interrupted: "已中断",
};

export function JobSummary({ job, cancel }: { job: ExportJob; cancel?: () => void }) {
  const active = job.state === "queued" || job.state === "running";
  return <div className="export-job">
    <div className="job-heading"><strong>{job.name}</strong><span>{stages[job.state]}</span></div>
    {active && <progress {...(job.total ? { value: job.current, max: job.total } : {})} />}
    {job.message && <small className={job.state === "failed" ? "inline-error" : "muted"}>{job.message}</small>}
    {job.result && <div className="job-result">
      <code>{job.result.path}</code>
      <span>{job.result.episodes} 条 episode · {job.result.frames} 帧 · {job.result.validStarts} 个可训练起点</span>
      {Boolean(job.result.syntheticFrames) && <span>含 {job.result.syntheticFrames} 帧平滑插帧</span>}
      {Boolean(job.result.reconstructedPoseFrames) && <span>已解算 {job.result.reconstructedPoseFrames} 帧末端位姿</span>}
      {job.result.invalidActions > 0 && <span className="inline-warning">训练时使用导出的索引以排除无效动作</span>}
      <span>{job.result.officialReadback ? "已通过配置的官方读取器回读" : "已生成导出文件，官方读取器待配置"}</span>
    </div>}
    {active && cancel && <button type="button" className="button" onClick={cancel}>取消导出</button>}
  </div>;
}

function parseOffsets(text: string): number[] {
  const parts = text.split(/[\s,，]+/).filter(Boolean);
  if (!parts.length || parts.some((part) => !/^-?\d+$/.test(part) || !Number.isSafeInteger(Number(part)))) {
    throw new Error("帧偏移用逗号或空格分隔，每项为整数");
  }
  return [...new Set(parts.map(Number))];
}

export function ExportDirectoryDialog({ initial, defaultDirectory, close, choose }: {
  initial: string; defaultDirectory: string; close: () => void; choose: (path: string) => void;
}) {
  const [input, setInput] = useState(initial);
  const [folder, setFolder] = useState<FolderPage | null>(null);
  const [loading, setLoading] = useState(true);
  const [failure, setFailure] = useState("");
  const pending = useRef<AbortController | null>(null);
  const browse = useCallback(async (path: string, offset = 0) => {
    pending.current?.abort();
    const controller = new AbortController();
    pending.current = controller;
    setLoading(true);
    setFailure("");
    try {
      const query = new URLSearchParams({ parent: path, offset: String(offset) });
      const page = await request<FolderPage>("/workspace/folders?" + query, { signal: controller.signal });
      if (controller.signal.aborted) return;
      setFolder((current) => offset > 0 && current?.path === page.path
        ? { ...page, items: [...current.items, ...page.items] } : page);
      setInput(page.path);
    } catch (error) {
      if (!controller.signal.aborted) setFailure(errorText(error));
    } finally {
      if (!controller.signal.aborted) setLoading(false);
    }
  }, []);

  useEffect(() => {
    void browse(initial);
    return () => pending.current?.abort();
  }, [browse, initial]);

  const selected = folder?.path === input ? folder.path : null;
  return <Dialog title="选择导出目录" close={close}>
    <div className="dialog-form">
      <form className="catalog-folder-nav" onSubmit={(event) => {
        event.preventDefault();
        if (input && !loading) void browse(input);
      }}>
        <button className="button catalog-folder-up" type="button" aria-label="上一级" title="上一级"
          disabled={loading || !folder?.parent} onClick={() => { if (folder?.parent) void browse(folder.parent); }}>
          <ArrowUp size={15} />
        </button>
        <input aria-label="导出目录路径" title={input} value={input} placeholder="输入文件夹路径"
          spellCheck={false} autoComplete="off" disabled={loading} onChange={(event) => {
            setInput(event.target.value);
            setFailure("");
          }} />
        <button className="button" type="submit" disabled={loading || !input}>定位</button>
      </form>
      {failure && <p className="inline-error" role="alert">{failure}</p>}
      {loading && <p className="muted" role="status">正在读取文件夹</p>}
      {folder && <div className="export-folders" key={folder.path} aria-busy={loading}>
        {folder.items.map(({ path, label }) => <button key={path} type="button" className="button export-folder"
          title={label} disabled={loading} onClick={() => void browse(path)}>
          <Folder size={15} /><span>{label}</span><ChevronRight size={13} />
        </button>)}
        {!folder.items.length && <p className="muted">此目录没有子文件夹</p>}
        {folder.next !== null && <button type="button" className="text-button" disabled={loading}
          onClick={() => void browse(folder.path, folder.next ?? 0)}>加载更多</button>}
      </div>}
      <div className="dialog-footer">
        <button type="button" className="text-button use-default-directory" title={defaultDirectory}
          onClick={() => choose(defaultDirectory)}>使用默认目录</button>
        <button type="button" className="button" onClick={close}>取消</button>
        <button type="button" className="button primary" disabled={loading || selected === null}
          onClick={() => { if (selected !== null) choose(selected); }}>选择此目录</button>
      </div>
    </div>
  </Dialog>;
}

export function ExportDialog({ config, directory, project, fields, defaultVersion, close, submit, jobs, cancel }: {
  config: Configuration; directory: string; project: Project; fields: FieldSpec[]; defaultVersion: Version;
  close: () => void; submit: (options: ExportOptions) => Promise<void>; jobs: ExportJob[];
  cancel: (job: ExportJob) => void;
}) {
  const [name, setName] = useState("episode-" + project.episode + "-edit-" + project.revision);
  const [version, setVersion] = useState(defaultVersion);
  const [training, setTraining] = useState<ExportOptions["training"]>("mask");
  const [history, setHistory] = useState("0");
  const [actions, setActions] = useState("0");
  const [smoothingAction, setSmoothingAction] = useState<ExportOptions["smoothing_actions"] | "">("");
  const [stateField, setStateField] = useState("observation.state");
  const [submitting, setSubmitting] = useState(false);
  const [failure, setFailure] = useState("");
  const hasSmoothing = project.seams.some((item) => item.smoothing?.enabled);
  const needsField = smoothingAction === "next_state" || smoothingAction === "delta_state";
  async function apply(event: FormEvent) {
    event.preventDefault();
    setFailure("");
    setSubmitting(true);
    try {
      await submit({ name, version, training, history_offsets: parseOffsets(history), action_offsets: parseOffsets(actions),
        ...(hasSmoothing && smoothingAction ? { smoothing_actions: smoothingAction } : {}),
        ...(hasSmoothing && needsField ? { smoothing_state_field: stateField.trim() } : {}),
      });
    } catch (error) { setFailure(errorText(error)); }
    finally { setSubmitting(false); }
  }
  return <Dialog title="导出 LeRobot 数据集" close={close}>
    <form className="dialog-form" onSubmit={apply}>
      <div className="export-directory-path"><small className="muted">导出目录</small><code>{directory}</code></div>
      <label>输出名称<input required value={name} onChange={(event) => setName(event.target.value)} /></label>
      <div className="form-row">
        <label>导出格式<select value={version} onChange={(event) => setVersion(event.target.value as Version)}>
          <option>v2.1</option><option>v3.0</option>
        </select></label>
        <label>训练端点策略<select value={training}
          onChange={(event) => setTraining(event.target.value as ExportOptions["training"])}>
          <option value="mask">生成有效起点索引</option>
          <option value="standard" disabled={hasSmoothing && smoothingAction === "mask"}>要求所有动作可直接使用</option>
        </select></label>
      </div>
      {hasSmoothing && <>
        <label>合成过渡的动作语义<select required value={smoothingAction} onChange={(event) => {
          const mode = event.target.value as ExportOptions["smoothing_actions"] | "";
          setSmoothingAction(mode);
          if (mode === "mask") setTraining("mask");
        }}>
          <option value="" disabled>选择数据集 action 的含义</option>
          <option value="absolute">绝对目标 · 平滑插值两端动作</option>
          <option value="next_state">下一帧目标 · 读取下一帧状态</option>
          <option value="delta_state">状态增量 · 下一帧减当前帧</option>
          <option value="mask">语义未知 · 保留合成帧并屏蔽过渡动作</option>
        </select></label>
        {needsField && <label>与 action 同分量、同顺序、同单位的状态字段
          <input required value={stateField} list="smoothing-action-fields"
            onChange={(event) => setStateField(event.target.value)} />
          <datalist id="smoothing-action-fields">{fields.filter((field) => field.name.startsWith("observation."))
            .map((field) => <option key={field.name} value={field.name} />)}</datalist>
        </label>}
      </>}
      <div className="form-row">
        <label>历史观测帧偏移<input required value={history} onChange={(event) => setHistory(event.target.value)} /></label>
        <label>动作帧偏移<input required value={actions} onChange={(event) => setActions(event.target.value)} /></label>
      </div>
      <small className="muted">{config.officialReaders.includes(version)
        ? "已配置该版本的 LeRobot 官方读取器，将在写出后回读" : "该版本的官方读取器尚未配置"}</small>
      {failure && <p className="inline-error" role="alert">{failure}</p>}
      <div className="dialog-footer"><span className="muted">{project.length} 帧 · 修订 {project.revision}</span>
        <button className="button primary" type="submit" disabled={submitting || !project.length ||
          hasSmoothing && (!smoothingAction || needsField && !stateField.trim())}>
          {submitting ? <LoaderCircle className="spin" size={15} /> : <Download size={15} />}另存为数据集
        </button>
      </div>
      {jobs.slice(0, 4).map((job) => <JobSummary key={job.id} job={job} cancel={() => cancel(job)} />)}
    </form>
  </Dialog>;
}
