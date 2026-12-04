// SPDX-License-Identifier: Apache-2.0
import { useEffect, useState } from "react";
import { AlertCircle, ArrowUpRight, Database, Film, FolderOpen } from "lucide-react";
import { datasetPath, errorText, isAbort, request } from "./api";
import { IssuesDialog } from "./Dialogs";
import type { Dataset, EpisodeSummary, Page } from "./types";

export function DatasetOverview({ selected, onOpen, revision }: {
  selected: Dataset | null; onOpen: (episode: EpisodeSummary) => void; revision: number;
}) {
  const [dataset, setDataset] = useState<Dataset | null>(null);
  const [page, setPage] = useState<Page<EpisodeSummary> | null>(null);
  const [offset, setOffset] = useState(0);
  const [onlyIssues, setOnlyIssues] = useState(false);
  const [failure, setFailure] = useState("");
  const [detail, setDetail] = useState<EpisodeSummary | null>(null);
  const id = selected?.id;
  useEffect(() => {
    setOffset(0);
    setOnlyIssues(false);
    setPage(null);
    setFailure("");
  }, [id]);
  useEffect(() => {
    if (!id) return;
    const controller = new AbortController();
    const options = { signal: controller.signal };
    void request<Dataset>(datasetPath(id), options).then(setDataset, (error) => {
      if (!isAbort(error)) setFailure(errorText(error));
    });
    const params = "?offset=" + offset + "&limit=60&issues=" + onlyIssues;
    void request<Page<EpisodeSummary>>(datasetPath(id) + "/episodes" + params, options).then(setPage, (error) => {
      if (!isAbort(error)) setFailure(errorText(error));
    });
    return () => controller.abort();
  }, [id, offset, onlyIssues, revision]);

  if (!selected) return <main className="workspace-empty">
    <div className="empty-symbol"><FolderOpen size={30} /></div>
    <h1>打开一条示教</h1>
    <p>在左侧打开文件夹，再选择 LeRobot 数据集或 episode。</p>
  </main>;
  const current = dataset?.id === selected.id ? dataset : selected;
  const issues = current.state === "unsupported" ? "版本未支持" :
    current.state === "broken" || current.decodeCount > 0 ? "有异常" : "结构通过";
  return <main className="dataset-overview" aria-label="数据集详情">
    <div className="dataset-header">
      <div className="dataset-symbol"><Database size={26} /></div>
      <div><div className="dataset-path">{current.path || current.label}</div>
        <h1>{current.label} <span className="version-tag">{current.version || "格式未知"}</span></h1></div>
    </div>
    <dl className="dataset-facts">
      <div><dt>示教</dt><dd>{current.count.toLocaleString()}</dd></div>
      <div><dt>相机</dt><dd>{current.imageKeys.length + current.videoKeys.length}</dd></div>
      <div><dt>帧率</dt><dd>{current.fps ?? "—"}</dd></div>
      <div><dt>目录状态</dt><dd className={issues !== "结构通过" ? "inline-warning" : ""}>{issues}</dd></div>
    </dl>
    {failure && <p className="inline-error" role="alert">{failure}</p>}
    {current.issues.length > 0 && <div className="dataset-alerts">
      {current.issues.map((item, index) => <div key={index}><AlertCircle size={14} /><span>{item}</span></div>)}
    </div>}
    <div className="episode-table-heading">
      <h2>示教</h2>
      <label className="checkbox-row"><input type="checkbox" checked={onlyIssues} onChange={(event) => {
        setOffset(0); setOnlyIssues(event.target.checked);
      }} />只显示异常</label>
    </div>
    <div className="episode-table">
      <table>
        <thead><tr><th>Episode</th><th>任务</th><th>帧数</th><th>状态</th><th aria-label="打开" /></tr></thead>
        <tbody>{page?.items.map((item) => <tr key={item.index}>
          <td><Film size={14} /><button type="button" className="text-button" onClick={() => onOpen(item)}>
            {String(item.index).padStart(4, "0")}
          </button></td>
          <td className="table-task" title={item.tasks.join(" · ")}>{item.tasks.join(" · ") || "—"}</td>
          <td>{item.length.toLocaleString()}</td>
          <td>{item.issues.length || item.decodeIssue
            ? <button type="button" className="issue-label text-button" onClick={() => setDetail(item)}><AlertCircle size={13} />异常详情</button>
            : <span className="muted">结构通过</span>}</td>
          <td><button type="button" className="icon-button" aria-label={"打开 episode " + item.index}
            title="打开剪辑" onClick={() => onOpen(item)}><ArrowUpRight size={15} /></button></td>
        </tr>)}</tbody>
      </table>
      {!page?.items.length && <p className="table-empty">{page ? onlyIssues ? "没有已记录异常的示教" : "没有可列出的示教" : "正在加载"}</p>}
    </div>
    <div className="pagination"><span>{page?.items.length ? (offset + 1) + "–" + (offset + page.items.length) : "0"}</span>
      <button className="button" type="button" disabled={offset === 0} onClick={() => setOffset((value) => Math.max(0, value - 60))}>上一页</button>
      <button className="button" type="button" disabled={page?.next == null} onClick={() => page?.next != null && setOffset(page.next)}>下一页</button>
    </div>
    {detail && <IssuesDialog episode={detail} close={() => setDetail(null)} />}
  </main>;
}
