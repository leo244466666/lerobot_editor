// SPDX-License-Identifier: Apache-2.0
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { DragEvent, KeyboardEvent, UIEvent } from "react";
import { AlertCircle, ArrowUp, ChevronDown, ChevronRight, Database, Film, Folder, FolderOpen, Plus, RefreshCw, Search } from "lucide-react";
import { datasetPath, errorText, isAbort, post, request, rootPath } from "./api";
import type { Dataset, DirectoryItem, EpisodeSummary, FolderPage, Page, Root, SearchItem } from "./types";

export const EPISODE_MIME = "application/x-lerobot-episode";

type Node =
  | { kind: "workspace"; path: string; label: string }
  | { kind: "folder"; path: string; label: string }
  | { kind: "dataset"; dataset: Dataset }
  | { kind: "episode"; episode: EpisodeSummary; pathLabel?: string };
type Branch = Page<Node> & { directory?: Pick<FolderPage, "path" | "parent"> };
type Target = { id: string; endpoint: string; kind: "workspace" | "folder" | "episodes" | "search" };
type Row =
  | { key: string; depth: number; node: Node; target?: Target }
  | { key: string; depth: number; more: number; target: Target };

interface Props {
  initialRoot: Root | null;
  workspace: string;
  datasetId: string | null;
  current: EpisodeSummary | null;
  canInsert: boolean;
  issueRevision: number;
  onDataset: (dataset: Dataset) => void;
  onEpisode: (episode: EpisodeSummary) => void;
  onInsert: (episode: EpisodeSummary) => void;
}

const ITEM_HEIGHT = 35;
function itemKey(node: Node) {
  if (node.kind === "workspace") return "workspace:" + node.path;
  if (node.kind === "folder") return "folder:" + node.path;
  if (node.kind === "dataset") return "dataset:" + node.dataset.id;
  return "episode:" + node.episode.dataset + ":" + node.episode.index;
}

function workspaceFolder(path: string, id = "workspace/" + encodeURIComponent(path)): Target {
  return {
    id,
    kind: "workspace",
    endpoint: "/workspace/folders?" + new URLSearchParams({ parent: path }),
  };
}

function dragEpisode(event: DragEvent, episode: EpisodeSummary) {
  event.dataTransfer.setData(EPISODE_MIME, JSON.stringify(episode));
  event.dataTransfer.effectAllowed = "copy";
}

export function Catalog({
  initialRoot, workspace, datasetId, current, canInsert, issueRevision, onDataset, onEpisode, onInsert,
}: Props) {
  const [selection, setSelection] = useState(initialRoot);
  const [browsingFolders, setBrowsingFolders] = useState(!initialRoot);
  const [pickerPath, setPickerPath] = useState(initialRoot?.path ?? workspace);
  const [pathInput, setPathInput] = useState(pickerPath);
  const [locatingFolder, setLocatingFolder] = useState(false);
  const [openingFolder, setOpeningFolder] = useState(false);
  const [branches, setBranches] = useState<Record<string, Branch>>({});
  const [expanded, setExpanded] = useState<Set<string>>(() => new Set());
  const [query, setQuery] = useState("");
  const [scroll, setScroll] = useState(0);
  const [height, setHeight] = useState(560);
  const [focus, setFocus] = useState(-1);
  const [failure, setFailure] = useState("");
  const treeRef = useRef<HTMLDivElement>(null);
  const pending = useRef(new Map<string, AbortController>());
  const targets = useRef(new Map<string, Target>());
  const loadedPages = useRef(new Map<string, number>());
  const rootId = selection?.id ?? "";
  const scan = selection?.scan;
  const scanning = scan?.state === "running";
  const changingFolder = locatingFolder || openingFolder;
  const searching = Boolean(query.trim());
  const picker = useMemo(() => workspaceFolder(pickerPath), [pickerPath]);
  const folder = useCallback((path: string): Target => ({
    id: rootId + "/dir/" + path,
    kind: "folder",
    endpoint: rootPath(rootId) + "/tree?" + new URLSearchParams({ parent: path }),
  }), [rootId]);
  const episodeBranch = useCallback((id: string): Target => ({
    id: rootId + "/episodes/" + id,
    kind: "episodes",
    endpoint: datasetPath(id) + "/episodes",
  }), [rootId]);
  const searchBranch = useMemo<Target>(() => ({
    id: rootId + "/search/" + query.trim(),
    kind: "search",
    endpoint: rootPath(rootId) + "/find?" + new URLSearchParams({ q: query.trim() }),
  }), [rootId, query]);

  const load = useCallback(async (target: Target, offset = 0, refresh = false) => {
    pending.current.get(target.id)?.abort();
    const controller = new AbortController();
    pending.current.set(target.id, controller);
    targets.current.set(target.id, target);
    setFailure("");
    async function one(start: number): Promise<Branch> {
      const path = target.endpoint + (target.endpoint.includes("?") ? "&" : "?") + "offset=" + start;
      const options = { signal: controller.signal };
      if (target.kind === "workspace") {
        const data = await request<FolderPage>(path, options);
        return {
          next: data.next,
          items: data.items.map((item) => ({ kind: "workspace", ...item })),
          directory: { path: data.path, parent: data.parent },
        };
      }
      if (target.kind === "search") {
        const data = await request<Page<SearchItem>>(path, options);
        return {
          next: data.next,
          items: data.items.map((item) => item.kind === "dataset"
            ? { kind: "dataset", dataset: item.item }
            : { kind: "episode", episode: item.item, pathLabel: item.path || item.label }),
        };
      }
      if (target.kind === "episodes") {
        const data = await request<Page<EpisodeSummary>>(path, options);
        return { next: data.next, items: data.items.map((episode) => ({ kind: "episode", episode })) };
      }
      const data = await request<Page<DirectoryItem>>(path, options);
      return {
        next: data.next,
        items: data.items.map((item) => item.dataset
          ? { kind: "dataset", dataset: item.dataset }
          : { kind: "folder", path: item.path, label: item.label }),
      };
    }
    try {
      let result = await one(offset);
      const seen = loadedPages.current.get(target.id) ?? 1;
      if (refresh) {
        for (let page = 1; page < seen && result.next !== null; page += 1) {
          const more = await one(result.next);
          result = { ...result, next: more.next, items: [...result.items, ...more.items] };
        }
      }
      if (!controller.signal.aborted) {
        if (!refresh) loadedPages.current.set(target.id, offset ? seen + 1 : 1);
        setBranches((existing) => ({ ...existing, [target.id]: {
          ...result,
          items: offset ? [...(existing[target.id]?.items ?? []), ...result.items] : result.items,
        } }));
        return result;
      }
    } catch (error) {
      if (!controller.signal.aborted && !isAbort(error)) setFailure(errorText(error));
    } finally {
      if (pending.current.get(target.id) === controller) pending.current.delete(target.id);
    }
  }, []);

  const refresh = useCallback(() => {
    if (!rootId && !browsingFolders) return;
    void load(browsingFolders ? picker : folder(""), 0, true);
    for (const id of expanded) {
      const target = targets.current.get(id);
      if (target && id.startsWith((browsingFolders ? picker.id : rootId) + "/")) {
        void load(target, 0, true);
      }
    }
    if (!browsingFolders && searching) void load(searchBranch, 0, true);
  }, [browsingFolders, expanded, folder, load, picker, rootId, searchBranch, searching]);
  const refreshRef = useRef(refresh);
  useEffect(() => { refreshRef.current = refresh; }, [refresh]);

  const startScan = useCallback(async (id: string) => {
    if (!id) return;
    try {
      const scan = await post<Root["scan"]>(rootPath(id) + "/scan");
      setSelection((current) => current?.id === id ? { ...current, scan } : current);
    } catch (error) {
      setFailure(errorText(error));
    }
  }, []);

  useEffect(() => {
    if (browsingFolders) {
      if (!loadedPages.current.has(picker.id)) void load(picker);
      return;
    }
    if (rootId) void load(folder(""));
  }, [browsingFolders, rootId, folder, load, picker]);

  useEffect(() => {
    if (!browsingFolders && scan?.state === "idle") void startScan(rootId);
  }, [browsingFolders, rootId, scan?.state, startScan]);

  useEffect(() => {
    if (browsingFolders || !scanning) return;
    const controller = new AbortController();
    let timeout = 0;
    const poll = async () => {
      try {
        const next = await request<Root>(rootPath(rootId), { signal: controller.signal });
        if (controller.signal.aborted) return;
        setSelection((current) => current?.id === next.id ? next : current);
        if (next.scan.state !== "running") refreshRef.current();
        else {
          void load(folder(""), 0, true);
          timeout = window.setTimeout(poll, 1200);
        }
      } catch (error) {
        if (!controller.signal.aborted) setFailure(errorText(error));
      }
    };
    timeout = window.setTimeout(poll, 800);
    return () => { controller.abort(); clearTimeout(timeout); };
  }, [scanning, browsingFolders, rootId, folder, load]);

  useEffect(() => {
    if (issueRevision && !browsingFolders) refreshRef.current();
  }, [issueRevision, browsingFolders]);

  useEffect(() => {
    if (browsingFolders || !searching) return;
    const timer = window.setTimeout(() => void load(searchBranch), 180);
    return () => {
      clearTimeout(timer);
      pending.current.get(searchBranch.id)?.abort();
    };
  }, [browsingFolders, searching, searchBranch, load]);

  useEffect(() => {
    if (!treeRef.current) return;
    const observer = new ResizeObserver(([entry]) => setHeight(entry.contentRect.height));
    observer.observe(treeRef.current);
    return () => observer.disconnect();
  }, []);

  const rows = useMemo(() => {
    const result: Row[] = [];
    const append = (target: Target, depth: number) => {
      const branch = branches[target.id];
      for (const node of branch?.items ?? []) {
        const children = node.kind === "workspace" ? workspaceFolder(node.path, target.id + "/" + encodeURIComponent(node.label))
          : node.kind === "folder" ? folder(node.path)
          : node.kind === "dataset" && node.dataset.count ? episodeBranch(node.dataset.id) : undefined;
        const key = target.id + "/" + itemKey(node);
        result.push({ key, depth, node, target: children });
        if (children && expanded.has(children.id)) append(children, depth + 1);
      }
      if (branch?.next !== null && branch?.next !== undefined) {
        result.push({ key: target.id + "/more", depth, target, more: branch.next });
      }
    };
    append(browsingFolders ? picker : searching ? searchBranch : folder(""), 0);
    return result;
  }, [branches, browsingFolders, expanded, folder, episodeBranch, picker, searchBranch, searching]);

  function resetTreePosition() {
    setFocus(-1);
    setScroll(0);
    treeRef.current?.scrollTo(0, 0);
  }

  async function locateFolder(path: string) {
    if (!path || changingFolder) return;
    setLocatingFolder(true);
    try {
      const branch = await load(workspaceFolder(path));
      if (branch?.directory) {
        setPickerPath(path);
        setPathInput(branch.directory.path);
        resetTreePosition();
      }
    } finally {
      setLocatingFolder(false);
    }
  }

  async function openFolder(path: string) {
    if (!path || changingFolder) return;
    setOpeningFolder(true);
    setFailure("");
    try {
      const root = await post<Root>("/roots/open", { path });
      setSelection(root);
      setPickerPath(root.path);
      setPathInput(root.path);
      setBrowsingFolders(false);
      setQuery("");
      resetTreePosition();
    } catch (error) {
      setFailure(errorText(error));
    } finally {
      setOpeningFolder(false);
    }
  }

  function toggle(target: Target, open = !expanded.has(target.id)) {
    if (target.kind === "workspace" && changingFolder) return;
    setExpanded((previous) => {
      const next = new Set(previous);
      if (open) next.add(target.id);
      else next.delete(target.id);
      return next;
    });
    if (open && !branches[target.id] && !pending.current.has(target.id)) void load(target);
  }

  function activate(row: Row) {
    if (browsingFolders && changingFolder) return;
    if ("more" in row) void load(row.target, row.more);
    else if (row.node.kind === "workspace") {
      setFailure("");
      setPathInput(row.node.path);
      if (row.target) toggle(row.target, true);
    } else if (row.node.kind === "episode") onEpisode(row.node.episode);
    else if (row.node.kind === "dataset") {
      onDataset(row.node.dataset);
      if (row.target) toggle(row.target, true);
    } else if (row.target) toggle(row.target);
  }

  function keyboard(event: KeyboardEvent<HTMLDivElement>) {
    const row = rows[focus];
    if (event.key === "ArrowUp" || event.key === "ArrowDown") {
      event.preventDefault();
      const index = Math.max(0, Math.min(rows.length - 1, focus + (event.key === "ArrowDown" ? 1 : -1)));
      setFocus(index);
      const top = index * ITEM_HEIGHT;
      if (top < scroll) treeRef.current?.scrollTo({ top });
      if (top + ITEM_HEIGHT > scroll + height) treeRef.current?.scrollTo({ top: top + ITEM_HEIGHT - height });
    } else if (row && (event.key === "Enter" || event.key === "ArrowLeft" || event.key === "ArrowRight")) {
      event.preventDefault();
      if (event.key === "Enter") activate(row);
      else if ("node" in row && row.target) toggle(row.target, event.key === "ArrowRight");
    }
  }

  const start = Math.max(0, Math.floor(scroll / ITEM_HEIGHT) - 6);
  const visible = rows.slice(start, Math.ceil((scroll + height) / ITEM_HEIGHT) + 6);
  const list = branches[browsingFolders ? picker.id : searching ? searchBranch.id : folder("").id];
  const shownPath = browsingFolders ? list?.directory?.path ?? pickerPath : selection?.path;
  const parentPath = list?.directory?.parent;
  return <aside className="catalog panel">
    <div className="panel-heading">
      <h2>{browsingFolders ? "选择文件夹" : "数据目录"}</h2>
      <button className="icon-button" type="button" onClick={() => browsingFolders ? refresh() : void startScan(rootId)}
        title={browsingFolders ? "刷新文件夹" : "刷新数据目录"} aria-label={browsingFolders ? "刷新文件夹" : "刷新数据目录"}
        disabled={changingFolder || (!browsingFolders && (!rootId || scanning))}>
        <RefreshCw size={15} className={!browsingFolders && scanning ? "spin" : ""} />
      </button>
    </div>
    <div className="catalog-controls">
      {rootId && <button type="button" className="button catalog-open-folder" disabled={changingFolder}
        onClick={() => { setFailure(""); setBrowsingFolders(!browsingFolders); resetTreePosition(); }}>
        <FolderOpen size={15} />{browsingFolders ? "返回数据目录" : "更换文件夹"}
      </button>}
      {browsingFolders ? <>
        <form className="catalog-folder-nav" onSubmit={(event) => {
          event.preventDefault();
          void locateFolder(pathInput);
        }}>
          <button type="button" className="button catalog-folder-up" title="上一级" aria-label="上一级"
            disabled={changingFolder || !parentPath} onClick={() => parentPath && void locateFolder(parentPath)}>
            <ArrowUp size={15} />
          </button>
          <input aria-label="文件夹路径" title={pathInput} placeholder="输入文件夹路径" value={pathInput}
            spellCheck={false} autoComplete="off" disabled={changingFolder} onChange={(event) => {
              setFailure("");
              setPathInput(event.target.value);
            }} />
          <button type="submit" className="button" disabled={changingFolder || !pathInput}>定位</button>
        </form>
        <button type="button" className="button primary catalog-open-folder" disabled={changingFolder || !pathInput}
          onClick={() => void openFolder(pathInput)}>
          <FolderOpen size={15} />{openingFolder ? "正在打开文件夹" : "打开此文件夹"}
        </button>
      </> : <label className="search-box"><Search size={15} />
        <input placeholder="找数据集或 episode 编号" value={query} onChange={(event) => {
          setQuery(event.target.value); resetTreePosition();
        }} />
      </label>}
      {failure && <p className="inline-error" role="alert">{failure}</p>}
      {!browsingFolders && scan?.issues?.length ? <p className="inline-warning" title={scan.issues.join("\n")}>{scan.issues[0]}</p> : null}
    </div>
    <div ref={treeRef} className="tree-scroll" tabIndex={0} role="tree"
      aria-label={browsingFolders ? "服务器文件夹" : "LeRobot 数据目录"}
      aria-busy={browsingFolders && locatingFolder}
      onKeyDown={keyboard} onScroll={(event: UIEvent<HTMLDivElement>) => setScroll(event.currentTarget.scrollTop)}>
      {!rows.length && <p className="tree-empty">
        {failure ? "可重新选择文件夹"
          : browsingFolders ? list ? "此目录没有子文件夹" : "正在读取文件夹"
          : searching ? list ? "没有匹配结果" : "正在搜索" : scanning ? "正在索引数据目录"
          : list ? "此目录没有识别到 LeRobot 数据集" : "正在加载目录"}
      </p>}
      <div className="tree-space" style={{ height: rows.length * ITEM_HEIGHT }}>
        {visible.map((row, i) => {
          const index = start + i;
          const style = { top: index * ITEM_HEIGHT, paddingLeft: 6 + Math.min(row.depth, 9) * 13, height: ITEM_HEIGHT };
          if ("more" in row) {
            return <div className="tree-item tree-more" style={style} key={row.key}>
              <button type="button" onClick={() => activate(row)}>加载更多</button>
            </div>;
          }
          const { node, target } = row;
          const isOpen = Boolean(target && expanded.has(target.id));
          const chosen = node.kind === "workspace" ? pathInput === node.path
            : node.kind === "episode" ? current?.dataset === node.episode.dataset && current?.index === node.episode.index
            : node.kind === "dataset" && !current && datasetId === node.dataset.id;
          const issue = node.kind === "dataset" ? node.dataset.state !== "ok" || node.dataset.decodeCount > 0
            : node.kind === "episode" && (node.episode.issues.length > 0 || node.episode.decodeIssue);
          const label = node.kind === "folder" || node.kind === "workspace" ? node.label : node.kind === "dataset" ? node.dataset.label
            : (node.pathLabel ? node.pathLabel + " / " : "") + "Episode " + String(node.episode.index).padStart(4, "0");
          return <div key={row.key} role="treeitem" aria-level={row.depth + 1} aria-expanded={target ? isOpen : undefined}
            aria-selected={Boolean(chosen)} style={style} className={"tree-item" + (chosen ? " selected" : "") + (focus === index ? " keyboard" : "")}
            draggable={canInsert && node.kind === "episode"}
            onDragStart={node.kind === "episode" ? (event) => dragEpisode(event, node.episode) : undefined}>
            <button type="button" className="tree-toggle" tabIndex={-1} disabled={!target || (node.kind === "workspace" && changingFolder)}
              aria-label={isOpen ? "收起" : "展开"} onClick={() => target && toggle(target)}>
              {target && (isOpen ? <ChevronDown size={14} /> : <ChevronRight size={14} />)}
            </button>
            <button type="button" className="tree-label" tabIndex={-1} title={node.kind === "workspace" ? node.path : label}
              disabled={node.kind === "workspace" && changingFolder} onClick={() => { setFocus(index); activate(row); }}
              onDoubleClick={node.kind === "workspace" ? () => void locateFolder(node.path) : undefined}>
              {node.kind === "folder" || node.kind === "workspace" ? isOpen ? <FolderOpen size={15} /> : <Folder size={15} />
                : node.kind === "dataset" ? <Database size={15} /> : <Film size={14} />}
              <span>{label}</span>
            </button>
            {node.kind === "dataset" && <small className={"version-tag" + (issue ? " with-issue" : "")}>
              {node.dataset.version || "异常"}
            </small>}
            {issue && <span className="tree-issue" title={node.kind === "dataset" ?
              node.dataset.state === "unsupported" ? "版本未支持" : "有格式或解码异常"
              : "有格式或解码异常"}><AlertCircle size={13} /></span>}
            {node.kind === "episode" && canInsert && <button type="button" className="tree-add" tabIndex={-1}
              title="加入当前时间轴" aria-label="加入当前时间轴" onClick={() => onInsert(node.episode)}><Plus size={15} /></button>}
          </div>;
        })}
      </div>
    </div>
    <div className="catalog-footer" title={shownPath}>
      {!browsingFolders && scan?.state === "running" ? "已发现 " + scan.datasets + " 个数据集" : shownPath ?? "数据根目录"}
    </div>
  </aside>;
}
