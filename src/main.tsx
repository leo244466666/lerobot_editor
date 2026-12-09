// SPDX-License-Identifier: Apache-2.0
import { useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import { AlertCircle, CircuitBoard, LoaderCircle } from "lucide-react";
import { datasetPath, errorText, isAbort, post, request } from "./api";
import { Catalog } from "./Catalog";
import { DatasetOverview } from "./DatasetOverview";
import { Editor } from "./Editor";
import type { InsertRequest } from "./Editor";
import type { Configuration, Dataset, EpisodeSummary, Project } from "./types";
import "./style.css";

type Opened = { dataset: Dataset; episode: EpisodeSummary; project: Project };

function App() {
  const [config, setConfig] = useState<Configuration | null>(null);
  const [selected, setSelected] = useState<Dataset | null>(null);
  const [opened, setOpened] = useState<Opened | null>(null);
  const [insertion, setInsertion] = useState<InsertRequest | null>(null);
  const [outputDirectory, setOutputDirectory] = useState<string | null>(null);
  const [issueRevision, setIssueRevision] = useState(0);
  const [loading, setLoading] = useState(false);
  const [failure, setFailure] = useState("");
  const active = useRef<AbortController | null>(null);
  useEffect(() => {
    const controller = new AbortController();
    void request<Configuration>("/config", { signal: controller.signal }).then(setConfig, (error) => {
      if (!isAbort(error)) setFailure(errorText(error));
    });
    return () => { controller.abort(); active.current?.abort(); };
  }, []);

  function showDataset(dataset: Dataset) {
    active.current?.abort();
    setLoading(false);
    setFailure("");
    setSelected(dataset);
    setOpened(null);
    setInsertion(null);
  }

  async function showEpisode(episode: EpisodeSummary) {
    if (opened?.episode.dataset === episode.dataset && opened.episode.index === episode.index) return;
    active.current?.abort();
    const controller = new AbortController();
    active.current = controller;
    setLoading(true);
    setFailure("");
    setInsertion(null);
    try {
      const [project, dataset] = await Promise.all([
        post<Project>("/projects/open", { dataset: episode.dataset, episode: episode.index }, controller.signal),
        request<Dataset>(datasetPath(episode.dataset), { signal: controller.signal }),
      ]);
      if (!controller.signal.aborted) {
        setSelected(dataset);
        setOpened({ project, dataset, episode });
      }
    } catch (error) {
      if (!controller.signal.aborted) setFailure(errorText(error));
    } finally {
      if (active.current === controller) setLoading(false);
    }
  }

  return <div className="workbench">
    <header className="app-header">
      <div className="brand-symbol"><CircuitBoard size={20} /></div>
      <span className="brand">LeRobot Viewer</span>
    </header>
    {failure && <div className="app-error" role="alert"><AlertCircle size={16} /><span>{failure}</span>
      {config && <button className="text-button" type="button" onClick={() => setFailure("")}>关闭</button>}
    </div>}
    <div className="workspace">
      {config && <Catalog initialRoot={config.initialRoot} workspace={config.workspace}
        datasetId={selected?.id ?? null}
        current={opened?.episode ?? null} canInsert={Boolean(opened)} issueRevision={issueRevision}
        onDataset={showDataset} onEpisode={(episode) => void showEpisode(episode)} onInsert={(episode) => setInsertion({ episode })} />}
      {!config ? <main className="workspace-empty"><div className="empty-symbol">
        {failure ? <AlertCircle size={26} /> : <LoaderCircle size={26} className="spin" />}
      </div><h1>{failure ? "连接本地工作台失败" : "正在连接本地工作台"}</h1></main>
        : opened ? <Editor key={opened.project.id} config={config} project={opened.project} episode={opened.episode}
          dataset={opened.dataset} insertion={insertion} onInsert={setInsertion}
          outputDirectory={outputDirectory} onOutputDirectory={setOutputDirectory}
          onProject={(project) => setOpened((value) => value?.project.id === project.id ? { ...value, project } : value)}
          onDataset={() => showDataset(opened.dataset)} onIssueFound={() => setIssueRevision((value) => value + 1)} />
          : <DatasetOverview selected={selected} onOpen={(episode) => void showEpisode(episode)} revision={issueRevision} />}
      {loading && <div className="workspace-loading" role="status"><LoaderCircle size={15} className="spin" />正在打开示教</div>}
    </div>
  </div>;
}

createRoot(document.getElementById("root")!).render(<App />);
