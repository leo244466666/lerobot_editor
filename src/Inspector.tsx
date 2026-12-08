// SPDX-License-Identifier: Apache-2.0
import { useEffect, useState } from "react";
import { AlertTriangle, ChevronRight, PencilLine, RotateCcw } from "lucide-react";
import type { Edit, FieldSpec, Frame, Json, Scalar } from "./types";

const groups: { key: string; title: string }[] = [
  { key: "state", title: "观测状态" }, { key: "action", title: "控制动作" },
  { key: "pose", title: "位姿" }, { key: "gripper", title: "夹爪" }, { key: "other", title: "其他字段" },
];

function flatten(value: Json): Scalar[] | null {
  if (Array.isArray(value)) {
    const items: Scalar[] = [];
    for (const element of value) {
      const flat = flatten(element);
      if (!flat) return null;
      items.push(...flat);
    }
    return items;
  }
  return typeof value === "object" && value !== null ? null : [value as Scalar];
}

function format(value: Scalar): string {
  if (value === null) return "—";
  if (typeof value === "number" && !Number.isInteger(value)) return Number(value.toPrecision(7)).toString();
  return String(value);
}

interface FieldProps {
  frame: Frame;
  spec: FieldSpec;
  readOnly: boolean;
  edit: (operation: Edit) => void;
}

function Field({ frame, spec, readOnly, edit }: FieldProps) {
  const [expanded, setExpanded] = useState(false);
  const [draft, setDraft] = useState<string[] | null>(null);
  const [error, setError] = useState("");
  const entry = frame.fields[spec.name];
  const raw = entry && flatten(entry.raw);
  const current = entry && flatten(entry.value);
  const awaiting = Boolean(!entry || entry.value === null || current?.some((value) => value === null));
  const integer = /^(u?int)/.test(spec.type);
  const boolean = spec.type === "bool";
  useEffect(() => { setDraft(null); setError(""); }, [frame.frame, frame.clip, entry?.value, readOnly]);
  if (!entry) return null;

  function submit() {
    if (!draft) return;
    const values = [];
    for (const text of draft) {
      if (boolean) values.push(text === "true");
      else if (integer) {
        if (!/^-?\d+$/.test(text.trim())) { setError("请输入整数"); return; }
        values.push(text.trim());
      } else {
        if (!text.trim() || !Number.isFinite(Number(text))) { setError("请输入有限数值"); return; }
        values.push(Number(text));
      }
    }
    setError("");
    edit({ kind: "setField", frame: frame.frame, field: spec.name, values });
    setDraft(null);
  }

  function update(index: number, value: string) {
    setDraft((previous) => previous?.map((item, i) => i === index ? value : item) ?? null);
  }

  const canEdit = spec.editable && !awaiting && current !== null && !readOnly;
  return <div className={"field-block" + (entry.changed ? " changed" : "")}>
    <button type="button" className="field-title" onClick={() => setExpanded((value) => !value)} aria-expanded={expanded}>
      <ChevronRight size={13} className={expanded ? "expanded" : ""} />
      <code title={spec.name}>{spec.name}</code>
      <small>{entry.changed ? "已修订" : spec.shape.length ? spec.shape.join(" × ") : spec.type}</small>
    </button>
    {expanded && <div className="field-content">
      {spec.coordinate && <div className="field-note">坐标系 {spec.coordinate}</div>}
      {current && current.length <= 2048 ?
        <div className="field-table">
          <div className="field-row field-head"><span>分量</span><span>原值</span><span>当前值</span></div>
          {current.map((value, index) => <div className="field-row" key={index}>
            <span className="field-axis" title={spec.dimensions[index]?.name ?? String(index)}>
              {spec.dimensions[index]?.name ?? String(index)}
              {spec.dimensions[index]?.unit && <small>{spec.dimensions[index].unit}</small>}
            </span>
            <code title={String(raw?.[index] ?? "—")}>{format(raw?.[index] ?? null)}</code>
            {draft ? boolean
              ? <select aria-label={spec.name + " " + index} value={draft[index]} onChange={(event) => update(index, event.target.value)}>
                <option value="true">true</option><option value="false">false</option>
              </select>
              : <input aria-label={spec.name + " " + index} inputMode={integer ? "numeric" : "decimal"} value={draft[index]}
                onChange={(event) => update(index, event.target.value)} onKeyDown={(event) => {
                  if (event.key === "Enter") submit();
                  if (event.key === "Escape") setDraft(null);
                }} />
              : <code title={String(value ?? "—")} className={raw?.[index] !== value ? "delta" : ""}>{format(value)}</code>}
          </div>)}
        </div> : <pre className="field-json">{JSON.stringify(entry.value, null, 2)}</pre>}
      {error && <p className="inline-error">{error}</p>}
      {draft ? <div className="field-actions">
        <button type="button" className="button" onClick={() => setDraft(null)}>取消</button>
        <button type="button" className="button primary" onClick={submit}>保存本帧</button>
      </div> : <div className="field-actions">
        {canEdit && <button type="button" className="button" onClick={() => setDraft(current.map((value) => String(value)))}>
          <PencilLine size={13} />修改
        </button>}
        {!readOnly && entry.changed && <button type="button" className="button" onClick={() => edit({
          kind: "resetField", frame: frame.frame, field: spec.name,
        })}><RotateCcw size={13} />恢复原值</button>}
      </div>}
    </div>}
  </div>;
}

interface Props {
  frame: Frame | null;
  fields: FieldSpec[];
  readOnly: boolean;
  waiting: boolean;
  onEdit: (operation: Edit) => void;
  onIssues: () => void;
}

export function Inspector({ frame, fields, readOnly, waiting, onEdit, onIssues }: Props) {
  const [open, setOpen] = useState(new Set(["state", "action", "pose", "gripper"]));
  const cameras = frame ? Object.entries(frame.media) : [];
  return <aside className="inspector panel">
    <div className="panel-heading"><h2>帧数据</h2>{frame && <small className="mono">#{frame.frame}</small>}</div>
    {!frame || waiting ? <p className="inspector-empty">{waiting ? "正在定位当前帧" : "选择时间轴上的一帧"}</p> :
      <div className="inspector-scroll">
        {frame.synthetic ? <div className="frame-origin">
          <span>平滑插帧 {frame.synthetic.index + 1} / {frame.synthetic.count}</span>
          <p title={frame.synthetic.left.label + " → " + frame.synthetic.right.label}>
            源帧 {frame.synthetic.left.frame} → {frame.synthetic.right.frame}
          </p>
          <small>动作标签按导出时选择的语义生成</small>
        </div> : <div className="frame-origin">
          <span>{frame.source.label} / Episode {frame.source.episode}</span>
          <div><small>源帧</small><code>{frame.source.frame}</code><small>源时间</small><code>{frame.source.time.toFixed(4)} s</code></div>
          {frame.task && <p title={frame.task}>{frame.task}</p>}
        </div>}
        {cameras.length > 0 && <div className="alignment">
          <div className="alignment-title"><h3>相机同步</h3>
            {cameras.some(([, media]) => media.status !== "ok" && media.status !== "synthetic") &&
              <button type="button" className="text-button" onClick={onIssues}>异常详情</button>}
          </div>
          {cameras.map(([name, media]) => <div className="alignment-row" key={name} title={[
            media.file, media.pts && "PTS " + media.pts + " × " + media.timeBase, media.message,
          ].filter(Boolean).join("\n")}>
            <span className={"status-dot" + (media.status === "ok" || media.status === "synthetic" ? "" : " problem")} />
            <span>{name.replace(/^observation\.images\./, "")}</span>
            {media.status === "synthetic" ? <code>平滑合成</code>
              : media.status === "ok" ? <code>{media.deltaMs === null ? "同一行" : media.deltaMs.toFixed(2) + " ms"}</code>
              : <span className="issue-label"><AlertTriangle size={12} />{media.status === "decode" ? "解码异常" : "缺失或未对齐"}</span>}
          </div>)}
        </div>}
        {groups.map(({ key, title }) => {
          const items = fields.filter((field) => field.group === key || (key === "other" && !groups.some((item) => item.key === field.group)));
          if (!items.length) return null;
          return <section className="field-group" key={key}>
            <button type="button" className="group-toggle" aria-expanded={open.has(key)} onClick={() => {
              const next = new Set(open); if (next.has(key)) next.delete(key); else next.add(key); setOpen(next);
            }}>
              <ChevronRight size={14} className={open.has(key) ? "expanded" : ""} /><span>{title}</span><small>{items.length}</small>
            </button>
            {open.has(key) && items.map((spec) => <Field key={spec.name} frame={frame} spec={spec} readOnly={readOnly} edit={onEdit} />)}
          </section>;
        })}
      </div>}
  </aside>;
}
