# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import json
import math
import os
import sqlite3
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from typing import Iterator

import pyarrow as pa

from .formats import (
    SUPPORTED, DatasetError, EpisodeSpec, Source, check_info, declared_version, digest,
    episode_metadata_paths, file_stamp, image_keys, inspect_episodes, inside, load_info,
    load_tasks, looks_like_dataset, video_keys,
)

SCHEMA = """
CREATE TABLE IF NOT EXISTS datasets (
    id TEXT PRIMARY KEY, root_id TEXT NOT NULL, path TEXT NOT NULL, version TEXT,
    info TEXT NOT NULL, tasks TEXT NOT NULL, header_stamp TEXT NOT NULL,
    state TEXT NOT NULL, issues TEXT NOT NULL, count INTEGER NOT NULL,
    bad_count INTEGER NOT NULL, generation TEXT NOT NULL, root_path TEXT
);
CREATE INDEX IF NOT EXISTS dataset_root ON datasets (root_id, generation);
CREATE TABLE IF NOT EXISTS tree (
    root_id TEXT NOT NULL, path TEXT NOT NULL, parent TEXT NOT NULL, label TEXT NOT NULL,
    kind TEXT NOT NULL, dataset_id TEXT, generation TEXT NOT NULL,
    PRIMARY KEY (root_id, path)
);
CREATE INDEX IF NOT EXISTS tree_children ON tree (root_id, parent, kind, label);
CREATE TABLE IF NOT EXISTS episodes (
    dataset_id TEXT NOT NULL REFERENCES datasets(id) ON DELETE CASCADE,
    episode INTEGER NOT NULL, length INTEGER NOT NULL, spec TEXT NOT NULL,
    quick_bad INTEGER NOT NULL, PRIMARY KEY (dataset_id, episode)
);
CREATE TABLE IF NOT EXISTS issues (
    dataset_id TEXT NOT NULL, episode INTEGER NOT NULL, stamp TEXT NOT NULL,
    channel TEXT NOT NULL, kind TEXT NOT NULL, start INTEGER NOT NULL, end INTEGER NOT NULL,
    message TEXT NOT NULL, file TEXT,
    PRIMARY KEY (dataset_id, episode, stamp, channel, kind, start, end),
    FOREIGN KEY (dataset_id, episode) REFERENCES episodes(dataset_id, episode) ON DELETE CASCADE
);
"""


class Missing(LookupError):
    pass


class Database:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript(SCHEMA)
            db.execute("BEGIN IMMEDIATE")
            if not any(row["name"] == "root_path" for row in db.execute("PRAGMA table_info(datasets)")):
                db.execute("ALTER TABLE datasets ADD COLUMN root_path TEXT")

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.path, timeout=20)
        db.row_factory = sqlite3.Row
        try:
            db.execute("PRAGMA foreign_keys=ON")
            with db:
                yield db
        finally:
            db.close()


def header_stamp(path: Path, version: str) -> str:
    files = [inside(path, "meta/info.json")]
    if version in SUPPORTED:
        files += episode_metadata_paths(path, version)
        files.append(inside(path, "meta/tasks.jsonl" if version == "v2.1" else "meta/tasks.parquet"))
    return digest([(str(file), file_stamp(file)) for file in files])


def parent_of(relative: str) -> str:
    parent = PurePosixPath(relative).parent.as_posix()
    return "" if parent == "." else parent


def page(items: list, offset: int, limit: int) -> dict:
    return {"items": items[:limit], "next": offset + limit if len(items) > limit else None}


class Catalog:
    def __init__(self, db: Database, roots: list[Path]):
        self.db = db
        self.workspace = Path(__file__).resolve().parents[2]
        self.roots = {digest(str(path)): path for path in roots}
        self.initial_root = next(iter(self.roots), None)
        self.workers = ThreadPoolExecutor(max_workers=1, thread_name_prefix="catalog")
        self.lock = threading.Lock()
        self.jobs: dict[str, dict] = {}
        with self.db.connect() as conn:
            indexed_roots = self.roots.copy()
            # Older indexes used the saved folder list to locate a project's sources.
            if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='workspace_roots'").fetchone():
                for row in conn.execute("SELECT path FROM workspace_roots WHERE workspace=?", (str(self.workspace),)):
                    path = self.workspace / row["path"]
                    indexed_roots.setdefault(digest(str(path)), path)
            conn.executemany(
                "UPDATE datasets SET root_path=? WHERE root_id=? AND root_path IS NULL",
                [(str(path), root_id) for root_id, path in indexed_roots.items()],
            )

    def workspace_folder(self, value: str) -> Path:
        try:
            path = (self.workspace / Path(value).expanduser()).resolve(strict=True)
            if not path.is_dir():
                raise Missing("路径不是文件夹")
        except (FileNotFoundError, NotADirectoryError) as exc:
            raise Missing("文件夹不存在") from exc
        except (OSError, RuntimeError, ValueError) as exc:
            raise DatasetError(f"无法访问文件夹：{exc}") from exc
        return path

    def workspace_children(self, parent: str, offset: int, limit: int) -> dict:
        path = self.workspace_folder(parent)
        names = []
        try:
            with os.scandir(path) as entries:
                for entry in entries:
                    try:
                        if entry.is_dir():
                            names.append(entry.name)
                    except OSError:
                        if not entry.is_symlink():
                            raise
        except OSError as exc:
            raise DatasetError(f"无法读取文件夹：{exc}") from exc
        names.sort(key=lambda name: (name.casefold(), name))
        result = page([
            {"path": str(path / name), "label": name}
            for name in names[offset:offset + limit + 1]
        ], offset, limit)
        return {**result, "path": str(path), "parent": str(path.parent) if path.parent != path else None}

    def open_folder(self, value: str) -> dict:
        path = self.workspace_folder(value)
        root_id = digest(str(path))
        with self.lock:
            self.roots.setdefault(root_id, path)
        self.scan(root_id)
        return self.root_info(root_id)

    def root(self, root_id: str) -> Path:
        with self.lock:
            path = self.roots.get(root_id)
        if path is None:
            raise Missing("找不到数据根目录")
        return path

    def root_info(self, root_id: str) -> dict:
        path = self.root(root_id)
        with self.lock:
            scan = dict(self.jobs.get(root_id, {"state": "idle", "datasets": 0}))
        return {"id": root_id, "label": path.name or str(path), "path": str(path), "scan": scan}

    def scan(self, root_id: str) -> dict:
        root = self.root(root_id)
        if self.workspace_folder(str(root)) != root:
            raise DatasetError("文件夹位置已变化，请从目录树重新打开")
        with self.lock:
            if self.jobs.get(root_id, {}).get("state") != "running":
                self.jobs[root_id] = {"state": "running", "datasets": 0, "issues": []}
                self.workers.submit(self._scan, root_id, root)
            return dict(self.jobs[root_id])

    def _scan(self, root_id: str, root: Path) -> None:
        generation = uuid.uuid4().hex
        warnings: list[str] = []
        found = 0
        try:
            if not root.is_dir():
                raise DatasetError(f"无法读取根目录 {root}")
            for directory, folders, files in os.walk(root, onerror=lambda exc: warnings.append(str(exc))):
                path = Path(directory)
                folders[:] = sorted(name for name in folders if not name.startswith(".") and not (path / name).is_symlink())
                if not looks_like_dataset(path, set(folders) | set(files)):
                    continue
                self._index(root_id, root, path, generation)
                found += 1
                with self.lock:
                    self.jobs[root_id]["datasets"] = found
                folders.clear()
            if not warnings:
                with self.db.connect() as db:
                    db.execute("DELETE FROM tree WHERE root_id=? AND generation<>?", (root_id, generation))
                    db.execute("DELETE FROM datasets WHERE root_id=? AND generation<>?", (root_id, generation))
            state = "partial" if warnings else "done"
        except Exception as exc:
            warnings.append(str(exc))
            state = "failed"
        with self.lock:
            self.jobs[root_id] = {"state": state, "datasets": found, "issues": warnings[:100]}

    def _index(self, root_id: str, root: Path, path: Path, generation: str) -> None:
        relative = path.relative_to(root).as_posix()
        relative = "" if relative == "." else relative
        dataset_id = digest(root_id, relative)
        info, version, tasks, stamp = {}, "", {}, ""
        problems: list[str] = []
        specs: list[EpisodeSpec] = []
        state = "ok"
        try:
            info = load_info(path)
            version = declared_version(info)
            if not version:
                raise DatasetError("meta/info.json 缺少 codebase_version")
            stamp = header_stamp(path, version)
            if version not in SUPPORTED:
                state = "unsupported"
            else:
                check_info(info)
                tasks = load_tasks(path, version, problems)
                stats_path = "meta/episodes_stats.jsonl" if version == "v2.1" else "meta/stats.json"
                if info.get("total_episodes", 1) and not inside(path, stats_path).is_file():
                    problems.append(f"统计文件缺失：{stats_path}")
                specs = list(inspect_episodes(path, version, info, problems))
        except (OSError, KeyError, ValueError, TypeError, RuntimeError, pa.ArrowException) as exc:
            problems.append(str(exc))
        bad_count = sum(bool(item.issues) for item in specs)
        if problems or bad_count:
            state = "broken"
        with self.db.connect() as db:
            db.execute(
                """INSERT INTO datasets (id,root_id,path,version,info,tasks,header_stamp,state,issues,
                count,bad_count,generation,root_path) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(id) DO UPDATE SET
                version=excluded.version, info=excluded.info, tasks=excluded.tasks, header_stamp=excluded.header_stamp,
                state=excluded.state, issues=excluded.issues, count=excluded.count, bad_count=excluded.bad_count,
                generation=excluded.generation, root_path=excluded.root_path""",
                (dataset_id, root_id, relative, version, json.dumps(info), json.dumps(tasks), stamp, state,
                 json.dumps(problems[:100]), len(specs), bad_count, generation, str(root)),
            )
            prior = {row[0] for row in db.execute("SELECT episode FROM episodes WHERE dataset_id=?", (dataset_id,))}
            db.executemany(
                """INSERT INTO episodes VALUES (?,?,?,?,?)
                ON CONFLICT(dataset_id,episode) DO UPDATE SET
                length=excluded.length, spec=excluded.spec, quick_bad=excluded.quick_bad""",
                [(dataset_id, ep.index, ep.length, json.dumps(ep.public()), bool(ep.issues)) for ep in specs],
            )
            missing = prior.difference(ep.index for ep in specs)
            db.executemany("DELETE FROM episodes WHERE dataset_id=? AND episode=?", [(dataset_id, ep) for ep in missing])
            indexed_issues = db.execute(
                "SELECT DISTINCT episode,stamp FROM issues WHERE dataset_id=?", (dataset_id,)
            ).fetchall()
            if indexed_issues:
                source = Source(dataset_id, path, version, info, tasks, stamp)
                by_index = {ep.index: ep for ep in specs}
                for old in indexed_issues:
                    spec = by_index.get(old["episode"])
                    if spec is None or old["stamp"] != source.stamp(spec):
                        db.execute("DELETE FROM issues WHERE dataset_id=? AND episode=? AND stamp=?",
                                   (dataset_id, old["episode"], old["stamp"]))
            rows = [(root_id, relative, parent_of(relative), path.name or str(path), "dataset", dataset_id, generation)]
            parent = parent_of(relative)
            while parent:
                rows.append((root_id, parent, parent_of(parent), PurePosixPath(parent).name, "folder", None, generation))
                parent = parent_of(parent)
            db.executemany(
                """INSERT INTO tree VALUES (?,?,?,?,?,?,?)
                ON CONFLICT(root_id,path) DO UPDATE SET
                kind=excluded.kind, dataset_id=excluded.dataset_id, generation=excluded.generation""",
                rows,
            )

    @staticmethod
    def _dataset(row: sqlite3.Row) -> dict:
        info = json.loads(row["info"])
        fps = info.get("fps")
        return {
            "id": row["id"], "rootId": row["root_id"], "path": row["path"], "label": row["label"],
            "version": row["version"], "fps": fps if isinstance(fps, (int, float)) and math.isfinite(fps) else None,
            "robot": info.get("robot_type"),
            "count": row["count"], "badCount": row["bad_count"], "state": row["state"],
            "issues": json.loads(row["issues"]),
            "videoKeys": video_keys(info) if isinstance(info.get("features"), dict) and row["count"] else [],
            "imageKeys": image_keys(info) if isinstance(info.get("features"), dict) and row["count"] else [],
            "decodeCount": row["decode_count"],
        }

    def children(self, root_id: str, parent: str, offset: int, limit: int) -> dict:
        self.root(root_id)
        with self.db.connect() as db:
            rows = db.execute(
                """SELECT t.*, d.id, d.version, d.info, d.count, d.bad_count, d.state, d.issues,
                   (SELECT COUNT(DISTINCT episode) FROM issues WHERE dataset_id=d.id) AS decode_count
                FROM tree t LEFT JOIN datasets d ON d.id=t.dataset_id
                WHERE t.root_id=? AND t.parent=? ORDER BY t.kind DESC,t.label COLLATE NOCASE,t.path
                LIMIT ? OFFSET ?""",
                (root_id, parent, limit + 1, offset),
            ).fetchall()
        return page([
            {"kind": row["kind"], "path": row["path"], "label": row["label"],
             "dataset": self._dataset(row) if row["kind"] == "dataset" else None}
            for row in rows
        ], offset, limit)

    def dataset(self, dataset_id: str) -> dict:
        with self.db.connect() as db:
            row = db.execute(
                """SELECT d.*, t.label, (SELECT COUNT(DISTINCT episode) FROM issues WHERE dataset_id=d.id) AS decode_count
                FROM datasets d JOIN tree t ON t.dataset_id=d.id WHERE d.id=?""", (dataset_id,),
            ).fetchone()
        if row is None:
            raise Missing("找不到数据集")
        return self._dataset(row)

    def episode_page(self, dataset_id: str, offset: int, limit: int, only_issues: bool = False) -> dict:
        self.dataset(dataset_id)
        with self.db.connect() as db:
            rows = db.execute(
                """SELECT e.*, EXISTS(SELECT 1 FROM issues i WHERE i.dataset_id=e.dataset_id AND i.episode=e.episode) AS has_decode
                FROM episodes e WHERE dataset_id=? AND (?=0 OR quick_bad OR has_decode)
                ORDER BY episode LIMIT ? OFFSET ?""",
                (dataset_id, only_issues, limit + 1, offset),
            ).fetchall()
        return page([self._episode_summary(row) for row in rows], offset, limit)

    @staticmethod
    def _episode_summary(row: sqlite3.Row) -> dict:
        spec = json.loads(row["spec"])
        return {"dataset": row["dataset_id"], "index": row["episode"], "length": row["length"],
                "tasks": spec["tasks"], "issues": spec["issues"], "decodeIssue": bool(row["has_decode"])}

    def find(self, root_id: str, query: str, offset: int, limit: int) -> dict:
        self.root(root_id)
        escaped = query.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        like = f"%{escaped}%"
        number = query.lower().removeprefix("episode").strip().lstrip("#").strip()
        with self.db.connect() as db:
            if number.isdecimal() and len(number) < 18:
                rows = db.execute(
                    """SELECT e.*, d.path, t.label, EXISTS(SELECT 1 FROM issues i
                    WHERE i.dataset_id=e.dataset_id AND i.episode=e.episode) AS has_decode
                    FROM episodes e JOIN datasets d ON d.id=e.dataset_id JOIN tree t ON t.dataset_id=d.id
                    WHERE d.root_id=? AND e.episode=? ORDER BY d.path LIMIT ? OFFSET ?""",
                    (root_id, int(number), limit + 1, offset),
                ).fetchall()
                return page([
                    {"kind": "episode", "item": self._episode_summary(row), "path": row["path"], "label": row["label"]}
                    for row in rows
                ], offset, limit)
            rows = db.execute(
                """SELECT d.*,t.label,(SELECT COUNT(DISTINCT episode) FROM issues WHERE dataset_id=d.id) AS decode_count
                FROM datasets d JOIN tree t ON t.dataset_id=d.id
                WHERE d.root_id=? AND (d.path LIKE ? ESCAPE '\\' OR t.label LIKE ? ESCAPE '\\')
                ORDER BY d.path LIMIT ? OFFSET ?""",
                (root_id, like, like, limit + 1, offset),
            ).fetchall()
        return page([{"kind": "dataset", "item": self._dataset(row), "path": row["path"], "label": row["label"]}
                     for row in rows], offset, limit)

    def records(self, dataset_id: str, indices: list[int]) -> tuple[Source, dict[int, EpisodeSpec]]:
        with self.db.connect() as db:
            ds = db.execute("SELECT * FROM datasets WHERE id=?", (dataset_id,)).fetchone()
            if ds is None:
                raise Missing("源数据集已移出目录，请检查根目录或刷新")
            if ds["version"] not in SUPPORTED:
                raise DatasetError("该数据集的版本无法读取")
            rows = {}
            for index in dict.fromkeys(indices):
                row = db.execute("SELECT spec FROM episodes WHERE dataset_id=? AND episode=?", (dataset_id, index)).fetchone()
                if row is None:
                    raise Missing(f"找不到源 episode {index}")
                rows[index] = EpisodeSpec.from_json(json.loads(row["spec"]))
        root = Path(ds["root_path"]) if ds["root_path"] else self.root(ds["root_id"])
        path = inside(root, ds["path"])
        if header_stamp(path, ds["version"]) != ds["header_stamp"]:
            raise DatasetError("源数据集元数据已变化，请刷新目录后重新打开")
        source = Source(dataset_id, path, ds["version"], json.loads(ds["info"]),
                        {int(key): value for key, value in json.loads(ds["tasks"]).items()}, ds["header_stamp"])
        return source, rows

    def record_issues(self, dataset_id: str, index: int, stamp: str, issues: list[dict]) -> None:
        with self.db.connect() as db:
            db.executemany(
                "INSERT OR REPLACE INTO issues VALUES (?,?,?,?,?,?,?,?,?)",
                [
                    (dataset_id, index, stamp, entry["channel"], entry["kind"], entry["start"], entry["end"],
                     entry["message"], entry.get("file")) for entry in issues
                ],
            )

    def episode_issues(self, dataset_id: str, index: int) -> dict:
        with self.db.connect() as db:
            row = db.execute("SELECT spec FROM episodes WHERE dataset_id=? AND episode=?", (dataset_id, index)).fetchone()
            if row is None:
                raise Missing("找不到 episode")
            rows = db.execute(
                """SELECT channel,kind,start,end,message,file FROM issues
                WHERE dataset_id=? AND episode=? ORDER BY channel,start LIMIT 500""", (dataset_id, index),
            ).fetchall()
        return {"quick": json.loads(row["spec"])["issues"], "media": [dict(item) for item in rows]}
