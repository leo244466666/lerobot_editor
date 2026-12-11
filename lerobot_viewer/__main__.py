# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import argparse
from pathlib import Path

import uvicorn

from .app import create_app
from .formats import read_json


def main() -> None:
    parser = argparse.ArgumentParser(prog="lerobot-viewer")
    parser.add_argument("--root", action="append", default=[], type=Path,
                        help="Optional initial data directory, repeatable. Omit to pick a folder in the browser.")
    parser.add_argument("--state", type=Path, default=Path(".viewer"), help="Local SQLite database and preview cache")
    parser.add_argument("--output", type=Path, help="Output root for new datasets, defaults to STATE/exports")
    parser.add_argument("--web", type=Path, default=Path(__file__).resolve().parents[1] / "dist", help="Built frontend directory")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--robot-profiles", type=Path, help="JSON robot metadata keyed by robot_type or absolute dataset path")
    parser.add_argument("--reader-v21-python", type=Path, help="Python interpreter with a LeRobot v2.1 reader")
    parser.add_argument("--reader-v30-python", type=Path, help="Python interpreter with a LeRobot v3.0 reader")
    args = parser.parse_args()

    def absolute(path: Path) -> Path:
        return path.expanduser().resolve()

    roots = list(dict.fromkeys(absolute(path) for path in args.root))
    state_dir = absolute(args.state)
    output = absolute(args.output) if args.output else state_dir / "exports"
    profiles_path = absolute(args.robot_profiles) if args.robot_profiles else None
    profiles = read_json(profiles_path) if profiles_path else {}
    if not isinstance(profiles, dict):
        parser.error("--robot-profiles must contain a JSON object")
    readers = {version: path.expanduser().absolute() for version, path in
               (("v2.1", args.reader_v21_python), ("v3.0", args.reader_v30_python)) if path}
    uvicorn.run(create_app(roots=roots, state_dir=state_dir, export_dir=output, dist=absolute(args.web),
                           profiles=profiles, official_readers=readers,
                           profiles_dir=profiles_path.parent if profiles_path else None), host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
