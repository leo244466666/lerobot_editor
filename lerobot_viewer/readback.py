# SPDX-License-Identifier: Apache-2.0
"""Entry point executed by the configured LeRobot interpreter after export."""
from __future__ import annotations

import json
import sys
from pathlib import Path


def main() -> None:
    from lerobot.datasets.lerobot_dataset import CODEBASE_VERSION, LeRobotDataset

    root, version, episodes, frames = sys.argv[1:]
    if CODEBASE_VERSION != version:
        raise ValueError(f"Expected a {version} reader, found {CODEBASE_VERSION}")
    path = Path(root)
    dataset = LeRobotDataset("local/workbench-export", root=path, download_videos=False, video_backend="pyav")
    if len(dataset) != int(frames) or dataset.num_episodes != int(episodes):
        raise ValueError(f"Reader returned {len(dataset)} frames and {dataset.num_episodes} episodes")
    wanted = set()
    if version == "v2.1":
        offset = 0
        for index in range(dataset.num_episodes):
            length = int(dataset.meta.episodes[index]["length"])
            wanted.update((offset, offset + length - 1))
            offset += length
    else:
        for index in range(dataset.num_episodes):
            entry = dataset.meta.episodes[index]
            wanted.update((int(entry["dataset_from_index"]), int(entry["dataset_to_index"]) - 1))
    for index in sorted(wanted):
        row = dataset[index]
        for camera in dataset.meta.camera_keys:
            image = row[camera]
            if image is None or len(image.shape) < 2:
                raise ValueError(f"Reader returned no image for {camera} at row {index}")
    print(json.dumps({"episodes": dataset.num_episodes, "frames": len(dataset), "checkedEndpoints": len(wanted)}))


if __name__ == "__main__":
    main()
