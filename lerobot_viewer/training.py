# SPDX-License-Identifier: Apache-2.0
from pathlib import Path

import pyarrow.parquet as pq


class ValidStartsDataset:
    """Wrap the full, unfiltered exported LeRobotDataset before creating its sampler."""

    def __init__(self, dataset, export_root: str | Path):
        self.dataset = dataset
        table = pq.read_table(Path(export_root) / "viewer/valid_starts.parquet", columns=["index", "valid"])
        if len(table) != len(dataset) or table["index"].to_pylist() != list(range(len(dataset))):
            raise ValueError("Valid starts do not match the full dataset")
        self.indices = table.filter(table["valid"])["index"].to_pylist()
        if not self.indices:
            raise ValueError("The configured training offsets leave no valid starting frames")

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        return self.dataset[self.indices[index]]
