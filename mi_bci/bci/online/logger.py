"""Timestamped logging of every decoder Output (JSONL, streaming) + CSV at close."""
from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd


class OutputLogger:
    def __init__(self, out_dir: str | Path, name: str = "outputs"):
        self.dir = Path(out_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.jsonl = self.dir / f"{name}.jsonl"
        self.csv = self.dir / f"{name}.csv"
        self._f = open(self.jsonl, "w")
        self.rows: list[dict] = []

    def log(self, outputs) -> None:
        for o in outputs:
            d = o.to_dict() if hasattr(o, "to_dict") else dict(o)
            d = {k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in d.items()}
            self._f.write(json.dumps(d) + "\n")
            self.rows.append(d)
        self._f.flush()

    def close(self) -> pd.DataFrame:
        self._f.close()
        df = pd.DataFrame(self.rows)
        df.to_csv(self.csv, index=False)
        return df

    def __enter__(self):
        return self

    def __exit__(self, *a):
        if not self._f.closed:
            self.close()
