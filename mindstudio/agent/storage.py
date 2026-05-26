from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

from .schemas import ImageRef, Transition


def _utc_ts() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


class RunStore:
    """
    管理一次 agent run 的落盘目录结构：

    experiments/mindstudio/<game>_vN/
      runs/<run_id>/
        trace.jsonl
        artifacts/
          images/
          wm/
          reports/
        data/
          transitions.jsonl
          static.json
          rules.json
    """

    def __init__(self, exp_dir: str, run_id: str):
        self.exp_dir = Path(exp_dir)
        self.run_id = run_id
        self.run_dir = self.exp_dir / "runs" / run_id
        self.artifacts_dir = self.run_dir / "artifacts"
        self.data_dir = self.run_dir / "data"
        self.images_dir = self.artifacts_dir / "images"
        self.wm_dir = self.artifacts_dir / "wm"
        self.reports_dir = self.artifacts_dir / "reports"
        self.trace_path = self.run_dir / "trace.jsonl"

        self._ensure_dirs()

    def _ensure_dirs(self) -> None:
        for p in [
            self.run_dir,
            self.artifacts_dir,
            self.data_dir,
            self.images_dir,
            self.wm_dir,
            self.reports_dir,
        ]:
            p.mkdir(parents=True, exist_ok=True)

    # -------- trace --------
    def log_event(self, kind: str, payload: Dict[str, Any]) -> None:
        rec = {
            "ts": _utc_ts(),
            "kind": kind,
            "payload": payload,
        }
        with self.trace_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # -------- images --------
    def save_image_bytes(self, png_bytes: bytes, name_hint: str) -> ImageRef:
        sha = hashlib.sha256(png_bytes).hexdigest()
        fname = f"{name_hint}_{sha[:12]}.png"
        path = self.images_dir / fname
        if not path.exists():
            path.write_bytes(png_bytes)
        rel = os.path.relpath(path, self.run_dir)
        return ImageRef(uri=rel, sha256=sha)

    # -------- data --------
    def write_json(self, rel_path: str, obj: Any) -> str:
        path = self.data_dir / rel_path
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=2, default=str)
        return str(path)

    def append_transitions(self, transitions: Iterable[Transition]) -> str:
        path = self.data_dir / "transitions.jsonl"
        with path.open("a", encoding="utf-8") as f:
            for t in transitions:
                f.write(json.dumps(t.to_dict(), ensure_ascii=False) + "\n")
        return str(path)

    # -------- world model code --------
    def write_wm_code(self, branch: str, code: str, suffix: str = "py") -> str:
        path = self.wm_dir / f"{branch}.{suffix}"
        path.write_text(code, encoding="utf-8")
        return str(path)

