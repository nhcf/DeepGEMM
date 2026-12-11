"""JSON LUT loader for SM80 W8A8-INT8 grouped GEMMs."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional

import torch

from ._C import clear_sm80_int8_lut, set_sm80_int8_lut_entry

# Map layout strings in JSON configs to `deep_gemm::sm80::Layout` enum integers.
_LAYOUT_MAP = {
    "compact": 0,
    "labeled": 1,
    "contiguous": 2,
    "masked": 3,
}


def sanitize_device_name(name: str) -> str:
    """Normalize CUDA device name into a filesystem-safe config directory name."""
    return name.strip().replace(" ", "_").replace("/", "_")


def default_lut_dir(device_index: int = 0) -> Path:
    """Return the bundled SM80 JSON LUT directory matching `device_index`."""
    dev_name = sanitize_device_name(torch.cuda.get_device_name(device_index))
    return Path(__file__).resolve().parent / "configs" / "sm80_int8" / dev_name


def _parse_layout(layout) -> int:
    if isinstance(layout, int):
        return layout
    key = str(layout).strip().lower()
    if key not in _LAYOUT_MAP:
        raise ValueError(f"Unknown SM80 INT8 layout: {layout!r}")
    return _LAYOUT_MAP[key]


def load_sm80_int8_lut_file(file_path: str | Path) -> int:
    """Parse one JSON LUT spec (single dict or list) and register entries into C++."""
    data = json.loads(Path(file_path).read_text())
    specs = data if isinstance(data, list) else [data]
    count = 0
    for spec in specs:
        layout = _parse_layout(spec.get("layout", "compact"))
        num_groups = int(spec["num_groups"])
        n = int(spec["n"])
        k = int(spec["k"])
        for entry in spec["entries"]:
            m_max = int(entry.get("m_max", 0))
            cfg = {
                "kind": entry["kind"],
                "row_groups": int(entry.get("row_groups", 1)),
                "warps": int(entry.get("warps", 4)),
                "block_k": int(entry.get("block_k", 0)),
                "stages": int(entry.get("stages", 0)),
                "inline_plan": bool(entry.get("inline_plan", False)),
                "swizzle": bool(entry.get("swizzle", True)),
            }
            set_sm80_int8_lut_entry(layout, num_groups, n, k, m_max, cfg)
            count += 1
    return count


def load_sm80_int8_lut(path: Optional[str | Path] = None, *, clear: bool = True) -> int:
    """Load SM80 INT8 LUT entries from a JSON file or directory.

    If ``path`` is None, inspects ``DG_SM80_INT8_LUT_PATH``. Setting that env var
    to ``"off"`` or ``"0"`` disables LUT loading and returns 0.
    """
    if path is None:
        env_path = os.environ.get("DG_SM80_INT8_LUT_PATH", "").strip()
        if env_path.lower() in ("off", "0", "false", "none"):
            if clear:
                clear_sm80_int8_lut()
            return 0
        target = Path(env_path) if env_path else default_lut_dir()
    else:
        target = Path(path)

    if clear:
        clear_sm80_int8_lut()

    if not target.exists():
        return 0

    files = [target] if target.is_file() else sorted(target.glob("*.json"))
    loaded = 0
    for fp in files:
        loaded += load_sm80_int8_lut_file(fp)
    return loaded


def auto_load_sm80_int8_lut() -> int:
    """Auto-load bundled SM80 JSON LUTs at import time when running on SM80."""
    if not torch.cuda.is_available():
        return 0
    if torch.cuda.get_device_capability() != (8, 0):
        return 0
    return load_sm80_int8_lut(clear=True)
