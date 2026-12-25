"""Checkpoint store (persistence layer)."""
# Multi-part plain-text source (readable; no compression).
from pathlib import Path as _Path
_dir = _Path(__file__).resolve().parent
_parts = [(_dir / f"_ck_body_{i}.txt").read_text() for i in range(9)]
_src = "".join(_parts)
_fname = str(_Path(__file__).resolve())
exec(compile(_src, _fname, "exec"), globals())
del _Path, _dir, _parts, _src, _fname
