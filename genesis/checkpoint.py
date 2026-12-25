"""Checkpoint store (persistence layer)."""
# Multi-part plain-text source (readable; no compression). Concatenate _ck_body_*.txt for full module.
from pathlib import Path as _Path
_dir = _Path(__file__).resolve().parent
_src = "".join((_dir / f"_ck_body_{i}.txt").read_text() for i in range(9))
exec(compile(_src, str(_Path(__file__).resolve()), "exec"), globals())
del _Path, _dir, _src
