"""Multi-population evolutionary ecosystems with migration, regimes, and events."""
# Multi-part plain-text source (readable; no compression). Concatenate _eco_body_*.txt for full module.
from pathlib import Path as _Path
_dir = _Path(__file__).resolve().parent
_src = "".join((_dir / f"_eco_body_{i}.txt").read_text() for i in range(13))
exec(compile(_src, str(_Path(__file__).resolve()), "exec"), globals())
del _Path, _dir, _src
