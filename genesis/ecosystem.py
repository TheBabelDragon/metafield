"""Multi-population evolutionary ecosystems with migration, regimes, and events."""
# Multi-part compressed source (size-safe sequential restore).
import zlib as _zlib, base64 as _base64
from pathlib import Path as _Path
_dir = _Path(__file__).resolve().parent
_parts = [(_dir / f"_eco_p{i}.txt").read_text().strip() for i in range(1, 8)]
_src = _zlib.decompress(_base64.b64decode("".join(_parts)))
_fname = str(_Path(__file__).resolve())
exec(compile(_src, _fname, "exec"), globals())
del _zlib, _base64, _Path, _dir, _parts, _src, _fname
