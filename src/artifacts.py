"""Read CLI logs consistently across Windows PowerShell and Python."""
from pathlib import Path


def read_log(path: Path) -> str:
    raw = Path(path).read_bytes()
    # Windows PowerShell 5 redirects native output as UTF-16 with a BOM.
    encoding = 'utf-16' if raw.startswith((b'\xff\xfe', b'\xfe\xff')) else 'utf-8-sig'
    return raw.decode(encoding, errors='replace')
