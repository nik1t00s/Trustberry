from pathlib import Path
import re
from uuid import uuid4

def allocate_upload_path(directory: Path, filename: str) -> Path:
    basename = Path(filename.replace("\\", "/")).name
    if not basename or basename in {".", ".."}:
        raise ValueError("Некорректное имя файла.")
    basename = re.sub(r'[<>:"|?*\x00-\x1f]', '_', basename)
    suffix = ''.join(Path(basename).suffixes)[-15:]
    stem = basename[:-len(suffix)] if suffix else basename
    basename = stem[:90] + suffix
    directory.mkdir(parents=True, exist_ok=True)
    return directory / f"{uuid4().hex}_{basename}"
