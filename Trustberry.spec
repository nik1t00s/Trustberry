# Build on Windows with .build-env. User data/models are never bundled.
from pathlib import Path
from PyInstaller.utils.hooks import collect_dynamic_libs, collect_data_files
root = Path(SPECPATH)
a = Analysis([str(root / 'desktop_launcher.py')], pathex=[str(root)],
    binaries=collect_dynamic_libs('xgboost'), datas=collect_data_files('xgboost', includes=['VERSION']) + [(str(root/'frontend/dist'), 'frontend/dist')],
    hiddenimports=['uvicorn.logging','uvicorn.loops.auto','uvicorn.protocols.http.auto','uvicorn.protocols.http.h11_impl','uvicorn.lifespan.on'],
    hookspath=[], hooksconfig={}, runtime_hooks=[], excludes=['tkinter','matplotlib','PIL','pytest','IPython','notebook'], noarchive=False)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name='Trustberry', debug=False,
    bootloader_ignore_signals=False, strip=False, upx=False, console=False,
    icon=str(root/'assets/icon.ico'))
coll = COLLECT(exe, a.binaries, a.datas, strip=False, upx=False, name='Trustberry')
