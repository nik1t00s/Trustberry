"""Compatibility entry point for ScriptLauncher; opens the ready application."""
from pathlib import Path
import subprocess
import os

if __name__ == '__main__':
    root = Path(__file__).resolve().parent
    executable = root / 'dist' / 'Trustberry' / 'Trustberry.exe'
    if not executable.is_file():
        raise SystemExit('Готовая сборка не найдена. См. README.md — раздел «Сборка».')
    subprocess.Popen([str(executable)], cwd=root, creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
