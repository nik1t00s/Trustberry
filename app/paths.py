"""Runtime paths; tests must set TRUSTBERRY_HOME before importing app modules."""
import os
import sys
from pathlib import Path

ROOT = Path(os.environ.get('TRUSTBERRY_HOME') or (Path(sys.executable).resolve().parents[2] if getattr(sys, 'frozen', False) else Path(__file__).resolve().parents[1]))
DATA = ROOT / 'data'
MODELS = ROOT / 'models'
ASSETS = Path(getattr(sys, '_MEIPASS', Path(__file__).resolve().parents[1])) / 'frontend' / 'dist'
