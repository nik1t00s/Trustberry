import atexit
import os
from pathlib import Path
import shutil
import tempfile

import pytest

# This is set BEFORE importing any app module: never touch the user's database.
home = Path(tempfile.mkdtemp(prefix='trustberry-suite-'))
os.environ['TRUSTBERRY_HOME'] = str(home)
atexit.register(lambda: shutil.rmtree(home, ignore_errors=True))


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    from app import db, dataio, labeling, main, ml, services
    monkeypatch.setattr(db, 'DB_PATH', tmp_path/'reviews.db')
    monkeypatch.setattr(ml, 'MODEL_PATH', tmp_path/'models'/'review_model.joblib')
    monkeypatch.setattr(ml, 'METRICS_PATH', tmp_path/'models'/'metrics.json')
    monkeypatch.setattr(labeling, 'LABELING_DIR', tmp_path/'sessions')
    monkeypatch.setattr(dataio, 'EXPORTS_DIR', tmp_path/'exports')
    monkeypatch.setattr(services, 'EXPORTS_DIR', tmp_path/'exports')
    monkeypatch.setattr(main, 'EXPORTS_DIR', tmp_path/'exports')
    monkeypatch.setattr(main, 'UPLOADS_DIR', tmp_path/'uploads')
    main.job = {}
    db.init_db()


@pytest.fixture
def records():
    return [{'text':f'Материал после недели использования номер {i}, сравнил качество упаковки', 'rating':4, 'label':0} for i in range(15)] + [{'text':f'Супер лучший товар номер {i}!!! Всем советую за бонус', 'rating':5, 'label':1} for i in range(15)]


@pytest.fixture
def client():
    from fastapi.testclient import TestClient
    from app.main import app
    with TestClient(app) as value:
        value.headers['x-trustberry-token'] = value.get('/api/state').json()['token']
        yield value
