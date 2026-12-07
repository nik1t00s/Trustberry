from __future__ import annotations

import json
import secrets
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import db, labeling, ml
from .dataio import EXPORTS_DIR, load_records
from .paths import ASSETS, DATA
from .schemas import PredictionOut, ReviewIn, TrainResponse
from .services import predict_from_path, train_from_path
from .uploads import allocate_upload_path

UPLOADS_DIR = DATA / 'uploads'
MAX_UPLOAD = 32 * 1024 * 1024
TOKEN = secrets.token_urlsafe(32)
INSTANCE = "source"
CAN_EXIT = False
gate = threading.RLock()
jobs_lock = threading.Lock()
executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='trustberry')
job: dict = {}


@asynccontextmanager
async def lifespan(app):
    db.init_db()
    yield


app = FastAPI(title='Trustberry', version='2.0.0', lifespan=lifespan)


@app.middleware('http')
async def local_requests(request: Request, call_next):
    # Same-origin browser requests only. GET /api/state issues the per-run token.
    host = request.url.hostname
    length = request.headers.get('content-length', '0')
    if length.isdigit() and int(length) > MAX_UPLOAD + 1024 * 1024:
        return JSONResponse({'detail': 'Файл больше 32 МБ.'}, status_code=413)
    if host not in {'127.0.0.1', 'localhost', 'testserver', '::1'}:
        return JSONResponse({'detail': 'Используйте локальный адрес Trustberry.'}, status_code=403)
    if request.method not in {'GET', 'HEAD', 'OPTIONS'}:
        origin = request.headers.get('origin')
        if origin and origin != f'{request.url.scheme}://{request.url.netloc}':
            return JSONResponse({'detail': 'Запрос с другого сайта запрещён.'}, status_code=403)
        if request.headers.get('x-trustberry-token') != TOKEN:
            return JSONResponse({'detail': 'Обновите страницу и повторите действие.'}, status_code=403)
    response = await call_next(request)
    response.headers['X-Content-Type-Options'] = 'nosniff'
    response.headers['Referrer-Policy'] = 'no-referrer'
    response.headers['Content-Security-Policy'] = "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; script-src 'self'; connect-src 'self'; frame-ancestors 'none'; base-uri 'self'"
    if request.url.path.startswith('/api') or request.url.path in {'/', '/health', '/reviews'}:
        response.headers['Cache-Control'] = 'no-store'
    return response


@app.exception_handler(ValueError)
async def invalid(request, exc):
    return JSONResponse({'detail': str(exc)}, status_code=400)


@app.exception_handler(FileNotFoundError)
async def missing(request, exc):
    return JSONResponse({'detail': 'Файл или модель не найдены. Проверьте выбор и повторите действие.'}, status_code=404)


def snapshot():
    with jobs_lock:
        return dict(job)


def submit(kind, work):
    global job
    with jobs_lock:
        if job.get('status') == 'running':
            raise HTTPException(409, 'Дождитесь завершения текущей задачи.')
        identifier = secrets.token_hex(10)
        job = {'id': identifier, 'kind': kind, 'status': 'running', 'started': time.time()}

    def run():
        try:
            with gate:
                result = work()
            with jobs_lock:
                job.update(status='done', result=result)
        except Exception as exc:
            with jobs_lock:
                job.update(status='error', error=str(exc))

    executor.submit(run)
    return snapshot()


def save_upload(dataset: UploadFile):
    name = dataset.filename or ''
    if not name.lower().endswith(('.csv', '.json', '.jsonl', '.jl', '.txt', '.json.zst')):
        raise ValueError('Поддерживаются CSV, JSON, JSONL, TXT и JSON.ZST.')
    path = allocate_upload_path(UPLOADS_DIR, name)
    try:
        total = 0
        with path.open('xb') as stream:
            while chunk := dataset.file.read(1024 * 1024):
                total += len(chunk)
                if total > MAX_UPLOAD:
                    raise ValueError('Файл больше 32 МБ. Разделите набор на несколько файлов.')
                stream.write(chunk)
        if not total:
            raise ValueError('Выбранный файл пуст.')
        return path
    except Exception:
        path.unlink(missing_ok=True)
        raise
    finally:
        dataset.file.close()


def with_upload(dataset, action):
    path = save_upload(dataset)
    def work():
        try:
            return action(path)
        finally:
            path.unlink(missing_ok=True)
    try:
        return submit('training' if action.__name__ == 'train' else 'batch', work)
    except Exception:
        path.unlink(missing_ok=True)
        raise


@app.get('/api/state')
def state():
    metrics = ml.load_metrics_payload()
    return {'token': TOKEN, 'model_ready': ml.active_model_path().is_file(), 'metrics': metrics,
            'model_options': ml.get_available_model_options(), 'reviews_total': db.count_reviews(),
            'recent': db.fetch_recent(100), 'sessions': labeling.list_sessions(), 'job': snapshot(),
            'database': str(db.DB_PATH), 'can_exit': CAN_EXIT}


@app.get('/api/job')
def active_job():
    return snapshot()


@app.get('/health')
def health():
    return {'status': 'ok', 'app': 'trustberry', 'version': '2.0.0', 'instance': INSTANCE, 'model_version': ml.get_model_version()}


@app.get('/reviews')
def reviews():
    return db.fetch_recent(100)


@app.post('/predict', response_model=PredictionOut)
def predict(review: ReviewIn):
    if snapshot().get('status') == 'running':
        raise HTTPException(409, 'Дождитесь завершения текущей задачи.')
    with gate:
        result = ml.predict_one(ml.load_model(), review.model_dump())
        db.insert_reviews([{**review.model_dump(), 'probability_fake': result['probability_fake'], 'predicted_label': result['prediction']}])
    return result


@app.post('/api/training')
def training(dataset: UploadFile = File(...), mode: Literal['single', 'compare'] = Form('single'), model: Literal['logistic_regression', 'xgboost', 'catboost'] = Form('logistic_regression'), speed: Literal['fast', 'tuned'] = Form('fast')):
    def train(path):
        return train_from_path(path, mode=mode, model_type=model, training_speed=speed)
    return with_upload(dataset, train)


@app.post('/api/batch')
def batch(dataset: UploadFile = File(...)):
    if not ml.active_model_path().is_file():
        raise ValueError('Сначала обучите модель в разделе «Обучение».')
    return with_upload(dataset, predict_from_path)


def session_view(identifier):
    session = labeling.load_session(identifier)
    return {'session': session, 'progress': labeling.get_progress(session),
            'record': labeling.get_next_record(session, labeling.load_source_records(identifier))}


@app.post('/api/sessions')
def create_session(dataset: UploadFile = File(...)):
    path = save_upload(dataset)
    try:
        with gate:
            session = labeling.create_session(load_records(path), Path(dataset.filename.replace('\\', '/')).name)
            return session_view(session['session_id'])
    finally:
        path.unlink(missing_ok=True)


@app.get('/api/sessions/{identifier}')
def get_session(identifier: str):
    with gate:
        return session_view(identifier)


class Decision(BaseModel):
    record_id: str
    decision: Literal['0', '1', 'skip']


@app.post('/api/sessions/{identifier}/decision')
def decide(identifier: str, decision: Decision):
    with gate:
        labeling.apply_decision(identifier, decision.record_id, decision.decision)
        return session_view(identifier)


@app.get('/api/sessions/{identifier}/download')
def download_labels(identifier: str):
    with gate:
        session = labeling.load_session(identifier)
        labeling.rebuild_exports(session)
        path = labeling.session_paths(identifier)['output']
    if not path.is_file():
        raise ValueError('В этой сессии пока нет размеченных отзывов.')
    return FileResponse(path, filename='trustberry_labels.jsonl', media_type='application/x-ndjson')


@app.get('/api/exports/{name}')
def download_export(name: str):
    if Path(name).name != name or not name.endswith(('_predictions.csv', '_predictions.jsonl')):
        raise HTTPException(404)
    path = EXPORTS_DIR / name
    if not path.is_file():
        raise HTTPException(404)
    return FileResponse(path, filename=name)


@app.post('/api/demo')
def demo():
    # Generated locally; never reuse the user's real labeled_records.jsonl as a demo.
    def train_demo():
        UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
        path = allocate_upload_path(UPLOADS_DIR, 'demo.json')
        rows = [{'text': f'Использую товар {i} неделю, материал и упаковка хорошие', 'rating': 4, 'label': 0} for i in range(30)]
        rows += [{'text': f'Супер товар {i}!!! Всем советую, лучший за бонус', 'rating': 5, 'label': 1} for i in range(30)]
        path.write_text(json.dumps(rows, ensure_ascii=False), encoding='utf-8')
        try:
            result = train_from_path(path)
            result['warnings'].append('Демонстрационная модель обучена на искусственных примерах. Метрики не отражают качество на реальных отзывах.')
            return result
        finally:
            path.unlink(missing_ok=True)
    return submit('training', train_demo)


@app.post('/train', response_model=TrainResponse)
def legacy_train():
    if snapshot().get('status') == 'running':
        raise HTTPException(409, 'Дождитесь завершения текущей задачи.')
    with gate:
        result = train_from_path(DATA / 'labeled_records.jsonl', mode='single')
    metrics = result['metrics']
    return TrainResponse(message='Модель обучена на data/labeled_records.jsonl', train_size=metrics['train_size'], test_size=metrics['test_size'], metrics=metrics)


if (ASSETS / 'assets').is_dir():
    app.mount('/assets', StaticFiles(directory=ASSETS / 'assets'), name='assets')


@app.get('/icon.svg')
def icon():
    return FileResponse(ASSETS / 'icon.svg')


@app.get('/')
@app.get('/training')
@app.get('/prediction')
@app.get('/labeling')
def index():
    if not (ASSETS / 'index.html').is_file():
        return JSONResponse({'detail': 'Сначала соберите frontend: npm ci && npm run build'}, status_code=503)
    return FileResponse(ASSETS / 'index.html')
