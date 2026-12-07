"""Small local web launcher. Binds loopback only; reuses its own running instance."""
from __future__ import annotations

import hashlib
import json
import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
import socket
import sys
import threading
import time
import urllib.request
import webbrowser


def run():
    from app.paths import ROOT
    run_dir = ROOT / 'data' / 'run'
    run_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    handler = RotatingFileHandler(run_dir / 'server.log', maxBytes=1024*1024, backupCount=1, encoding='utf-8')
    handler.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'))
    logger.addHandler(handler)
    identity = hashlib.sha256(str(ROOT.resolve()).casefold().encode()).hexdigest()[:20]
    lock = (run_dir / 'server.lock').open('a+b')
    if lock.tell() == 0:
        lock.write(b'0')
        lock.flush()
    lock.seek(0)
    try:
        if os.name == 'nt':
            import msvcrt
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        for _ in range(40):
            try:
                runtime = json.loads((run_dir / 'server.json').read_text(encoding='utf-8'))
                url = f"http://127.0.0.1:{int(runtime['port'])}"
                with urllib.request.urlopen(url + '/health', timeout=1) as response:
                    health = json.load(response)
                if health.get('instance') == identity:
                    if not os.getenv('TRUSTBERRY_NO_BROWSER'):
                        webbrowser.open(url)
                    return
            except Exception:
                time.sleep(.25)
        raise RuntimeError('Trustberry уже запускается, но пока не отвечает. Повторите запуск чуть позже.')

    import uvicorn
    from app import main
    from fastapi import HTTPException

    main.INSTANCE = identity
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(('127.0.0.1', 0))
    port = sock.getsockname()[1]
    url = f'http://127.0.0.1:{port}'
    server = uvicorn.Server(uvicorn.Config(main.app, host='127.0.0.1', port=port, log_config=None, access_log=False, workers=1))
    main.CAN_EXIT = True

    @main.app.post('/api/exit')
    def exit_server():
        if main.snapshot().get('status') == 'running':
            raise HTTPException(409, 'Дождитесь завершения текущей задачи перед выходом.')
        threading.Timer(.4, lambda: setattr(server, 'should_exit', True)).start()
        return {'ok': True}

    runtime_path = run_dir / 'server.json'
    runtime_path.write_text(json.dumps({'port': port, 'pid': os.getpid()}), encoding='utf-8')
    def open_when_ready():
        for _ in range(200):
            if server.started:
                if not os.getenv('TRUSTBERRY_NO_BROWSER'):
                    webbrowser.open(url)
                return
            if server.should_exit:
                return
            time.sleep(.1)
    threading.Thread(target=open_when_ready, daemon=True).start()
    try:
        server.run(sockets=[sock])
    finally:
        sock.close()
        runtime_path.unlink(missing_ok=True)
        lock.close()


if __name__ == '__main__':
    import multiprocessing
    multiprocessing.freeze_support()
    try:
        run()
    except Exception as exc:
        logging.exception('Trustberry launch failed')
        if os.name == 'nt' and not os.getenv('TRUSTBERRY_NO_BROWSER'):
            import ctypes
            ctypes.windll.user32.MessageBoxW(None, str(exc), 'Trustberry — ошибка запуска', 0x10)
        sys.exit(1)
