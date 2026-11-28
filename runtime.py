import json
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parent
CONFIG=ROOT/'runtime.json'


def config():
    try:
        data=json.loads(CONFIG.read_text(encoding='utf-8'))
        return data if isinstance(data,dict) else {}
    except (OSError,ValueError):
        return {}


def pypy():
    path=config().get('pypy')
    return path if isinstance(path,str) and Path(path).is_file() else None


def engine_interpreter():
    return pypy() or sys.executable


def describe():
    path=pypy()
    return f'PyPy at {path}' if path else f'{sys.implementation.name} at {sys.executable}'
