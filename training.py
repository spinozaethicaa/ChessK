import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import time
import sys
import os
from contextlib import contextmanager
from datetime import datetime, timezone
from engine import DEFAULT_WEIGHTS

RUNS = Path(__file__).resolve().parent / 'runs'
DEFAULT_WORKERS = min(4,max(1,(os.cpu_count() or 2)//2))
from evolution import SETTINGS
PROFILES = {name:dict(move_ms=budget,depth=depth) for name,(budget,depth) in SETTINGS.items()}


@contextmanager
def training_lease():
    RUNS.mkdir(exist_ok=True)
    with (RUNS/'training.lock').open('a+b') as file:
        if file.tell() == 0:
            file.write(b'0')
            file.flush()
        file.seek(0)
        try:
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(file.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(file,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError('Another ChessK training session is already using this runs folder. Stop it before starting another.') from exc
        try:
            yield
        finally:
            file.seek(0)
            if os.name == 'nt':
                msvcrt.locking(file.fileno(),msvcrt.LK_UNLCK,1)
            else:
                fcntl.flock(file,fcntl.LOCK_UN)


def atomic_json(path, data):
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
    temporary.replace(path)


def validate_weights(data):
    weights = data.get('weights') if isinstance(data,dict) else None
    if not isinstance(weights,list) or len(weights) not in (8,24,144,160,len(DEFAULT_WEIGHTS)) or not all(isinstance(w,(int,float)) and math.isfinite(w) and abs(w) <= 10000 for w in weights):
        raise ValueError('A model must contain 192 finite weights; legacy 8/24/144/160 weights are supported.')
    return list(weights)+[0.]*(len(DEFAULT_WEIGHTS)-len(weights))


def load_checkpoint(source='best'):
    if isinstance(source,dict):
        return dict(source,weights=validate_weights(source))
    if source in (None,'fresh'):
        return None
    path = RUNS / ('best-model.json' if source == 'best' else 'latest-model.json') if source in ('best','latest') else Path(source)
    if not path.exists():
        if source == 'best' and (RUNS/'latest-model.json').exists():
            return load_checkpoint('latest')
        if source in ('best','latest'):
            return None
        raise FileNotFoundError(path)
    data = json.loads(path.read_text(encoding='utf-8'))
    data['weights'] = validate_weights(data)
    return data


def train(samples=3, seed=None, weights=None, on_event=None, should_stop=None, resume='best', profile='balanced',workers=None):
    from learner import run
    with training_lease():
        return run(sys.modules[__name__],samples,seed,weights,on_event,should_stop,resume,profile,workers)


if __name__ == '__main__':
    import signal
    import threading
    parser = argparse.ArgumentParser(description='ChessK local training')
    parser.add_argument('--generations','--samples',dest='samples',type=int,default=3,help='Generations; 0 means continuous training until Ctrl+C')
    parser.add_argument('--seed',type=int)
    parser.add_argument('--resume',default='latest',help='best, latest, fresh, or a model JSON path')
    parser.add_argument('--profile',choices=tuple(PROFILES),default='balanced')
    parser.add_argument('--workers',type=int,default=DEFAULT_WORKERS,help='Independent game processes; default uses up to four CPU workers')
    args = parser.parse_args()
    interrupted = threading.Event()
    signal.signal(signal.SIGINT,lambda *_:interrupted.set())
    def report(e):
        if e['type'] == 'league_complete':
            return
        color = "\033[96m" if e['type']=='league_best' and sys.stdout.isatty() else ''
        print(color+json.dumps(e)+("\033[0m" if color else ''),flush=True)
    outcome = train(None if args.samples == 0 else args.samples,args.seed,on_event=report,resume=args.resume,profile=args.profile,should_stop=interrupted.is_set,workers=args.workers)
    print(json.dumps({k:v for k,v in outcome.items() if k not in ('weights','best_model','run_best')},ensure_ascii=False))
