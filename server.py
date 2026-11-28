import json
from collections import deque
import math
import mimetypes
import os
from pathlib import Path
import threading
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs
from engine import DEFAULT_WEIGHTS, from_moves, state, search
from training import train, RUNS, validate_weights

ROOT = Path(__file__).resolve().parent
PORT = int(os.environ.get('PORT', '3000'))
training_lock = threading.Lock()
search_lock = threading.Lock()
stop_event = threading.Event()
training_state = dict(running=False, events=deque(maxlen=2000), cursor=0, error=None)


def model_weights(data):
    weights = data.get('weights')
    if weights is None:
        return DEFAULT_WEIGHTS[:]
    return validate_weights({'weights':weights})


def run_training(samples,seed,weights):
    def event(e):
        with training_lock:
            training_state['events'].append(e)
            training_state['cursor'] += 1
    try:
        train(samples,seed,weights,event,stop_event.is_set)
    except Exception as exc:
        with training_lock:
            training_state['error'] = str(exc)
    finally:
        with training_lock:
            training_state['running'] = False


class Handler(BaseHTTPRequestHandler):
    def log_message(self,fmt,*args):
        if args and str(args[0]).startswith('POST'):
            super().log_message(fmt,*args)

    def send_json(self,data,status=200):
        body = json.dumps(data,ensure_ascii=False,allow_nan=False).encode()
        self.send_response(status)
        self.send_header('Content-Type','application/json; charset=utf-8')
        self.send_header('Content-Length',str(len(body)))
        self.send_header('Cache-Control','no-store')
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        url = urlparse(self.path)
        if url.path == '/api/training/status':
            try:
                since = max(0,int(parse_qs(url.query).get('since',['0'])[0]))
            except ValueError:
                self.send_json({'error':'Geçersiz sıra'},400)
                return
            with training_lock:
                cursor = training_state['cursor']
                offset = max(0,since-(cursor-len(training_state['events'])))
                payload = dict(running=training_state['running'],events=list(training_state['events'])[offset:],cursor=cursor,error=training_state['error'])
            self.send_json(payload)
            return
        if url.path == '/api/training/history':
            file = RUNS / 'latest-run.json'
            self.send_json(json.loads(file.read_text(encoding='utf-8')) if file.exists() else [])
            return
        assets = {'/':'index.html','/style.css':'style.css','/app.mjs':'app.mjs','/favicon.svg':'favicon.svg'}
        if url.path not in assets:
            self.send_json({'error':'Bulunamadı'},404)
            return
        file = ROOT / assets[url.path]
        if not file.is_file():
            self.send_json({'error':'Dosya bulunamadı'},404)
            return
        body = file.read_bytes()
        self.send_response(200)
        self.send_header('Content-Type', 'text/javascript; charset=utf-8' if file.suffix == '.mjs' else (mimetypes.guess_type(str(file))[0] or 'text/plain')+'; charset=utf-8')
        self.send_header('Content-Length',str(len(body)))
        self.send_header('Cache-Control','no-cache')
        self.send_header('X-Content-Type-Options','nosniff')
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        origin = self.headers.get('Origin')
        if origin and origin not in (f'http://127.0.0.1:{PORT}',f'http://localhost:{PORT}'):
            self.send_json({'error':'Bu istek yerel uygulamadan gelmeli'},403)
            return
        streaming = False
        try:
            length = int(self.headers.get('Content-Length','0'))
            if length > 50000:
                raise ValueError('İstek çok büyük')
            data = json.loads(self.rfile.read(length))
            if self.path == '/api/state':
                pos,records = from_moves(data.get('moves',[]))
                self.send_json(state(pos,records))
            elif self.path == '/api/search':
                if not search_lock.acquire(blocking=False):
                    self.send_json({'error':'Motor önceki aramayı tamamlıyor. Birkaç saniye sonra tekrar dene.'},409)
                    return
                try:
                    pos,records = from_moves(data.get('moves',[]))
                    weights = model_weights(data)
                    limit = max(100,min(5000,int(data.get('time_ms',1500))))
                    self.send_response(200)
                    self.send_header('Content-Type','application/x-ndjson; charset=utf-8')
                    self.send_header('Cache-Control','no-store')
                    self.end_headers()
                    streaming = True
                    def emit(event):
                        self.wfile.write((json.dumps(event,ensure_ascii=False)+'\n').encode())
                        self.wfile.flush()
                    result = search(pos,time_ms=limit,weights=weights,on_info=lambda info:emit(dict(type='info',**info)))
                    if result['move']:
                        m = next(m for m in pos.moves() if m.uci() == result['move'])
                        san = pos.san(m)
                        pos.make(m)
                        records.append(dict(uci=result['move'],san=san))
                    emit(dict(type='best',**result,state=state(pos,records)))
                finally:
                    search_lock.release()
            elif self.path == '/api/training/start':
                requested = int(data.get('samples',10000))
                if requested < 0:
                    raise ValueError('Position count cannot be negative')
                samples = None if requested == 0 else requested
                seed,weights = int(data.get('seed',42)),model_weights(data)
                with training_lock:
                    if training_state['running']:
                        self.send_json({'error':'Eğitim zaten çalışıyor'},409)
                        return
                    training_state.update(running=True,events=deque(maxlen=2000),cursor=0,error=None)
                    stop_event.clear()
                threading.Thread(target=run_training,args=(samples,seed,weights),daemon=True).start()
                self.send_json({'started':True})
            elif self.path == '/api/training/stop':
                stop_event.set()
                self.send_json({'stopping':True})
            else:
                self.send_json({'error':'Bulunamadı'},404)
        except (BrokenPipeError,ConnectionResetError,ConnectionAbortedError):
            pass
        except (ValueError,TypeError,KeyError) as exc:
            if not streaming:
                self.send_json({'error':str(exc)},400)
        except Exception as exc:
            if not streaming:
                self.send_json({'error':str(exc)},500)


if __name__ == '__main__':
    print(f'ChessK hazır: http://localhost:{PORT}',flush=True)
    server = ThreadingHTTPServer(('127.0.0.1',PORT),Handler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        stop_event.set()
        server.server_close()
