import queue
import subprocess
import threading
import time
from pathlib import Path
import runtime

ROOT=Path(__file__).resolve().parent


def parse(line):
    tokens=line.split()
    data=dict(kind=tokens[0])
    if tokens[0]=='bestmove':
        data['move']=tokens[1] if len(tokens)>1 and tokens[1]!='none' else None
        tokens=tokens[2:]
    else:
        tokens=tokens[1:]
    index=0
    while index<len(tokens):
        key=tokens[index]
        if key=='pv':
            data['pv']=tokens[index+1:]
            break
        value=tokens[index+1] if index+1<len(tokens) else ''
        if key in ('depth','score','nodes'):
            data[key]=int(value)
        elif key=='time':
            data['elapsed']=int(value)
        else:
            data[key]=value
        index+=2
    if 'move' not in data and data.get('pv'):
        data['move']=data['pv'][0]
    data.setdefault('pv',[data['move']] if data.get('move') else [])
    for key in ('depth','score','nodes','elapsed'):
        data.setdefault(key,0)
    return data


class EngineProcess:
    def __init__(self,interpreter=None):
        self.interpreter=interpreter or runtime.engine_interpreter()
        self.lock=threading.Lock()
        self.lines=queue.Queue()
        self.process=subprocess.Popen([self.interpreter,str(ROOT/'engine_server.py')],cwd=str(ROOT),stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True,encoding='utf-8',bufsize=1,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        threading.Thread(target=self._read,daemon=True).start()
        self.expect('ready',90)
        self.send('identify')
        self.identity=self.expect('id',30)[3:]
        self.settings=None

    def _read(self):
        for line in self.process.stdout:
            self.lines.put(line.rstrip('\n'))
        self.lines.put(None)

    def alive(self):
        return self.process.poll() is None

    def send(self,line):
        with self.lock:
            self.process.stdin.write(line+'\n')
            self.process.stdin.flush()

    def expect(self,prefix,timeout):
        deadline=time.monotonic()+timeout
        while True:
            remaining=deadline-time.monotonic()
            if remaining<=0:
                raise TimeoutError('Engine process did not answer: '+prefix)
            try:
                line=self.lines.get(timeout=remaining)
            except queue.Empty:
                continue
            if line is None:
                raise RuntimeError('Engine process exited.')
            if line.startswith('error'):
                raise RuntimeError(line)
            if line.startswith(prefix):
                return line

    def configure(self,model_name=None,threads=1,book=True):
        settings=(model_name,threads,book)
        if settings==self.settings:
            return
        self.send(f'load-model {model_name}' if model_name else 'load-default')
        self.expect('ok model',90)
        self.send(f"options threads={threads} book={'on' if book else 'off'}")
        self.expect('ok threads',30)
        self.settings=settings

    def think(self,moves,think_ms,soft=True,on_info=None,should_stop=None):
        self.send('position startpos moves '+' '.join(moves) if moves else 'position startpos')
        self.expect('ok position',60)
        self.send(f"go think={int(think_ms)} soft={1 if soft else 0}")
        stopped=False
        while True:
            try:
                line=self.lines.get(timeout=.05)
            except queue.Empty:
                if should_stop and should_stop() and not stopped:
                    self.send('stop')
                    stopped=True
                continue
            if line is None:
                raise RuntimeError('Engine process exited.')
            if line.startswith('error'):
                raise RuntimeError(line)
            if line.startswith('info') and on_info:
                on_info(parse(line))
            elif line.startswith('bestmove'):
                return parse(line)

    def ponder(self,move,think_ms):
        self.send(f'ponder {move} {int(think_ms)}')

    def close(self):
        try:
            self.send('quit')
            self.process.wait(timeout=3)
        except Exception:
            self.process.kill()
