import json
import subprocess
import random
import sys
import threading
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))

BOOK=ROOT/'benchmarks'/'opening-book.json'
_WORKER={}


def book_key(fen):
    return ' '.join(fen.split()[:4])


def load_book(path=BOOK):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'))['positions']
    except (OSError,ValueError,KeyError):
        return {}


def book_move(book,fen,legal,rng):
    entries=[(move,weight) for move,weight in book.get(book_key(fen),[]) if move in legal and weight>0]
    if not entries:
        return None
    total=sum(weight for _,weight in entries)
    pick=rng.random()*total
    for move,weight in entries:
        pick-=weight
        if pick<=0:
            return move
    return entries[-1][0]


def _split_search(task):
    engine_path,weights,fen,moves,subset,time_ms,soft_ms=task
    from league import reference_search
    search=reference_search(engine_path) if engine_path else __import__('engine').search
    module=sys.modules[search.__module__]
    extra=dict(soft_ms=soft_ms) if 'soft_ms' in search.__code__.co_varnames else {}
    key=(engine_path,fen,tuple(moves))
    pos=_WORKER.get('position') if _WORKER.get('key')==key else None
    if pos is None:
        pos=module.Position(fen)
        for move in moves:
            pos.play(move)
        _WORKER.update(key=key,position=pos)
    return search(pos,time_ms=time_ms,max_depth=64,weights=weights,cpu_budget=False,root_moves=subset,**extra)


def combine(results):
    results=[r for r in results if r and r.get('move')]
    if not results:
        return None
    depth=min(r['depth'] for r in results)
    best=None
    for r in results:
        info=next((i for i in r['infos'] if i['depth']==depth),None) or (r['infos'][-1] if r['infos'] else None)
        if info and (best is None or info['score']>best[0]['score']):
            best=(info,r)
    info,r=best
    return dict(move=info['move'],score=info['score'],depth=info['depth'],nodes=sum(x['nodes'] for x in results),elapsed=max(x['elapsed'] for x in results),pv=info.get('pv',[info['move']]))


class Server:
    def __init__(self,out=sys.stdout):
        self.out=out
        self.lock=threading.Lock()
        self.search=None
        self.module=None
        self.engine_path=None
        self.weights=None
        self.model='DEFAULT'
        self.fen=None
        self.moves=[]
        self.position=None
        self.thread=None
        self.cancel=threading.Event()
        self.pondering=None
        self.book=load_book()
        self.use_book=True
        self.threads=1
        self.pool=None
        self.rng=random.Random()
        self.load_default()

    def send(self,line):
        with self.lock:
            self.out.write(line+'\n')
            self.out.flush()

    def load_default(self):
        import engine
        self.search,self.module,self.engine_path,self.weights,self.model=engine.search,engine,None,list(engine.DEFAULT_WEIGHTS),'DEFAULT'
        self.position=None

    def load_model(self,name):
        from model_library import ModelLibrary,model_search
        model=ModelLibrary().load(name)
        self.search=model_search(model)
        self.module=sys.modules[self.search.__module__]
        self.engine_path=model['reference_engine']
        self.weights=list(model['weights'])
        self.model=model['model_name']
        self.position=None
        self.send(f"ok model {self.model} engine {Path(self.engine_path).name}")

    def set_position(self,fen,moves):
        if fen=='startpos':
            fen=self.module.START
        if self.position is not None and self.fen==fen and moves[:len(self.moves)]==self.moves:
            for move in moves[len(self.moves):]:
                if self.position.play(move) is None:
                    raise ValueError('illegal move '+move)
        else:
            position=self.module.Position(fen)
            context=getattr(self.position,'search_context',None)
            for move in moves:
                if position.play(move) is None:
                    raise ValueError('illegal move '+move)
            if context is not None:
                position.search_context=context
            self.position=position
        self.fen,self.moves=fen,list(moves)

    def info(self,data):
        self.send(f"info depth {data['depth']} score {data['score']} nodes {data['nodes']} time {data['elapsed']} pv {' '.join(data.get('pv',[data['move']]))}")

    def bestmove(self,result,source='search'):
        self.send(f"bestmove {result['move']} score {result.get('score',0)} depth {result.get('depth',0)} nodes {result.get('nodes',0)} time {result.get('elapsed',0)} source {source} pv {' '.join(result.get('pv',[result['move']]))}")

    def go(self,think_ms,soft=False,ponder=None):
        self.stop()
        legal=[m.uci() for m in self.position.moves()]
        if not legal:
            self.send('bestmove none')
            return
        if self.use_book and ponder is None:
            move=book_move(self.book,self.position.fen(),legal,self.rng)
            if move:
                self.bestmove(dict(move=move,pv=[move]),'book')
                return
        self.cancel=threading.Event()
        cancel=self.cancel
        supported=self.search.__code__.co_varnames
        soft=soft and 'soft_ms' in supported
        hard=int(think_ms*(1.6 if soft else 1))
        soft_ms=int(think_ms*.6) if soft else None
        extra=dict(soft_ms=soft_ms) if soft else {}
        def work():
            try:
                if self.threads>1 and len(legal)>=self.threads and 'root_moves' in supported:
                    result=self.parallel(legal,hard,soft_ms)
                else:
                    result=self.search(self.position,time_ms=hard,max_depth=64,weights=self.weights,on_info=self.info,should_stop=cancel.is_set,**extra)
                self.bestmove(result)
            except Exception as error:
                self.send('error '+str(error).replace('\n',' '))
        self.thread=threading.Thread(target=work,daemon=True)
        self.thread.start()

    def workers(self):
        if self.pool is None or len(self.pool)!=self.threads or any(w.poll() is not None for w in self.pool):
            self.close_workers()
            flags=getattr(subprocess,'CREATE_NO_WINDOW',0)
            self.pool=[subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'--split-worker'],cwd=str(ROOT),stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True,encoding='utf-8',bufsize=1,creationflags=flags) for _ in range(self.threads)]
        return self.pool

    def close_workers(self):
        for worker in self.pool or []:
            try:
                worker.stdin.close()
                worker.wait(timeout=2)
            except Exception:
                worker.kill()
        self.pool=None

    def parallel(self,legal,hard,soft_ms):
        pool=self.workers()
        parts=[legal[i::self.threads] for i in range(self.threads)]
        for worker,part in zip(pool,parts):
            worker.stdin.write(json.dumps([self.engine_path,self.weights,self.fen,self.moves,part,hard,soft_ms])+chr(10))
            worker.stdin.flush()
        results=[json.loads(worker.stdout.readline() or 'null') for worker in pool]
        result=combine(results)
        self.info(result)
        return result

    def ponder(self,move,think_ms):
        self.stop()
        self.position.play(move)
        self.moves.append(move)
        self.pondering=dict(move=move,think_ms=think_ms,started=time.monotonic())
        self.cancel=threading.Event()
        cancel=self.cancel
        def work():
            try:
                self.search(self.position,time_ms=120000,max_depth=64,weights=self.weights,should_stop=cancel.is_set)
            except Exception:
                pass
        self.thread=threading.Thread(target=work,daemon=True)
        self.thread.start()

    def stop(self):
        if self.thread is not None and self.thread.is_alive():
            self.cancel.set()
            self.thread.join()
        self.thread=None

    def handle(self,line):
        parts=line.split()
        if not parts:
            return True
        command=parts[0]
        if command=='quit':
            self.stop()
            self.close_workers()
            return False
        if command=='isready':
            self.send('readyok')
        elif command=='identify':
            self.send(f"id ChessK {sys.implementation.name} {'.'.join(map(str,sys.version_info[:3]))} model {self.model}")
        elif command=='load-model':
            self.stop()
            self.load_model(' '.join(parts[1:]))
        elif command=='load-default':
            self.stop()
            self.load_default()
            self.send('ok model DEFAULT')
        elif command=='options':
            for item in parts[1:]:
                key,_,value=item.partition('=')
                if key=='threads':
                    self.threads=max(1,min(16,int(value)))
                    self.close_workers()
                elif key=='book':
                    self.use_book=value=='on'
            self.send(f"ok threads {self.threads} book {'on' if self.use_book else 'off'}")
        elif command=='position':
            self.stop()
            self.pondering=None
            fen=' '.join(parts[1:parts.index('moves')]) if 'moves' in parts else ' '.join(parts[1:])
            moves=parts[parts.index('moves')+1:] if 'moves' in parts else []
            self.set_position(fen,moves)
            self.send('ok position')
        elif command=='go':
            values=dict(item.partition('=')[::2] for item in parts[1:])
            self.go(int(values.get('think','1500')),values.get('soft','0')=='1')
        elif command=='ponder':
            self.ponder(parts[1],int(parts[2]) if len(parts)>2 else 1500)
        elif command=='stop':
            self.stop()
            self.send('ok stopped')
        else:
            self.send('error unknown command '+command)
        return True


def split_worker():
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            result=_split_search(tuple(json.loads(line)))
        except Exception as error:
            result=dict(move=None,error=str(error))
        sys.stdout.write(json.dumps(result)+chr(10))
        sys.stdout.flush()


def main():
    if '--split-worker' in sys.argv:
        split_worker()
        return
    server=Server()
    server.send('ready')
    for line in sys.stdin:
        try:
            if not server.handle(line.strip()):
                break
        except Exception as error:
            server.send('error '+str(error).replace('\n',' '))


if __name__=='__main__':
    main()
