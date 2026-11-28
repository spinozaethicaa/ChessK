from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, TimeoutError, wait
import hashlib
import math
import multiprocessing
import random
import time
import importlib.util
import sys
from pathlib import Path
from engine import Position, DEFAULT_WEIGHTS, search


_CANCEL = None
_REFERENCES = {}


def freeze_engine():
    root = Path(__file__).resolve().parent
    source = (root/'engine.py').read_text(encoding='utf-8')
    fast = (root/'fast_eval.py').read_text(encoding='utf-8')
    net_path = root/'nnue_net.py'
    net = net_path.read_text(encoding='utf-8') if net_path.exists() and 'from nnue_net import' in fast else ''
    identifier = hashlib.sha256((source+fast+net).encode()).hexdigest()[:16]
    folder = root/'benchmarks'
    folder.mkdir(exist_ok=True)
    fast_name = 'candidate_fast_'+identifier
    path = folder/('candidate_engine_'+identifier+'.py')
    if net:
        net_name = 'candidate_net_'+identifier
        (folder/(net_name+'.py')).write_text(net,encoding='utf-8')
        fast = fast.replace('from nnue_net import','from benchmarks.'+net_name+' import')
    (folder/(fast_name+'.py')).write_text(fast,encoding='utf-8')
    path.write_text(source.replace('from fast_eval import','from benchmarks.'+fast_name+' import'),encoding='utf-8')
    return str(path),identifier


def reference_search(path):
    if path not in _REFERENCES:
        spec=importlib.util.spec_from_file_location('chessk_reference_'+str(len(_REFERENCES)),path)
        module=importlib.util.module_from_spec(spec)
        sys.modules[spec.name]=module
        spec.loader.exec_module(module)
        _REFERENCES[path]=module.search
    return _REFERENCES[path]


def initialize(cancel,candidate=None,opponent=None):
    global _CANCEL
    _CANCEL = cancel
    if candidate is not None:
        from fast_eval import compile_weights
        compile_weights(tuple(candidate))
        compile_weights(tuple(opponent))


OPENINGS = [
    'e2e4 e7e5 g1f3 b8c6 f1b5 a7a6',
    'e2e4 e7e5 g1f3 b8c6 f1c4 g8f6',
    'e2e4 c7c5 g1f3 d7d6 d2d4 c5d4',
    'e2e4 e7e6 d2d4 d7d5 b1c3 g8f6',
    'd2d4 d7d5 c2c4 e7e6 b1c3 g8f6',
    'd2d4 g8f6 c2c4 g7g6 b1c3 f8g7',
    'c2c4 e7e5 b1c3 g8f6 g1f3 b8c6',
    'g1f3 d7d5 g2g3 g8f6 f1g2 e7e6',
]


def opening_suite(seed,count,excluded=()):
    rng = random.Random(seed)
    result = []
    seen = {' '.join(fen.split()[:4]) for fen in excluded}
    while len(result) < count:
        p = Position()
        for move in OPENINGS[len(result)%len(OPENINGS)].split():
            p.play(move)
        for _ in range(2+2*rng.randrange(3)):
            legal = p.moves()
            if not legal:
                break
            p.make(rng.choice(legal))
        key = ' '.join(p.fen().split()[:4])
        if p.in_check() or p.drawn() or not p.moves() or key in seen:
            continue
        seen.add(key)
        result.append(p.fen())
    return result


def balanced_opening_suite(seed,count,reference,weights,excluded=(),stop=lambda:False,on_progress=None):
    searcher = reference_search(reference)
    position_type = sys.modules[searcher.__module__].Position
    candidates = opening_suite(seed,max(count*6,64),excluded)
    accepted,evaluations = [],[]
    for index,fen in enumerate(candidates):
        if stop():
            raise InterruptedError('Opening preparation stopped.')
        result = searcher(position_type(fen),time_ms=500,max_depth=6,weights=weights,cpu_budget=True,should_stop=stop)
        if stop():
            raise InterruptedError('Opening preparation stopped.')
        if result['depth']>=3 and abs(result['score'])<=80:
            accepted.append(fen)
            evaluations.append(dict(score_cp=result['score'],depth=result['depth']))
            if on_progress:
                on_progress(dict(tested=index+1,accepted=len(accepted),required=count))
            if len(accepted)==count:
                return accepted,evaluations
        elif on_progress and (index+1)%8==0:
            on_progress(dict(tested=index+1,accepted=len(accepted),required=count))
    raise RuntimeError('Insufficient balanced starting positions; choose another seed.')


def play_game(task):
    fen,candidate,opponent,side,budget,depth,limit = task[:7]
    opponent_search = reference_search(task[7]) if len(task)>7 and task[7] else search
    candidate_search = reference_search(task[8]) if len(task)>8 and task[8] else search
    p = Position(fen)
    candidate_position = sys.modules[candidate_search.__module__].Position(fen)
    opponent_position = sys.modules[opponent_search.__module__].Position(fen)
    moves = []
    nodes = 0
    for ply in range(limit+1):
        if _CANCEL is not None and _CANCEL.is_set():
            return dict(score=.5,reason='cancelled',moves=moves,nodes=nodes)
        legal = p.moves()
        if not legal:
            score = (0. if p.turn == side else 1.) if p.in_check() else .5
            return dict(score=score,reason='mate' if p.in_check() else 'stalemate',moves=moves,nodes=nodes)
        if p.drawn():
            return dict(score=.5,reason='rules_draw',moves=moves,nodes=nodes)
        if ply == limit:
            return dict(score=.5,reason='censored',moves=moves,nodes=nodes)
        searcher = candidate_search if p.turn==side else opponent_search
        search_position = candidate_position if p.turn==side else opponent_position
        result = searcher(search_position,time_ms=budget,max_depth=depth,weights=candidate if p.turn == side else opponent,cpu_budget=True,should_stop=_CANCEL.is_set if _CANCEL is not None else None)
        p.play(result['move'])
        candidate_position.play(result['move'])
        opponent_position.play(result['move'])
        moves.append(result['move'])
        nodes += result['nodes']


def summarize(games):
    scores = [g['score'] for g in games]
    pairs = [(scores[i]+scores[i+1])/2 for i in range(0,len(scores)-1,2)]
    mean = sum(scores)/len(scores) if scores else .5
    variance = sum((x-mean)**2 for x in pairs)/max(1,len(pairs)-1)
    lower = mean-2.1*math.sqrt(variance/len(pairs)) if len(pairs)>1 else 0.
    return dict(games=len(games),pairs=len(pairs),score=mean,wins=scores.count(1.),draws=scores.count(.5),losses=scores.count(0.),censored=sum(g['reason']=='censored' for g in games),pair_lower_bound=lower)


def match(candidate,opponent,fens,budget=80,depth=6,limit=160,workers=4,stop=lambda:False,on_game=None,opponent_engine=None,candidate_engine=None,on_result=None,on_wait=None):
    tasks = [(fen,candidate,opponent,side,budget,depth,limit,opponent_engine,candidate_engine) for fen in fens for side in (1,-1)]
    games = []
    context = multiprocessing.get_context('spawn')
    cancel = context.Event()
    with ProcessPoolExecutor(max_workers=workers,mp_context=context,initializer=initialize,initargs=(cancel,candidate,opponent)) as pool:
        pending = [pool.submit(play_game,task) for task in tasks]
        try:
            last_wait=time.monotonic()
            for index,future in enumerate(pending):
                while True:
                    try:
                        game = future.result(timeout=.2)
                        break
                    except TimeoutError:
                        if stop():
                            cancel.set()
                            for item in pending:
                                item.cancel()
                            return dict(cancelled=True,**summarize(games),results=games)
                        if on_wait and time.monotonic()-last_wait>=5:
                            on_wait(dict(completed=len(games),total=len(tasks)))
                            last_wait=time.monotonic()
                if stop() or game['reason']=='cancelled':
                    cancel.set()
                    return dict(cancelled=True,**summarize(games),results=games)
                game.update(fen=tasks[index][0],candidate_side=tasks[index][3])
                games.append(game)
                if on_result:
                    on_result(dict(index=index+1,total=len(tasks),game=game))
                if on_game:
                    on_game(dict(index=index+1,total=len(tasks),summary=summarize(games)))
        except BaseException:
            cancel.set()
            for future in pending:
                future.cancel()
            raise
    return dict(cancelled=False,**summarize(games),results=games,budget_ms=budget,depth_limit=depth,ply_limit=limit,opponent_engine=opponent_engine or 'current',candidate_engine=candidate_engine or 'current')


def run_games(tasks,workers=4,stop=lambda:False,on_result=None,on_wait=None):
    results = {}
    if not tasks:
        return results,False
    context = multiprocessing.get_context('spawn')
    cancel = context.Event()
    with ProcessPoolExecutor(max_workers=workers,mp_context=context,initializer=initialize,initargs=(cancel,)) as pool:
        futures = {pool.submit(play_game,task):key for key,task in tasks}
        pending = set(futures)
        last_wait = time.monotonic()
        try:
            while pending:
                done,pending = wait(pending,timeout=.2,return_when=FIRST_COMPLETED)
                for future in done:
                    game = future.result()
                    if game['reason']=='cancelled':
                        continue
                    key = futures[future]
                    results[key] = game
                    if on_result:
                        on_result(key,game)
                if stop():
                    cancel.set()
                    for item in pending:
                        item.cancel()
                    return results,True
                if on_wait and time.monotonic()-last_wait>=5:
                    on_wait(dict(completed=len(results),total=len(futures)))
                    last_wait = time.monotonic()
        except BaseException:
            cancel.set()
            for item in pending:
                item.cancel()
            raise
    return results,False


def propose(anchor,rng,index,seeded=False):
    model = anchor[:]
    if seeded and index<3:
        scale = 2.
        for j,value in {8:12,9:6,13:15,14:8,15:45,18:8,19:12,20:10,21:20,22:12}.items():
            model[j] = max(-120.,min(120.,model[j]+scale*value))
        mobility_scale = (.65,1.,1.4)[index]
        model[144:152] = [4*mobility_scale,5*mobility_scale,2*mobility_scale,mobility_scale,4*mobility_scale,10.,8.,8.]
    elif index%5 == 0:
        for j in (5,6,7):
            model[j] = max(1.,min(100.,model[j]*rng.uniform(.8,1.2)))
        for j in range(1,5):
            model[j] = max(DEFAULT_WEIGHTS[j]*.8,min(DEFAULT_WEIGHTS[j]*1.2,model[j]*rng.uniform(.95,1.05)))
    else:
        group = list(range(8,24)) if index%5==1 else list(range(24,48)) if index%5==2 else list(range(48,144)) if index%5==3 else list(range(144,152))
        for j in rng.sample(group,6):
            model[j] = max(-120.,min(120.,model[j]+rng.gauss(0,max(2.,abs(model[j])*.2))))
    return model


def fingerprint(weights):
    return hashlib.sha256(repr(weights).encode()).hexdigest()
