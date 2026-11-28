import hashlib
import json
import math
import multiprocessing
import random
import sys
from pathlib import Path
import engine as current_engine
from league import reference_search


VALUES = (0,100,320,330,500,950,20000)
DEAD = frozenset(list(range(152,160))+list(range(172,176))+list(range(188,192)))
_SHARD = None


def engine_module(path=None):
    if not path:
        return current_engine
    return sys.modules[reference_search(str(Path(path).resolve())).__module__]


def normalize_record(row):
    game = row.get('game',row) if isinstance(row,dict) else None
    if not isinstance(game,dict) or not game.get('fen') or not isinstance(game.get('moves'),list):
        return None
    if game.get('reason') not in ('mate','stalemate','rules_draw'):
        return None
    if 'white_score' in game:
        white = float(game['white_score'])
    elif 'candidate_side' in game and 'score' in game:
        white = game['score'] if game['candidate_side']==1 else 1-game['score']
    else:
        return None
    return dict(fen=game['fen'],moves=list(game['moves']),white=white)


def iter_game_files(paths):
    for path in paths:
        path = Path(path)
        try:
            if path.suffix=='.jsonl':
                for line in path.read_text(encoding='utf-8').splitlines():
                    if line.strip():
                        yield json.loads(line)
            else:
                data = json.loads(path.read_text(encoding='utf-8'))
                stack = [data]
                while stack:
                    item = stack.pop()
                    if isinstance(item,dict):
                        if 'moves' in item and 'fen' in item and 'reason' in item:
                            yield item
                        else:
                            stack.extend(item.values())
                    elif isinstance(item,list):
                        stack.extend(item)
        except (OSError,ValueError):
            continue


def collect_games(paths,exclude_fens=()):
    blocked = {' '.join(f.split()[:4]) for f in exclude_fens}
    seen,games = set(),[]
    for row in iter_game_files(paths):
        game = normalize_record(row)
        if game is None or ' '.join(game['fen'].split()[:4]) in blocked:
            continue
        key = (game['fen'],tuple(game['moves']))
        if key in seen:
            continue
        seen.add(key)
        games.append(game)
    return games


def quiet(p):
    if p.in_check():
        return False
    turn = p.turn
    board = p.board
    for m in p.pseudo(True):
        if m.promotion:
            return False
        victim = VALUES[abs(m.captured)] if not m.ep else 100
        attacker = VALUES[abs(board[m.start])]
        if victim>attacker or not p.attacked(m.end,-turn):
            return False
    return True


def group_of(fen):
    return int(hashlib.sha256(' '.join(fen.split()[:4]).encode()).hexdigest()[:8],16)


def _extract_chunk(task):
    engine_path,games,skip,per_game,seed = task
    module = engine_module(engine_path)
    zeros = [0.]*current_engine.WEIGHT_COUNT
    rng = random.Random(seed)
    rows = []
    for game in games:
        p = module.Position(game['fen'])
        picks = []
        for ply,move in enumerate(game['moves']):
            if p.play(move) is None:
                break
            if ply+1<skip or p.drawn() or not p.moves():
                continue
            if quiet(p):
                picks.append(p.fen())
        if len(picks)>per_game:
            picks = rng.sample(picks,per_game)
        group = group_of(game['fen'])
        for fen in picks:
            q = module.Position(fen)
            f = module.features(q)
            fixed = module.evaluate(q,zeros)
            index = tuple(j for j,x in enumerate(f) if x)
            rows.append((group,index,tuple(f[j] for j in index),float(fixed),game['white']))
    return rows


def build_dataset(games,engine_path=None,skip=10,per_game=40,seed=1,workers=4):
    chunks = [games[i:i+40] for i in range(0,len(games),40)]
    tasks = [(engine_path,chunk,skip,per_game,seed+i) for i,chunk in enumerate(chunks)]
    if workers<=1 or len(tasks)<=1:
        parts = [_extract_chunk(t) for t in tasks]
    else:
        with multiprocessing.get_context('spawn').Pool(workers) as pool:
            parts = pool.map(_extract_chunk,tasks)
    return [row for part in parts for row in part]


def split(rows,holdout=.2,salt=0):
    train,held = [],[]
    for row in rows:
        (held if ((row[0]*2654435761+salt)%1000)/1000<holdout else train).append(row)
    return train,held


def _shard_init(rows):
    global _SHARD
    _SHARD = rows


def _shard_eval(args):
    weights,scale,want_gradient = args
    return evaluate_rows(_SHARD,weights,scale,want_gradient)


def evaluate_rows(rows,weights,scale,want_gradient=True):
    loss = 0.
    gradient = [0.]*current_engine.WEIGHT_COUNT if want_gradient else None
    for _,index,values,fixed,target in rows:
        z = fixed
        for j,x in zip(index,values):
            z += weights[j]*x
        z *= scale
        if z>30:
            z = 30.
        elif z<-30:
            z = -30.
        p = 1/(1+math.exp(-z))
        loss -= target*math.log(max(p,1e-12))+(1-target)*math.log(max(1-p,1e-12))
        if want_gradient:
            d = (p-target)*scale
            for j,x in zip(index,values):
                gradient[j] += d*x
    return loss,gradient,len(rows)


class Evaluator:
    def __init__(self,rows,workers=1):
        self.rows = rows
        self.pool = None
        if workers>1 and len(rows)>4000:
            size = math.ceil(len(rows)/workers)
            context = multiprocessing.get_context('spawn')
            self.pools = []
            for i in range(workers):
                pool = context.Pool(1,initializer=_shard_init,initargs=(rows[i*size:(i+1)*size],))
                self.pools.append(pool)
            self.pool = True

    def __call__(self,weights,scale,want_gradient=True):
        if not self.pool:
            loss,gradient,n = evaluate_rows(self.rows,weights,scale,want_gradient)
        else:
            parts = [pool.apply_async(_shard_eval,((weights,scale,want_gradient),)) for pool in self.pools]
            loss,gradient,n = 0.,[0.]*current_engine.WEIGHT_COUNT if want_gradient else None,0
            for part in parts:
                l,g,c = part.get()
                loss += l
                n += c
                if want_gradient:
                    for j in range(current_engine.WEIGHT_COUNT):
                        gradient[j] += g[j]
        n = max(1,n)
        return loss/n,[g/n for g in gradient] if want_gradient else None

    def close(self):
        if self.pool:
            for pool in self.pools:
                pool.close()
                pool.join()
            self.pool = None


def feature_scales(rows):
    total = [0.]*current_engine.WEIGHT_COUNT
    for _,index,values,_,_ in rows:
        for j,x in zip(index,values):
            total[j] += x*x
    return [math.sqrt(t/max(1,len(rows))) for t in total]


def fit_scale(evaluator,weights):
    low,high = 1e-4,3e-2
    for _ in range(40):
        a = low+(high-low)*.382
        b = low+(high-low)*.618
        if evaluator(weights,a,False)[0]<evaluator(weights,b,False)[0]:
            high = b
        else:
            low = a
    return (low+high)/2


def bounds(j,parent):
    if 1<=j<=4:
        return parent[j]*.75,parent[j]*1.25
    if 144<=j<152:
        return -40.,40.
    return -250.,250.


def fit(evaluator,parent,scale,scales,lam=1e-3,iterations=300,step_cp=3.,frozen=(0,),on_progress=None):
    trainable = [j for j in range(current_engine.WEIGHT_COUNT) if j not in frozen and j not in DEAD and scales[j]>1e-6]
    w = parent[:]
    m = [0.]*current_engine.WEIGHT_COUNT
    v = [0.]*current_engine.WEIGHT_COUNT
    best = None
    for t in range(1,iterations+1):
        loss,gradient = evaluator(w,scale)
        reg = 0.
        for j in trainable:
            delta = (w[j]-parent[j])*scales[j]*scale
            reg += lam*delta*delta
            gradient[j] += 2*lam*delta*scales[j]*scale
        total = loss+reg
        if best is None or total<best[0]:
            best = (total,w[:],loss)
        rate = step_cp*(0.1+0.9*(1-t/iterations))
        for j in trainable:
            g = gradient[j]
            m[j] = .9*m[j]+.1*g
            v[j] = .999*v[j]+.001*g*g
            mh = m[j]/(1-.9**t)
            vh = v[j]/(1-.999**t)
            low,high = bounds(j,parent)
            w[j] = min(high,max(low,w[j]-rate/scales[j]*mh/(math.sqrt(vh)+1e-12)))
        if on_progress and t%25==0:
            on_progress(dict(iteration=t,loss=loss,regularized=total))
    return best[1],best[2]


def rounded(weights):
    return [float(round(w,2)) for w in weights]
