import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from engine import Position, features, evaluate
import training


def dataset():
    rows = []
    seen = set()
    sources = list(Path('.qa').glob('league-v8*/*.json'))+list(Path('.qa').glob('*v8-audit/result.json'))
    for path in sorted(sources):
        data = json.loads(path.read_text(encoding='utf-8'))
        result = data.get('match',data.get('confirmation',data.get('screen',data)))
        if not isinstance(result,dict):
            continue
        for game in result.get('results',[]):
            if game.get('reason') not in ('mate','stalemate','rules_draw') or not game.get('fen'):
                continue
            identifier = (game['fen'],tuple(game['moves']))
            if identifier in seen:
                continue
            seen.add(identifier)
            target = game['score'] if game['candidate_side']==1 else 1-game['score']
            group = int(hashlib.sha256(' '.join(game['fen'].split()[:4]).encode()).hexdigest(),16)%5
            p = Position(game['fen'])
            for ply,move in enumerate(game['moves']):
                played = p.play(move)
                if played is None:
                    raise ValueError('Illegal move in recorded game: '+str(path))
                if ply<12 or ply%6 or p.in_check() or played.captured:
                    continue
                f = features(p)
                bias = evaluate(p,[0.]*160)
                rows.append((group,[(j,x/400) for j,x in enumerate(f) if x],target,bias/400,' '.join(p.fen().split()[:4])))
    held_keys = {row[4] for row in rows if row[0]==0}
    train = [row for row in rows if row[0]!=0 and row[4] not in held_keys]
    held = [row for row in rows if row[0]==0]
    return train,held,len(seen)


def probability(row,weights):
    z = max(-30,min(30,row[3]+sum(weights[j]*x for j,x in row[1])))
    return 1/(1+math.exp(-z))


def loss(rows,weights):
    total = 0.
    for row in rows:
        p = max(1e-12,min(1-1e-12,probability(row,weights)))
        total -= row[2]*math.log(p)+(1-row[2])*math.log(1-p)
    return total/len(rows)


def bounds(j):
    if j==0:
        return 100.,100.
    if j<5:
        base=(100,320,335,500,950)[j]
        return base*.8,base*1.2
    if 24<=j<29:
        return -80.,80.
    if 48<=j<144:
        return -80.,80.
    if j>=144:
        return -10.,35.
    return -100.,150.


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('name')
    parser.add_argument('--anchor',default='runs/target75/dynamic-seed.json')
    parser.add_argument('--epochs',type=int,default=40)
    args = parser.parse_args()
    root = Path('runs/target75')/args.name
    root.mkdir(exist_ok=False)
    started = time.perf_counter()
    train,held,games = dataset()
    if len(held)<100 or len(train)<500:
        raise ValueError('Insufficient independent recorded games.')
    anchor = training.load_checkpoint(args.anchor)['weights']
    weights = anchor[:]
    first,second = [0.]*160,[0.]*160
    step,best = 0,loss(held,weights)
    rng = random.Random(81126000)
    meta = dict(version=8,engine_revision=9,method='game-outcome-adam',games=games,train_positions=len(train),holdout_positions=len(held),label='Actual game outcomes; held-out log loss is not playing strength or Elo.',promotion='unverified_candidate',starting_holdout_loss=best)
    training.atomic_json(root/'model.json',dict(meta,weights=weights,epoch=0,holdout_loss=best))
    print(json.dumps(meta),flush=True)
    for epoch in range(args.epochs):
        rng.shuffle(train)
        for offset in range(0,len(train),128):
            batch = train[offset:offset+128]
            gradient = [0.]*160
            for row in batch:
                error = probability(row,weights)-row[2]
                for j,x in row[1]:
                    gradient[j] += error*x/len(batch)
            step += 1
            for j,g in enumerate(gradient):
                first[j] = .9*first[j]+.1*g
                second[j] = .999*second[j]+.001*g*g
                change = .25*(first[j]/(1-.9**step))/(math.sqrt(second[j]/(1-.999**step))+1e-8)
                low,high = bounds(j)
                weights[j] = max(low,min(high,weights[j]-change-.0003*(weights[j]-anchor[j])))
        held_loss = loss(held,weights)
        improved = held_loss<best
        if improved:
            best = held_loss
            training.atomic_json(root/'model.json',dict(meta,weights=weights[:],epoch=epoch+1,holdout_loss=best))
        event = dict(epoch=epoch+1,train_loss=loss(train,weights),holdout_loss=held_loss,best_holdout_loss=best,validation_improved=improved,elapsed_seconds=round(time.perf_counter()-started,1))
        with (root/'training.jsonl').open('a',encoding='utf-8') as file:
            file.write(json.dumps(event)+'\n')
        print(json.dumps(event),flush=True)
    training.atomic_json(root/'optimizer.json',dict(weights=weights,first=first,second=second,step=step,epochs=args.epochs,anchor=anchor,random_state=rng.getstate()))


if __name__=='__main__':
    main()
