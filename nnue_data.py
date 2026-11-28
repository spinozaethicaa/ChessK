import argparse
import json
import multiprocessing
import random
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))

from league import opening_suite,reference_search
import texel


def play_and_label(task):
    engine_path,weights,fen,seed,move_ms,label_ms,skip,every=task
    search=reference_search(engine_path)
    module=sys.modules[search.__module__]
    rng=random.Random(seed)
    p=module.Position(fen)
    fens=[]
    for ply in range(240):
        if not p.moves() or p.drawn():
            break
        if ply>=skip and ply%every==0 and texel.quiet(p):
            fens.append(p.fen())
        r=search(p,time_ms=move_ms,max_depth=10,weights=weights,cpu_budget=True)
        p.play(r['move'])
    status=p.status()
    if status=='mate':
        white=0. if p.turn==1 else 1.
    elif status in ('draw','stalemate'):
        white=.5
    else:
        white=None
    rows=[]
    for item in fens:
        q=module.Position(item)
        r=search(q,time_ms=label_ms,max_depth=12,weights=weights,cpu_budget=True)
        score=r['score']*q.turn
        if abs(score)>=29000:
            continue
        rows.append(dict(fen=item,score=score,depth=r['depth'],result=white))
    return rows


def main():
    multiprocessing.freeze_support()
    parser=argparse.ArgumentParser(description='Generate labelled positions for the ChessK NNUE correction network.')
    parser.add_argument('engine')
    parser.add_argument('weights')
    parser.add_argument('output')
    parser.add_argument('--games',type=int,default=2000)
    parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--move-ms',type=int,default=40)
    parser.add_argument('--label-ms',type=int,default=150)
    parser.add_argument('--seed',type=int,default=1)
    args=parser.parse_args()
    data=json.loads(Path(args.weights).read_text(encoding='utf-8'))
    weights=data['weights'] if isinstance(data,dict) else data
    fens=opening_suite(args.seed,args.games)
    tasks=[(str(Path(args.engine).resolve()),weights,fen,args.seed*100003+i,args.move_ms,args.label_ms,8,2) for i,fen in enumerate(fens)]
    output=Path(args.output)
    output.parent.mkdir(parents=True,exist_ok=True)
    started=time.time()
    count=0
    with multiprocessing.get_context('spawn').Pool(args.workers) as pool, output.open('a',encoding='utf-8') as file:
        for index,rows in enumerate(pool.imap_unordered(play_and_label,tasks,chunksize=1),1):
            for row in rows:
                file.write(json.dumps(row)+'\n')
            count+=len(rows)
            file.flush()
            if index%25==0:
                print(f'{index}/{len(tasks)} games, {count} positions, {time.time()-started:.0f}s',flush=True)
    print(f'done {count} positions in {time.time()-started:.0f}s',flush=True)


if __name__=='__main__':
    main()
