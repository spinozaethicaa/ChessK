import argparse
import heapq
import json
import multiprocessing
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))

import engine
from engine_server import BOOK,book_key
from league import OPENINGS


def score_move(task):
    fen,move,weights,depth=task
    p=engine.Position(fen)
    p.play(move)
    if not p.moves():
        return move,30000 if p.in_check() else 0
    if p.drawn():
        return move,0
    r=engine.search(p,time_ms=10**7,max_depth=depth,weights=weights)
    return move,-r['score']


def main():
    multiprocessing.freeze_support()
    parser=argparse.ArgumentParser(description='Build the ChessK opening book with the ChessK engine itself.')
    parser.add_argument('--weights',required=True)
    parser.add_argument('--depth',type=int,default=5)
    parser.add_argument('--nodes',type=int,default=160)
    parser.add_argument('--max-ply',type=int,default=12)
    parser.add_argument('--margin',type=int,default=30)
    parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--output',default=str(BOOK))
    args=parser.parse_args()
    data=json.loads(Path(args.weights).read_text(encoding='utf-8'))
    weights=data['weights'] if isinstance(data,dict) else data
    book={}
    queue=[]
    counter=0
    seeded=0
    for line in OPENINGS:
        p=engine.Position()
        for move in line.split():
            key=book_key(p.fen())
            entries=book.setdefault(key,[])
            if not any(m==move for m,_ in entries):
                entries.append([move,100])
                seeded+=1
            p.play(move)
        heapq.heappush(queue,(-1./len(OPENINGS),counter,p.fen(),len(line.split())))
        counter+=1
    seeded_keys=set(book)
    started=time.time()
    with multiprocessing.get_context('spawn').Pool(args.workers) as pool:
        while queue and len(book)-len(seeded_keys)<args.nodes:
            negative,_,fen,ply=heapq.heappop(queue)
            key=book_key(fen)
            if key in book and key not in seeded_keys or ply>=args.max_ply:
                continue
            p=engine.Position(fen)
            legal=[m.uci() for m in p.moves()]
            if not legal or key in seeded_keys:
                continue
            scored=sorted(pool.map(score_move,[(fen,m,weights,args.depth) for m in legal]),key=lambda x:-x[1])
            best=scored[0][1]
            chosen=[(m,s) for m,s in scored if s>=best-args.margin][:3]
            entries=[[m,max(1,100-3*(best-s))] for m,s in chosen]
            book[key]=entries
            total=sum(w for _,w in entries)
            for m,w in entries:
                q=engine.Position(fen)
                q.play(m)
                heapq.heappush(queue,(negative*w/total,counter,q.fen(),ply+1))
                counter+=1
            print(f"{len(book)}/{args.nodes} ply={ply} p={-negative:.3f} {key[:40]} -> {' '.join(f'{m}:{w}' for m,w in entries)} {time.time()-started:.0f}s",flush=True)
    meta=dict(depth=args.depth,nodes=len(book),seeded_moves=seeded,seed_lines=OPENINGS,max_ply=args.max_ply,margin=args.margin,weights=Path(args.weights).name,engine='ChessK '+str(engine.SEARCH_DEFAULTS),created=time.strftime('%Y-%m-%dT%H:%M:%S'),method='Seeded with the eight mainstream opening lines in league.OPENINGS; beyond them every legal move is searched to a fixed depth by the ChessK engine and moves within the margin of the best are kept with linear weights.')
    Path(args.output).write_text(json.dumps(dict(meta=meta,positions=book),indent=0),encoding='utf-8')
    print('book written',args.output,meta,flush=True)


if __name__=='__main__':
    main()
