import argparse
import json
import multiprocessing
import sys
import time
from datetime import datetime,timezone
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

import training
from evolution import SETTINGS
from league import opening_suite,run_games,summarize
from model_library import ModelLibrary,model_search,read_json


def excluded_positions(library):
    result=[]
    for path in library.jobs.glob('*/round-*/positions-*.json'):
        result.extend(read_json(path)['positions'])
    for path in (library.root/'experiments').glob('positions-*.json'):
        result.extend(read_json(path)['positions'])
    return result


def main():
    multiprocessing.freeze_support()
    parser=argparse.ArgumentParser(description='Play two archived ChessK models against each other with their own archived engines.')
    parser.add_argument('candidate')
    parser.add_argument('opponent')
    parser.add_argument('--pairs',type=int,default=64)
    parser.add_argument('--profile',choices=tuple(SETTINGS),default='deep')
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--seed',type=int,default=time.time_ns()%2147483647)
    args=parser.parse_args()
    library=ModelLibrary()
    candidate=library.load(args.candidate)
    opponent=library.load(args.opponent)
    for model in (candidate,opponent):
        model_search(model)
    folder=library.root/'experiments'
    folder.mkdir(exist_ok=True)
    tag=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    label=f"compare-{candidate['model_name']}-vs-{opponent['model_name']}-{args.profile}-{tag}"
    fens=opening_suite(args.seed,args.pairs,excluded_positions(library))
    training.atomic_json(folder/f'positions-{label}.json',dict(seed=args.seed,positions=fens,label=label))
    budget,depth=SETTINGS[args.profile]
    tasks=[(f'{o:03d}:{c}',(fens[o],candidate['weights'],opponent['weights'],side,budget,depth,240,opponent['reference_engine'],candidate['reference_engine'])) for o in range(len(fens)) for c,side in (('w',1),('b',-1))]
    sides={key:task[3] for key,task in tasks}
    started=time.monotonic()
    done={}
    def on_result(key,game):
        done[key]=dict(game,fen=fens[int(key.split(':')[0])],candidate_side=sides[key])
        if len(done)%16==0 or len(done)==len(tasks):
            q=summarize(list(done.values()))
            print(f"{len(done)}/{len(tasks)} W/D/L {q['wins']}/{q['draws']-q['censored']}/{q['losses']} unfinished={q['censored']} score={q['score']:.1%} {time.monotonic()-started:.0f}s",flush=True)
    results,cancelled=run_games(tasks,workers=args.workers,on_result=on_result)
    rows=[done[key] for key,_ in tasks if key in done]
    q=summarize(rows)
    report=dict(label=label,candidate=candidate['model_name'],opponent=opponent['model_name'],candidate_engine=candidate['reference_engine'],opponent_engine=opponent['reference_engine'],profile=args.profile,budget_ms=budget,depth_limit=depth,ply_limit=240,seed=args.seed,cancelled=cancelled,wall_seconds=round(time.monotonic()-started),**q,results=rows)
    training.atomic_json(folder/f'{label}.json',report)
    print(json.dumps({k:v for k,v in report.items() if k!='results'},indent=1))


if __name__=='__main__':
    main()
