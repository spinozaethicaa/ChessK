import json
import multiprocessing
import time
from datetime import datetime,timezone
from pathlib import Path
import training
from engine import Position
from evolution import SETTINGS
from league import opening_suite,run_games,summarize
from model_library import model_search,read_json
import texel


ROOT=Path(__file__).resolve().parent
SUITE=ROOT/'benchmarks'/'mate-suite.json'


def mates_within(pos,n):
    for m in pos.moves():
        pos.make(m)
        try:
            if delivers(pos,n):
                return True
        finally:
            pos.undo()
    return False


def delivers(pos,n):
    if n==1:
        return pos.in_check() and not pos.moves()
    replies=pos.moves()
    if not replies:
        return pos.in_check()
    for reply in replies:
        pos.make(reply)
        try:
            if not mates_within(pos,n-1):
                return False
        finally:
            pos.undo()
    return True


def solutions(fen,n):
    pos=Position(fen)
    result=[]
    for m in pos.moves():
        pos.make(m)
        try:
            if delivers(pos,n):
                result.append(m.uci())
        finally:
            pos.undo()
    return result


def _classify(fen):
    one=solutions(fen,1)
    if one:
        return dict(fen=fen,mate_in=1,solutions=one)
    two=solutions(fen,2)
    if two:
        return dict(fen=fen,mate_in=2,solutions=two)
    return None


def build_mate_suite(paths,per_depth=150,workers=4):
    candidates,seen=[],set()
    for game in texel.collect_games(paths):
        if game['white'] not in (0.,1.):
            continue
        p=Position(game['fen'])
        fens=[]
        for move in game['moves']:
            fens.append(p.fen())
            if p.play(move) is None:
                break
        if p.status()!='mate':
            continue
        for back in (1,3):
            if len(fens)>=back:
                fen=fens[-back]
                key=' '.join(fen.split()[:4])
                if key not in seen:
                    seen.add(key)
                    candidates.append(fen)
    with multiprocessing.get_context('spawn').Pool(workers) as pool:
        rows=[row for row in pool.map(_classify,candidates,chunksize=4) if row]
    suite=[row for row in rows if row['mate_in']==1][:per_depth]+[row for row in rows if row['mate_in']==2][:per_depth]
    return dict(created_at=datetime.now(timezone.utc).isoformat(),method='Positions one and three plies before a recorded checkmate; every first move that forces mate within the stated number of moves was proven by exhaustive search.',positions=suite)


def _solve(task):
    engine,weights,fen,ms,depth=task
    module=texel.engine_module(engine)
    result=module.search(module.Position(fen),time_ms=ms,max_depth=depth,weights=weights,cpu_budget=True)
    return result['move'],result['depth'],result['score']


def run_tactics(model,ms=250,depth=12,workers=4,suite_path=SUITE):
    model_search(model)
    suite=read_json(suite_path)['positions']
    tasks=[(model['reference_engine'],model['weights'],row['fen'],ms,depth) for row in suite]
    with multiprocessing.get_context('spawn').Pool(workers) as pool:
        answers=pool.map(_solve,tasks,chunksize=2)
    report=dict(model=model['model_name'],engine=Path(model['reference_engine']).name,ms=ms,depth_limit=depth,by_depth={},failures=[])
    for row,(move,reached,score) in zip(suite,answers):
        bucket=report['by_depth'].setdefault(str(row['mate_in']),dict(total=0,solved=0))
        bucket['total']+=1
        if move in row['solutions']:
            bucket['solved']+=1
        else:
            report['failures'].append(dict(fen=row['fen'],mate_in=row['mate_in'],played=move,solutions=row['solutions'],depth=reached))
    report['solved']=sum(b['solved'] for b in report['by_depth'].values())
    report['total']=len(suite)
    return report


def excluded_positions(library):
    result=[]
    for path in library.jobs.glob('*/round-*/positions-*.json'):
        result.extend(read_json(path)['positions'])
    for path in (library.root/'experiments').glob('positions-*.json'):
        result.extend(read_json(path)['positions'])
    return result


def run_gauntlet(library,candidate_name,opponent_names,pairs=32,profile='deep',workers=4,seed=None,stop=lambda:False,on_progress=None):
    candidate=library.load(candidate_name)
    model_search(candidate)
    folder=library.root/'experiments'
    folder.mkdir(exist_ok=True)
    budget,depth=SETTINGS[profile]
    seed=time.time_ns()%2147483647 if seed is None else seed
    reports=[]
    for index,name in enumerate(opponent_names):
        opponent=library.load(name)
        model_search(opponent)
        tag=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
        label=f"gauntlet-{candidate['model_name']}-vs-{opponent['model_name']}-{profile}-{tag}"
        fens=opening_suite(seed+index*7919,pairs,excluded_positions(library))
        training.atomic_json(folder/f'positions-{label}.json',dict(seed=seed+index*7919,positions=fens,label=label))
        tasks=[(f'{o:03d}:{c}',(fens[o],candidate['weights'],opponent['weights'],side,budget,depth,240,opponent['reference_engine'],candidate['reference_engine'])) for o in range(len(fens)) for c,side in (('w',1),('b',-1))]
        sides={key:task[3] for key,task in tasks}
        done={}
        started=time.monotonic()
        def on_result(key,game):
            done[key]=dict(game,fen=fens[int(key[:3])],candidate_side=sides[key])
            if on_progress and (len(done)%16==0 or len(done)==len(tasks)):
                on_progress(dict(opponent=opponent['model_name'],completed=len(done),total=len(tasks),summary=summarize(list(done.values())),elapsed_seconds=round(time.monotonic()-started)))
        _,cancelled=run_games(tasks,workers=workers,stop=stop,on_result=on_result)
        rows=[done[key] for key,_ in tasks if key in done]
        report=dict(label=label,candidate=candidate['model_name'],opponent=opponent['model_name'],profile=profile,budget_ms=budget,depth_limit=depth,cancelled=cancelled,wall_seconds=round(time.monotonic()-started),**summarize(rows),results=rows)
        training.atomic_json(folder/f'{label}.json',report)
        reports.append({k:v for k,v in report.items() if k!='results'})
        if cancelled:
            break
    return reports
