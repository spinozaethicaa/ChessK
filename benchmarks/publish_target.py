import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import re
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from engine import Position
from evolution import qualifies
from game_report import pgn
from league import summarize
import training


def verify(protocol,result):
    rows=result['results']
    summary=summarize(rows)
    for key,value in summary.items():
        if result[key]!=value:
            raise ValueError('Result summary mismatch: '+key)
    if not qualifies(result):
        raise ValueError('The candidate has not passed the 75% / 128-game gate.')
    if len(protocol['positions'])*2!=len(rows):
        raise ValueError('Incomplete opening pairs.')
    if len({' '.join(fen.split()[:4]) for fen in protocol['positions']})!=len(protocol['positions']):
        raise ValueError('Confirmation requires distinct starting positions.')
    for index,row in enumerate(rows):
        if row['fen']!=protocol['positions'][index//2] or row['candidate_side']!=(1 if index%2==0 else -1):
            raise ValueError('Opening/color pairing mismatch.')
        position=Position(row['fen'])
        for move in row['moves']:
            if position.play(move) is None:
                raise ValueError('Illegal move in verification record.')
        status=position.status()
        if row['reason']=='mate':
            expected=0. if position.turn==row['candidate_side'] else 1.
            valid=status=='mate'
        elif row['reason'] in ('rules_draw','stalemate'):
            expected=.5
            valid=status in ('draw','stalemate')
        else:
            expected=.5
            valid=row['reason']=='censored' and len(row['moves'])==protocol['ply_limit']
        if not valid or row['score']!=expected:
            raise ValueError('Incorrect terminal result.')
    return summary


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('experiment')
    args=parser.parse_args()
    root=Path(args.experiment).resolve()
    protocol=json.loads((root/'protocol.json').read_text(encoding='utf-8'))
    data=json.loads((root/'result.json').read_text(encoding='utf-8'))
    result=data['match']
    summary=verify(protocol,result)
    baseline=json.loads(Path('runs/target75/baseline.json').read_text(encoding='utf-8'))
    if protocol['baseline']['baseline_id']!=baseline['baseline_id'] or result['opponent_engine']!=baseline['reference_engine']:
        raise ValueError('The opponent is not the frozen applied model.')
    if data['weights']!=protocol['weights'] or result['budget_ms']!=protocol['budget_ms']:
        raise ValueError('Candidate or time control mismatch.')
    snapshot=Path(protocol['candidate_engine'])
    source=snapshot.read_text(encoding='utf-8')
    module=re.search(r'from benchmarks\.(candidate_fast_[a-f0-9]+) import',source)
    if module is None:
        raise ValueError('Missing frozen evaluation implementation.')
    fast=(snapshot.parent/(module[1]+'.py')).read_text(encoding='utf-8')
    source=source.replace('from benchmarks.'+module[1]+' import','from fast_eval import')
    revision=hashlib.sha256((source+fast).encode()).hexdigest()[:16]
    if snapshot.stem!='candidate_engine_'+revision:
        raise ValueError('Frozen engine integrity mismatch.')
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    archive=Path('runs/target75')/('accepted-'+stamp)
    archive.mkdir()
    for name in ('engine.py','fast_eval.py'):
        (archive/('previous-'+name)).write_bytes(Path(name).read_bytes())
    with training.training_lease():
        old=training.load_checkpoint('best')
        if old:
            training.atomic_json(Path('runs')/('best-archive-'+stamp+'.json'),old)
        Path('engine.py').write_text(source,encoding='utf-8')
        Path('fast_eval.py').write_text(fast,encoding='utf-8')
        checkpoint=dict(engine='ChessK',version=8,engine_revision=9,feature_count=len(data['weights']),weights=data['weights'],method='game-selected-positional-evaluation',promotion='paired_game_improvement',target_score=.75,baseline_id=baseline['baseline_id'],reference_engine=str(snapshot.resolve()),source_revision=revision,assessment=result,proof=str(root/'protocol.json'),steps=1,total_steps=1,seed=protocol['seed'],run_id='target75-'+stamp,profile='deep',workers=4,saved_at=datetime.now(timezone.utc).isoformat())
        training.atomic_json(Path('runs/best-model.json'),checkpoint)
        training.atomic_json(Path('runs/latest-model.json'),checkpoint)
        event=dict(type='league_best',timestamp=checkpoint['saved_at'],run_id=checkpoint['run_id'],generation=1,summary=summary,path=str(Path('runs/best-model.json').resolve()))
        (Path('runs')/(checkpoint['run_id']+'.jsonl')).write_text(json.dumps(event)+'\n',encoding='utf-8')
    (root/'verification.pgn').write_text(pgn(result,'ChessK applied-model 75 percent verification'),encoding='utf-8')
    training.atomic_json(root/'publication.json',dict(checkpoint=str(Path('runs/best-model.json').resolve()),source_revision=revision,published_at=stamp,summary=summary))
    print('\033[96mNEW BEST SAVED / '+json.dumps(summary)+'\033[0m',flush=True)


if __name__=='__main__':
    main()
