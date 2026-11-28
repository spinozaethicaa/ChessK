import argparse
import json
from pathlib import Path
import random
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import training
from league import match, opening_suite, balanced_opening_suite, freeze_engine, fingerprint


def candidates(anchor,seed):
    rng = random.Random(seed)
    result = [anchor[:]]
    for index in range(5):
        weights = anchor[:]
        if index<2:
            factor = .65 if index==0 else 1.4
            for j in range(144,149):
                weights[j] *= factor
        elif index==2:
            for j in (15,18,21,22,149,150):
                weights[j] *= 1.5
        else:
            for j in rng.sample(list(range(5,24))+list(range(144,152)),12):
                weights[j] += rng.gauss(0,max(2,abs(weights[j])*.25))
            for j in range(1,5):
                weights[j] *= rng.uniform(.96,1.04)
        result.append(weights)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('name')
    parser.add_argument('--seed',type=int,required=True)
    parser.add_argument('--anchor',default='runs/target75/dynamic-seed.json')
    parser.add_argument('--pairs',type=int,default=8)
    parser.add_argument('--budget',type=int,default=100)
    parser.add_argument('--depth',type=int,default=10)
    parser.add_argument('--balanced',action='store_true')
    args = parser.parse_args()
    root = Path('runs/target75')/args.name
    if root.exists():
        raise ValueError('Choose a new run name to preserve previous evidence.')
    root.mkdir()
    anchor = training.load_checkpoint(args.anchor)['weights']
    baseline = json.loads(Path('runs/target75/baseline.json').read_text(encoding='utf-8'))
    engine,revision = freeze_engine()
    excluded = []
    for p in Path('runs/target75').glob('*/protocol.json'):
        excluded.extend(json.loads(p.read_text(encoding='utf-8')).get('positions',[]))
    positions,opening_scores = balanced_opening_suite(args.seed,args.pairs,baseline['reference_engine'],baseline['weights'],excluded) if args.balanced else (opening_suite(args.seed,args.pairs,excluded),[])
    population = candidates(anchor,args.seed)
    training.atomic_json(root/'protocol.json',dict(positions=positions,opening_scores=opening_scores,population=population,baseline=baseline,candidate_engine=engine,source_revision=revision,budget_ms=args.budget,depth_limit=args.depth,stage='training_screen_only'))
    scores = []
    start = time.perf_counter()
    for index,weights in enumerate(population):
        def report(e):
            if e['index']%8==0:
                print(json.dumps(dict(candidate=index+1,**e)),flush=True)
        result = match(weights,baseline['weights'],positions,budget=args.budget,depth=args.depth,limit=240,workers=4,opponent_engine=baseline['reference_engine'],candidate_engine=engine,on_game=report)
        record = dict(weights=weights,match=result,candidate_id=fingerprint(weights),source_revision=revision,reference_engine=engine,promotion='unverified_training_candidate',version=8,total_steps=index+1)
        training.atomic_json(root/f'candidate-{index+1}.json',record)
        scores.append((result['score'],-result['censored'],index,record))
        leader = max(scores,key=lambda row:row[:2])
        training.atomic_json(root/'training-leader.json',leader[3])
        print(json.dumps(dict(type='training_progress',candidate=index+1,score=result['score'],leader=leader[2]+1,leader_score=leader[0],elapsed_seconds=round(time.perf_counter()-start,1))),flush=True)
    print(json.dumps(dict(type='training_complete',leader=max(scores,key=lambda row:row[:2])[2]+1,needs_independent_confirmation=True)),flush=True)


if __name__=='__main__':
    main()
