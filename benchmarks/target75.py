import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import training
from league import match, opening_suite, balanced_opening_suite, fingerprint


def freeze_engine():
    engine = Path('engine.py').read_text(encoding='utf-8')
    fast = Path('fast_eval.py').read_text(encoding='utf-8')
    identifier = hashlib.sha256((engine+fast).encode()).hexdigest()[:16]
    fast_name = 'candidate_fast_'+identifier
    engine_path = Path('benchmarks/candidate_engine_'+identifier+'.py')
    Path('benchmarks/'+fast_name+'.py').write_text(fast,encoding='utf-8')
    engine_path.write_text(engine.replace('from fast_eval import','from benchmarks.'+fast_name+' import'),encoding='utf-8')
    return str(engine_path.resolve()),identifier


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('name')
    parser.add_argument('--weights',default='.qa/league-v8d/confirmation.json')
    parser.add_argument('--pairs',type=int,default=16)
    parser.add_argument('--seed',type=int,required=True)
    parser.add_argument('--budget',type=int,default=100)
    parser.add_argument('--depth',type=int,default=10)
    parser.add_argument('--candidate-engine')
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--balanced',action='store_true')
    args = parser.parse_args()
    baseline = json.loads(Path('runs/target75/baseline.json').read_text(encoding='utf-8'))
    candidate = training.load_checkpoint(args.weights)['weights']
    root = Path('runs/target75')/args.name
    if root.exists():
        raise ValueError('Experiment name already exists; evidence is immutable.')
    root.mkdir()
    excluded = []
    for protocol in Path('runs/target75').glob('*/protocol.json'):
        excluded.extend(json.loads(protocol.read_text(encoding='utf-8')).get('positions',[]))
    candidate_engine,revision = freeze_engine() if not args.candidate_engine else (args.candidate_engine,hashlib.sha256(Path(args.candidate_engine).read_bytes()).hexdigest())
    positions,opening_scores = balanced_opening_suite(args.seed,args.pairs,baseline['reference_engine'],baseline['weights'],excluded) if args.balanced else (opening_suite(args.seed,args.pairs,excluded),[])
    protocol = dict(weights=candidate,baseline=baseline,positions=positions,opening_filter='reference depth >=3, absolute score <=80cp' if args.balanced else 'unfiltered randomized continuations',opening_scores=opening_scores,seed=args.seed,budget_ms=args.budget,depth_limit=args.depth,candidate_engine=candidate_engine,candidate_revision=revision,candidate_id=fingerprint(candidate),minimum_score=.75,minimum_games=128,ply_limit=240)
    training.atomic_json(root/'protocol.json',protocol)
    started = time.perf_counter()
    def report(event):
        event['elapsed_seconds'] = round(time.perf_counter()-started,1)
        with (root/'games.jsonl').open('a',encoding='utf-8') as file:
            file.write(json.dumps(event)+'\n')
        if event['index']%8 == 0:
            print(json.dumps(event),flush=True)
    result = match(candidate,baseline['weights'],positions,budget=args.budget,depth=args.depth,limit=240,workers=args.workers,opponent_engine=baseline['reference_engine'],candidate_engine=candidate_engine,on_game=report)
    result['elapsed_seconds'] = round(time.perf_counter()-started,1)
    result['target_passed'] = result['games']>=128 and result['score']>=.75 and result['pair_lower_bound']>.5 and result['censored']<=result['games']//10
    training.atomic_json(root/'result.json',dict(weights=candidate,match=result))
    print(json.dumps({k:v for k,v in result.items() if k!='results'}),flush=True)


if __name__ == '__main__':
    main()
