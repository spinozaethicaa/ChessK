from datetime import datetime, timezone
import json
import random
import time
from pathlib import Path
import hashlib
from engine import DEFAULT_WEIGHTS
from league import match, opening_suite, propose, fingerprint, freeze_engine


SETTINGS = {'fast':(40,8),'balanced':(100,10),'deep':(250,12)}


def rejection_reasons(result):
    reasons=[]
    if result.get('cancelled',False):
        reasons.append('Match cancelled; partial evidence cannot promote.')
    if result['games']<128 or result['pairs']<64:
        reasons.append('Requires 128 games and 64 color pairs.')
    if result['score']<.75:
        reasons.append(f"Score {result['score']:.2%} is below the 75.00% target.")
    if result['pair_lower_bound']<=.5:
        reasons.append('Paired evidence guard did not exceed 50%.')
    if result['censored']>result['games']//10:
        reasons.append('More than 10% of games were unfinished.')
    return reasons


def qualifies(result):
    return not rejection_reasons(result)


def run(storage,samples=3,seed=None,weights=None,on_event=None,should_stop=None,resume='latest',profile='balanced',workers=None):
    if samples is not None and (not isinstance(samples,int) or samples < 0):
        raise ValueError('Generation count must be nonnegative or None.')
    if profile not in SETTINGS:
        raise ValueError('Unknown profile.')
    workers = storage.DEFAULT_WORKERS if workers is None else workers
    if not isinstance(workers,int) or not 1 <= workers <= 32:
        raise ValueError('Worker count must be 1..32.')
    storage.RUNS.mkdir(exist_ok=True)
    parent = storage.load_checkpoint(resume) if weights is None else None
    best = storage.load_checkpoint('best') if (storage.RUNS/'best-model.json').exists() else None
    model = storage.validate_weights({'weights':weights}) if weights is not None else parent['weights'][:] if parent else DEFAULT_WEIGHTS[:]
    seed = int(seed if seed is not None else parent.get('seed',41)+1 if parent else 42)
    rng = random.Random(seed)
    previous = int(parent.get('total_steps',0)) if parent else 0
    if parent and parent.get('version') != 8 and weights is None:
        model = best['weights'][:] if best else DEFAULT_WEIGHTS[:]
        previous = 0
    stop = should_stop or (lambda:False)
    run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    started = time.perf_counter()
    log = storage.RUNS/f'{run_id}.jsonl'
    steps,games,promotions = 0,0,0
    budget,depth = SETTINGS[profile]
    candidate_engine,candidate_revision = freeze_engine()
    def emit(kind,**data):
        event = dict(data)
        event.update(type=kind,run_id=run_id,timestamp=datetime.now(timezone.utc).isoformat())
        with log.open('a',encoding='utf-8') as file:
            file.write(json.dumps(event)+'\n')
        if on_event:
            on_event(event)
    def payload(candidate,**extra):
        return dict(engine='ChessK',version=8,engine_revision=9,reference_engine=candidate_engine,source_revision=candidate_revision,target_score=.75,method='paired-game-evolution',weights=candidate[:],feature_count=len(candidate),steps=steps,total_steps=previous+steps,seed=seed,run_id=run_id,parent_run_id=parent.get('run_id') if parent else None,profile=profile,workers=workers,elapsed=round((time.perf_counter()-started)*1000),saved_at=datetime.now(timezone.utc).isoformat(),**extra)
    if best is None:
        best = payload(model,promotion='initial_baseline')
        storage.atomic_json(storage.RUNS/'best-model.json',best)
    storage.atomic_json(storage.RUNS/'latest-model.json',payload(model,promotion='unverified_candidate'))
    emit('league_start',generations=samples,seed=seed,workers=workers,budget_ms=budget,depth_limit=depth,previous_steps=previous)
    try:
        while not stop() and (samples is None or steps < samples):
            generation = steps+1
            train_seed,confirm_seed = rng.randrange(2**31),rng.randrange(2**31)
            train_fens = opening_suite(train_seed,6)
            confirm_fens = opening_suite(confirm_seed,64,train_fens)
            reference = best.get('reference_engine') or candidate_engine
            sources = Path(__file__).with_name('engine.py').read_bytes()+Path(__file__).with_name('fast_eval.py').read_bytes()
            protocol = dict(generation=generation,screen_seed=train_seed,confirm_seed=confirm_seed,screen_positions=train_fens,confirm_positions=confirm_fens,opponent=fingerprint(best['weights']),opponent_engine=reference or 'current',candidate_engine_hash=hashlib.sha256(sources).hexdigest(),budget_ms=budget,depth=depth)
            storage.atomic_json(storage.RUNS/f'{run_id}-generation-{generation}-protocol.json',protocol)
            contenders = []
            for index in range(4):
                if stop():
                    break
                candidate = propose(model,rng,index if previous+steps == 0 else index+4*(previous+steps),seeded=previous+steps == 0)
                result = match(candidate,best['weights'],train_fens,budget=budget,depth=depth,limit=180,workers=workers,stop=stop,opponent_engine=reference,candidate_engine=candidate_engine,on_game=lambda e:emit('league_game',stage='screen',generation=generation,candidate=index+1,**e))
                games += result['games']
                if result['cancelled']:
                    break
                contenders.append((result['score'],candidate,result))
                storage.atomic_json(storage.RUNS/f'{run_id}-g{generation}-c{index+1}.json',dict(weights=candidate,screen=result))
                emit('league_candidate',generation=generation,candidate=index+1,summary={k:v for k,v in result.items() if k!='results'})
            if stop() or len(contenders)<4:
                break
            score,candidate,screen = max(contenders,key=lambda item:(item[0],item[2]['pair_lower_bound'],-item[2]['censored']))
            if score > .5:
                model = candidate[:]
                emit('league_confirm',generation=generation,message='Frozen candidate; 128 fresh color-paired games. Target: at least 75% score.')
                confirmation = match(model,best['weights'],confirm_fens,budget=budget,depth=depth,limit=240,workers=workers,stop=stop,opponent_engine=reference,candidate_engine=candidate_engine,on_game=lambda e:emit('league_game',stage='confirmation',generation=generation,candidate=0,**e))
                games += confirmation['games']
                storage.atomic_json(storage.RUNS/f'{run_id}-generation-{generation}-confirmation.json',confirmation)
                promoted = qualifies(confirmation)
                if promoted:
                    storage.atomic_json(storage.RUNS/f'best-archive-{run_id}-{generation}.json',best)
                    best = payload(model,promotion='paired_game_improvement',assessment=confirmation)
                    best.update(steps=steps+1,total_steps=previous+steps+1)
                    storage.atomic_json(storage.RUNS/'best-model.json',best)
                    promotions += 1
                    emit('league_best',generation=generation,summary={k:v for k,v in confirmation.items() if k!='results'},path=str(storage.RUNS/'best-model.json'))
                else:
                    emit('league_rejected',generation=generation,reasons=rejection_reasons(confirmation),summary={k:v for k,v in confirmation.items() if k!='results'})
            else:
                model = best['weights'][:]
            steps += 1
            storage.atomic_json(storage.RUNS/'latest-model.json',payload(model,promotion='candidate',screen_score=score))
    finally:
        storage.atomic_json(storage.RUNS/'latest-model.json',payload(model,promotion='candidate'))
    result = payload(model,type='league_complete',stopped=bool(stop()),accepted=steps,games=games,promotions=promotions,best_model=best,best_checkpoint=str(storage.RUNS/'best-model.json'),log=str(log))
    emit('league_complete',**result)
    storage.atomic_json(storage.RUNS/'latest-run.json',[result])
    return result
