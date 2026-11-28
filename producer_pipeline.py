from datetime import datetime,timezone
import hashlib
import json
import math
import platform
import sys
from pathlib import Path
import random
import re
import time
import traceback
import training
from engine import Position
from evolution import SETTINGS
from league import balanced_opening_suite,freeze_engine,opening_suite,run_games,summarize,fingerprint
from model_library import ModelLibrary,identity,now,read_json,valid_name
import texel
import spsa


PIPELINE_VERSION=3
INTERPRETER=f'{sys.implementation.name} {platform.python_version()}'
METHODS=('spsa','evolution')
SPSA_ITERATIONS=192
SPSA_BLOCK=32
DEV_STAGE_PAIRS=32
DEV_MAX_PAIRS=320
TARGET=.70
CONFIRM_PAIRS=64
SCREEN_PAIRS=24
STAGE_PAIRS=8
CANDIDATES=6
PLY_LIMIT=240
H0,H1=.60,.70
LLR_BOUND=math.log(9)
LEADER_MARGIN=.04
LEADER_Z=1.
EVAL_GROUPS={
    'mobility':(144,145,146,147),
    'king_attack':(148,),
    'king_safety':(7,19,43),
    'pawn_structure':(16,17,18,40,41,42),
    'passed_pawns':(15,39,150),
    'rooks':(10,13,14,21,37,38),
    'minor_pieces':(6,8,9,20),
    'center_pawns':(5,23,29),
    'endgame_king':(22,46,149),
    'hanging_pieces':(151,),
    'bishop_pair':(12,36),
    'queen_activity':(11,35),
}
KINDS=('search','search','eval-group','eval-group','combo')


def source_manifest(path):
    path=Path(path).resolve()
    from model_library import snapshot_dependencies
    return {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [path]+snapshot_dependencies(path)}


def check_sources(manifest):
    if any(not Path(p).is_file() or hashlib.sha256(Path(p).read_bytes()).hexdigest()!=digest for p,digest in manifest.items()):
        raise ValueError('Frozen engine files changed or are missing; refusing an invalid comparison.')


def rejection_reasons(result):
    reasons=[]
    if result.get('cancelled'):
        reasons.append('Interrupted matches cannot promote a model.')
    if result['games']<128 or result['pairs']<64:
        reasons.append('At least 128 games / 64 color pairs are required.')
    if result['score']<TARGET:
        reasons.append(f"Score {result['score']:.2%} < required {TARGET:.0%}.")
    if result['pair_lower_bound']<=.5:
        reasons.append('Paired lower guard must exceed 50%.')
    if result['censored']>result['games']//10:
        reasons.append('Too many unfinished games: maximum 10%.')
    return reasons


def verify_result(result,fens):
    rows=result['results']
    if len(rows)!=2*len(fens) or len({' '.join(f.split()[:4]) for f in fens})!=len(fens):
        raise ValueError('Confirmation must contain complete, distinct color pairs.')
    for key,value in summarize(rows).items():
        if result[key]!=value:
            raise ValueError('Saved result summary does not match recorded games.')
    for index,row in enumerate(rows):
        if row['fen']!=fens[index//2] or row['candidate_side']!=(1 if index%2==0 else -1):
            raise ValueError('Opening or color mismatch.')
        p=Position(row['fen'])
        for move in row['moves']:
            if p.play(move) is None:
                raise ValueError('An illegal move was recorded.')
        status=p.status()
        if row['reason']=='mate':
            expected=0. if p.turn==row['candidate_side'] else 1.
            valid=status=='mate'
        elif row['reason'] in ('rules_draw','stalemate'):
            expected=.5
            valid=status in ('draw','stalemate')
        else:
            expected=.5
            valid=row['reason']=='censored' and len(row['moves'])==result['ply_limit']
        if not valid or row['score']!=expected:
            raise ValueError('Recorded game result does not match the final position.')


def pair_scores(rows):
    return [(rows[i]['score']+rows[i+1]['score'])/2 for i in range(0,len(rows)-1,2)]


def sequential_stats(pairs):
    n=len(pairs)
    if not n:
        return dict(pairs=0,score=.5,se=.5,llr=0.)
    mean=sum(pairs)/n
    variance=max(.01,sum((x-mean)**2 for x in pairs)/max(1,n-1))
    llr=n*(mean*(H1-H0)-(H1*H1-H0*H0)/2)/variance
    return dict(pairs=n,score=mean,se=math.sqrt(variance/n),llr=llr)


def screen_decision(stats,final):
    if stats['llr']<=-LLR_BOUND:
        return 'rejected',f"Sequential test favours <= {H0:.0%} (LLR {stats['llr']:.2f} <= {-LLR_BOUND:.2f})."
    if stats['llr']>=LLR_BOUND:
        return 'eligible',f"Sequential test favours >= {H1:.0%} (LLR {stats['llr']:.2f} >= {LLR_BOUND:.2f})."
    if final:
        if stats['llr']>0:
            return 'eligible',f"Screen complete; estimate {stats['score']:.1%} is closer to {H1:.0%} than {H0:.0%}."
        return 'rejected',f"Screen complete; estimate {stats['score']:.1%} is closer to {H0:.0%} than {H1:.0%}."
    return 'continue','Evidence inconclusive; more color pairs needed.'


def paired_difference(candidate,control):
    diffs=[candidate[i]-control[i] for i in range(min(len(candidate),len(control)))]
    n=len(diffs)
    if n<2:
        return dict(pairs=n,mean=0.,se=1.,z=0.)
    mean=sum(diffs)/n
    variance=sum((x-mean)**2 for x in diffs)/(n-1)
    se=math.sqrt(max(variance,1e-4)/n)
    return dict(pairs=n,mean=mean,se=se,z=mean/se)


def search_layout(module):
    if not hasattr(module,'SEARCH_SLOT'):
        return None
    slots=getattr(module,'SEARCH_SLOTS',tuple(range(module.SEARCH_SLOT,module.SEARCH_SLOT+len(module.SEARCH_NAMES))))
    return dict(slot=module.SEARCH_SLOT,slots=slots,names=module.SEARCH_NAMES,limits=module.SEARCH_LIMITS,current=module.search_parameters)


def normalized(weights,module):
    result=training.validate_weights({'weights':list(weights)})
    result+=[0.]*max(0,getattr(module,'WEIGHT_COUNT',len(result))-len(result))
    layout=search_layout(module)
    if layout:
        for slot,value in zip(layout['slots'],layout['current'](result)):
            if slot<len(result):
                result[slot]=float(value)
    return result


def mutate_search(weights,rng,layout,count):
    current=layout['current'](weights)
    changes=[]
    for index in rng.sample(range(len(layout['names'])),count):
        low,high=layout['limits'][index]
        value=current[index]
        proposal=value
        for _ in range(8):
            proposal=int(round(min(high,max(low,value*math.exp(rng.gauss(0,.35))))))
            if proposal!=value:
                break
        if proposal==value:
            proposal=min(high,value+1) if value<high else value-1
        weights[layout['slots'][index]]=float(proposal)
        changes.append(dict(slot=layout['slots'][index],name='search.'+layout['names'][index],before=value,after=proposal))
    return changes


def mutate_group(weights,rng,baseline):
    group=rng.choice(sorted(EVAL_GROUPS))
    factor=math.exp(rng.gauss(0,.35))
    changes=[]
    for j in EVAL_GROUPS[group]:
        noise=1. if j>=144 else 6.
        before=weights[j]
        low,high=(-40.,40.) if j>=144 else (-250.,250.)
        after=round(min(high,max(low,before*factor+rng.gauss(0,noise))),2)
        weights[j]=after
        changes.append(dict(slot=j,name='eval.'+group,before=before,after=after))
    return changes


def propose_candidates(leader,baseline,seed,round_number,layout):
    rng=random.Random(seed)
    rows=[dict(kind='control',parent=leader['id'],weights=leader['weights'][:],changes=[])]
    for index,kind in enumerate(KINDS):
        weights=leader['weights'][:]
        if kind=='search' and layout is None:
            kind='eval-group'
        if kind=='combo' and layout is None:
            kind='material'
        if kind=='search':
            changes=mutate_search(weights,rng,layout,2)
        elif kind=='eval-group':
            changes=mutate_group(weights,rng,baseline)
        elif kind=='combo':
            changes=mutate_search(weights,rng,layout,1)+mutate_group(weights,rng,baseline)
        else:
            changes=[]
            for j in (1,2,3,4):
                before=weights[j]
                weights[j]=round(min(baseline[j]*1.25,max(baseline[j]*.75,before*(1+rng.gauss(0,.06)))),2)
                changes.append(dict(slot=j,name='eval.material',before=before,after=weights[j]))
        rows.append(dict(kind=kind,parent=leader['id'],weights=training.validate_weights({'weights':weights}),changes=changes))
    for index,row in enumerate(rows,1):
        row['id']=f'r{round_number:06d}-c{index:02d}'
        row['fingerprint']=fingerprint(row['weights'])
    return rows


def describe_changes(changes):
    if not changes:
        return 'unchanged leader (control arm)'
    return ', '.join(f"{c['name']}[{c['slot']}] {c['before']:g}->{c['after']:g}" for c in changes)


def read_journal(path):
    rows={}
    if path.exists():
        for line in path.read_text(encoding='utf-8').splitlines():
            if line.strip():
                row=json.loads(line)
                rows.setdefault(row['key'],row['game'])
    return rows


class ProducerPipeline:
    def __init__(self,library=None,on_event=None):
        self.library=library or ModelLibrary()
        self.on_event=on_event or (lambda event:None)
        self.job=None
        self.state=None

    def save(self):
        self.state['updated_at']=now()
        training.atomic_json(self.job/'state.json',self.state)

    def emit(self,event_type,**values):
        event=dict(type=event_type,timestamp=now(),name=self.state['name'],**values)
        with (self.job/'events.jsonl').open('a',encoding='utf-8') as file:
            file.write(json.dumps(event,ensure_ascii=False)+'\n')
        self.state['last_event']=event
        self.save()
        self.on_event(event)

    def excluded(self):
        result=[]
        for job in self.library.jobs.iterdir():
            for path in job.glob('round-*/positions-*.json'):
                result.extend(read_json(path)['positions'])
        for path in (self.library.root/'experiments').glob('positions-*.json'):
            result.extend(read_json(path)['positions'])
        return result

    def openings(self,folder,stage,count,seed,stop):
        self.state['stage']='preparing-'+stage
        path=folder/('positions-'+stage+'.json')
        if path.exists():
            return read_json(path)['positions']
        excluded=self.excluded()
        for attempt in range(6):
            self.emit('preparing',stage=stage,round=self.state['round'],message=f'Preparing {count} independent starting positions; attempt {attempt+1}.')
            try:
                fens,scores=balanced_opening_suite(seed+attempt*7919,count,self.state['baseline']['reference_engine'],self.state['baseline']['weights'],excluded,stop=stop,on_progress=lambda progress:self.emit('openings',stage=stage,round=self.state['round'],**progress))
                training.atomic_json(path,dict(seed=seed+attempt*7919,positions=fens,reference_scores=scores,filter='Baseline only: depth >=3 and absolute evaluation <=80cp.',excluded_positions=len(excluded)))
                return fens
            except RuntimeError as error:
                self.emit('retry',message=str(error))
        raise RuntimeError('Could not prepare balanced openings. Saved progress can be resumed.')

    def task(self,job,budget,depth):
        if len(job)==3:
            fen,weights,side=job
            return (fen,weights,self.state['baseline']['weights'],side,budget,depth,PLY_LIMIT,self.state['baseline']['reference_engine'],self.state['candidate_engine'])
        fen,weights,side,opponent=job
        return (fen,weights,opponent,side,budget,depth,PLY_LIMIT,self.state['candidate_engine'],self.state['candidate_engine'])

    def play(self,label,journal,jobs,stop,progress,profile=None):
        budget,depth=SETTINGS[profile or self.state['profile']]
        done=read_journal(journal)
        missing=[(key,self.task(job,budget,depth)) for key,job in jobs.items() if key not in done]
        if done:
            self.emit('reused',stage=label,round=self.state['round'],games=len([k for k in jobs if k in done]),message='Completed games from an interrupted session are reused once; only missing games are played.')
        started=time.monotonic()
        fresh=[0]
        cost=self.state.setdefault('cost',dict(games=0,plies=0,nodes=0,budgeted_cpu_seconds=0.))
        def on_result(key,game):
            fen,side=jobs[key][0],jobs[key][2]
            game=dict(game,fen=fen,candidate_side=side)
            done[key]=game
            fresh[0]+=1
            cost['games']+=1
            cost['plies']+=len(game['moves'])
            cost['nodes']+=game.get('nodes',0)
            cost['budgeted_cpu_seconds']=round(cost['budgeted_cpu_seconds']+len(game['moves'])*budget/1000,1)
            with journal.open('a',encoding='utf-8') as file:
                file.write(json.dumps(dict(key=key,game=game))+'\n')
            elapsed=time.monotonic()-started
            remaining=len(jobs)-sum(1 for k in jobs if k in done)
            progress(key,game,done,dict(completed=len(jobs)-remaining,total=len(jobs),elapsed_seconds=round(elapsed,1),eta_seconds=round(elapsed/fresh[0]*remaining)))
        self.state['stage']=label
        self.emit('match_start',stage=label,round=self.state['round'],games=len(jobs),remaining=len(missing),budget_ms=budget,depth=depth,workers=self.state['workers'])
        _,cancelled=run_games(missing,workers=self.state['workers'],stop=stop,on_result=on_result,on_wait=lambda event:self.emit('thinking',stage=label,message=f"Workers playing / {len(jobs)-len(missing)+event['completed']}/{len(jobs)} games recorded / {time.monotonic()-started:.0f}s elapsed"))
        if cancelled or stop():
            raise InterruptedError('Stopped; completed games are journaled and will be reused once on resume.')
        return done

    def screen(self,folder,candidates,fens,stop):
        journal=folder/'screen-games.jsonl'
        summary_path=folder/'screen-summary.json'
        if summary_path.exists():
            return read_json(summary_path)
        decisions={row['id']:dict(decision='continue',reason='Not yet screened.') for row in candidates}
        stages=SCREEN_PAIRS//STAGE_PAIRS
        rows_by={}
        for stage in range(1,stages+1):
            stage_path=folder/f'screen-stage-{stage}.json'
            active=[row for row in candidates if row['kind']=='control' or decisions[row['id']]['decision']=='continue']
            if stage_path.exists():
                decisions=read_json(stage_path)['decisions']
                continue
            if not active:
                break
            openings=range((stage-1)*STAGE_PAIRS,stage*STAGE_PAIRS)
            jobs={f"{row['id']}:{o:02d}:{'w' if side==1 else 'b'}":(fens[o],row['weights'],side) for row in active for o in openings for side in (1,-1)}
            by_id={row['id']:row for row in candidates}
            def progress(key,game,done,info):
                cid=key.split(':')[0]
                rows=[done[k] for k in sorted(done) if k.startswith(cid+':')]
                q=summarize(rows)
                self.emit('game',stage=f'screen-{stage}',round=self.state['round'],candidate=cid,kind=by_id[cid]['kind'],index=info['completed'],total=info['total'],summary=q,elapsed_seconds=info['elapsed_seconds'],eta_seconds=info['eta_seconds'])
            done=self.play(f'screen-{stage}',journal,jobs,stop,progress)
            all_done=read_journal(journal)
            all_done.update(done)
            for row in candidates:
                keys=[f"{row['id']}:{o:02d}:{c}" for o in range(stage*STAGE_PAIRS) for c in ('w','b')]
                rows_by[row['id']]=[all_done[k] for k in keys if k in all_done]
            for row in active:
                stats=sequential_stats(pair_scores(rows_by[row['id']]))
                decision,reason=screen_decision(stats,stage==stages)
                if row['kind']=='control' and decision=='continue':
                    reason='Control arm always plays every screening pair.'
                decisions[row['id']]=dict(decision=decision,reason=reason,**stats)
                q=summarize(rows_by[row['id']])
                self.emit('screen_decision',round=self.state['round'],stage=stage,candidate=row['id'],kind=row['kind'],parent=row['parent'],decision=decision,reason=reason,pairs=stats['pairs'],score=stats['score'],se=stats['se'],llr=stats['llr'],wins=q['wins'],draws=q['draws']-q['censored'],losses=q['losses'],unfinished=q['censored'])
            training.atomic_json(stage_path,dict(stage=stage,decisions=decisions))
        all_done=read_journal(journal)
        result=dict(candidates={})
        for index,row in enumerate(candidates,1):
            keys=[f"{row['id']}:{o:02d}:{c}" for o in range(SCREEN_PAIRS) for c in ('w','b')]
            games=[all_done[k] for k in keys if k in all_done]
            q=summarize(games)
            stats=sequential_stats(pair_scores(games))
            entry=dict(id=row['id'],kind=row['kind'],parent=row['parent'],changes=row['changes'],fingerprint=row['fingerprint'],pair_scores=pair_scores(games),decision=decisions[row['id']],**{k:v for k,v in q.items()},se=stats['se'],llr=stats['llr'])
            result['candidates'][row['id']]=entry
            training.atomic_json(folder/f'screen-{index:02d}.json',dict(cancelled=False,**q,results=games,candidate=row['id'],kind=row['kind'],decision=decisions[row['id']]))
        training.atomic_json(summary_path,result)
        return result

    def confirm(self,folder,candidate,fens,stop):
        output=folder/'confirmation.json'
        if output.exists():
            result=read_json(output)
            self.emit('reused',stage='confirmation',round=self.state['round'],games=result['games'])
            return result
        journal=folder/'confirmation-games.jsonl'
        jobs={f"{o:02d}:{'w' if side==1 else 'b'}":(fens[o],candidate['weights'],side) for o in range(len(fens)) for side in (1,-1)}
        def progress(key,game,done,info):
            rows=[done[k] for k in sorted(done)]
            q=summarize(rows)
            self.emit('game',stage='confirmation',round=self.state['round'],candidate=candidate['id'],kind=candidate['kind'],index=info['completed'],total=info['total'],summary=q,elapsed_seconds=info['elapsed_seconds'],eta_seconds=info['eta_seconds'])
        done=self.play('confirmation',journal,jobs,stop,progress)
        rows=[done[f"{o:02d}:{c}"] for o in range(len(fens)) for c in ('w','b')]
        budget,depth=SETTINGS[self.state['profile']]
        result=dict(cancelled=False,**summarize(rows),results=rows,budget_ms=budget,depth_limit=depth,ply_limit=PLY_LIMIT,opponent_engine=self.state['baseline']['reference_engine'],candidate_engine=self.state['candidate_engine'],candidate=candidate['id'],kind=candidate['kind'],attempt=self.state.get('confirmation_attempts',0))
        training.atomic_json(output,result)
        return result

    def publish(self,candidate,result,fens,folder,screening):
        weights=candidate['weights']
        if rejection_reasons(result):
            raise ValueError('Unqualified candidate cannot be published.')
        verify_result(result,fens)
        check_sources(self.state['candidate_sources'])
        check_sources(self.state['baseline_sources'])
        if identity(self.library.active())!=self.state['baseline_id']:
            raise ValueError('Active best changed; refusing to replace a different incumbent.')
        module=texel.engine_module(self.state['candidate_engine'])
        layout=search_layout(module)
        model=dict(engine='ChessK',version=8,engine_revision=10 if layout else 9,weights=weights,feature_count=len(weights),reference_engine=self.state['candidate_engine'],source_revision=self.state['candidate_revision'],model_name=self.state['name'],parent_model=self.state['baseline']['model_name'],parent_identity=self.state['baseline_id'],method='automated-game-evolution-v2',promotion='producer_verified_70',verified=True,target_score=TARGET,target_passed=True,assessment=result,screening={k:v for k,v in screening.items() if k!='pair_scores'},candidate_id=candidate['id'],candidate_kind=candidate['kind'],candidate_parent=candidate['parent'],candidate_changes=candidate['changes'],confirmation_attempt=self.state.get('confirmation_attempts',0),search_parameters=dict(zip(layout['names'],layout['current'](weights))) if layout else None,proof=str(folder.resolve()),run_id=self.state['name'],seed=self.state['seed'],profile=self.state['profile'],workers=self.state['workers'],steps=self.state['round'],total_steps=self.state['round'],pipeline_version=PIPELINE_VERSION,interpreter=self.state.get('interpreter',INTERPRETER),saved_at=now())
        target=self.library.resolve_name(self.library.models,self.state['name'])
        if target.exists():
            stored=self.library.load(self.state['name'])
            if identity(stored)!=identity(model) or stored.get('proof')!=model['proof']:
                raise ValueError('Reserved model name already contains different evidence.')
            model=stored
        else:
            model=self.library.store(self.state['name'],model)
        if model['weights']!=weights or identity(model)!=identity(dict(weights=weights,source_revision=self.state['candidate_revision'],reference_engine=self.state['candidate_engine'])):
            raise ValueError('Archived weights differ from confirmed weights.')
        self.library.activate(model)
        self.state.update(status='complete',stage='ready',completed_rounds=self.state['round'],published_model=model['model_name'])
        self.emit('best',model=model['model_name'],candidate=candidate['id'],summary={k:v for k,v in result.items() if k!='results'},message='Verified model archived and selected for GUI apply.')

    def changed(self,weights):
        if self.state['candidate_revision']!=self.state['baseline'].get('source_revision'):
            return True
        module=texel.engine_module(self.state['candidate_engine'])
        return normalized(weights,module)!=normalized(self.state['baseline']['weights'],module)

    def setup(self,name,resume,profile,workers,seed,method,spsa_profile,dev_profile):
        self.job=self.library.resolve_name(self.library.jobs,name)
        if resume:
            if not (self.job/'state.json').exists():
                raise ValueError('Unknown production name.')
            self.state=read_json(self.job/'state.json')
            if self.state['status']=='complete':
                return False
            if self.state.get('pipeline_version',1) not in (2,3):
                raise ValueError('This job was created by the legacy producer (v1) with a different engine snapshot and protocol. Its records are preserved; start a new name to use the current producer.')
            self.state.setdefault('method','evolution')
            return True
        if self.job.exists() or self.library.resolve_name(self.library.models,name).exists():
            raise ValueError('Name already exists. Use resume NAME or choose a new name.')
        if method not in METHODS or spsa_profile not in SETTINGS or dev_profile not in SETTINGS:
            raise ValueError('Invalid method or profile.')
        baseline=self.library.active()
        if not baseline.get('model_name'):
            raise ValueError('Initialize the named model library first.')
        candidate_engine,revision=freeze_engine()
        self.job.mkdir()
        stored=dict(baseline)
        if isinstance(stored.get('assessment'),dict):
            stored['assessment']={k:v for k,v in stored['assessment'].items() if k!='results'}
        leader=dict(id='baseline:'+baseline['model_name'],kind='baseline',weights=baseline['weights'][:],round=0)
        self.state=dict(name=name,pipeline_version=PIPELINE_VERSION,method=method,status='created',stage='created',profile=profile,workers=workers,seed=seed,round=1,completed_rounds=0,leader=leader,baseline=stored,baseline_id=identity(baseline),candidate_engine=candidate_engine,candidate_revision=revision,candidate_sources=source_manifest(candidate_engine),baseline_sources=source_manifest(baseline['reference_engine']),target_score=TARGET,confirmation_games=2*CONFIRM_PAIRS,confirmation_attempts=0,confirmed_fingerprints=[],interpreter=INTERPRETER,created_at=now())
        if method=='spsa':
            module=texel.engine_module(candidate_engine)
            base=training.validate_weights({'weights':baseline['weights']})
            if hasattr(module,'network_loaded') and module.network_loaded() and len(base)>172 and not base[172]:
                base[172]=100.
            spec=spsa.tuning_spec(module,base)
            theta=spsa.initial_theta(spec,base,module)
            self.state.update(spsa_profile=spsa_profile,dev_profile=dev_profile,tuning_base=base,spec=spec,theta=theta,spsa_k=0,dev_base=dict(id='dev-0',weights=spsa.apply_theta(base,spec,theta),theta=theta[:],k=0),dev_accepted=0,dev_tests=0,release_tested=[])
        self.save()
        return True

    def recover(self):
        active=self.library.active()
        if active.get('model_name')==self.state['name'] and active.get('parent_identity')==self.state['baseline_id'] and active.get('target_passed') and active.get('verified'):
            if identity(self.library.load(self.state['name']))!=identity(active):
                raise ValueError('Published model archive mismatch.')
            self.state.update(status='complete',stage='ready',published_model=self.state['name'],completed_rounds=self.state['round'])
            self.emit('recovered',message='Publication had completed before interruption; model is already ready for apply.')
            return True
        if identity(active)!=self.state['baseline_id']:
            raise ValueError('Best differs from this job baseline. Use the original parent before resuming, or produce a new name.')
        return False

    def run(self,name,stop,resume=False,rounds=0,profile='deep',workers=4,seed=42,method='spsa',spsa_profile='fast',dev_profile='balanced'):
        valid_name(name)
        if rounds<0 or not 1<=workers<=32 or profile not in SETTINGS:
            raise ValueError('Invalid rounds, workers or profile.')
        with training.training_lease():
            if not self.setup(name,resume,profile,workers,seed,method,spsa_profile,dev_profile):
                self.on_event(dict(type='info',message='This production is already complete. Use models or best.'))
                return self.state
            try:
                check_sources(self.state['candidate_sources'])
                check_sources(self.state['baseline_sources'])
                if self.recover():
                    return self.state
                self.state['status']='running'
                self.emit('started',parent=self.state['baseline']['model_name'],method=self.state['method'],target=TARGET,profile=self.state['profile'],workers=self.state['workers'],engine=self.state['candidate_revision'],baseline_engine=self.state['baseline'].get('source_revision'),message='Existing models are protected. Stop is available; 0 rounds means until success.')
                limit=self.state['completed_rounds']+rounds if rounds else None
                loop=self.spsa_cycle if self.state['method']=='spsa' else self.evolution_round
                while not stop() and (limit is None or self.state['completed_rounds']<limit):
                    number=self.state['completed_rounds']+1
                    self.state['round']=number
                    folder=self.job/f'round-{number:06d}'
                    folder.mkdir(exist_ok=True)
                    if loop(number,folder,self.state['seed']+number*104729,stop):
                        return self.state
                    self.state['completed_rounds']=number
                    self.state.pop('confirming',None)
                    self.save()
                self.state['status']='paused' if stop() else 'round_limit'
                self.emit('paused',message='Progress saved. Resume continues the job; completed games are reused once.')
            except InterruptedError as error:
                self.state['status']='paused'
                self.emit('paused',message=str(error))
            except Exception as error:
                self.state['status']='error'
                (self.job/'last-error.txt').write_text(traceback.format_exc(),encoding='utf-8')
                self.emit('error',message=str(error))
                raise
            return self.state

    def try_confirm(self,number,folder,seed,candidate,entry,stop):
        self.state.update(last_screen_score=entry['score'],selected_candidate=entry['id'])
        if not (folder/'confirmation.json').exists() and self.state.get('confirming')!=number:
            self.state['confirmation_attempts']=self.state.get('confirmation_attempts',0)+1
            self.state['confirming']=number
        self.emit('selected',round=number,candidate=entry['id'],kind=entry['kind'],score=entry['score'],pairs=entry['pairs'],attempt=self.state['confirmation_attempts'],message='Screening selects a candidate; it is not a strength certification. Confirmation uses fresh openings never used before.')
        confirmation=self.openings(folder,'confirmation',CONFIRM_PAIRS,seed+2,stop)
        result=self.confirm(folder,candidate,confirmation,stop)
        self.state['last_confirmation']={k:v for k,v in result.items() if k!='results'}
        if candidate['fingerprint'] not in self.state['confirmed_fingerprints']:
            self.state['confirmed_fingerprints'].append(candidate['fingerprint'])
        reasons=rejection_reasons(result)
        if not reasons:
            self.publish(candidate,result,confirmation,folder,entry)
            return True
        self.emit('rejected',round=number,candidate=entry['id'],score=result['score'],wins=result['wins'],draws=result['draws']-result['censored'],losses=result['losses'],unfinished=result['censored'],lower_guard=result['pair_lower_bound'],reasons=reasons,message='Current best preserved. The confirmation result does not change the search leader or the dev base.')
        return False

    def evolution_round(self,number,folder,seed,stop):
        layout=search_layout(texel.engine_module(self.state['candidate_engine']))
        manifest=folder/'population.json'
        if not manifest.exists():
            candidates=propose_candidates(self.state['leader'],self.state['baseline']['weights'],seed,number,layout)
            training.atomic_json(manifest,dict(seed=seed,candidates=candidates,weights=[row['weights'] for row in candidates],engine=self.state['candidate_engine'],baseline_id=self.state['baseline_id'],leader=self.state['leader']['id']))
            for index,row in enumerate(candidates,1):
                training.atomic_json(folder/f'candidate-{index:02d}.json',dict(row,name=f"{self.state['name']}/r{number:06d}/c{index:02d}",reference_engine=self.state['candidate_engine'],status='unverified_candidate'))
            self.emit('round_start',round=number,leader=self.state['leader']['id'],candidates=len(candidates),message=f"Leader {self.state['leader']['id']} plus {len(candidates)-1} candidates; screening up to {SCREEN_PAIRS} color pairs each in stages of {STAGE_PAIRS}.")
            for row in candidates:
                self.emit('candidate',round=number,candidate=row['id'],kind=row['kind'],parent=row['parent'],changes=describe_changes(row['changes']))
        candidates=read_json(manifest)['candidates']
        fens=self.openings(folder,'screen',SCREEN_PAIRS,seed+1,stop)
        screening=self.screen(folder,candidates,fens,stop)
        entries=screening['candidates']
        control=next(e for e in entries.values() if e['kind']=='control')
        best_leader=None
        for entry in entries.values():
            if entry['kind']=='control':
                continue
            diff=paired_difference(entry['pair_scores'],control['pair_scores'])
            entry['versus_control']=diff
            if (diff['pairs']>=2*STAGE_PAIRS or entry['decision']['decision']=='eligible') and diff['mean']>=LEADER_MARGIN and diff['z']>=LEADER_Z and (best_leader is None or diff['mean']>best_leader[0]):
                best_leader=(diff['mean'],entry,diff)
        if best_leader:
            _,entry,diff=best_leader
            row=next(r for r in candidates if r['id']==entry['id'])
            self.state['leader']=dict(id=row['id'],kind=row['kind'],weights=row['weights'][:],round=number,parent=row['parent'],changes=row['changes'])
            self.emit('leader',round=number,candidate=row['id'],kind=row['kind'],delta=diff['mean'],se=diff['se'],z=diff['z'],pairs=diff['pairs'],message=f"New search leader: +{diff['mean']:.1%} paired score versus control on the same openings (z={diff['z']:.2f}). Screening evidence only.")
        else:
            self.emit('leader',round=number,candidate=self.state['leader']['id'],message=f'Leader kept: no candidate beat the control by >={LEADER_MARGIN:.0%} with z>={LEADER_Z:.1f} on paired openings.')
        eligible=[e for e in entries.values() if e['decision']['decision']=='eligible' and self.changed(next(r for r in candidates if r['id']==e['id'])['weights']) and e['fingerprint'] not in self.state['confirmed_fingerprints']]
        self.save()
        if eligible:
            entry=max(eligible,key=lambda e:(e['score']-e['se'],-e['censored']))
            candidate=next(r for r in candidates if r['id']==entry['id'])
            return self.try_confirm(number,folder,seed,candidate,entry,stop)
        best=max(entries.values(),key=lambda e:e['score'])
        self.emit('rejected',round=number,score=best['score'],candidate=best['id'],reasons=['No changed candidate passed the sequential screen; confirmation skipped.'])
        return False

    def dev_candidate(self,dev):
        base=self.state['baseline']['weights']
        changes=[dict(slot=j,name=f'slot.{j}',before=base[j] if j<len(base) else 0.,after=w) for j,w in enumerate(dev['weights']) if (base[j] if j<len(base) else 0.)!=w]
        return dict(id=dev['id'],kind='spsa-dev',parent=self.state['baseline']['model_name'],weights=dev['weights'],changes=changes,fingerprint=fingerprint(dev['weights']))

    def release_check(self,number,folder,seed,stop):
        dev=self.state['dev_base']
        candidate=self.dev_candidate(dev)
        if not self.changed(candidate['weights']) or candidate['fingerprint'] in self.state['confirmed_fingerprints']:
            return False
        self.emit('release_check',round=number,candidate=dev['id'],message=f"Release check: dev base {dev['id']} against the named best {self.state['baseline']['model_name']} at the release profile ({self.state['profile']}).")
        fens=self.openings(folder,'screen',SCREEN_PAIRS,seed+1,stop)
        screening=self.screen(folder,[candidate],fens,stop)
        entry=screening['candidates'][candidate['id']]
        if dev['id'] not in self.state['release_tested']:
            self.state['release_tested'].append(dev['id'])
        self.save()
        if entry['decision']['decision']=='eligible':
            return self.try_confirm(number,folder,seed,candidate,entry,stop)
        self.emit('rejected',round=number,candidate=dev['id'],score=entry['score'],reasons=['Dev base did not pass the release screen against the named best; internal tuning continues.'])
        return False

    def spsa_block(self,folder,k0,count,fens,stop):
        module_spec=self.state['spec']
        path=folder/f'spsa-block-{k0:06d}.json'
        if path.exists():
            block=read_json(path)
        else:
            theta=self.state['theta'][:]
            rows=[]
            for k in range(k0,k0+count):
                eta,c_scale=spsa.schedule(k)
                delta=spsa.perturbation(self.state['seed'],k,len(module_spec))
                plus,minus=spsa.perturbed(module_spec,theta,delta,c_scale)
                rows.append(dict(k=k,eta=eta,c_scale=c_scale,delta=delta,plus=spsa.apply_theta(self.state['tuning_base'],module_spec,plus),minus=spsa.apply_theta(self.state['tuning_base'],module_spec,minus)))
            block=dict(k0=k0,theta=theta,iterations=rows)
            training.atomic_json(path,block)
        jobs={}
        for row in block['iterations']:
            fen=fens[row['k']%len(fens)]
            for code,side in (('w',1),('b',-1)):
                jobs[f"s{row['k']}:{code}"]=(fen,row['plus'],side,row['minus'])
        def progress(key,game,done,info):
            if info['completed']%16==0 or info['completed']==info['total']:
                rows=[done[k] for k in jobs if k in done]
                self.emit('game',stage='spsa',round=self.state['round'],candidate=f"theta+ k{k0}-{k0+count-1}",kind='spsa',index=info['completed'],total=info['total'],summary=summarize(rows),elapsed_seconds=info['elapsed_seconds'],eta_seconds=info['eta_seconds'])
        done=self.play('spsa',folder/'spsa-games.jsonl',jobs,stop,progress,self.state['spsa_profile'])
        theta=block['theta'][:]
        before=theta[:]
        points=0.
        for row in block['iterations']:
            p=done[f"s{row['k']}:w"]['score']+done[f"s{row['k']}:b"]['score']
            points+=p
            theta=spsa.update(module_spec,theta,row['delta'],2*p-2,row['eta'])
        self.state['theta']=theta
        self.state['spsa_k']=k0+count
        moved=spsa.movers(module_spec,before,theta)
        self.emit('spsa_block',round=self.state['round'],k=k0+count,games=2*count,plus_score=points/(2*count),movers=moved,message=f"SPSA k={k0+count}: theta+ scored {points/(2*count):.1%} against theta- over {2*count} games; largest moves: "+', '.join(f"{m['name']} {m['before']}->{m['after']}" for m in moved[:3]))
        return theta

    def dev_test(self,number,folder,seed,candidate_weights,stop):
        output=folder/'dev-test.json'
        if output.exists():
            return read_json(output)
        path=folder/'positions-dev.json'
        if path.exists():
            fens=read_json(path)['positions']
        else:
            fens=opening_suite(seed+3,DEV_MAX_PAIRS,self.excluded())
            training.atomic_json(path,dict(seed=seed+3,positions=fens,filter='Unfiltered opening suite for internal dev testing; excluded from all later confirmations.'))
        dev=self.state['dev_base']
        journal=folder/'dev-games.jsonl'
        self.state['dev_tests']=self.state.get('dev_tests',0)+(0 if self.state.get('dev_testing')==number else 1)
        self.state['dev_testing']=number
        self.emit('dev_test_start',round=number,opponent=dev['id'],profile=self.state['dev_profile'],message=f"Dev test: SPSA candidate versus {dev['id']} at {self.state['dev_profile']}; SPRT +{spsa.DEV_ELO0:g} vs +{spsa.DEV_ELO1:g} Elo, at most {DEV_MAX_PAIRS} pairs.")
        decision,reason,stats=None,None,None
        stage=0
        while True:
            stage+=1
            pairs=min(DEV_MAX_PAIRS,stage*DEV_STAGE_PAIRS)
            jobs={f"d{o:03d}:{c}":(fens[o],candidate_weights,side,dev['weights']) for o in range(pairs) for c,side in (('w',1),('b',-1))}
            def progress(key,game,done,info):
                if info['completed']%32==0 or info['completed']==info['total']:
                    rows=[done[k] for k in jobs if k in done]
                    self.emit('game',stage='dev-test',round=number,candidate='spsa-candidate',kind='dev',index=info['completed'],total=info['total'],summary=summarize(rows),elapsed_seconds=info['elapsed_seconds'],eta_seconds=info['eta_seconds'])
            done=self.play('dev-test',journal,jobs,stop,progress,self.state['dev_profile'])
            rows=[done[f"d{o:03d}:{c}"] for o in range(pairs) for c in ('w','b')]
            stats=spsa.sprt(pair_scores(rows))
            decision,reason=spsa.sprt_decision(stats,DEV_MAX_PAIRS)
            q=summarize(rows)
            self.emit('dev_stage',round=number,pairs=stats['pairs'],score=stats['score'],elo=stats['elo'],se=stats['se'],llr=stats['llr'],wins=q['wins'],draws=q['draws']-q['censored'],losses=q['losses'],unfinished=q['censored'],decision=decision,reason=reason)
            if decision!='continue':
                break
        result=dict(decision=decision,reason=reason,**stats,**{k:v for k,v in summarize(rows).items() if k not in ('pairs','score')},opponent=dev['id'],profile=self.state['dev_profile'])
        training.atomic_json(output,result)
        self.state.pop('dev_testing',None)
        return result

    def spsa_cycle(self,number,folder,seed,stop):
        dev=self.state['dev_base']
        if dev['id'] not in self.state['release_tested']:
            if self.release_check(number,folder,seed,stop):
                return True
        path=folder/'positions-spsa.json'
        if path.exists():
            fens=read_json(path)['positions']
        else:
            fens=opening_suite(seed+5,SPSA_ITERATIONS,self.excluded())
            training.atomic_json(path,dict(seed=seed+5,positions=fens,filter='Unfiltered openings for SPSA perturbation games; excluded from all later confirmations.'))
        start=self.state.get('cycle_start_k')
        if start is None or self.state.get('cycle_round')!=number:
            start=self.state['spsa_k']
            self.state.update(cycle_start_k=start,cycle_round=number)
            self.save()
        self.emit('spsa_start',round=number,k=self.state['spsa_k'],parameters=len(self.state['spec']),profile=self.state['spsa_profile'],message=f"SPSA cycle {number}: {SPSA_ITERATIONS} perturbation pairs over {len(self.state['spec'])} parameters at {self.state['spsa_profile']}.")
        while self.state['spsa_k']<start+SPSA_ITERATIONS:
            k0=self.state['spsa_k']
            self.spsa_block(folder,k0,min(SPSA_BLOCK,start+SPSA_ITERATIONS-k0),fens,stop)
            self.save()
        candidate_weights=spsa.apply_theta(self.state['tuning_base'],self.state['spec'],self.state['theta'])
        training.atomic_json(folder/'spsa-candidate.json',dict(weights=candidate_weights,theta=self.state['theta'],k=self.state['spsa_k'],engine=self.state['candidate_engine']))
        result=self.dev_test(number,folder,seed,candidate_weights,stop)
        if result['decision']=='accepted':
            self.state['dev_accepted']=self.state.get('dev_accepted',0)+1
            new=dict(id=f"dev-{self.state['dev_accepted']}",weights=candidate_weights,theta=self.state['theta'][:],k=self.state['spsa_k'],round=number,elo=result['elo'],parent=dev['id'])
            self.state['dev_base']=new
            self.emit('dev_accepted',round=number,candidate=new['id'],parent=dev['id'],elo=result['elo'],se=result['se'],llr=result['llr'],pairs=result['pairs'],message=f"DEV BASE ACCEPTED {new['id']}: about {result['elo']:+.0f} Elo over {dev['id']} at {self.state['dev_profile']} ({result['pairs']} pairs). Internal tier only; a named model still needs the 70% release gate.")
        else:
            self.emit('dev_rejected',round=number,parent=dev['id'],elo=result['elo'],llr=result['llr'],pairs=result['pairs'],reasons=[result['reason']],message=f"Dev base {dev['id']} kept; SPSA continues from its current parameters.")
        self.save()
        return False
