import argparse
from datetime import datetime
import cmd
import json
import multiprocessing
import shlex
import sys
import threading
import time
from pathlib import Path
from evolution import SETTINGS
from model_library import ModelLibrary,read_json
import os
import training
from producer_pipeline import ProducerPipeline,SCREEN_PAIRS,STAGE_PAIRS,CONFIRM_PAIRS,H0,H1,METHODS,SPSA_ITERATIONS,DEV_MAX_PAIRS
import spsa


DEFAULT_WORKERS=max(1,min(8,(os.cpu_count() or 2)//2))


def stamp(value):
    try:
        moment=datetime.fromisoformat(value).astimezone()
        return moment.strftime('%m-%d %H:%M:%S')
    except (TypeError,ValueError):
        return time.strftime('%m-%d %H:%M:%S')


class ProducerConsole(cmd.Cmd):
    prompt='chessk> '

    def __init__(self,library=None):
        super().__init__()
        self.library=library or ModelLibrary()
        self.worker=None
        self.cancel=threading.Event()
        self.active_name=None
        self.output_lock=threading.Lock()
        self.colors=sys.stdout.isatty()
        if self.colors and sys.platform=='win32':
            import ctypes
            handle=ctypes.windll.kernel32.GetStdHandle(-11)
            mode=ctypes.c_ulong()
            if ctypes.windll.kernel32.GetConsoleMode(handle,ctypes.byref(mode)):
                ctypes.windll.kernel32.SetConsoleMode(handle,mode.value|4)

    def write(self,message,color=None):
        codes={'cyan':'96','green':'92','yellow':'93','red':'91','dim':'90'}
        with self.output_lock:
            prefix='\033['+codes[color]+'m' if self.colors and color else ''
            print(prefix+str(message)+('\033[0m' if prefix else ''),flush=True)

    def event(self,event):
        kind=event['type']
        prefix=stamp(event.get('timestamp'))+' '+kind.upper()
        if kind=='game':
            q=event['summary']
            filled=round(20*event['index']/event['total'])
            bar='['+'#'*filled+'.'*(20-filled)+']'
            who=f" {event['candidate']} ({event.get('kind','?')})" if event.get('candidate') else ''
            self.write(f"{prefix} r{event['round']} {event['stage']} {bar} {event['index']}/{event['total']}{who}\n  W/D/L {q['wins']}/{q['draws']-q['censored']}/{q['losses']} unfinished={q['censored']} score={q['score']:.1%} pair-guard={q['pair_lower_bound']:.1%} elapsed={event['elapsed_seconds']:.0f}s ETA={event['eta_seconds']}s")
        elif kind=='best':
            q=event['summary']
            self.write(f"\n{'='*68}\nNEW BEST READY: {event['model']}\n  candidate {event.get('candidate','?')} / {q['games']} games / score {q['score']:.2%} / target 70%\n  W/D/L {q['wins']}/{q['draws']-q['censored']}/{q['losses']} unfinished={q['censored']} pair-guard={q['pair_lower_bound']:.1%}\n  Archived permanently. GUI command: apply\n{'='*68}",'cyan')
        elif kind=='candidate':
            self.write(f"{prefix} r{event['round']} {event['candidate']} kind={event['kind']} parent={event['parent']}\n  {event['changes']}",'dim')
        elif kind=='screen_decision':
            color='green' if event['decision']=='eligible' else 'yellow' if event['decision']=='rejected' else 'dim'
            self.write(f"{prefix} r{event['round']} stage {event['stage']} {event['candidate']} ({event['kind']}) {event['decision'].upper()}\n  pairs={event['pairs']} W/D/L {event['wins']}/{event['draws']}/{event['losses']} unfinished={event['unfinished']} score={event['score']:.1%} +/-{event['se']:.1%} (1 SE over color pairs) LLR={event['llr']:.2f}\n  {event['reason']}",color)
        elif kind=='openings':
            self.write(f"{prefix} {event['stage']} accepted={event['accepted']}/{event['required']} tested={event['tested']}",'dim')
        elif kind=='match_start':
            self.write(f"{prefix} r{event['round']} {event['stage']} / {event['games']} games / both sides {event['budget_ms']} CPU ms / depth <= {event['depth']}",'cyan')
        elif kind=='spsa_start':
            self.write(f"{prefix} r{event['round']} SPSA / k={event['k']} / {event['parameters']} parameters / {event['profile']}",'cyan')
        elif kind=='spsa_block':
            self.write(f"{prefix} r{event['round']} SPSA k={event['k']} theta+ {event['plus_score']:.1%} over {event['games']} games",'dim')
            for m in event.get('movers',[])[:3]:
                self.write(f"  {m['name']}: {m['before']} -> {m['after']} ({m['steps']} c-steps)",'dim')
        elif kind=='dev_stage':
            color='green' if event['decision']=='accepted' else 'yellow' if event['decision']=='rejected' else 'dim'
            self.write(f"{prefix} r{event['round']} DEV TEST pairs={event['pairs']} W/D/L {event['wins']}/{event['draws']}/{event['losses']} unfinished={event['unfinished']} score={event['score']:.1%} ~{event['elo']:+.0f} Elo +/-{event['se']:.1%} LLR={event['llr']:.2f} {event['decision'].upper()}",color)
        elif kind=='dev_accepted':
            self.write(f"{prefix} {event['message']}",'green')
        elif kind=='release_check':
            self.write(f"{prefix} {event['message']}",'cyan')
        elif kind=='gauntlet':
            q=event['summary']
            self.write(f"{prefix} vs {event['opponent']} {event['completed']}/{event['total']} W/D/L {q['wins']}/{q['draws']-q['censored']}/{q['losses']} unfinished={q['censored']} score={q['score']:.1%} {event['elapsed_seconds']}s",'dim')
        elif kind=='selected':
            self.write(f"{prefix} r{event['round']} candidate={event['candidate']} ({event.get('kind','?')}) screen={event['score']:.1%} attempt={event.get('attempt','?')} / independent confirmation on fresh openings still required.",'yellow')
        else:
            details=event.get('message',json.dumps({k:v for k,v in event.items() if k not in ('type','timestamp','name')}))
            self.write(prefix+' / '+details,'red' if kind=='error' else 'yellow' if kind in ('rejected','paused','retry') else 'green')
            for reason in event.get('reasons',[]):
                self.write('  '+reason,'yellow')

    def busy(self):
        return self.worker is not None and self.worker.is_alive()

    def emptyline(self):
        pass

    def onecmd(self,line):
        try:
            if line.startswith('/'):
                line=line[1:]
            return super().onecmd(line)
        except (ValueError,OSError,RuntimeError) as error:
            self.write('ERROR / '+str(error),'red')

    def do_help(self,arg):
        self.write(f'''MODELS
  models                    List archived named models
  best                      Show the model selected for GUI apply
  show NAME                 Model identity and benchmark details
  use NAME                  Select any archived model for apply
PRODUCTION
  produce NAME              Search until a candidate passes the 70% gate
  produce NAME --rounds 3    Run at most three rounds, then save progress
  resume NAME               Continue a paused or interrupted production
  resume NAME --rounds 2     Continue for at most two more rounds
  stop                      Cancel active searches and save progress
  status [NAME]             Current stage and last measured result
  jobs                      List all production jobs
  candidates NAME           List every saved candidate in a job
  logs NAME                 Show the last 15 log events
ASSESSMENT
  tactics NAME              Proven mate-in-1/2 suite (300 positions)
  tactics NAME --depth 3    Deterministic fixed-depth variant
  gauntlet NAME             Matches against every other archived model
  gauntlet NAME --opponents A B --pairs 32 --profile deep
  quit                      Stop safely and leave the console
OPTIONS FOR PRODUCE
  --profile deep|balanced|fast   Default: deep (250 CPU ms, depth <=12)
  --workers 1..32               Default: {DEFAULT_WORKERS}
  --seed NUMBER                 Optional reproducible seed
  --method spsa|evolution       Default: spsa (v3); evolution = v2 arms
  --spsa-profile fast|...       Default: fast (SPSA perturbation games)
  --dev-profile balanced|...    Default: balanced (internal dev SPRT)
RULES (spsa, default)
  Cycle: release check of an untested dev base, {SPSA_ITERATIONS} SPSA pairs (theta+ vs
  theta-), then a dev SPRT (+{spsa.DEV_ELO0:g} vs +{spsa.DEV_ELO1:g} Elo, <= {DEV_MAX_PAIRS} pairs) against the dev base.
  Accepted dev bases are internal only. A named model needs the release
  gate below against the named best at the release profile.
RULES (evolution)
  Six arms per round: the current leader (control) and five changes
  to search parameters or coherent evaluation groups.
  Sequential screen: up to {SCREEN_PAIRS} color pairs in stages of {STAGE_PAIRS}; LLR test
  of {H0:.0%} versus {H1:.0%}. The control always plays every pair.
  Leader changes only on a paired win over the control; confirmation
  results never change the leader.
  Confirmation: {2*CONFIRM_PAIRS} fresh games / {CONFIRM_PAIRS} color pairs / score >=70%.
  Paired lower guard >50%; unfinished games <=10%.
  All candidates, game moves, protocols and model snapshots are saved.
  Names are never overwritten. No Elo or guaranteed improvement claim.
  Completed games are journaled; resume reuses each one once.''','cyan')

    def do_models(self,arg):
        active=self.library.active().get('model_name')
        self.write('  NAME                              STATUS                 PARENT','cyan')
        for model in self.library.list_models():
            mark='*' if model['model_name']==active else ' '
            status='verified' if model.get('verified') else 'user-selected'
            self.write(f"{mark} {model['model_name']:<33} {status:<22} {model.get('parent_model','initial preserved model')}")
        self.write('* = selected for GUI apply','dim')

    def describe(self,model):
        self.write('MODEL / '+model.get('model_name','Unnamed'),'cyan')
        for key in ('parent_model','promotion','source_revision','feature_count','saved_at','target_score'):
            if key in model:
                self.write(f'  {key}: {model[key]}')
        q=model.get('assessment',{})
        if 'score' in q:
            self.write(f"  recorded score: {q['score']:.2%} / {q['games']} games / verified={bool(model.get('verified'))}")
            self.write(f"  W/D/L: {q['wins']}/{q['draws']-q.get('censored',0)}/{q['losses']} / unfinished: {q.get('censored',0)}")
        self.write('  file: '+str(self.library.models/model.get('model_name','')/'checkpoint.json'),'dim')

    def do_best(self,arg):
        self.describe(self.library.active())

    def do_show(self,arg):
        self.describe(self.library.load(arg.strip()))

    def do_use(self,arg):
        if self.busy():
            raise ValueError('Stop production before changing its reference best.')
        model=self.library.use(arg.strip())
        self.write('SELECTED / '+model['model_name']+' / type apply in the chess GUI.','cyan')

    def launch(self,arg,resume):
        if self.busy():
            raise ValueError('Production is already running. Use status or stop.')
        parser=argparse.ArgumentParser(prog='resume' if resume else 'produce')
        parser.add_argument('name')
        parser.add_argument('--rounds',type=int,default=0)
        if not resume:
            parser.add_argument('--profile',choices=tuple(SETTINGS),default='deep')
            parser.add_argument('--workers',type=int,default=DEFAULT_WORKERS)
            parser.add_argument('--seed',type=int,default=time.time_ns()%2147483647)
            parser.add_argument('--method',choices=METHODS,default='spsa')
            parser.add_argument('--spsa-profile',dest='spsa_profile',choices=tuple(SETTINGS),default='fast')
            parser.add_argument('--dev-profile',dest='dev_profile',choices=tuple(SETTINGS),default='balanced')
        try:
            args=parser.parse_args(shlex.split(arg))
        except SystemExit:
            return
        if args.rounds<0:
            raise ValueError('Rounds must be nonnegative; 0 means until success.')
        self.library.resolve_name(self.library.jobs,args.name)
        self.cancel=threading.Event()
        self.active_name=args.name
        options=vars(args)
        def work():
            try:
                ProducerPipeline(self.library,self.event).run(stop=self.cancel.is_set,resume=resume,**options)
            except Exception as error:
                self.write('PRODUCTION ERROR / '+str(error)+' / saved progress is retained.','red')
        self.worker=threading.Thread(target=work,name='ChessKProducer',daemon=False)
        self.worker.start()
        self.write('Production started. Commands remain available: status, stop, models.','cyan')

    def do_produce(self,arg):
        self.launch(arg,False)

    def do_resume(self,arg):
        self.launch(arg,True)

    def background(self,label,job):
        if self.busy():
            raise ValueError('A production or assessment is already running. Use status or stop.')
        self.cancel=threading.Event()
        def work():
            try:
                job()
            except Exception as error:
                self.write(label+' ERROR / '+str(error),'red')
        self.worker=threading.Thread(target=work,name='ChessK'+label,daemon=False)
        self.worker.start()
        self.write(label+' started in the background. stop cancels it.','cyan')

    def do_tactics(self,arg):
        parser=argparse.ArgumentParser(prog='tactics')
        parser.add_argument('name')
        parser.add_argument('--ms',type=int,default=250)
        parser.add_argument('--depth',type=int,default=0)
        parser.add_argument('--workers',type=int,default=DEFAULT_WORKERS)
        try:
            args=parser.parse_args(shlex.split(arg))
        except SystemExit:
            return
        model=self.library.load(args.name)
        def job():
            import assessment
            report=assessment.run_tactics(model,ms=10**7 if args.depth else args.ms,depth=args.depth or 12,workers=args.workers)
            mode=f'fixed depth {args.depth}' if args.depth else f'{args.ms} CPU ms'
            folder=self.library.root/'experiments'
            folder.mkdir(exist_ok=True)
            training.atomic_json(folder/f"tactics-{model['model_name']}-{time.strftime('%Y%m%dT%H%M%S')}.json",report)
            self.write(f"TACTICS {model['model_name']} / {mode} / solved {report['solved']}/{report['total']}",'cyan')
            for depth,row in sorted(report['by_depth'].items()):
                self.write(f"  mate in {depth}: {row['solved']}/{row['total']}")
            self.write('  Proven mate positions from recorded games; not a rating. Time-based runs vary by a few positions.','dim')
        self.background('TACTICS',job)

    def do_gauntlet(self,arg):
        parser=argparse.ArgumentParser(prog='gauntlet')
        parser.add_argument('name')
        parser.add_argument('--opponents',nargs='*')
        parser.add_argument('--pairs',type=int,default=32)
        parser.add_argument('--profile',choices=tuple(SETTINGS),default='deep')
        parser.add_argument('--workers',type=int,default=DEFAULT_WORKERS)
        try:
            args=parser.parse_args(shlex.split(arg))
        except SystemExit:
            return
        candidate=self.library.load(args.name)['model_name']
        opponents=args.opponents or [m['model_name'] for m in self.library.list_models() if m['model_name']!=candidate]
        if not opponents:
            raise ValueError('No opponent models to play against.')
        def job():
            import assessment
            reports=assessment.run_gauntlet(self.library,candidate,opponents,pairs=args.pairs,profile=args.profile,workers=args.workers,stop=self.cancel.is_set,on_progress=lambda e:self.event(dict(type='gauntlet',**e)))
            self.write(f'GAUNTLET {candidate} / {args.profile} / {args.pairs} colour pairs per opponent','cyan')
            for r in reports:
                self.write(f"  vs {r['opponent']:<24} {r['score']:.1%}  W/D/L {r['wins']}/{r['draws']-r['censored']}/{r['losses']} unfinished={r['censored']} pair-guard={r['pair_lower_bound']:.1%}{' (stopped)' if r['cancelled'] else ''}")
            self.write('  Match points on fresh openings; not Elo. Files are in runs/experiments.','dim')
        self.background('GAUNTLET',job)

    def do_stop(self,arg):
        if self.busy():
            self.cancel.set()
            self.write('STOP REQUESTED / cancelling worker searches and saving results...','yellow')
        else:
            self.write('No active production.')

    def do_status(self,arg):
        name=arg.strip() or self.active_name
        if not name:
            self.do_jobs('')
            return
        path=self.library.resolve_name(self.library.jobs,name)/'state.json'
        if not path.exists() and self.busy():
            self.write('Starting production...')
            return
        state=read_json(path)
        self.write(f"{state['name']} / {self.live_status(state)} / round {state['round']} / stage {state['stage']}",'cyan')
        self.write(f"  parent={state['baseline']['model_name']} / target=70% / profile={state['profile']} / workers={state['workers']} / pipeline v{state.get('pipeline_version',1)}")
        if state.get('method')=='spsa':
            dev=state.get('dev_base',{})
            self.write(f"  method=spsa / k={state.get('spsa_k',0)} / dev base={dev.get('id','?')} / dev accepted={state.get('dev_accepted',0)} of {state.get('dev_tests',0)} tests / confirmation attempts={state.get('confirmation_attempts',0)}")
        elif state.get('leader'):
            self.write(f"  leader={state['leader']['id']} ({state['leader'].get('kind','?')}) / confirmation attempts={state.get('confirmation_attempts',0)}")
        if state.get('cost'):
            c=state['cost']
            self.write(f"  cost: {c['games']} games / {c['plies']} plies / {c['budgeted_cpu_seconds']/3600:.2f} budgeted CPU hours")
        if 'last_confirmation' in state:
            result=state['last_confirmation']
            self.write(f"  last confirmation: {result['score']:.2%} / {result['games']} games / W/D/L {result['wins']}/{result['draws']-result['censored']}/{result['losses']} / unfinished={result['censored']} / pair-guard={result['pair_lower_bound']:.1%}")
        if state.get('last_event'):
            self.event(state['last_event'])

    def live_status(self,state):
        if state['status']!='running' or (self.busy() and self.active_name and self.active_name.casefold()==state['name'].casefold()):
            return state['status']
        try:
            with training.training_lease():
                if state.get('pipeline_version',1)<2:
                    return 'interrupted legacy v1 job (no live process; records preserved; start a new name for v2)'
                return 'interrupted (state says running, but no live producer holds the lock; use resume)'
        except RuntimeError:
            return 'running (another process holds the lock)'

    def do_jobs(self,arg):
        for path in sorted(self.library.jobs.glob('*/state.json')):
            state=read_json(path)
            self.write(f"{state['name']:<32} {self.live_status(state):<12} completed rounds={state['completed_rounds']} stage={state['stage']} pipeline=v{state.get('pipeline_version',1)}")

    def do_candidates(self,arg):
        folder=self.library.resolve_name(self.library.jobs,arg.strip())
        if not folder.is_dir():
            raise ValueError('Unknown production name.')
        for path in sorted(folder.glob('round-*/candidate-*.json')):
            data=read_json(path)
            match_path=path.with_name('screen-'+path.stem.split('-')[-1]+'.json')
            if match_path.exists():
                result=read_json(match_path)
                decision=result.get('decision',{}).get('decision','')
                score=f"{result['score']:.1%} over {result['games']} games {decision}".strip()
            else:
                score='pending'
            kind=data.get('kind','legacy')
            self.write(f"{data['name']} / {kind} / screen={score} / {data['fingerprint'][:12]}")

    def do_logs(self,arg):
        path=self.library.resolve_name(self.library.jobs,arg.strip())/'events.jsonl'
        for line in path.read_text(encoding='utf-8').splitlines()[-15:]:
            self.event(json.loads(line))

    def do_quit(self,arg):
        self.do_stop('')
        while self.busy():
            self.worker.join(.2)
        return True

    do_exit=do_quit
    do_EOF=do_quit

    def complete_use(self,text,line,begidx,endidx):
        return [model['model_name'] for model in self.library.list_models() if model['model_name'].startswith(text)]

    complete_show=complete_use
    complete_tactics=complete_use
    complete_gauntlet=complete_use

    def complete_resume(self,text,line,begidx,endidx):
        return [path.parent.name for path in self.library.jobs.glob('*/state.json') if path.parent.name.startswith(text)]


def main():
    multiprocessing.freeze_support()
    parser=argparse.ArgumentParser(description='ChessK New Model Producer')
    parser.add_argument('--command',help='Execute one console command; useful for scripts.')
    args=parser.parse_args()
    library=ModelLibrary()
    library.initialize()
    console=ProducerConsole(library)
    console.write('\n'+'='*68+'\n CHESSK / NEW MODEL PRODUCER\n Local Python training + immutable model library\n'+'='*68,'cyan')
    console.do_best('')
    console.write('NEW MODEL TARGET / >=70% score against this best / 128 fresh games','cyan')
    console.write('Type help. Example: produce ChessK-0.3\n','dim')
    if args.command:
        console.onecmd(args.command)
        try:
            while console.busy():
                console.worker.join(.2)
        except KeyboardInterrupt:
            console.do_quit('')
    else:
        while True:
            try:
                console.cmdloop()
                break
            except KeyboardInterrupt:
                if console.busy():
                    console.do_stop('')
                else:
                    break


if __name__=='__main__':
    main()
