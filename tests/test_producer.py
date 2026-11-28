import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import training
from engine import DEFAULT_WEIGHTS,Position
from league import freeze_engine,opening_suite,run_games,summarize
from model_library import ModelLibrary,identity,model_search,read_json,valid_name
from model_producer import ProducerConsole
import producer_pipeline
from producer_pipeline import ProducerPipeline,rejection_reasons,verify_result,sequential_stats,screen_decision,paired_difference,propose_candidates,search_layout
import texel


def fake_openings(seed,count,reference,weights,excluded=(),**kwargs):
    if kwargs.get('stop',lambda:False)():
        raise InterruptedError('Stopped during opening preparation.')
    return opening_suite(seed,count,excluded),[]


def scripted(confirm_rate=.85,screen_rate=.85,favoured=None):
    def outcome(key,task):
        baseline=task[2]
        changed=task[1]!=baseline
        parts=key.split(':')
        confirmation=len(parts)==2
        opening=int(parts[-2])
        rate=confirm_rate if confirmation else screen_rate
        if favoured is not None and not confirmation:
            rate=.95 if parts[0]==favoured else .5
        if not changed:
            rate=.5
        slot=(opening*2+(parts[-1]=='b'))%20
        score=1. if slot<round(rate*20) else 0.
        return dict(score=score,reason='mate',moves=[],nodes=10)
    return outcome


def fake_runner(outcome,stop_after=None,counter=None):
    def runner(tasks,workers=4,stop=lambda:False,on_result=None,on_wait=None):
        results={}
        for key,task in tasks:
            if stop_after is not None and counter is not None and counter[0]>=stop_after:
                return results,True
            game=outcome(key,task)
            results[key]=game
            if counter is not None:
                counter[0]+=1
                counter.append(key)
            if on_result:
                on_result(key,game)
        return results,False
    return runner


class ProducerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine,cls.revision=freeze_engine()

    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.root=Path(self.temp.name)
        self.patches=[patch.object(training,'RUNS',self.root),patch('producer_pipeline.balanced_opening_suite',side_effect=fake_openings),patch('producer_pipeline.run_games',side_effect=fake_runner(scripted())),patch('producer_pipeline.verify_result')]
        for item in self.patches:
            item.start()
        model=dict(weights=DEFAULT_WEIGHTS[:],version=8,reference_engine=self.engine,source_revision=self.revision,verified=False,promotion='user_selected_candidate')
        training.atomic_json(self.root/'best-model.json',model)
        self.library=ModelLibrary(self.root)
        self.library.initialize()

    def tearDown(self):
        for item in reversed(self.patches):
            item.stop()
        self.temp.cleanup()

    def test_initial_model_is_named_without_changing_weights_and_never_overwritten(self):
        self.assertEqual(self.library.active()['model_name'],'ChessK-0.2')
        self.assertEqual(self.library.active()['weights'],DEFAULT_WEIGHTS)
        before=(self.root/'models/ChessK-0.2/checkpoint.json').read_bytes()
        self.library.initialize()
        with self.assertRaises(ValueError):
            self.library.store('chessk-0.2',self.library.active())
        self.assertEqual(before,(self.root/'models/ChessK-0.2/checkpoint.json').read_bytes())

    def test_name_cannot_escape_library(self):
        for name in ('../best','a/b','a\\b','CON','NUL.txt','x.','',':x'):
            with self.assertRaises(ValueError):
                valid_name(name)

    def test_success_archives_confirmed_weights_and_selects_requested_name(self):
        old=self.library.active()
        before=(self.root/'models/ChessK-0.2/checkpoint.json').read_bytes()
        result=ProducerPipeline(self.library).run('ChessK-0.3',lambda:False,rounds=1,workers=2,method='evolution')
        self.assertEqual(result['status'],'complete')
        active=self.library.active()
        self.assertEqual(active['model_name'],'ChessK-0.3')
        self.assertEqual(before,(self.root/'models/ChessK-0.2/checkpoint.json').read_bytes())
        folder=self.root/'producer-jobs/ChessK-0.3/round-000001'
        self.assertEqual(len(list(folder.glob('candidate-*.json'))),6)
        population=read_json(folder/'population.json')['candidates']
        chosen=next(row for row in population if row['id']==active['candidate_id'])
        self.assertEqual(active['weights'],chosen['weights'])
        confirmation=read_json(folder/'confirmation.json')
        self.assertEqual(confirmation['candidate'],chosen['id'])
        self.assertEqual(active['assessment']['score'],confirmation['score'])
        screen=read_json(folder/'positions-screen.json')['positions']
        held=read_json(folder/'positions-confirmation.json')['positions']
        self.assertFalse(set(screen)&set(held))
        self.assertEqual(len(held),64)
        self.assertEqual(len(screen),producer_pipeline.SCREEN_PAIRS)
        events=[json.loads(line) for line in (self.root/'producer-jobs/ChessK-0.3/events.jsonl').read_text(encoding='utf-8').splitlines()]
        self.assertTrue(any(e['type']=='best' for e in events))
        self.assertTrue(all('kind' in e and 'parent' in e for e in events if e['type']=='candidate'))
        self.library.use('ChessK-0.2')
        self.assertEqual(identity(self.library.active()),identity(old))

    def test_failed_confirmation_preserves_best_and_does_not_move_leader(self):
        before=(self.root/'best-model.json').read_bytes()
        with patch('producer_pipeline.run_games',side_effect=fake_runner(scripted(confirm_rate=.65,screen_rate=.85))):
            state=ProducerPipeline(self.library).run('Rejected',lambda:False,rounds=1,workers=2,method='evolution')
        self.assertEqual(state['status'],'round_limit')
        self.assertEqual(before,(self.root/'best-model.json').read_bytes())
        self.assertFalse((self.root/'models/Rejected').exists())
        self.assertTrue((self.root/'producer-jobs/Rejected/round-000001/confirmation.json').exists())
        self.assertEqual(state['confirmation_attempts'],1)

    def test_leader_changes_only_on_paired_screen_advantage(self):
        favoured='r000001-c03'
        with patch('producer_pipeline.run_games',side_effect=fake_runner(scripted(confirm_rate=.6,favoured=favoured))):
            state=ProducerPipeline(self.library).run('Leader',lambda:False,rounds=1,workers=2,method='evolution')
        self.assertEqual(state['leader']['id'],favoured)
        population=read_json(self.root/'producer-jobs/Leader/round-000001/population.json')['candidates']
        self.assertEqual(state['leader']['weights'],population[2]['weights'])
        with patch('producer_pipeline.run_games',side_effect=fake_runner(scripted(confirm_rate=.6,screen_rate=.85))):
            state=ProducerPipeline(self.library).run('Leader',lambda:False,resume=True,rounds=1,workers=2,method='evolution')
        self.assertEqual(state['confirmation_attempts'],2)
        self.assertEqual(state['leader']['id'],favoured)
        second=read_json(self.root/'producer-jobs/Leader/round-000002/confirmation.json')
        self.assertNotEqual(second['candidate'],'r000002-c01')

    def test_stop_resume_reuses_each_completed_game_once(self):
        counter=[0]
        stopped=[False]
        runner=fake_runner(scripted(),stop_after=20,counter=counter)
        def interrupted(*args,**kwargs):
            result=runner(*args,**kwargs)
            if result[1]:
                stopped[0]=True
            return result
        with patch('producer_pipeline.run_games',side_effect=interrupted):
            state=ProducerPipeline(self.library).run('Resumable',lambda:stopped[0],rounds=1,workers=2,method='evolution')
        self.assertEqual(state['status'],'paused')
        first=counter[1:]
        manifest=self.root/'producer-jobs/Resumable/round-000001/population.json'
        before=manifest.read_bytes()
        second=[0]
        with patch('producer_pipeline.run_games',side_effect=fake_runner(scripted(),counter=second)):
            state=ProducerPipeline(self.library).run('Resumable',lambda:False,resume=True,rounds=1,workers=2,method='evolution')
        self.assertEqual(state['status'],'complete')
        self.assertFalse(set(first)&set(second[1:]))
        self.assertEqual(before,manifest.read_bytes())
        keys=[json.loads(line)['key'] for line in (manifest.parent/'screen-games.jsonl').read_text(encoding='utf-8').splitlines()]
        self.assertEqual(len(keys),len(set(keys)))

    def test_unchanged_baseline_is_not_promoted(self):
        def unchanged(leader,baseline,seed,number,layout):
            rows=[dict(kind='control' if i==0 else 'search',parent=leader['id'],weights=leader['weights'][:],changes=[]) for i in range(6)]
            for i,row in enumerate(rows,1):
                row['id']=f'r{number:06d}-c{i:02d}'
                row['fingerprint']=str(i)
            return rows
        with patch('producer_pipeline.propose_candidates',side_effect=unchanged):
            state=ProducerPipeline(self.library).run('Unchanged',lambda:False,rounds=1,workers=2,method='evolution')
        self.assertEqual(state['status'],'round_limit')
        self.assertFalse((self.root/'producer-jobs/Unchanged/round-000001/confirmation.json').exists())

    def test_legacy_job_is_preserved_and_not_resumed_with_new_protocol(self):
        folder=self.root/'producer-jobs/Legacy'
        folder.mkdir(parents=True)
        training.atomic_json(folder/'state.json',dict(name='Legacy',status='running',stage='confirmation',round=3,completed_rounds=2))
        before=(folder/'state.json').read_bytes()
        with self.assertRaisesRegex(ValueError,'legacy'):
            ProducerPipeline(self.library).run('Legacy',lambda:False,resume=True)
        self.assertEqual(before,(folder/'state.json').read_bytes())

    def test_single_writer_and_console_read_commands(self):
        with training.training_lease():
            self.assertEqual(self.library.initialize(),'ChessK-0.2')
            with self.assertRaises(RuntimeError):
                self.library.use('ChessK-0.2')
        output=io.StringIO()
        with contextlib.redirect_stdout(output):
            console=ProducerConsole(self.library)
            for command in ('models','best','show ChessK-0.2','help','jobs'):
                console.onecmd(command)
        self.assertIn('ChessK-0.2',output.getvalue())
        self.assertIn('resume NAME',output.getvalue())

    def test_console_reports_stale_running_state(self):
        folder=self.root/'producer-jobs/Stale'
        folder.mkdir(parents=True)
        training.atomic_json(folder/'state.json',dict(name='Stale',pipeline_version=2,status='running',stage='screen-1',round=1,completed_rounds=0,profile='deep',workers=4,baseline=dict(model_name='ChessK-0.2')))
        output=io.StringIO()
        with contextlib.redirect_stdout(output):
            ProducerConsole(self.library).onecmd('status Stale')
        self.assertIn('interrupted',output.getvalue())

    def test_source_integrity_is_enforced(self):
        model=self.library.load('ChessK-0.2')
        key=next(iter(model['source_files']))
        model['source_files'][key]='changed'
        with self.assertRaises(ValueError):
            model_search(model)

    def test_seventy_percent_gate_rejects_small_or_unfinished_evidence(self):
        good=dict(games=128,pairs=64,score=.70,pair_lower_bound=.56,censored=0,cancelled=False)
        self.assertFalse(rejection_reasons(good))
        for change in (dict(games=126),dict(pairs=63),dict(score=.699),dict(pair_lower_bound=.5),dict(censored=13),dict(cancelled=True)):
            self.assertTrue(rejection_reasons(dict(good,**change)))

    def test_resume_recovers_publication_completed_before_status_write(self):
        state=ProducerPipeline(self.library).run('Recovered',lambda:False,rounds=1,workers=2,method='evolution')
        state['status']='running'
        training.atomic_json(self.root/'producer-jobs/Recovered/state.json',state)
        with patch('producer_pipeline.run_games') as runner:
            recovered=ProducerPipeline(self.library).run('Recovered',lambda:False,resume=True)
        self.assertEqual(recovered['status'],'complete')
        runner.assert_not_called()


class SequentialScreenTests(unittest.TestCase):
    def test_noise_level_scores_are_not_promoted(self):
        stats=sequential_stats([.5,.75,.25,.5,.5,.75,.5,.25])
        self.assertLess(stats['llr'],0)
        self.assertEqual(screen_decision(stats,True)[0],'rejected')

    def test_strong_evidence_is_eligible_early(self):
        stats=sequential_stats([1.,1.,.75,1.,1.,.75,1.,1.])
        self.assertEqual(screen_decision(stats,False)[0],'eligible')

    def test_sixty_percent_like_first_stage_is_inconclusive(self):
        stats=sequential_stats([.5,.75,.5,.75,.5,.75,.5,.75])
        self.assertEqual(screen_decision(stats,False)[0],'continue')

    def test_paired_difference_uses_common_openings(self):
        diff=paired_difference([1.,1.,1.,1.],[.5,.5,.5,.5,0.,0.])
        self.assertEqual(diff['pairs'],4)
        self.assertAlmostEqual(diff['mean'],.5)


class CandidateTests(unittest.TestCase):
    def test_candidates_change_behaviourally_relevant_parameters(self):
        module=texel.engine_module(None)
        layout=search_layout(module)
        leader=dict(id='baseline:test',weights=DEFAULT_WEIGHTS[:])
        rows=propose_candidates(leader,DEFAULT_WEIGHTS,7,1,layout)
        self.assertEqual(rows[0]['weights'],DEFAULT_WEIGHTS)
        self.assertEqual(rows[0]['kind'],'control')
        self.assertEqual(len({row['fingerprint'] for row in rows}),6)
        for row in rows[1:]:
            self.assertTrue(row['changes'])
            if row['kind']=='search':
                self.assertNotEqual(module.search_parameters(row['weights']),module.search_parameters(DEFAULT_WEIGHTS))
        self.assertEqual(module.search_parameters(DEFAULT_WEIGHTS),module.SEARCH_DEFAULTS)


class RealGameTests(unittest.TestCase):
    def test_real_parallel_runner_records_replayable_rows(self):
        fen='7k/6Q1/6K1/8/8/8/8/8 b - - 0 1'
        tasks=[(f'00:{c}',(fen,DEFAULT_WEIGHTS,DEFAULT_WEIGHTS,side,1,1,2)) for c,side in (('w',1),('b',-1))]
        results,cancelled=run_games(tasks,workers=1)
        self.assertFalse(cancelled)
        rows=[dict(results[key],fen=fen,candidate_side=side) for key,side in (('00:w',1),('00:b',-1))]
        result=dict(cancelled=False,**summarize(rows),results=rows,ply_limit=2)
        self.assertEqual(result['wins'],1)
        self.assertEqual(result['losses'],1)
        verify_result(result,[fen])
        result['results'][0]['score']=0.
        with self.assertRaises(ValueError):
            verify_result(result,[fen])


if __name__=='__main__':
    unittest.main()
