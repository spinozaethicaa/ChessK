import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import training
import spsa
import texel
from engine import DEFAULT_WEIGHTS
from league import freeze_engine,opening_suite
from model_library import ModelLibrary,read_json
from producer_pipeline import ProducerPipeline


def fake_openings(seed,count,reference,weights,excluded=(),**kwargs):
    return opening_suite(seed,count,excluded),[]


def slot_score(index,colour,rate):
    return 1. if (index*2+(colour=='b'))%20<round(rate*20) else 0.


def spsa_outcome(dev_rate=.9,release_rate=.85,confirm_rate=.85):
    def outcome(key,task):
        parts=key.split(':')
        head=parts[0]
        if len(parts)==3:
            score=slot_score(int(parts[1]),parts[2],release_rate)
        elif head.startswith('d'):
            score=slot_score(int(head[1:]),parts[1],dev_rate)
        elif head.startswith('s'):
            k=int(head[1:])
            score=1. if k%2==0 else 0. if k%4==1 else .5
        else:
            score=slot_score(int(head),parts[1],confirm_rate)
        return dict(score=score,reason='mate' if score!=.5 else 'rules_draw',moves=[],nodes=1)
    return outcome


def runner(outcome,stop_after=None,log=None):
    count=[0]
    def run(tasks,workers=4,stop=lambda:False,on_result=None,on_wait=None):
        results={}
        for key,task in tasks:
            if stop_after is not None and count[0]>=stop_after:
                return results,True
            game=outcome(key,task)
            results[key]=game
            count[0]+=1
            if log is not None:
                log.append(key)
            if on_result:
                on_result(key,game)
        return results,False
    return run


class SpsaProducerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine,cls.revision=freeze_engine()

    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.root=Path(self.temp.name)
        self.patches=[patch.object(training,'RUNS',self.root),patch('producer_pipeline.balanced_opening_suite',side_effect=fake_openings),patch('producer_pipeline.run_games',side_effect=runner(spsa_outcome())),patch('producer_pipeline.verify_result')]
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

    def test_dev_tier_accepts_then_release_gate_publishes(self):
        before=(self.root/'models/ChessK-0.2/checkpoint.json').read_bytes()
        state=ProducerPipeline(self.library).run('Tuned',lambda:False,rounds=2,workers=2,seed=7)
        self.assertEqual(state['status'],'complete')
        self.assertEqual(state['dev_accepted'],1)
        active=self.library.active()
        self.assertEqual(active['model_name'],'Tuned')
        self.assertEqual(active['candidate_id'],'dev-1')
        self.assertEqual(active['weights'],state['dev_base']['weights'])
        self.assertEqual(before,(self.root/'models/ChessK-0.2/checkpoint.json').read_bytes())
        events=[json.loads(line) for line in (self.root/'producer-jobs/Tuned/events.jsonl').read_text(encoding='utf-8').splitlines()]
        kinds=[e['type'] for e in events]
        self.assertLess(kinds.index('dev_accepted'),kinds.index('release_check'))
        self.assertIn('spsa_block',kinds)
        self.assertNotIn('results',state['baseline'].get('assessment',{}))

    def test_dev_rejection_keeps_dev_base_and_skips_release(self):
        with patch('producer_pipeline.run_games',side_effect=runner(spsa_outcome(dev_rate=.3))):
            state=ProducerPipeline(self.library).run('Kept',lambda:False,rounds=1,workers=2,seed=7)
        self.assertEqual(state['status'],'round_limit')
        self.assertEqual(state['dev_base']['id'],'dev-0')
        self.assertEqual(state['spsa_k'],192)
        self.assertNotEqual(state['theta'],state['dev_base']['theta'])
        self.assertFalse((self.root/'models/Kept').exists())
        self.assertEqual(read_json(self.root/'producer-jobs/Kept/round-000001/dev-test.json')['decision'],'rejected')

    def test_interrupted_spsa_resumes_to_the_same_parameters(self):
        with patch('producer_pipeline.run_games',side_effect=runner(spsa_outcome(dev_rate=.3))):
            straight=ProducerPipeline(self.library).run('Straight',lambda:False,rounds=1,workers=2,seed=7)
        stopped=[False]
        first=[]
        inner=runner(spsa_outcome(dev_rate=.3),stop_after=150,log=first)
        def interrupted(*args,**kwargs):
            result=inner(*args,**kwargs)
            if result[1]:
                stopped[0]=True
            return result
        with patch('producer_pipeline.run_games',side_effect=interrupted):
            state=ProducerPipeline(self.library).run('Split',lambda:stopped[0],rounds=1,workers=2,seed=7)
        self.assertEqual(state['status'],'paused')
        second=[]
        with patch('producer_pipeline.run_games',side_effect=runner(spsa_outcome(dev_rate=.3),log=second)):
            resumed=ProducerPipeline(self.library).run('Split',lambda:False,resume=True,rounds=1,workers=2)
        self.assertEqual(resumed['theta'],straight['theta'])
        self.assertEqual(resumed['spsa_k'],straight['spsa_k'])
        self.assertFalse({k for k in first if k.startswith('s')}&{k for k in second if k.startswith('s')})
        keys=[json.loads(line)['key'] for line in (self.root/'producer-jobs/Split/round-000001/spsa-games.jsonl').read_text(encoding='utf-8').splitlines()]
        self.assertEqual(len(keys),len(set(keys)))


class SpsaUnitTests(unittest.TestCase):
    def setUp(self):
        self.module=texel.engine_module(None)
        self.base=DEFAULT_WEIGHTS[:]
        self.spec=spsa.tuning_spec(self.module,self.base)

    def test_spec_covers_material_eval_dynamic_extra_and_search(self):
        names={row['name'].split('.')[0] for row in self.spec}
        self.assertEqual(names,{'material','eval','dynamic','extra','search'})
        self.assertEqual(len({row['slot'] for row in self.spec}),len(self.spec))

    def test_default_theta_reproduces_default_behaviour(self):
        theta=spsa.initial_theta(self.spec,self.base,self.module)
        weights=spsa.apply_theta(self.base,self.spec,theta)
        self.assertEqual(self.module.search_parameters(weights),self.module.SEARCH_DEFAULTS)
        self.assertEqual(weights[:8],self.base[:8])

    def test_update_moves_towards_the_winning_perturbation(self):
        theta=spsa.initial_theta(self.spec,self.base,self.module)
        delta=spsa.perturbation(3,0,len(self.spec))
        self.assertEqual(delta,spsa.perturbation(3,0,len(self.spec)))
        plus,minus=spsa.perturbed(self.spec,theta,delta,1.)
        after=spsa.update(self.spec,theta,delta,2.,.5)
        moved=[(a-t)*(p-t) for a,t,p in zip(after,theta,plus) if p!=t]
        self.assertTrue(moved and all(x>=0 for x in moved))
        for row,value in zip(self.spec,after):
            self.assertTrue(row['low']<=value<=row['high'])

    def test_sprt_decisions(self):
        self.assertEqual(spsa.sprt_decision(spsa.sprt([.5,.5,.75,.25]*40),320)[0],'rejected')
        self.assertEqual(spsa.sprt_decision(spsa.sprt([1.,.75,.75,1.,.5]*20),320)[0],'accepted')
        self.assertEqual(spsa.sprt_decision(spsa.sprt([.5,.75]*4),320)[0],'continue')
        self.assertAlmostEqual(spsa.score_to_elo(spsa.elo_to_score(42.)),42.,places=6)


if __name__=='__main__':
    unittest.main()
