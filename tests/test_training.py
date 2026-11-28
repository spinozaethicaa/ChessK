import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import math
from engine import DEFAULT_WEIGHTS, Position, features, feature_bias
import training


def validation_fixture():
    positions = []
    for piece in ('P','N','B','R','Q','p','n','r'):
        p = Position(f'4k3/8/8/8/{piece}7/8/8/4K3 w - - 0 1')
        f = features(p)
        positions.append(dict(fen=p.fen(),features=f,target=math.tanh((sum(x*w for x,w in zip(f,DEFAULT_WEIGHTS))+feature_bias(f))/600),depth=3))
    canonical = json.dumps(positions,sort_keys=True,separators=(',',':'))
    return dict(version=1,id=hashlib.sha256(canonical.encode()).hexdigest(),positions=positions)


def fake_match(candidate,opponent,fens,**kwargs):
    n = len(fens)*2
    return dict(cancelled=False,games=n,pairs=len(fens),score=.75,wins=n*3//4,draws=0,losses=n//4,censored=0,pair_lower_bound=.60,results=[])


class TrainingCheckpointTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.patches = [patch.object(training,'RUNS',self.root),patch('evolution.match',side_effect=fake_match)]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in reversed(self.patches):
            p.stop()
        self.temp.cleanup()

    def test_promotion_requires_independent_games(self):
        events=[]
        result=training.train(1,resume='fresh',on_event=events.append,profile='fast')
        self.assertEqual(result['promotions'],1)
        self.assertEqual(training.load_checkpoint('best')['promotion'],'paired_game_improvement')
        self.assertEqual(result['games'],176)
        protocol=json.loads(next(self.root.glob('*protocol.json')).read_text())
        self.assertFalse(set(protocol['screen_positions']) & set(protocol['confirm_positions']))
        self.assertTrue(any(e['type']=='league_best' for e in events))

    def test_rejected_candidate_does_not_overwrite_best(self):
        training.train(0,resume='fresh')
        before=(self.root/'best-model.json').read_bytes()
        def weak(*args,**kwargs):
            result=fake_match(*args,**kwargs)
            if result['games']==128:
                result.update(score=.5,pair_lower_bound=.4)
            return result
        with patch('evolution.match',side_effect=weak):
            result=training.train(1,profile='fast')
        self.assertEqual(result['promotions'],0)
        self.assertEqual(before,(self.root/'best-model.json').read_bytes())
        self.assertIsNotNone(training.load_checkpoint('latest'))

    def test_stop_and_resume_preserves_latest(self):
        result=training.train(20,resume='fresh',should_stop=lambda:True)
        self.assertTrue(result['stopped'])
        self.assertEqual(result['games'],0)
        saved=training.load_checkpoint('latest')
        result=training.train(0,resume='latest')
        self.assertEqual(result['weights'],saved['weights'])
        self.assertEqual(result['parent_run_id'],saved['run_id'])

    def test_lease_blocks_parallel_writers(self):
        with training.training_lease():
            with self.assertRaises(RuntimeError):
                training.train(0)

    def test_legacy_models_remain_loadable(self):
        for n in (8,24,144,160,len(DEFAULT_WEIGHTS)):
            self.assertEqual(len(training.load_checkpoint({'weights':DEFAULT_WEIGHTS[:n]})['weights']),len(DEFAULT_WEIGHTS))

    def test_validation_of_arguments(self):
        with self.assertRaises(ValueError):
            training.train(-1)
        with self.assertRaises(ValueError):
            training.train(0,workers=0)
