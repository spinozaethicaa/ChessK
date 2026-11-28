import importlib.util
import random
import sys
import unittest
from pathlib import Path
import engine
import fast_eval
from engine import Position,DEFAULT_WEIGHTS,search,search_parameters,SEARCH_SLOT,SEARCH_DEFAULTS,SEARCH_LIMITS


ROOT=Path(__file__).resolve().parents[1]
ARCHIVED_FAST=ROOT/'benchmarks'/'candidate_fast_0fc90e8639b1d99f.py'


def archived_fast():
    spec=importlib.util.spec_from_file_location('archived_fast_for_test',ARCHIVED_FAST)
    module=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=module
    spec.loader.exec_module(module)
    return module


def sample_positions(count=400,seed=3):
    rng=random.Random(seed)
    result=[]
    while len(result)<count:
        p=Position()
        for _ in range(rng.randrange(4,90)):
            legal=p.moves()
            if not legal or p.drawn():
                break
            p.make(rng.choice(legal))
        if p.moves():
            result.append(Position(p.fen()))
    return result


@unittest.skipUnless(ARCHIVED_FAST.exists(),'Archived ChessK-0.2 evaluator is not present.')
class EvaluatorEquivalenceTests(unittest.TestCase):
    def test_optimized_evaluator_matches_archived_evaluator_exactly(self):
        old=archived_fast()
        rng=random.Random(11)
        weight_sets=[DEFAULT_WEIGHTS[:]]+[[rng.uniform(-60,60) if rng.random()<.7 else 0. for _ in range(160)] for _ in range(3)]
        positions=sample_positions()
        for weights in weight_sets:
            a=old.compile_weights(tuple(weights))
            b=fast_eval.compile_weights(tuple(weights))
            for p in positions:
                self.assertEqual(old.evaluate_position(p,a),fast_eval.evaluate_position(p,b),p.fen())
        for p in positions[::5]:
            self.assertEqual(old.dynamic_features(p),fast_eval.dynamic_features(p))


class SearchParameterTests(unittest.TestCase):
    def test_zero_slots_use_defaults_and_values_are_clamped(self):
        self.assertEqual(search_parameters(DEFAULT_WEIGHTS),SEARCH_DEFAULTS)
        self.assertEqual(search_parameters([100.]*8),SEARCH_DEFAULTS)
        weights=DEFAULT_WEIGHTS[:]
        weights[SEARCH_SLOT]=10000.
        weights[SEARCH_SLOT+1]=1.
        values=search_parameters(weights)
        self.assertEqual(values[0],SEARCH_LIMITS[0][1])
        self.assertEqual(values[1],SEARCH_LIMITS[1][0])

    def test_search_slots_do_not_change_static_evaluation(self):
        weights=DEFAULT_WEIGHTS[:]
        weights[144:152]=[5.,7.,3.,1.,5.,10.,8.,8.]
        tuned=weights[:]
        tuned[SEARCH_SLOT:SEARCH_SLOT+8]=[90.,150.,300.,6.,10.,150.,3.,30.]
        for p in sample_positions(120,5):
            self.assertEqual(engine.evaluate(p,weights),engine.evaluate(p,tuned))

    def test_search_still_finds_mate_with_pruning_parameters(self):
        weights=DEFAULT_WEIGHTS[:]
        weights[SEARCH_SLOT:SEARCH_SLOT+8]=[40.,60.,120.,3.,5.,50.,2.,15.]
        for w in (DEFAULT_WEIGHTS,weights):
            p=Position('6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1')
            before=p.fen()
            result=search(p,time_ms=4000,max_depth=4,weights=w)
            self.assertEqual(result['move'],'a1a8')
            self.assertGreater(result['score'],29000)
            self.assertEqual(p.fen(),before)

    def test_repetition_inside_search_scores_as_draw_without_changing_rules(self):
        p=Position()
        for move in ('g1f3','g8f6','f3g1','f6g8','g1f3','g8f6','f3g1'):
            p.play(move)
        self.assertFalse(p.drawn())
        result=search(p,time_ms=2000,max_depth=3)
        self.assertIsNotNone(result['move'])


if __name__=='__main__':
    unittest.main()
