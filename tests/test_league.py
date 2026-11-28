import unittest
import time
import tempfile
from pathlib import Path
from engine import DEFAULT_WEIGHTS, Position
from evolution import qualifies
from league import opening_suite, play_game, summarize, match


class LeagueTests(unittest.TestCase):
    def test_each_frozen_search_uses_its_own_position_implementation(self):
        with tempfile.TemporaryDirectory() as folder:
            paths=[]
            for label in ('candidate','opponent'):
                path=Path(folder)/(label+'.py')
                path.write_text("from engine import Position as Base\nclass Position(Base):\n    marker = "+repr(label)+"\ndef search(p,**kwargs):\n    assert p.marker == "+repr(label)+"\n    return dict(move=p.moves()[0].uci(),nodes=1)\n",encoding='utf-8')
                paths.append(str(path))
            result=play_game((Position().fen(),DEFAULT_WEIGHTS,DEFAULT_WEIGHTS,1,1,1,2,paths[1],paths[0]))
            self.assertEqual(len(result['moves']),2)

    def test_cancel_stops_parallel_games_without_promoting_partial_results(self):
        started=time.monotonic()
        result=match(DEFAULT_WEIGHTS,DEFAULT_WEIGHTS,[Position().fen()]*2,budget=5000,depth=10,limit=180,workers=2,stop=lambda:time.monotonic()-started>.3)
        self.assertTrue(result['cancelled'])
        self.assertFalse(qualifies(result))
        self.assertLess(time.monotonic()-started,8)

    def test_heldout_positions_are_disjoint_and_legal(self):
        train = opening_suite(12,6)
        held = opening_suite(13,32,train)
        keys = lambda rows:{' '.join(f.split()[:4]) for f in rows}
        self.assertFalse(keys(train)&keys(held))
        self.assertEqual(len(keys(held)),32)
        self.assertTrue(all(Position(f).moves() for f in train+held))

    def test_mate_result_respects_candidate_color(self):
        fen='7k/6Q1/6K1/8/8/8/8/8 b - - 0 1'
        for side,expected in ((1,1.),(-1,0.)):
            result=play_game((fen,DEFAULT_WEIGHTS,DEFAULT_WEIGHTS,side,1,1,2))
            self.assertEqual(result['score'],expected)
            self.assertEqual(result['reason'],'mate')

    def test_move_limit_is_marked_censored(self):
        result=play_game((Position().fen(),DEFAULT_WEIGHTS,DEFAULT_WEIGHTS,1,1,1,0))
        self.assertEqual(result['reason'],'censored')
        self.assertEqual(result['score'],.5)

    def test_promotion_rejects_weak_small_or_censored_evidence(self):
        good=dict(cancelled=False,games=128,pairs=64,score=.75,pair_lower_bound=.55,censored=0)
        self.assertTrue(qualifies(good))
        for changes in (dict(games=126),dict(pairs=63),dict(score=.749),dict(pair_lower_bound=.49),dict(censored=13),dict(cancelled=True)):
            self.assertFalse(qualifies(dict(good,**changes)))

    def test_pair_summary_keeps_color_pairs_together(self):
        rows=[dict(score=x,reason='mate') for x in (1.,0.,1.,0.,1.,0.,1.,0.)]
        result=summarize(rows)
        self.assertEqual(result['score'],.5)
        self.assertEqual(result['pair_lower_bound'],.5)
        self.assertFalse(qualifies(dict(result,cancelled=False)))
