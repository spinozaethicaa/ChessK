import unittest
from benchmarks.publish_target import verify
from league import summarize
from engine import Position


class PublicationTests(unittest.TestCase):
    def test_repeated_games_cannot_masquerade_as_independent_evidence(self):
        games=[dict(score=score,reason='mate') for score in [1.,1.,1.,0.]*32]
        result=dict(summarize(games),results=games,cancelled=False)
        protocol=dict(positions=[Position().fen()]*64)
        with self.assertRaisesRegex(ValueError,'distinct'):
            verify(protocol,result)

    def test_below_target_never_passes_publication(self):
        games=[dict(score=score,reason='mate') for score in [1.,1.,0.,0.]*32]
        result=dict(summarize(games),results=games,cancelled=False)
        with self.assertRaisesRegex(ValueError,'75%'):
            verify(dict(positions=[]),result)

    def test_edited_summary_is_rejected(self):
        games=[dict(score=0.,reason='mate')]*128
        result=dict(summarize(games),results=games,cancelled=False)
        result['score']=1.
        with self.assertRaisesRegex(ValueError,'summary mismatch'):
            verify(dict(positions=[]),result)
