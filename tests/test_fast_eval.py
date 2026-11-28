import random
import unittest
from engine import Position, DEFAULT_WEIGHTS, features, evaluate, SQUARES


def reference(position,weights):
    score=sum(x*w for x,w in zip(features(position),weights))
    for side in (1,-1):
        pawns=[s for s in SQUARES if position.board[s]==side]
        if sum(position.board[s]==side*3 for s in SQUARES)>=2:
            score+=side*25
        files=[sum(s&7==file for s in pawns) for file in range(8)]
        for file,count in enumerate(files):
            if count>1:
                score-=side*14*(count-1)
            if count and not (files[file-1] if file else 0) and not (files[file+1] if file<7 else 0):
                score-=side*10
    return round(score)


class FastEvaluationTests(unittest.TestCase):
    def test_compiled_scores_match_feature_definition_across_games(self):
        rng=random.Random(2941)
        weights=DEFAULT_WEIGHTS[:]
        for j in range(5,len(weights)):
            weights[j]+=rng.uniform(-15,15)
        for game in range(16):
            p=Position()
            for ply in range(24):
                moves=p.moves()
                if not moves:
                    break
                p.make(rng.choice(moves))
                self.assertLessEqual(abs(evaluate(p,weights)-reference(p,weights)),1)
                self.assertEqual(evaluate(p,DEFAULT_WEIGHTS),reference(p,DEFAULT_WEIGHTS))

    def test_pawn_cache_distinguishes_structure_changes(self):
        weights=DEFAULT_WEIGHTS[:]
        weights[15]=80.
        weights[18]=12.
        for fen in ('4k3/8/8/8/P7/P7/8/4K3 w - - 0 1','4k3/8/8/8/PP6/8/8/4K3 w - - 0 1','4k3/8/8/p7/P7/8/8/4K3 w - - 0 1'):
            p=Position(fen)
            self.assertEqual(evaluate(p,weights),reference(p,weights))

    def test_conversion_rewards_king_assistance(self):
        from fast_eval import dynamic_features
        far=Position('7k/8/8/8/8/8/8/KQ6 w - - 0 1')
        near=Position('7k/8/5K2/8/8/8/8/1Q6 w - - 0 1')
        self.assertGreater(dynamic_features(near)[5],dynamic_features(far)[5])

    def test_old_weights_keep_their_evaluation(self):
        p=Position('r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3')
        self.assertEqual(evaluate(p,DEFAULT_WEIGHTS[:144]),evaluate(p,DEFAULT_WEIGHTS))
