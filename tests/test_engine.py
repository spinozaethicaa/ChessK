import unittest
from engine import Position, START, perft, search, evaluate, from_moves


class EngineTests(unittest.TestCase):
    def test_start_perft(self):
        p = Position()
        for depth,count in ((1,20),(2,400),(3,8902),(4,197281)):
            self.assertEqual(perft(p,depth),count)
        self.assertEqual(p.fen(),START)

    def test_kiwipete_perft(self):
        p = Position('r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1')
        for depth,count in ((1,48),(2,2039),(3,97862)):
            self.assertEqual(perft(p,depth),count)

    def test_ep_pin(self):
        p = Position('k3r3/8/8/3pP3/8/8/8/4K3 w - d6 0 1')
        self.assertFalse(any(m.ep for m in p.moves()))

    def test_promotion(self):
        p = Position('7k/P7/8/8/8/8/8/7K w - - 0 1')
        self.assertEqual(len([m for m in p.moves() if m.promotion]),4)
        self.assertTrue(p.play('a7a8n'))
        self.assertEqual(p.board[0],2)
        p.undo()
        self.assertEqual(p.board[16],1)

    def test_castle_undo(self):
        p = Position('r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1')
        fen = p.fen()
        self.assertTrue(p.play('e1g1'))
        self.assertEqual(p.board[117],4)
        p.undo()
        self.assertEqual(p.fen(),fen)

    def test_mate_stalemate(self):
        self.assertEqual(Position('7k/6Q1/5K2/8/8/8/8/8 b - - 0 1').status(),'mate')
        self.assertEqual(Position('7k/5K2/6Q1/8/8/8/8/8 b - - 0 1').status(),'stalemate')

    def test_repetition(self):
        p,_ = from_moves(['g1f3','g8f6','f3g1','f6g8']*2)
        self.assertEqual(p.status(),'draw')

    def test_search_mate_and_restore(self):
        p = Position('7k/8/5KQ1/8/8/8/8/8 w - - 0 1')
        fen = p.fen()
        r = search(p,time_ms=1000,max_depth=3)
        self.assertEqual(p.fen(),fen)
        self.assertTrue(p.play(r['move']))
        self.assertEqual(p.status(),'mate')
        self.assertGreater(r['score'],29000)

    def test_timeout_restore(self):
        p = Position()
        r = search(p,time_ms=150)
        self.assertIn(r['move'],[m.uci() for m in p.moves()])
        self.assertEqual(p.fen(),START)
        self.assertLess(r['elapsed'],600)
        self.assertEqual(evaluate(p),0)

    def test_search_restores_history_and_king_cache(self):
        p,records=from_moves(['e2e4','e7e5','g1f3','b8c6','f1b5'])
        before=(p.fen(),p.keys[:],p.history[:],dict(p.kings))
        search(p,time_ms=300,max_depth=10,cpu_budget=True)
        self.assertEqual((p.fen(),p.keys,p.history,p.kings),before)

    def test_search_cache_changes_with_model(self):
        from engine import DEFAULT_WEIGHTS
        p=Position()
        search(p,time_ms=30,weights=DEFAULT_WEIGHTS)
        previous=p.search_context
        weights=DEFAULT_WEIGHTS[:]
        weights[8]=40.
        search(p,time_ms=30,weights=weights)
        self.assertIsNot(previous,p.search_context)
        self.assertEqual(p.search_context[0],tuple(weights))

    def test_san(self):
        _,records = from_moves(['e2e4','e7e5','g1f3','b8c6','f1b5'])
        self.assertEqual([r['san'] for r in records],['e4','e5','Nf3','Nc6','Bb5'])

    def test_extended_features_are_color_symmetric(self):
        from engine import features, DEFAULT_WEIGHTS
        p = Position()
        self.assertEqual(len(features(p)),len(DEFAULT_WEIGHTS))
        self.assertTrue(all(abs(f) < 1e-10 for f in features(p)))
        self.assertEqual(evaluate(p,DEFAULT_WEIGHTS[:8]),evaluate(p,DEFAULT_WEIGHTS))

    def test_new_features_affect_evaluation(self):
        from engine import features, DEFAULT_WEIGHTS
        p = Position('4k3/8/8/8/N7/8/8/4K3 w - - 0 1')
        weights = DEFAULT_WEIGHTS[:]
        weights[8] = 30
        self.assertNotEqual(evaluate(p,weights),evaluate(p,DEFAULT_WEIGHTS))
        self.assertGreater(features(p)[8],0)

    def test_extended_features_reverse_with_colors(self):
        from engine import features, SQUARES
        p,_ = from_moves(['e2e4','e7e5','g1f3','b8c6','f1b5','a7a6','b5c6','d7c6'])
        q = Position()
        q.board = [0]*128
        for s in SQUARES:
            q.board[(7-(s >> 4))*16+(s & 7)] = -p.board[s]
        for white,black in zip(features(p),features(q)):
            self.assertAlmostEqual(white,-black)


if __name__ == '__main__':
    unittest.main()
