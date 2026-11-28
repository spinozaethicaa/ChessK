import io
import json
import random
import unittest
from pathlib import Path
import engine
import engine_server
import fast_eval
import nnue
from engine import Position,DEFAULT_WEIGHTS,search
from league import freeze_engine
from model_library import snapshot_dependencies


ROOT=Path(__file__).resolve().parents[1]


@unittest.skipUnless(engine.TABLEBASE is not None,'Tablebase files are not generated.')
class TablebaseTests(unittest.TestCase):
    def test_known_positions(self):
        tb=engine.TABLEBASE
        self.assertEqual(tb.probe(Position('7k/8/6K1/8/8/8/8/R7 w - - 0 1')),29999)
        self.assertEqual(tb.probe(Position('4k3/4P3/4K3/8/8/8/8/8 b - - 0 1')),0)
        self.assertEqual(tb.probe(Position('8/8/8/8/8/2k5/2p5/2K5 w - - 0 1')),0)
        self.assertLess(tb.probe(Position('4k3/8/4K3/4P3/8/8/8/8 b - - 0 1')),-29000)
        self.assertLess(tb.probe(Position('8/8/8/8/8/1k6/2p5/4K3 w - - 0 1')),-29000)
        self.assertIsNone(tb.probe(Position()))

    def test_values_agree_with_one_ply_of_the_game_tree(self):
        tb=engine.TABLEBASE
        rng=random.Random(8)
        checked=0
        while checked<300:
            squares=rng.sample(range(64),3)
            board=['']*64
            board[squares[0]],board[squares[1]],board[squares[2]]='K','k',rng.choice('QRPqrp')
            if board[squares[2]] in 'Pp' and squares[2]//8 in (0,7):
                continue
            rows=[]
            for r in range(8):
                row,empty='',0
                for f in range(8):
                    c=board[r*8+f]
                    if c:
                        row+=(str(empty) if empty else '')+c
                        empty=0
                    else:
                        empty+=1
                rows.append(row+(str(empty) if empty else ''))
            try:
                p=Position('/'.join(rows)+rng.choice((' w',' b'))+' - - 0 1')
            except ValueError:
                continue
            if p.in_check(-p.turn) or abs(squares[0]//8-squares[1]//8)<=1 and abs(squares[0]%8-squares[1]%8)<=1 or not p.moves():
                continue
            values=[]
            for m in p.moves():
                p.make(m)
                if not p.moves():
                    v=-30000 if p.in_check() else 0
                elif p.count<3 or p.drawn():
                    v=0
                else:
                    v=tb.probe(p)
                p.undo()
                values.append(-v)
            best=max(values)
            expected=0 if best==0 else best-1 if best>0 else best+1
            self.assertEqual(tb.probe(p),expected,p.fen())
            checked+=1

    def test_search_converts_a_won_ending(self):
        p=Position('8/8/8/8/8/5k2/6R1/7K w - - 0 1')
        for _ in range(40):
            if not p.moves():
                break
            p.play(search(p,time_ms=200,max_depth=8)['move'])
        self.assertEqual(p.status(),'mate')


class ServerTests(unittest.TestCase):
    def setUp(self):
        self.out=io.StringIO()
        self.server=engine_server.Server(self.out)

    def lines(self):
        return self.out.getvalue().splitlines()

    def wait_bestmove(self):
        if self.server.thread is not None:
            self.server.thread.join(60)
        return next(line for line in reversed(self.lines()) if line.startswith('bestmove'))

    def test_protocol_search_book_and_ponder(self):
        self.server.handle('options threads=1 book=off')
        self.server.handle('position startpos moves e2e4 e7e5')
        self.server.handle('go think=300 soft=1')
        line=self.wait_bestmove()
        self.assertIn('source search',line)
        self.assertIn(' pv ',line)
        start=Position()
        start.play('e2e4')
        self.server.book={engine_server.book_key(start.fen()):[['c7c5',5],['e7e5',0]]}
        self.server.handle('options book=on')
        self.server.handle('position startpos moves e2e4')
        self.server.handle('go think=300')
        self.assertTrue(self.wait_bestmove().startswith('bestmove c7c5'))
        self.server.handle('position startpos moves e2e4 e7e5 g1f3')
        self.server.handle('ponder b8c6 300')
        self.assertTrue(self.server.thread.is_alive())
        self.server.handle('position startpos moves e2e4 e7e5 g1f3 b8c6')
        self.assertIsNotNone(getattr(self.server.position,'search_context',None))
        self.server.handle('quit')

    def test_root_split_combines_subsets(self):
        results=[dict(move='a',score=10,depth=4,nodes=5,elapsed=9,infos=[dict(depth=3,score=40,move='a'),dict(depth=4,score=10,move='a')]),dict(move='b',score=30,depth=3,nodes=7,elapsed=8,infos=[dict(depth=3,score=30,move='b')])]
        combined=engine_server.combine(results)
        self.assertEqual((combined['move'],combined['depth'],combined['nodes']),('a',3,12))

    def test_book_move_respects_weights_and_legality(self):
        rng=random.Random(1)
        book={'k w KQkq -':[['e2e4',3],['zz99',100],['d2d4',0]]}
        self.assertEqual({engine_server.book_move(book,'k w KQkq - 0 1',['e2e4','d2d4'],rng) for _ in range(20)},{'e2e4'})
        self.assertIsNone(engine_server.book_move(book,'other',['e2e4'],rng))


class NetworkTests(unittest.TestCase):
    def test_training_reduces_held_out_loss_on_a_learnable_signal(self):
        rng=random.Random(3)
        def sample():
            features=rng.sample(range(768),20)
            signal=150. if 5 in features or 77 in features else -150.
            return features,0.,nnue.sigmoid(signal/nnue.SCALE)
        data=[sample() for _ in range(1500)]
        held=[sample() for _ in range(300)]
        baseline=nnue.Network(16)
        baseline.w2=[0.]*16
        before=baseline.loss(held)
        best,network=nnue.train(data,held,hidden=16,epochs=6,lr=.01,batch=64)
        self.assertLess(best,before*.7)
        self.assertEqual(len(network['w1']),768)

    def test_disabled_network_leaves_evaluation_unchanged(self):
        weights=DEFAULT_WEIGHTS[:]
        weights[fast_eval.NNUE_SLOT]=0.
        p=Position('r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4')
        self.assertEqual(engine.evaluate(p,weights),engine.evaluate(p,DEFAULT_WEIGHTS))

    def test_frozen_engine_carries_its_network(self):
        path,revision=freeze_engine()
        names=[p.name for p in snapshot_dependencies(path)]
        self.assertIn('candidate_net_'+revision+'.py',names)
        self.assertIn('candidate_fast_'+revision+'.py',names)
        fast=(Path(path).parent/('candidate_fast_'+revision+'.py')).read_text(encoding='utf-8')
        self.assertIn('from benchmarks.candidate_net_'+revision+' import NETWORK',fast)


class TimeManagementTests(unittest.TestCase):
    def test_soft_limit_stops_early_on_a_stable_position(self):
        p=Position('6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1')
        result=search(p,time_ms=3000,max_depth=30,soft_ms=100)
        self.assertEqual(result['move'],'a1a8')
        self.assertLess(result['elapsed'],2500)

    def test_single_legal_reply_is_immediate_with_time_management(self):
        p=Position('7k/8/8/8/8/8/6q1/7K w - - 0 1')
        result=search(p,time_ms=3000,max_depth=30,soft_ms=1000)
        self.assertEqual(result['move'],'h1g2')
        self.assertLessEqual(result['depth'],1)


if __name__=='__main__':
    unittest.main()
