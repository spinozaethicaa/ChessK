import tempfile
import time
import tkinter as tk
import sys
import unittest
from unittest.mock import patch
from pathlib import Path
import chessk
import training
from test_training import validation_fixture, fake_match
from engine import Position, START, DEFAULT_WEIGHTS, search


class DesktopTests(unittest.TestCase):
    def test_named_model_apply_play_and_restore_uses_frozen_engine(self):
        from model_library import ModelLibrary
        training.train(samples=0,resume='fresh')
        library=ModelLibrary(chessk.RUNS)
        library.initialize()
        self.app.apply_model()
        self.assertEqual(self.app.model_name,'ChessK-0.2')
        self.assertEqual(self.app.model_label.get(),'MODEL: ChessK-0.2')
        self.assertIsNot(self.app.searcher,search)
        self.app.human_move(next(m for m in self.app.legal if m.uci()=='e2e4'))
        self.wait_for(lambda:len(self.app.records)==2 and not self.app.busy)
        self.app.model_name=None
        self.app.searcher=search
        self.app.restore()
        self.assertEqual(self.app.model_name,'ChessK-0.2')
        self.assertIsNot(self.app.searcher,search)

    def test_archived_model_selector_applies_named_engine_without_changing_best(self):
        from model_library import ModelLibrary
        from league import freeze_engine
        training.train(samples=0,resume='fresh')
        library=ModelLibrary(chessk.RUNS)
        library.initialize()
        engine,revision=freeze_engine()
        second=dict(library.active(),weights=[w+1. if 8<=i<24 else w for i,w in enumerate(library.active()['weights'])],reference_engine=engine,source_revision=revision,verified=True,assessment=dict(score=.73,games=128))
        second.pop('source_files',None)
        library.store('Second-Model',second)
        best_before=(chessk.RUNS/'best-model.json').read_bytes()
        self.assertEqual(self.app.refresh_models(),['ChessK-0.2','Second-Model'])
        self.app.command.delete(0,'end')
        self.app.command.insert(0,'model second-model')
        self.app.execute()
        self.assertEqual(self.app.model_name,'Second-Model')
        self.assertEqual(self.app.model_choice.get(),'Second-Model')
        self.assertEqual(self.app.weights,library.load('Second-Model')['weights'])
        self.assertIsNot(self.app.searcher,search)
        self.assertEqual(Path(sys.modules[self.app.searcher.__module__].__file__).resolve(),Path(engine).resolve())
        self.assertEqual(best_before,(chessk.RUNS/'best-model.json').read_bytes())
        self.app.command.insert(0,'models')
        self.app.execute()
        self.assertIn('* Second-Model',self.app.console.get('1.0','end'))
        self.app.human_move(next(m for m in self.app.legal if m.uci()=='e2e4'))
        self.wait_for(lambda:len(self.app.records)==2 and not self.app.busy)
        self.app.model_name=None
        self.app.searcher=search
        self.app.restore()
        self.assertEqual(self.app.model_name,'Second-Model')
        self.app.model_choice.set('ChessK-0.2')
        self.app.apply_named(self.app.model_choice.get())
        self.assertEqual(self.app.model_name,'ChessK-0.2')

    def test_verified_best_uses_light_blue_console_tag(self):
        self.assertEqual(self.app.console.tag_cget('best','foreground'),'#8fdcff')
        from model_library import ModelLibrary
        training.train(samples=0,resume='fresh')
        ModelLibrary(chessk.RUNS).initialize()
        self.app.apply_model()
        self.assertTrue(self.app.console.tag_ranges('best'))
        self.assertIn('MODEL NAME / ChessK-0.2',self.app.console.get('1.0','end'))

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.patches = [patch('evolution.match',side_effect=fake_match),patch.object(chessk,'RUNS',Path(self.temp.name)),patch.object(training,'RUNS',Path(self.temp.name)),patch.object(training,'DEFAULT_WORKERS',1)]
        for item in self.patches:
            item.start()
        self.root = tk.Tk()
        self.root.withdraw()
        self.app = chessk.ChessKApp(self.root)
        self.app.think.set('300 ms')
        self.app.engine_mode.set('internal')
        self.app.book_on.set(False)

    def tearDown(self):
        self.app.close()
        limit = time.monotonic()+5
        while time.monotonic() < limit:
            try:
                if not self.root.winfo_exists():
                    break
                self.root.update()
            except tk.TclError:
                break
            time.sleep(.01)
        for item in reversed(self.patches):
            item.stop()
        self.temp.cleanup()

    def wait_for(self,condition,timeout=12):
        limit = time.monotonic()+timeout
        while not condition() and time.monotonic() < limit:
            self.root.update()
            time.sleep(.01)
        self.assertTrue(condition())

    def test_play_undo_and_confidence_log(self):
        self.app.human_move(next(m for m in self.app.legal if m.uci() == 'e2e4'))
        self.wait_for(lambda:len(self.app.records) == 2 and not self.app.busy)
        log = self.app.console.get('1.0','end')
        self.assertIn('ENGINE MOVE',log)
        self.assertIn('CONFIDENCE=',log)
        self.assertIn('nodes=',log)
        self.assertIsNotNone(getattr(self.app.position,'search_context',None))
        self.app.undo()
        self.assertEqual(self.app.position.fen(),START)
        self.assertEqual(self.app.records,[])

    def test_gui_has_no_training_controls_and_points_to_producer(self):
        self.assertFalse(hasattr(self.app,'train_button'))
        self.assertFalse(hasattr(self.app,'start_training'))
        self.assertEqual(self.root.bind('<F5>'),'')
        for command in ('train 3','train-fresh 2','profile deep','workers 4','stop'):
            self.app.command.delete(0,'end')
            self.app.command.insert(0,command)
            self.app.execute()
        self.assertEqual(self.app.console.get('1.0','end').count('TRAINING MOVED'),5)
        self.assertNotIn('TRAIN START',self.app.console.get('1.0','end'))
        training.train(samples=0,resume='fresh')
        self.app.apply_model()
        self.assertEqual(self.app.weights,self.app.trained['weights'])
        self.assertTrue((chessk.RUNS/'desktop-state.json').exists())
        self.app.reset_model()
        self.assertIsNone(self.app.weights)

    def test_cost_command(self):
        self.app.command.delete(0,'end')
        self.app.command.insert(0,'cost 45 3 1')
        self.app.execute()
        self.assertIn('0.13500 TL',self.app.console.get('1.0','end'))

    def test_black_side_and_generation(self):
        self.app.side.set('Black')
        self.app.new_game()
        self.wait_for(lambda:len(self.app.records) == 1 and not self.app.busy)
        self.assertEqual(self.app.human,-1)
        self.assertEqual(self.app.position.turn,-1)
        self.assertTrue(self.app.flipped)

    def test_cancel_keeps_position(self):
        p = Position()
        search(p,time_ms=4000,should_stop=lambda:True)
        self.assertEqual(p.fen(),START)

    def test_english_commands_and_best_model_restore(self):
        training.train(samples=0,resume='fresh')
        self.app.apply_model()
        self.assertEqual(self.app.model_label.get(),'MODEL: BEST')
        self.app.command.delete(0,'end')
        self.app.command.insert(0,'help')
        self.app.execute()
        log = self.app.console.get('1.0','end')
        self.assertIn('model_producer.py',log)
        self.assertIn('models | model NAME',log)
        self.assertNotIn('train 20',log)
        self.app.weights = None
        self.app.restore()
        self.assertEqual(self.app.weights,DEFAULT_WEIGHTS)
        self.assertEqual(self.app.model_label.get(),'MODEL: BEST')

    def test_external_engine_process_plays_and_ponders(self):
        self.app.engine_mode.set('external')
        self.app.ponder_on.set(True)
        self.app.human_move(next(m for m in self.app.legal if m.uci()=='e2e4'))
        self.wait_for(lambda:len(self.app.records)==2 and not self.app.busy,timeout=90)
        log=self.app.console.get('1.0','end')
        self.assertIn('ENGINE PROCESS',log)
        self.assertIn('source=search',log)
        self.assertTrue(self.app.engine_process.alive())
        self.app.human_move(next(m for m in self.app.legal))
        self.wait_for(lambda:len(self.app.records)==4 and not self.app.busy,timeout=90)

    def test_opening_book_move_is_used_in_process(self):
        self.app.book_on.set(True)
        after=Position()
        after.play('e2e4')
        self.app.opening_book={' '.join(after.fen().split()[:4]):[['c7c5',1]]}
        self.app.human_move(next(m for m in self.app.legal if m.uci()=='e2e4'))
        self.wait_for(lambda:len(self.app.records)==2 and not self.app.busy)
        self.assertEqual(self.app.records[1]['uci'],'c7c5')
        self.assertIn('source=book',self.app.console.get('1.0','end'))

    def test_stability_is_measured(self):
        self.assertEqual(chessk.stability([dict(move='e2e4',score=10)])[0],'INSUFFICIENT DATA')
        self.assertEqual(chessk.stability([dict(move='e2e4',score=i) for i in (10,15,20)])[0],'STABLE')
        self.assertNotEqual(chessk.stability([dict(move=m,score=10) for m in ('e2e4','d2d4','g1f3')])[0],'STABLE')


if __name__ == '__main__':
    unittest.main()
