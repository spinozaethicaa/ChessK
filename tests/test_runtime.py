import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import launch
import runtime


class RuntimeTests(unittest.TestCase):
    def test_missing_or_invalid_config_falls_back_to_current_python(self):
        with tempfile.TemporaryDirectory() as folder:
            config=Path(folder)/'runtime.json'
            with patch.object(runtime,'CONFIG',config):
                self.assertIsNone(runtime.pypy())
                self.assertEqual(runtime.engine_interpreter(),sys.executable)
                config.write_text('{not json',encoding='utf-8')
                self.assertIsNone(runtime.pypy())
                config.write_text(json.dumps(dict(pypy=str(Path(folder)/'missing.exe'))),encoding='utf-8')
                self.assertIsNone(runtime.pypy())

    def test_configured_interpreter_is_used_and_gui_prefers_windowless_binary(self):
        with tempfile.TemporaryDirectory() as folder:
            exe=Path(folder)/'pypy.exe'
            exe.write_bytes(b'')
            (Path(folder)/'pypyw.exe').write_bytes(b'')
            config=Path(folder)/'runtime.json'
            config.write_text(json.dumps(dict(pypy=str(exe))),encoding='utf-8')
            with patch.object(runtime,'CONFIG',config):
                self.assertEqual(runtime.engine_interpreter(),str(exe))
                self.assertEqual(launch.interpreter('producer'),str(exe))
                self.assertEqual(Path(launch.interpreter('gui')).name,'pypyw.exe')


if __name__=='__main__':
    unittest.main()
