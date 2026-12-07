import importlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from arhtmodelviewer import PROJECT, __version__, setups


class BrandingTests(unittest.TestCase):
    def test_new_entrypoint_shares_the_existing_implementation(self):
        app = importlib.import_module('oarht')
        entry = importlib.import_module('oarht.__main__')
        legacy = importlib.import_module('arhtmodelviewer.__main__')
        self.assertEqual(app.PROJECT, PROJECT)
        self.assertEqual(app.__version__, __version__)
        self.assertIs(entry.main, legacy.main)

    def test_branding_and_supported_launcher(self):
        self.assertIn('-m oarht serve', (PROJECT/'OARHT.cmd').read_text())
        self.assertFalse((PROJECT/'ARHT-MODEL Viewer.cmd').exists())
        self.assertIn('<title>OARHT</title>', (PROJECT/'web/index.html').read_text(encoding='utf-8'))

    def test_supervisor_restarts_the_new_entrypoint_after_a_gpu_fault(self):
        entry = importlib.import_module('arhtmodelviewer.__main__')
        first = SimpleNamespace(wait=lambda: entry.RESTART_CODE)
        second = SimpleNamespace(wait=lambda: 0)
        with patch.object(entry.subprocess, 'Popen', side_effect=[first, second]) as launch, \
             patch.object(entry.time, 'sleep'), patch('builtins.print') as notice:
            with self.assertRaises(SystemExit) as stopped:
                entry.supervise(8830, False, True)
        self.assertEqual(stopped.exception.code, 0)
        self.assertEqual(launch.call_count, 2)
        for call in launch.call_args_list:
            self.assertEqual(call.args[0][1:4], ['-m', 'oarht', 'serve'])
            self.assertIn('--child', call.args[0])
            self.assertIn('--lan', call.args[0])
        self.assertIn('OARHT', notice.call_args.args[0])

    def test_new_cli_routes_to_the_existing_server(self):
        entry = importlib.import_module('oarht.__main__')
        with patch('arhtmodelviewer.server.serve') as serve:
            entry.main(['serve', '8841', '--no-supervisor', '--no-browser'])
        serve.assert_called_once_with(8841, open_browser=False, lan=False)

    def test_new_setup_format_keeps_both_legacy_formats_readable(self):
        self.assertEqual(setups.FORMAT, 'oarht-setup')
        with tempfile.TemporaryDirectory(dir=PROJECT/'output') as tmp, patch.object(setups, 'SETUPS', Path(tmp)):
            for i, fmt in enumerate(('arht-model-viewer-setup', 'atmosphere-sandbox-setup', 'oarht-setup')):
                settings = {'grid': '1km'}
                (Path(tmp)/f'legacy{i}.json').write_text(json.dumps({'format': fmt, 'settings': settings}))
                self.assertEqual(setups.load(f'legacy{i}')['settings'], settings)
            saved = setups.save('new', {'grid': '1km'})
            doc = json.loads((Path(tmp)/'new.json').read_text(encoding='utf-8'))
            self.assertEqual(doc['format'], 'oarht-setup')
            self.assertEqual(saved['name'], 'new')


if __name__ == '__main__':
    unittest.main()
