import os
import tempfile
import unittest
from pathlib import Path

from arhtmodelviewer import server


class FingerprintTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.root = Path(self.dir.name)
        (self.root / 'pkg').mkdir()
        self.a = self.root / 'pkg' / 'a.py'
        self.a.write_text('x = 1\n')
        os.utime(self.a, ns=(2_000_000_000_000_000_000, 2_000_000_000_000_000_000))
        (self.root / 'b.py').write_text('y = 2\n')
        (self.root / 'notes.txt').write_text('not code')

    def tearDown(self):
        self.dir.cleanup()

    def test_an_older_copy_over_a_newer_file_is_an_update(self):
        f = server._Fingerprint(self.root, ('.py',))
        self.assertFalse(f.changed())
        # an unzipped release: different code, same size, an older time (the newest time did not move)
        self.a.write_text('x = 3\n')
        os.utime(self.a, ns=(1_000_000_000_000_000_000, 1_000_000_000_000_000_000))
        self.assertTrue(f.changed())

    def test_a_touched_file_is_not_an_update_but_added_and_removed_ones_are(self):
        f = server._Fingerprint(self.root, ('.py',))
        os.utime(self.a, None)                                   # touched, same content
        (self.root / 'notes.txt').write_text('other suffix')     # not watched
        self.assertFalse(f.changed())
        new = self.root / 'pkg' / 'c.py'
        new.write_text('')
        self.assertTrue(f.changed())
        new.unlink()
        self.assertFalse(f.changed(), 'back to the files it started on')
        (self.root / 'b.py').unlink()
        self.assertTrue(f.changed())

    def test_the_update_state_reports_both_digests(self):
        u = server._update_state()
        self.assertEqual(set(u), {'changed', 'code', 'page', 'busy', 'supervised'})
        self.assertFalse(u['changed'])
        self.assertEqual(len(u['page']), 64)


if __name__ == '__main__':
    unittest.main()
