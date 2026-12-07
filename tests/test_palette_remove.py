"""OARHT Forecast's Settings tab takes colour tables off the list: an imported copy is deleted, one in the user's own
folders only hidden (library.Library.remove_palette)."""
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from arhtmodelviewer import library as L


def _entry(path: Path) -> dict:
    return {"kind": "palette", "path": str(path), "name": path.name, "fmt": "BR", "group": "g", "order": 0}


class RemovePaletteTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.imported = self.tmp / "imported"
        (self.imported / "palettes").mkdir(parents=True)
        self.patches = [mock.patch.object(L, "IMPORTED", self.imported),
                        mock.patch.object(L, "HIDDEN_PALETTES", self.tmp / "hidden.json")]
        for p in self.patches:
            p.start()
        self.lib = L.Library.__new__(L.Library)
        self.lib.lock = L.threading.RLock()
        self.lib._cache = {}
        self.mine = self.imported / "palettes" / "mine.pal"
        self.mine.write_text("Product: BR\n", encoding="utf-8")
        own = self.tmp / "folder"
        own.mkdir()
        self.theirs = own / "theirs.pal"
        self.theirs.write_text("Product: BR\n", encoding="utf-8")
        self.lib.entries = {str(self.mine): _entry(self.mine), str(self.theirs): _entry(self.theirs)}

    def tearDown(self):
        for p in self.patches:
            p.stop()

    def test_an_imported_copy_is_deleted(self):
        out = self.lib.remove_palette(str(self.mine))
        self.assertEqual(out["removed"], "deleted")
        self.assertFalse(self.mine.exists())
        self.assertEqual([p["path"] for p in self.lib.palettes()], [str(self.theirs)])

    def test_a_table_in_the_users_folder_is_hidden_not_deleted(self):
        out = self.lib.remove_palette(str(self.theirs))
        self.assertEqual(out["removed"], "hidden")
        self.assertTrue(self.theirs.exists(), "the user's own file stays")
        self.assertEqual([p["path"] for p in self.lib.palettes()], [str(self.mine)])

    def test_an_unknown_path_is_refused(self):
        with self.assertRaises(ValueError):
            self.lib.remove_palette(str(self.tmp / "nope.pal"))


if __name__ == "__main__":
    unittest.main()
