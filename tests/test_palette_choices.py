import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from arhtmodelviewer import palettes


class PaletteChoiceTests(unittest.TestCase):
    """The table picked for each product family is kept on the PC: every device showing the viewer uses it."""
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        p = patch.object(palettes, 'CHOICES', Path(tmp.name) / 'cache' / 'palette-choices.json')
        p.start()
        self.addCleanup(p.stop)

    def test_a_choice_is_kept_and_read_back(self):
        self.assertEqual(palettes.choices(), {})
        palettes.choose('BR', r'D:\tables\ref.pal')
        palettes.choose('BV', 'default')
        self.assertEqual(palettes.choices(), {'BR': r'D:\tables\ref.pal', 'BV': 'default'})
        self.assertEqual(json.loads(palettes.CHOICES.read_text(encoding='utf-8'))['BR'], r'D:\tables\ref.pal')

    def test_only_color_tables_or_default(self):
        for family, path in (('BR', r'C:\Windows\win.ini'), ('', 'default')):
            with self.subTest(family=family, path=path), self.assertRaises(ValueError):
                palettes.choose(family, path)

    def test_a_damaged_file_reads_as_no_choices(self):
        palettes.CHOICES.parent.mkdir(parents=True)
        palettes.CHOICES.write_text('{not json', encoding='utf-8')
        self.assertEqual(palettes.choices(), {})
