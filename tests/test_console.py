import io
import logging
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from arhtmodelviewer import console


def record(msg, *args, level=logging.INFO, name="arhtmodelviewer.sim", **extra):
    r = logging.LogRecord(name, level, __file__, 1, msg, args, None)
    r.__dict__.update(extra)
    return r


class ConsoleTests(unittest.TestCase):
    def test_a_message_like_one_just_shown_is_held_back_and_counted(self):
        out = io.StringIO()
        h = console.ConsoleHandler(out, color=False)
        clock = [100.0]
        with patch.object(console.time, "monotonic", lambda: clock[0]):
            h.emit(record("storm %d split", 3))
            h.emit(record("storm %d split", 4))
            h.emit(record("storm %d split", 5))
            h.emit(record("tornado lost"))
            clock[0] += console.REPEAT_WINDOW + 1
            h.emit(record("storm %d split", 9))
        lines = out.getvalue().splitlines()
        self.assertEqual(len(lines), 3, lines)
        self.assertIn("storm 3 split", lines[0])
        self.assertIn("storm 9 split  (+2 like it)", lines[2])

    def test_run_events_show_their_kind_and_model_time_without_colour_codes(self):
        out = io.StringIO()
        h = console.ConsoleHandler(out, color=False)
        h.emit(record("%s", "a supercell split", name="arhtmodelviewer.engine", kind="storm", model_t=3725.0))
        line = out.getvalue()
        self.assertIn("+1:02:05 storm", line)
        self.assertIn("a supercell split", line)
        self.assertNotIn("\x1b", line)

    def test_the_status_line_reads_the_run(self):
        h = console.ConsoleHandler(io.StringIO(), color=False)
        sim = SimpleNamespace(status="running", engine=SimpleNamespace(t=5400.0), real_speed=lambda: 3.25, frames=[1] * 12)
        text = console.run_status(h, sim, "http://127.0.0.1:8860/")
        for part in ("● running", "model 1:30:00", "3.2× real time", "12 frames"):
            self.assertIn(part, text)
        self.assertIn("no run", console.run_status(h, None, "u"))


if __name__ == "__main__":
    unittest.main()
