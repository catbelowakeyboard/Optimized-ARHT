import os
import subprocess
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from arhtmodelviewer import sysmon


class SysmonTests(unittest.TestCase):
    """The PC dashboard's figures (web/js/pcdash.js): nvidia-smi parsing, Windows' counters, the sampler's history."""

    def test_nvidia_smi_line_with_unsupported_fields(self):
        out = 'NVIDIA GeForce RTX 5060 Ti, 99, 5360, 16311, 42.45, 107.60, 198.00, 3135, 3090, [N/A], 621.14\n'
        with patch.object(sysmon.shutil, 'which', return_value='nvidia-smi'), \
             patch.object(sysmon.subprocess, 'run', return_value=SimpleNamespace(returncode=0, stdout=out)):
            g = sysmon.gpu()
        self.assertEqual((g['name'], g['util'], g['mem_total'], g['power_limit'], g['driver']),
                         ('NVIDIA GeForce RTX 5060 Ti', 99.0, 16311.0, 198.0, '621.14'))
        self.assertIsNone(g['fan'])

    def test_no_nvidia_driver_is_no_gpu(self):
        with patch.object(sysmon.shutil, 'which', return_value=None):
            self.assertIsNone(sysmon.gpu())
        with patch.object(sysmon.shutil, 'which', return_value='nvidia-smi'), \
             patch.object(sysmon.subprocess, 'run', side_effect=subprocess.TimeoutExpired('nvidia-smi', 4)):
            self.assertIsNone(sysmon.gpu())

    @unittest.skipUnless(os.name == 'nt', 'Windows counters')
    def test_windows_counters_read_cpu_cores_memory_and_traffic(self):
        c = sysmon.Counters()
        time.sleep(0.6)
        d = c.read()
        self.assertTrue(0.0 <= d['cpu'] <= 100.0)
        self.assertEqual(len(d['cores']), os.cpu_count())
        for k in ('disk_read', 'disk_write', 'net_rx', 'net_tx'):
            self.assertGreaterEqual(d[k], 0, k)
        m = sysmon.memory()
        self.assertTrue(0 < m['mem_used'] < m['mem_total'])
        p = sysmon.Process()
        p.read()
        self.assertGreater(p.read()['proc_mem'], 0)

    def test_history_returns_only_newer_samples_and_starts_the_sampler(self):
        m = sysmon.Monitor()
        m._info = {'drive': 'C:'}
        m.samples.extend({'t': t} for t in (1.0, 2.0, 3.0))
        with patch.object(m, '_run'):
            got = m.history(since=1.5, sim_stats=lambda: {'speed': 3.0})
        self.assertEqual([s['t'] for s in got['samples']], [2.0, 3.0])
        self.assertEqual(m.sim_stats(), {'speed': 3.0})
        self.assertGreater(m.asked, 0)
