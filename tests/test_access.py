import unittest
from types import SimpleNamespace
from unittest.mock import patch

from arhtmodelviewer import remote
from arhtmodelviewer.server import Handler


def request(addr, host, path='/', mine='192.168.1.135', **headers):
    h = Handler.__new__(Handler)
    h.client_address = (addr, 50000)
    h.connection = SimpleNamespace(getsockname=lambda: (mine, 8830))
    h.headers = {'Host': host, **headers}
    h.command = 'GET'
    sent = []
    h._send = lambda code, *a, **k: sent.append(code)
    return h, (lambda: h._remote_refused(path)), sent


class AccessTests(unittest.TestCase):
    """With signing in from other devices switched off (the default), whatever this PC's own remote.json says."""
    def setUp(self):
        p = patch.object(remote, 'config', lambda: {'on': False, 'watch_pin': '111111', 'control_pin': '222222'})
        p.start()
        self.addCleanup(p.stop)

    def test_this_pcs_browser_gets_everything(self):
        h, refused, _ = request('127.0.0.1', '127.0.0.1:8830')
        self.assertTrue(h._is_local())
        self.assertFalse(refused())

    def test_a_phone_on_the_lan_gets_the_remote_and_the_polling_feed_but_not_the_page(self):
        # Atmos-WRF's chase-mode tunnel check took every non-localhost Host for a tunnel: a phone opening
        # http://192.168.1.135:8830/remote got 403 (2026-11-07), and so did GR2Analyst polling over the LAN
        for path in ('/remote', '/api/r/state', '/poll/KTLX/dir.list'):
            with self.subTest(path=path):
                h, refused, _ = request('192.168.1.50', '192.168.1.135:8830', path)
                self.assertFalse(h._tunneled())
                self.assertFalse(refused())
        h, refused, sent = request('192.168.1.50', '192.168.1.135:8830', '/')
        self.assertTrue(refused())
        self.assertEqual(sent, [403])

    def test_the_cloudflare_tunnel_gets_neither_the_remote_nor_the_polling_feed(self):
        for path in ('/', '/remote', '/poll/KTLX/dir.list'):
            with self.subTest(path=path):
                h, refused, sent = request('127.0.0.1', 'words.trycloudflare.com', path, **{'CF-Connecting-IP': '8.8.8.8'})
                self.assertTrue(h._tunneled())
                self.assertFalse(h._is_local())
                self.assertTrue(refused())
                self.assertEqual(h._client_ip(), '8.8.8.8')

    def test_a_lan_device_cannot_pick_its_own_address_with_forwarding_headers(self):
        h, _, _ = request('192.168.1.50', '192.168.1.135:8830', **{'X-Forwarded-For': '10.9.9.9'})
        self.assertEqual(h._client_ip(), '192.168.1.50')

    def test_only_this_pcs_browser_may_restart_on_new_code(self):
        # a restart ends the run going: not for a phone signed in with the control PIN, nor through the tunnel
        h, _, _ = request('127.0.0.1', '127.0.0.1:8830')
        self.assertTrue(h._may_restart())
        h, _, _ = request('192.168.1.50', '192.168.1.135:8830')
        with patch.object(Handler, '_session_role', lambda self: 'control'):
            self.assertTrue(h._is_local())
            self.assertFalse(h._may_restart())
        h, _, _ = request('127.0.0.1', 'words.trycloudflare.com', **{'CF-Connecting-IP': '8.8.8.8'})
        self.assertFalse(h._may_restart())


class SignInAccessTests(unittest.TestCase):
    """Other devices sign in with a PIN (Radar tab: Let phones and tablets sign in): on the home network or over
    Tailscale alike."""
    DEVICES = {'wifi': dict(addr='192.168.1.50', host='192.168.1.135:8830', mine='192.168.1.135'),
               'tailscale': dict(addr='100.101.7.8', host='100.88.1.2:8830', mine='100.88.1.2')}

    def setUp(self):
        self.cfg = {'on': True, 'watch_pin': '111111', 'control_pin': '222222'}
        for p in (patch.object(remote, 'config', lambda: self.cfg), patch.object(remote, '_TOKENS', {}),
                  patch.object(remote, '_FAILS', {})):
            p.start()
            self.addCleanup(p.stop)

    def device(self, path='/', method='GET', pin=None, via='wifi'):
        """A request from another device, signed in with `pin` (None: not signed in)."""
        d = self.DEVICES[via]
        cookie = {}
        if pin:
            tok = remote.login(pin, d['addr'])['token']
            cookie = {'Cookie': f'{Handler.SESSION}={tok}'}
        h, refused, sent = request(d['addr'], d['host'], path, mine=d['mine'], **cookie)
        h.command = method
        return h, refused, sent

    def test_not_signed_in_gets_the_sign_in_page_the_lite_remote_and_polling_only(self):
        for via in self.DEVICES:
            with self.subTest(via=via):
                h, refused, _ = self.device('/', via=via)
                self.assertFalse(refused())
                self.assertIsNone(h._role())
                for path in ('/remote', '/api/r/state', '/poll/KTLX/dir.list'):
                    self.assertFalse(self.device(path, via=via)[1](), path)
                for path in ('/api/state', '/api/remote/config', '/static/js/app.js'):
                    h, refused, sent = self.device(path, via=via)
                    self.assertTrue(refused(), path)
                    self.assertEqual(sent, [401])
                self.assertFalse(self.device('/api/session/login', 'POST', via=via)[1]())

    def test_only_a_signed_in_device_learns_every_address_of_this_pc(self):
        from arhtmodelviewer import server
        lan = ['192.168.1.135', '100.88.1.2']
        for pin, want in ((None, None), ('111111', lan), ('222222', lan)):
            with self.subTest(pin=pin), patch.dict(server._NET, {'port': 8830, 'lan': lan}):
                h, _, _ = self.device('/api/session', pin=pin)
                h.path = '/api/session'
                got = []
                h._json = got.append
                h.do_GET()
                self.assertEqual(got[0].get('addresses'), want and [f'http://{a}:8830/' for a in want])

    def test_a_phone_gets_the_android_app_before_it_has_a_pin(self):
        self.assertFalse(self.device(Handler.APK_PATH)[1]())
        self.cfg['on'] = False                                   # switched off: no app either
        self.assertTrue(self.device(Handler.APK_PATH)[1]())

    def test_the_control_pin_gets_everything(self):
        for via in self.DEVICES:
            with self.subTest(via=via):
                h, refused, _ = self.device('/api/run/stop', 'POST', pin='222222', via=via)
                self.assertEqual(h._role(), 'control')
                self.assertTrue(h._is_local())
                self.assertFalse(refused())

    def test_the_watch_pin_reads_but_changes_nothing(self):
        for path in ('/', '/api/state', '/api/frames', '/api/volume', '/api/survey', '/static/js/app.js'):
            with self.subTest(read=path):
                h, refused, _ = self.device(path, pin='111111')
                self.assertEqual(h._role(), 'watch')
                self.assertFalse(h._is_local())
                self.assertFalse(refused())
        for path, method in (('/api/run/stop', 'POST'), ('/api/run/new', 'POST'), ('/api/setups/save', 'POST'),
                             ('/api/remote/config', 'GET'), ('/api/remote/config', 'POST'), ('/api/hrrr/check', 'GET')):
            with self.subTest(denied=path, method=method):
                h, refused, sent = self.device(path, method, pin='111111')
                self.assertTrue(refused())
                self.assertEqual(sent, [403])
        self.assertFalse(self.device('/api/r/login', 'POST', pin='111111')[1]())   # the lite remote's own PIN check

    def test_wrong_pins_and_a_forged_cookie_get_nowhere(self):
        with patch.object(remote.time, 'sleep'):
            with self.assertRaises(PermissionError):
                remote.login('999999', '192.168.1.50')
        h, refused, _ = request('192.168.1.50', '192.168.1.135:8830', '/api/state', Cookie=f'{Handler.SESSION}=made-up')
        self.assertIsNone(h._role())
        self.assertTrue(refused())

    def test_switching_it_off_or_new_pins_sign_every_device_out(self):
        h, _, _ = self.device('/api/state', pin='222222')
        self.cfg['on'] = False
        self.assertIsNone(h._role())
        self.assertTrue(h._remote_refused('/'))               # off: not even the sign-in page
        self.cfg['on'] = True
        self.assertEqual(h._role(), 'control')
        remote._TOKENS.clear()                                 # what remote.update does on new PINs
        self.assertIsNone(h._role())

    def test_the_cloudflare_tunnel_cannot_sign_in(self):
        h, refused, _ = request('127.0.0.1', 'words.trycloudflare.com', '/', mine='127.0.0.1',
                                **{'CF-Connecting-IP': '8.8.8.8'})
        self.assertFalse(h._signin())
        self.assertTrue(refused())
