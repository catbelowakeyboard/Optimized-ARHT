import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from arhtmodelviewer import server, setups


class ServerErrorTests(unittest.TestCase):
    """What is not there is a 404; a bug in a handler stays a 500 (and is logged), whatever its exception."""

    def setUp(self):
        self.http = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        threading.Thread(target=self.http.serve_forever, daemon=True).start()

    def tearDown(self):
        self.http.shutdown()
        self.http.server_close()

    def get(self, path):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{self.http.server_port}{path}", timeout=10) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    def test_no_runs_yet_is_not_found(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(server, "PROJECT", Path(tmp)), \
                patch.object(server.APP, "sim", None):
            self.assertEqual(self.get("/api/loop/sources"), (404, {"error": "no runs yet"}))
            self.assertEqual(self.get("/api/loop/sources?run=nope")[0], 404)

    def test_a_missing_setup_is_not_found_but_a_key_error_is_a_server_fault(self):
        with patch.object(setups, "load", side_effect=setups.NotFound("x")):
            self.assertEqual(self.get("/api/setups/get?name=x")[0], 404)
        with patch.object(setups, "entries", side_effect=KeyError("settings")), self.assertLogs(server.log, "ERROR"):
            self.assertEqual(self.get("/api/setups")[0], 500)


if __name__ == "__main__":
    unittest.main()
