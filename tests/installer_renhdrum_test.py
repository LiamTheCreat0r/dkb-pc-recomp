"""installer/renhdrum.py: RenHDrum's download, against a local HTTP server with stand-in files (no network, no real DLL).

The pinned table (FILES) is replaced by stand-ins pointing at the local server. Checked: fetch() puts the DLL and the
license files in place and installed() then holds; a file whose bytes differ is refused and leaves no file and no .part
behind; the real table is one RenHDrum release with a size and a SHA-256 on every file, the DLL and the licenses of
MIT OR Apache-2.0 among them.
"""
import hashlib
import http.server
import re
import shutil
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from installer import renhdrum  # noqa: E402

BLOBS = {'dll': b'MZ renhdrum' + bytes(range(256)) * 20, 'mit': b'Stand-in MIT.\n' * 5, 'apache': b'Stand-in Apache.\n' * 9}
NAMES = {'dll': 'renhdrum.dll', 'mit': 'RenHDrum-LICENSE-MIT', 'apache': 'RenHDrum-LICENSE-APACHE'}


class Handler(http.server.BaseHTTPRequestHandler):
    served = {}

    def do_GET(self):
        data = Handler.served.get(self.path.lstrip('/'))
        if data is None:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


class RenhdrumTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.base = f'http://127.0.0.1:{cls.server.server_port}/'

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()

    def setUp(self):
        Handler.served = dict(BLOBS)
        self.dir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.dir)
        files = tuple((self.base + key, NAMES[key], len(data), hashlib.sha256(data).hexdigest())
                      for key, data in BLOBS.items())
        self.pins = mock.patch.object(renhdrum, 'FILES', files)
        self.pins.start()
        self.addCleanup(self.pins.stop)

    def test_fetch_and_keep(self):
        self.assertFalse(renhdrum.installed(self.dir))
        seen = []
        renhdrum.fetch(self.dir, seen.append)
        self.assertTrue(renhdrum.installed(self.dir))
        self.assertEqual(seen[-1], renhdrum.total_bytes())
        Handler.served = {}   # present with the pinned hash: kept, so no request is needed
        renhdrum.fetch(self.dir)

    def test_wrong_bytes_refused(self):
        Handler.served['dll'] = BLOBS['dll'][:-1] + b'!'
        with self.assertRaises(renhdrum.FetchError) as caught:
            renhdrum.fetch(self.dir)
        self.assertEqual(caught.exception.args[0], 'renhdrum.dll')
        self.assertFalse((self.dir / 'renhdrum.dll').exists())
        self.assertFalse((self.dir / 'renhdrum.dll.part').exists())

    def test_pinned_release(self):
        self.pins.stop()
        self.assertEqual([name for _, name, _, _ in renhdrum.FILES],
                         ['renhdrum.dll', 'RenHDrum-LICENSE-MIT', 'RenHDrum-LICENSE-APACHE', 'RenHDrum-NOTICE'])
        header = ROOT / 'runtime/third_party/renhdrum/renhdrum.h'
        version = re.search(r'^#define RENHDRUM_VERSION (0x[0-9a-fA-F]+)$', header.read_text(encoding='utf-8'), re.MULTILINE)
        self.assertIsNotNone(version)
        major, minor, patch = map(int, renhdrum.TAG.removeprefix('v').split('.'))
        self.assertEqual(int(version[1], 16), major << 16 | minor << 8 | patch)
        for url, _, size, sha in renhdrum.FILES:
            self.assertTrue(url.startswith('https://'))
            self.assertIn(renhdrum.TAG, url)
            self.assertGreater(size, 0)
            self.assertEqual(len(sha), 64)
        self.pins.start()


if __name__ == '__main__':
    unittest.main()
