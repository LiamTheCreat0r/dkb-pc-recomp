"""Flight viewer CLI on synthetic captures, including folders trimmed before sharing."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

try:
    from PIL import Image
except ModuleNotFoundError as e:
    if e.name != 'PIL':
        raise
    reason = 'flight viewer tests require Pillow'
    if __name__ == '__main__':
        print(reason)
        sys.exit(77)  # tools/test.py reports the whole test as skipped
    raise unittest.SkipTest(reason) from None

ROOT = Path(__file__).resolve().parents[1]
FRAMES = (10, 11, 39, 40, 41)


class FlightViewTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dump = Path(tmp.name)
        self.sheet = self.dump / 'contact.png'

    def capture(self, retained, thumb_column=True):
        columns = 'frame interval_ms submits passes draws draws_seen clears copies dispatches'.split()
        if thumb_column:
            columns.append('thumb')
        lines = ['# dkb flight dump: F8 at frame 40, interval 20 ms', '\t'.join(columns)]
        for frame in FRAMES:
            row = [frame, 20, 1, 1, 15, 15, 1, 1, 1]
            if thumb_column:
                row.append(1)
            lines.append('\t'.join(map(str, row)))
            if frame in retained:
                Image.new('RGB', (8, 8), (frame, 0, 0)).save(self.dump / f'f{frame:06d}.png')
        (self.dump / 'frames.tsv').write_text('\n'.join(lines), encoding='utf-8')

    def view(self, *args):
        p = subprocess.run([sys.executable, ROOT / 'tools/flight_view.py', self.dump, '--span', '1', '--cols', '3',
                            *args], check=True, capture_output=True, text=True)
        return p.stdout

    def check_tiles(self, expected):
        with Image.open(self.sheet) as img:
            for i, frame in enumerate(expected):
                self.assertEqual(img.getpixel((240 * i + 40, 50)), (frame, 0, 0))

    def test_full_capture_centres_on_trigger(self):
        self.capture(FRAMES)
        self.assertIn('thumbnails 5 present', self.view())
        self.check_tiles([39, 40, 41])

    def test_trimmed_capture_centres_sheet_on_nearest_remaining_thumbnail(self):
        self.capture([10, 11])
        log = self.view()
        self.assertIn('thumbnails 2 present (5 recorded)', log)
        self.assertIn('frames around f40 (trigger)', log)
        self.assertIn('nearest available thumbnail to f40', log)
        self.check_tiles([10, 11])

    def test_explicit_centre_keeps_its_window(self):
        self.capture([10, 11])
        self.assertIn('no thumbnails in range', self.view('--around', '40'))
        self.assertFalse(self.sheet.exists())
        self.view('--around', '10')
        self.check_tiles([10, 11])

    def test_no_matching_thumbnails(self):
        self.capture([])
        Image.new('RGB', (8, 8)).save(self.dump / 'f000999.png')  # no matching timing row
        log = self.view()
        self.assertIn('thumbnails 0 present (5 recorded)', log)
        self.assertIn('no thumbnails for the recorded frames', log)
        self.assertFalse(self.sheet.exists())

    def test_older_timing_table_without_thumbnail_column(self):
        self.capture([40], thumb_column=False)
        self.assertIn('thumbnails 1 present', self.view())
        self.check_tiles([40])


if __name__ == '__main__':
    unittest.main()
