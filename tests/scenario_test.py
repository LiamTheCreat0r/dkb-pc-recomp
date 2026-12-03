"""tools/scenario.py without the game: how a run ended, the crash excerpt, the near-black share, scenario files and the
missing-save skip. Synthetic logs and images only; no game files.
Run: python tests/scenario_test.py
"""
import importlib.util
import io
import json
import shutil
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location('scenario', ROOT / 'tools' / 'scenario.py')
sc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sc)

PERF = '[host] perf: frame 60: interval avg 16.70 ms max 20.00 ms (59.9 fps); render thread blocked: pacing 40% ...\n'


class Ending(unittest.TestCase):
    def test_completed(self):
        self.assertEqual(sc.ending(0, PERF + '[host] frametime: exit: 900 frames\n', False), ('completed', ''))

    def test_completed_without_perf_output(self):
        kind, detail = sc.ending(0, 'nothing\n', False)
        self.assertEqual(kind, 'completed')
        self.assertIn('DKB_TRACE=perf', detail)

    def test_reported_crash(self):
        text = PERF + '[host] FATAL: access violation (0xc0000005) at host 00007FF6 (dkb+0x91c9630), reading address 0x38\n'
        self.assertEqual(sc.ending(71, text, False)[0], 'crashed')
        self.assertIn('access violation', sc.ending(71, text, False)[1])

    def test_crash_without_report(self):
        kind, detail = sc.ending(0xC0000005, PERF, False)
        self.assertEqual(kind, 'crashed, no report')
        self.assertIn('0xc0000005 (access violation)', detail)
        self.assertIn('stack overflow', sc.ending(-1073741571, PERF, False)[1])   # 0xC00000FD as a signed exit code

    def test_device_lost(self):
        text = PERF + '[host] vk: device lost; fault: instruction pointer (invalid)\n'
        self.assertEqual(sc.ending(70, text, False)[0], 'device lost')

    def test_device_lost_before_fatal(self):
        text = (PERF + '[host] vk: device fault address 0: instruction pointer (invalid) at 0x2004f1cf0, precision 0x10\n'
                '[host] FATAL: vk: upload submit failed (-4)\n')
        kind, detail = sc.ending(70, text, False)
        self.assertEqual(kind, 'device lost')
        self.assertIn('instruction pointer (invalid)', detail)

    def test_vram_peak(self):
        text = ('[host] perf: frame 60: gpu avg 1.0 ms; vram 1302 of 7127 MiB; bound: pace\n'
                '[host] vk: device lost: heap 0 usage 2947 MiB of budget 2763 MiB (VMA blocks 2836 MiB)\n')
        self.assertEqual(sc.vram(text), (2947, 2763))
        self.assertEqual(sc.vram('nothing'), (None, None))

    def test_hung_and_not_started(self):
        self.assertEqual(sc.ending(None, PERF, True)[0], 'hung')
        self.assertEqual(sc.ending(None, 'scenario: could not start: [WinError 2]\n', False)[0], 'did not start')

    def test_crash_excerpt_takes_the_reporter_block(self):
        text = ('before\n[host] FATAL: access violation\n  in lifted function f_7000123 = main+0x123\n  x0  0000\n'
                '[host] after\n')
        self.assertEqual(sc.crash_excerpt(text),
                         '[host] FATAL: access violation\n  in lifted function f_7000123 = main+0x123\n  x0  0000\n')


class Image(unittest.TestCase):
    def test_reference_frame_matches_region_and_rejects_other_state(self):
        try:
            from PIL import Image as PILImage
        except ImportError:
            self.skipTest('no Pillow')
        with tempfile.TemporaryDirectory(dir=ROOT / 'build') as d:
            ref, same, other = (Path(d) / n for n in ('ref.png', 'same.png', 'other.png'))
            PILImage.new('RGB', (100, 100), (255, 0, 100)).save(ref)
            PILImage.new('RGB', (200, 200), (255, 0, 100)).save(same)
            PILImage.new('RGB', (100, 100), (0, 0, 0)).save(other)
            spec = {'reference': str(ref), 'region': [0, 0, 0.5, 0.5], 'max_mean_error': 10}
            self.assertTrue(sc.reference_check(same, spec)['passed'])
            self.assertFalse(sc.reference_check(other, spec)['passed'])
            with self.assertRaises(OSError):
                sc.reference_check(Path(d) / 'missing.png', spec)
            with self.assertRaises(ValueError):
                sc.reference_check(same, {**spec, 'reference': str(ROOT / 'outside.png')})
            with self.assertRaises(ValueError):
                sc.reference_check(same, {**spec, 'region': [0, 0, 0, 1]})

    def test_black_share_below_the_hud(self):
        try:
            from PIL import Image as PILImage
        except ImportError:
            self.skipTest('no Pillow')
        with tempfile.TemporaryDirectory() as d:
            png = Path(d) / 'f.png'
            im = PILImage.new('RGB', (100, 100), (200, 150, 100))
            for y in range(0, 20):           # the HUD band: black, left out
                for x in range(100):
                    im.putpixel((x, y), (0, 0, 0))
            for y in range(60, 100):         # 40 of the 80 rows below the band
                for x in range(100):
                    im.putpixel((x, y), (2, 2, 2))
            im.save(png)
            self.assertAlmostEqual(sc.black_share(png, 0.20), 0.5)
            self.assertIsNone(sc.black_share(Path(d) / 'missing.png', 0.2))

    def test_hud_band_tells_gameplay_from_a_loading_screen(self):
        try:
            from PIL import Image as PILImage
        except ImportError:
            self.skipTest('no Pillow')
        with tempfile.TemporaryDirectory() as d:
            loading, game = Path(d) / 'loading.png', Path(d) / 'game.png'
            PILImage.new('RGB', (100, 100), (0, 0, 0)).save(loading)
            im = PILImage.new('RGB', (100, 100), (0, 0, 0))
            for x in range(10):              # a heart in the HUD band: 10 of its 1500 pixels bright
                im.putpixel((x, 5), (255, 60, 120))
            im.save(game)
            self.assertEqual(sc.frame_stats(loading, 0.15), (1.0, 0.0))
            black, hud = sc.frame_stats(game, 0.15)
            self.assertEqual(black, 1.0)
            self.assertAlmostEqual(hud, 10 / 1500)


class Files(unittest.TestCase):
    def test_every_scenario_parses_and_names_its_input(self):
        for p in sorted(sc.SCENARIOS.glob('*.toml')):
            with self.subTest(p.stem):
                s = sc.load(p.stem)
                self.assertTrue((ROOT / s['input']).is_file(), s['input'])
                self.assertGreater(s['seconds'], 0)
                for envs in s['variants'].values():
                    self.assertGreaterEqual(len(envs), 2)

    def test_missing_save_skips_with_77(self):
        s = sc.load('tutorial-cave')
        saved = sc.SAVES
        with tempfile.TemporaryDirectory() as d:
            sc.SAVES = Path(d)
            try:
                out = io.StringIO()
                with redirect_stdout(out):
                    code = sc.main(['tutorial-cave'])
            finally:
                sc.SAVES = saved
            self.assertEqual(code, sc.SKIP)
            self.assertIn(str(Path(d) / s['save']), out.getvalue())   # the message names the folder to create

    def test_run_env_placeholder_and_trace(self):
        s = dict(input='tools/input/dkb-title-to-save.txt', env={'DKB_FLIGHT_DIR': '{run}/flight'})
        out = Path('build') / 'scenarios' / 'x' / 'run-1'
        env = sc.run_env(s, {'DKB_DUMP_DIR': '{run}/dump', 'DKB_TRACE': 'fs'}, out, {'DKB_TRACE': 'gfx', 'KEEP': '1'})
        self.assertEqual(env['DKB_DUMP_DIR'], f'{out}/dump')
        self.assertEqual(env['DKB_FLIGHT_DIR'], f'{out}/flight')
        self.assertEqual(env['DKB_TRACE'], 'fs,perf')   # --env replaces the caller's value, perf is added
        self.assertEqual(env['KEEP'], '1')
        self.assertTrue(env['DKB_INPUT_SCRIPT'].endswith('dkb-title-to-save.txt'))
        self.assertEqual(env['DKB_VOLUME'], '0')   # muted by default
        self.assertEqual(sc.run_env(s, {}, out, {'DKB_VOLUME': '40'})['DKB_VOLUME'], '40')

    def test_perf_is_judged_only_when_asked(self):
        self.assertFalse(sc.perf_fails({}, 'SLOW'))
        self.assertTrue(sc.perf_fails({'perf': 'SLOW'}, 'SLOW'))
        self.assertFalse(sc.perf_fails({'perf': 'SLOW'}, 'HITCHY'))
        self.assertTrue(sc.perf_fails({'perf': 'HITCHY'}, 'HITCHY'))
        self.assertFalse(sc.perf_fails({'perf': 'HITCHY'}, 'OK'))

    def test_busy_reasons(self):
        m = dict(games=[], heavy=[dict(name='godot', id=1, mib=6191)], free_commit_gib=2.5, checked=True)
        self.assertEqual(sc.busy_reasons(m), ['godot (6191 MiB)', 'only 2.5 GiB of commit memory free'])
        self.assertEqual(sc.busy_reasons(dict(games=[], heavy=[], free_commit_gib=20.0, checked=True)), [])

    def test_gpuav_reports(self):
        nan = ('[host] vk validation error: vkCmdDrawIndexed(): FMax (from GLSL.std.450) has an undefined result '
               'because the y operand is NaN.\nStage = Fragment.  Fragment coord (x,y) = (1.5, 2.5). \n'
               'Command buffer (0x1)\n\tDraw Index 52\nShader Module (0x1b72) (internal ID 59)\n')
        oob = ('[host] vk validation error: vkCmdDraw(): Out of bounds access of buffer device address.\n'
               'Stage = Vertex.\nShader Module (0x2a) (internal ID 7)\n')
        text = ('[host] vk validation warning: vkCreateDevice(): Warning that validation is adjusting settings:\n'
                + nan + nan + '[gfx] frame 10\n' + oob
                + '[host] vk validation error: (Warning - This VUID has now been reported 50 times, which is the '
                'duplicate_message_limit value, this will be the last time reporting it).\n')
        r = sc.gpuav_reports(text)
        self.assertEqual(r['undefined_results'], {'Fragment shader 59': dict(count=2, from_world_s=None)})
        self.assertEqual(r['errors'], 1)
        self.assertTrue(r['first_error'].startswith('vkCmdDraw(): Out of bounds'))
        later = '[host] perf: frame 60: interval avg 16 ms; world 43.1 s\n' + nan
        self.assertEqual(sc.gpuav_reports(later)['undefined_results'],
                         {'Fragment shader 59': dict(count=1, from_world_s=43.1)})

    def test_ending_after_a_stuck_exit(self):
        self.assertEqual(sc.ending(None, 'boot: shot x.png', 'exit')[0], 'completed')
        self.assertEqual(sc.ending(None, 'FATAL: vk: upload submit failed (-4)', 'exit')[0], 'device lost')
        self.assertEqual(sc.ending(None, '', True)[0], 'hung')

    def test_log_tail_reads_new_lines_and_sees_stalls(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'game.log'
            path.write_bytes(b'[host] perf: frame 60: interval avg 16 ms\n[host] stall: no fr')
            t = sc.LogTail(path)
            t.read(100.0)
            self.assertEqual((t.progress, t.stall, t.shot), (100.0, None, False))
            with open(path, 'ab') as f:   # the rest of a stall line, then the watchdog's dump
                f.write(b'ame for 5.0 s after frame 60\n[host] stall: core 0 free\n')
            t.read(110.0)
            self.assertEqual(t.progress, 100.0)   # watchdog lines are not progress
            self.assertAlmostEqual(t.stalled_for(130.0), 25.0)
            with open(path, 'ab') as f:
                f.write(b'[host] perf: frame 120: interval avg 16 ms\n[host] boot: shot last.png\n')
            t.read(140.0)
            self.assertEqual((t.progress, t.stall, t.shot), (140.0, None, True))
            self.assertEqual(t.stalled_for(150.0), 0.0)

    def test_warp_failure_is_a_failed_run(self):
        class Args:
            seconds = None
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / 'run-1'
            out.mkdir()
            r = sc.warp_failed(dict(name='x', seconds=60), out, out / 'profile', 'NoSuchStage', {}, 'dkb.exe', Args(),
                               sc.save_warp.SaveError('no stage "NoSuchStage" in the RomFS'))
            self.assertEqual((r['ok'], r['ending'], r['perf']), (False, 'warp failed', 'no data'))
            self.assertTrue((out / 'result.json').is_file())


class Folder(unittest.TestCase):
    """A scenario given as a folder, as the game saves one beside dkb.exe (runtime/scenario_save.c)."""

    def test_folder_mode(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d) / '20260101-120000'
            (folder / 'save' / 'uid').mkdir(parents=True)
            (folder / 'account.uid').write_bytes(b'x' * 16)
            (folder / 'input.txt').write_text('@100 A\n', encoding='utf-8')
            (folder / 'scenario.toml').write_text('description = "recorded"\nsave = "20260101-120000"\n'
                                                  'input = "input.txt"\nseconds = 35\n[checks]\nmin_fps = 50\n',
                                                  encoding='utf-8')
            s = sc.load(str(folder))
            self.assertEqual((s['name'], s['checks']['min_fps']), ('20260101-120000', 50))
            self.assertEqual(sc.save_dir(s), folder.resolve())
            self.assertTrue(sc.has_save(s))
            env = sc.run_env(s, {}, Path(d) / 'out', {})
            self.assertEqual(Path(env['DKB_INPUT_SCRIPT']), folder.resolve() / 'input.txt')
            # only the save is copied into a run's profile
            prof = Path(d) / 'profile'
            shutil.copytree(sc.save_dir(s), prof, ignore=sc.save_only(s))
            self.assertEqual(sorted(p.name for p in prof.iterdir()), ['account.uid', 'save'])

    def test_name_mode_unchanged(self):
        s = sc.load('tutorial-cave')
        self.assertIsNone(s['dir'])
        self.assertEqual(sc.save_dir(s), sc.SAVES / 'tutorial-cave')


def fake_run(root, name, ending='completed', fps=60.0, low=55.0, hitches=0, worst=30.0, warp=None, ok=True):
    """A run folder as run_once leaves it: result.json and perf.json with the fields the suite summary reads."""
    d = Path(root) / name
    d.mkdir(parents=True)
    r = dict(scenario='cave', variant=name, warp=warp, ending=ending, ok=ok, fps=fps, worst_frame_ms=worst,
             black_share=0.02, in_scene=True, timings_reliable=True)
    (d / 'result.json').write_text(json.dumps(r), encoding='utf-8')
    (d / 'perf.json').write_text(json.dumps(dict(hitches=hitches, summaries=[dict(what='60 s', low=1.0),
                                                                              dict(what='exit', low=low)])), encoding='utf-8')
    return sc.suite_row(d, r)


class Suites(unittest.TestCase):
    def test_release_suite_parses_and_names_known_scenarios(self):
        entries = sc.load_suite('release')
        self.assertGreaterEqual(len(entries), 2)
        for e in entries:
            sc.load(e['scenario'])
        self.assertEqual(sc.entry_argv(dict(scenario='a', seconds=25, sweep='X$', repeat=2, env=dict(K=1))),
                         ['a', '--seconds', '25', '--sweep', 'X$', '--repeat', '2', '--env', 'K=1'])

    def test_bad_suite_files(self):
        with tempfile.TemporaryDirectory() as d:
            saved, sc.SUITES = sc.SUITES, Path(d)
            try:
                (Path(d) / 'a.toml').write_text('[[entry]]\nseconds = 5\n', encoding='utf-8')
                (Path(d) / 'b.toml').write_text('[[entry]]\nscenario = "x"\nbogus = 1\n', encoding='utf-8')
                for name in ('a', 'b', 'missing'):
                    with self.assertRaises(SystemExit):
                        sc.load_suite(name)
            finally:
                sc.SUITES = saved

    def test_row_from_run_folder(self):
        with tempfile.TemporaryDirectory() as d:
            row = fake_run(d, 'HillLevelStage-1', fps=58.2, low=44.0, hitches=3, worst=120.0, warp='HillLevelStage')
            self.assertEqual((row['stage'], row['outcome'], row['fps'], row['low1'], row['hitches'], row['worst_ms']),
                             ('HillLevelStage', 'completed', 58.2, 44.0, 3, 120.0))
            self.assertEqual(sc.suite_keys([row, row]), ['cave/HillLevelStage', 'cave/HillLevelStage#2'])

    def test_regression_rules(self):
        with tempfile.TemporaryDirectory() as d:
            base = fake_run(d, 'base-1', fps=60.0, low=50.0, hitches=1)
            same = fake_run(d, 'same-1', fps=57.5, low=46.0, hitches=1)   # -4.2 %, -8 %: inside the limits
            self.assertEqual(sc.regressions(same, base), [])
            self.assertEqual(len(sc.regressions(fake_run(d, 'fps-1', fps=56.0, low=50.0, hitches=1), base)), 1)
            self.assertEqual(len(sc.regressions(fake_run(d, 'low-1', fps=60.0, low=44.0, hitches=1), base)), 1)
            self.assertEqual(len(sc.regressions(fake_run(d, 'hit-1', fps=60.0, low=50.0, hitches=2), base)), 1)
            crash = fake_run(d, 'crash-1', ending='crashed', ok=False, fps=None, low=None, hitches=None)
            self.assertEqual(sc.regressions(crash, base), ['new crashed'])
            self.assertEqual(sc.regressions(crash, crash), [])   # already in the baseline
            slow_busy = dict(fps=40.0, low1=20.0, hitches=9, outcome='completed', timings_reliable=False)
            self.assertEqual(sc.regressions(slow_busy, base), [])   # unreliable timings are not compared

    def test_summary_markdown_and_run_suite(self):
        with tempfile.TemporaryDirectory() as d:
            row = fake_run(d, 'run-1')
            md = sc.suite_markdown(dict(suite='t', build='b', stamp='s', rows=[row]))
            self.assertIn('| cave |  | completed | 60.0 | 55.0 | 30 | 0 | 2.0% | yes |', md)
            worse = dict(row, fps=50.0, regressions=['mean fps 50.0 < 60.0 - 5%'])
            md = sc.suite_markdown(dict(suite='t', build='b', stamp='s2', rows=[worse]), dict(build='b', stamp='s', rows=[row]))
            self.assertIn('50.0 (-10.0)', md)
            self.assertIn('mean fps 50.0 < 60.0', md)
            self.assertIn('1 with regressions', md)

    def test_suite_exit_codes(self):
        """run_suite with main() stubbed: save, compare with a regression, and all entries skipped."""
        with tempfile.TemporaryDirectory() as d:
            saved = (sc.RUNS, sc.BASELINES, sc.SUITES, sc.main)
            sc.RUNS, sc.BASELINES, sc.SUITES = Path(d) / 'runs', Path(d) / 'runs' / 'baselines', Path(d) / 'suites'
            sc.SUITES.mkdir()
            (sc.SUITES / 't.toml').write_text('[[entry]]\nscenario = "cave"\n', encoding='utf-8')
            state = dict(fps=60.0, code=0)

            def fake_main(argv):
                if state['code'] == sc.SKIP:
                    return sc.SKIP
                state['n'] = state.get('n', 0) + 1
                base = Path(d) / 'fake' / str(state['n'])
                base.mkdir(parents=True)
                fake_run(base, 'run-1', fps=state['fps'])
                sc.LAST.update(base=base, results=[json.loads((base / 'run-1' / 'result.json').read_text())])
                return state['code']
            sc.main = fake_main
            try:
                args = lambda mode: type('A', (), dict(suite='t', build=Path('build/x'), baseline=mode))
                with redirect_stdout(io.StringIO()):
                    self.assertEqual(sc.run_suite(args('save'), []), 0)
                    self.assertTrue((sc.BASELINES / 't-x.json').is_file() and (sc.BASELINES / 'latest-t.json').is_file())
                    self.assertEqual(sc.run_suite(args(None), []), 0)   # compare by default, same numbers
                    state['fps'] = 40.0
                    self.assertEqual(sc.run_suite(args('compare'), []), 1)
                    state['code'] = sc.SKIP
                    self.assertEqual(sc.run_suite(args('none'), []), sc.SKIP)
            finally:
                sc.RUNS, sc.BASELINES, sc.SUITES, sc.main = saved


if __name__ == '__main__':
    unittest.main()
