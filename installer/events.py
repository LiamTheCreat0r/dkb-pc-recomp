"""Progress events: one JSON object per line on stdout for the window and tests, the same in English to a log file.

Every event has "type" and "t" (seconds since the start). Types:

    start     release, mode (install, resume, update), dest, log, steps (the step ids in order)
    step      step, state: started | done (seconds) | skipped (reason: current, not_needed)
    progress  step, phase, and done/total/unit (bytes, chunks, objects, shaders) when the amount is known
    space     dest, need, free (bytes on the install disk; with the temp folder on the same disk need includes it),
              temp, temp_need, temp_free, same_disk
    warning   id, params
    error     id, params, step (absent outside a step)
    end       result: ok | failed | cancelled, seconds

Text is never the payload: ids name a step ("step.<id>"), a phase ("phase.<step>.<phase>") or a message ("<id>"),
and installer/text/en.json holds their English text with {param} placeholders. The log renders events with it.
"""
import json
import os
import sys
import threading
import time
from pathlib import Path

CATALOG = Path(__file__).resolve().parent / 'text' / 'en.json'
PROGRESS_EVERY = 0.5   # seconds between two progress events of one phase


def load_catalog(path=CATALOG):
    return json.loads(path.read_text(encoding='utf-8'))


GAME_EXE = 'dkb.exe' if os.name == 'nt' else 'dkb'   # {game_exe} in the catalogs


def render(catalog, id, params=None):
    """The English text of id, or the id itself when the catalog lacks it."""
    text = catalog.get(id, id)
    try:
        return text.format(**{'game_exe': GAME_EXE, **(params or {})})
    except (KeyError, IndexError, ValueError):
        return f'{text} {params}'


def ensure_utf8_stdio():
    """Switch stdout and stderr to UTF-8 so piped frontends on Windows never receive ANSI codepage bytes."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, 'reconfigure'):
            try:
                stream.reconfigure(encoding='utf-8', errors='replace')
            except (OSError, ValueError):
                pass


class Reporter:
    def __init__(self, out=None, log_path=None):
        if out is None:
            ensure_utf8_stdio()
        self.out = out or sys.stdout
        self.t0 = time.monotonic()
        self.catalog = load_catalog()
        self.lock = threading.Lock()
        self.log_file = None
        self.last_progress = {}
        if log_path:
            Path(log_path).parent.mkdir(parents=True, exist_ok=True)
            self.log_file = open(log_path, 'a', encoding='utf-8', buffering=1)
        self.log_path = log_path

    def elapsed(self):
        return time.monotonic() - self.t0

    def log(self, text):
        """A line for the log file only."""
        if self.log_file:
            with self.lock:
                self.log_file.write(f'[{self.elapsed():8.1f}] {text}\n')

    def _write_out(self, text):
        err = None
        with self.lock:
            if self.out is None:
                return
            try:
                self.out.write(text + '\n')
                self.out.flush()
            except OSError as e:
                # A closed stdout pipe (BrokenPipeError on POSIX, EINVAL on Windows pipes) must not abort setup
                # or cause Py_FinalizeEx to exit with code 120 when flushing sys.stdout at shutdown.
                err = e
                dead = self.out
                self.out = None
                if dead is sys.stdout:
                    try:
                        devnull = os.open(os.devnull, os.O_WRONLY)
                        try:
                            os.dup2(devnull, dead.fileno())
                        finally:
                            os.close(devnull)
                    except (OSError, ValueError):
                        pass
        if err is not None:
            self.log(f'stdout write failed: {err}')

    def emit(self, type, **fields):
        event = {'type': type, 't': round(self.elapsed(), 2), **fields}
        self.log(self.describe(event))
        self._write_out(json.dumps(event, ensure_ascii=False))
        return event

    def describe(self, e):
        c = self.catalog
        kind = e['type']
        if kind == 'step':
            name = render(c, 'step.' + e['step'])
            extra = f' ({e["seconds"]:.1f} s)' if 'seconds' in e else f' ({e["reason"]})' if 'reason' in e else ''
            return f'{name}: {e["state"]}{extra}'
        if kind == 'progress':
            text = render(c, f'phase.{e["step"]}.{e["phase"]}')
            if e.get('total'):
                text += f' {e["done"]}/{e["total"]} {e.get("unit", "")}'.rstrip()
            return text
        if kind in ('warning', 'error'):
            return f'{kind}: {render(c, e["id"], e.get("params"))} [{e["id"]}]'
        return json.dumps(e, ensure_ascii=False)

    def step(self, step, state, **fields):
        return self.emit('step', step=step, state=state, **fields)

    def progress(self, step, phase, done=None, total=None, unit=None, force=False):
        """A progress event, at most one per PROGRESS_EVERY per phase unless it is the first or the last."""
        now = time.monotonic()
        key = (step, phase)
        last = self.last_progress.get(key)
        final = total is not None and done is not None and done >= total
        if last is not None and not final and not force and now - last < PROGRESS_EVERY:
            return None
        self.last_progress[key] = now
        fields = {'step': step, 'phase': phase}
        if done is not None:
            fields['done'] = done
        if total is not None:
            fields['total'] = total
        if unit:
            fields['unit'] = unit
        return self.emit('progress', **fields)

    def warning(self, id, **params):
        return self.emit('warning', id=id, params=params)

    def error(self, id, params, step=None):
        fields = {'id': id, 'params': params}
        if step:
            fields['step'] = step
        return self.emit('error', **fields)

    def close(self):
        if self.log_file:
            self.log_file.close()
            self.log_file = None


class LauncherReporter(Reporter):
    """The output RecompLauncher's prepare step reads (--prepare): `progress <0..1> <text>` lines on stdout, whose text
    it shows under its setup step. It ignores every other line, so the JSON events are left out. Each step the plan runs
    gets an equal share of the bar, and a phase that knows its amount moves within its step's share. An error is shown
    as the last line's text, so the player reads why before the launcher reports the exit code. The log file is the
    same as Reporter's."""

    def __init__(self, out=None, log_path=None):
        super().__init__(out, log_path)
        self.plan = []
        self.fraction = 0.0

    def emit(self, type, **fields):
        event = {'type': type, 't': round(self.elapsed(), 2), **fields}
        self.log(self.describe(event))
        line = self.launcher_line(event)
        if line:
            self._write_out(line)
        return event

    def launcher_line(self, e):
        kind = e['type']
        if kind == 'plan':
            self.plan = list(e['run'])
            return None
        if kind == 'step' and e['state'] == 'started':
            return self.line(e['step'], 0.0, render(self.catalog, 'step.' + e['step']))
        if kind == 'progress':
            within = e['done'] / e['total'] if e.get('total') else 0.0
            return self.line(e['step'], within, render(self.catalog, f'phase.{e["step"]}.{e["phase"]}'))
        if kind == 'error':
            return self.line(None, 0.0, render(self.catalog, e['id'], e.get('params')))
        if kind == 'end' and e['result'] == 'ok':
            self.fraction = 1.0
            return self.line(None, 0.0, render(self.catalog, 'ui.state_done'))
        return None

    def line(self, step, within, text):
        """The bar only moves forward: a step that runs a second phase from 0 does not pull it back."""
        if step in self.plan:
            share = (self.plan.index(step) + min(within, 1.0)) / len(self.plan)
            self.fraction = max(self.fraction, share)
        text = ' '.join(text.split())   # one line, whatever the catalog text holds
        return f'progress {self.fraction:.3f} {text}'
