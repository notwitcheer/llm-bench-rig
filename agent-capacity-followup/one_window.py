"""Run a baseline or a loaded window against an already running local server."""
import argparse
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('rep', type=int, choices=(2, 4, 5, 7, 8, 9))
    parser.add_argument('workers', type=int, choices=(0, 1, 2, 4))
    parser.add_argument('--port', type=int, default=8294)
    parser.add_argument('--mock', action='store_true', help='CPU mechanics test only')
    args = parser.parse_args()
    out, rep, n = args.out.resolve(), args.rep, args.workers
    out.mkdir(parents=True, exist_ok=True)
    label = f'S{n}' if n else 'chat'
    tag = f'{label}-rep{rep}'
    dest = out / f'{tag}.jsonl'
    stop = out / f'probe.stop.{tag}'
    if any(out.glob(f'*{tag}*')) or (not n and (out / f'chat-only-rep{rep}.json').exists()):
        parser.error('use a fresh output directory for a repeated window')
    base = ['--base-url', f'http://127.0.0.1:{args.port}', '--alias', 'qwen4-9e0', '--rep', str(rep)]
    kind = 'mock' if args.mock else 'nvidia'
    probe = [sys.executable, str(HERE / 'chat.py'), *base, '--arm', label,
             '--origin', kind, '--out', str(dest)]
    if args.mock:
        probe.append('--fast-test')
    if not n:
        subprocess.run([*probe, '--window', str(out / f'chat-only-rep{rep}.json')], check=True, timeout=85)
        return
    proc = subprocess.Popen([*probe, '--until-file', str(stop)], stdout=subprocess.DEVNULL)
    try:
        expires = time.monotonic() + 15
        while not dest.exists() or not dest.stat().st_size:
            if proc.poll() is not None or time.monotonic() > expires:
                raise RuntimeError('no first probe')
            time.sleep(.1)
        subprocess.run([sys.executable, str(HERE / 'observe.py'), '--journal',
                        str(out / f'{tag}.events.jsonl'), '--', *base, '--slots', str(n),
                        '--jobs', '240', '--out-dir', str(out), '--telemetry', kind,
                        '--deadline-epoch', str(time.time() + 7200)], check=True, timeout=7250)
        if proc.poll() is not None:
            raise RuntimeError('probe ended early')
    finally:
        stop.touch()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.terminate()
            proc.wait(timeout=10)
            raise
    if proc.returncode:
        raise RuntimeError('foreground probe failed')


if __name__ == '__main__':
    main()
