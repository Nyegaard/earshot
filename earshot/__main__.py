import argparse, os, re, sys, warnings
warnings.filterwarnings('ignore')
from . import ear, text


def part(arg):
    """file.wav, or file.wav@17:33 for the stretch from 17 to 33 seconds"""
    m = re.match(r'^(.*)@([\d.]*):([\d.]*)$', arg); path, a, b = (m[1], float(m[2]) if m[2] else None, float(m[3]) if m[3] else None) if m else (arg, None, None)
    g = re.match(r'^/([a-zA-Z])/(.*)$', path)                         # Git Bash leaves its own way of writing D:\ alone when there is an @ in it
    if g and os.name == 'nt': path = f'{g[1]}:/{g[2]}'
    if not os.path.exists(path): sys.exit(f'no such file: {path}')
    return path, a, b


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    p = argparse.ArgumentParser(prog='hear', description='Tells what is in a sound file, in words and numbers.', epilog=text.KEY, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('files', nargs='*', help='one file to describe, or two to compare; file.wav@17:33 takes only seconds 17 to 33')
    p.add_argument('--at', help='a close-up of one moment, seconds: 2.45, or 2.3:2.8. Numbers every few ms, and with --png a picture')
    p.add_argument('--png', help='write a picture here'); p.add_argument('--detail', action='store_true', help='colour of every event too'); p.add_argument('--all', action='store_true', help='also what is probably not heard')
    p.add_argument('--brief', action='store_true', help='only the summary'); p.add_argument('--json', help='write everything here as well'); p.add_argument('--key', action='store_true', help='what the words mean')
    p.add_argument('--faults', action='store_true', help='for singing: what a small net hears wrong with it. Lists small things that nobody hears too')
    p.add_argument('--gate', action='store_true', help='two folders with the same phrases, sung by the old and the new version: BETTER, SAME, WORSE or UNSURE, and an exit code')
    o = p.parse_args()
    if o.key or not o.files: print(text.KEY); return
    if o.gate:
        from . import gate
        if len(o.files) != 2 or not all(map(os.path.isdir, o.files)): sys.exit('--gate takes two folders, the old one first')
        sys.exit(gate.main(*o.files))
    from .events import Scene
    if len(o.files) == 2:
        from . import compare; compare.main([part(f) for f in o.files], o); return
    if len(o.files) > 2: sys.exit('one file, or two to compare')
    path, a, b = part(o.files[0]); x, about = ear.load(path, a, b)
    if o.at or o.png:
        from . import closeup; closeup.main([(path, x, about)], o); return
    S = Scene(x); print('\n'.join(text.head(S, os.path.basename(path), about)))
    from . import faults
    if o.faults:
        W = faults.tell(S.x.mean(0), ear.SR, about['start'])
        if W: print('faults a small net hears, if this is singing (mean strength; where):\n' + '\n'.join(W))
    if not o.brief:
        print()
        for t, s in text.lines(S, o.detail, o.all, about['start']): print(f'{t:8.3f}  {s}')
    if o.json: import json; json.dump(dict(about=about, events=S.events, gaps=S.gaps, notes=S.notes), open(o.json, 'w'), default=float, indent=1)


if __name__ == '__main__': main()
