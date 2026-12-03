#!/Users/leomulholland/miniforge3/bin/python3.12
"""
make_opt_input.py -- build a auto_opt_par.py JSON input from a template das.

    make_opt_input.py template.das -o opt.json --nist nist.dat
    make_opt_input.py template.das --opt 0,1,4 --bounds 0.7 1.4 -o opt.json
    make_opt_input.py template.das --oic oic -o opt.json      # use an existing oic
    make_opt_input.py template.das --restart ../stage1/RESTART -o opt.json

What it does
  1. Parses the das: CUP, MXVORB, orbital list, MSTART, NLAM, the lambda
     values after &SMINIM, and the &SRADCON line (copied to sradcon_line,
     because auto_opt_par rewrites everything after &SMINIM).
  2. Flags problems: NLAM missing, NLAM != number of lambda values,
     MSTART=5 without a RESTART file.
  3. Runs AUTOSTRUCTURE once on the das exactly as auto_opt_par will write it
     (or reads --oic), locates the level block in the oic, and checks the
     result with your read_oic() -> num_levels_in_as, num_csf_in_as.
  4. Writes the JSON (all other auto_opt_par settings at their defaults).

Must sit next to auto_opt_par.py (and read_oic must be importable).
"""
import os
import re
import sys
import json
import shutil
import argparse
from dataclasses import asdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import auto_opt_par                                         # noqa: E402

L_LETTERS = 'spdfghiklmnoqrtuv'


def warn(msg):
    print(f'  !! WARNING: {msg}')


def nml_value(text, key):
    m = re.search(rf'\b{key}\s*=\s*([\'"]?)([^\s\'"&/]*)\1', text, re.IGNORECASE)
    return m.group(2) if m else None


# --------------------------------------------------------------------------
# das parsing
# --------------------------------------------------------------------------
def parse_das(path):
    with open(path) as f:
        lines = f.readlines()
    info = {'warnings': []}
    W = info['warnings']

    header, sminim = auto_opt_par._split_das(lines)
    info['sminim'] = sminim.strip()
    i_sm = len(header) + sminim.count('\n')            # first line after &SMINIM namelist

    # &SALGEB (may span several lines)
    salgeb = ''
    i_sal = None
    for i, l in enumerate(header):
        if l.strip().upper().startswith('&SALGEB'):
            i_sal = i
            for l2 in header[i:]:
                salgeb += l2
                if re.search(r'&END|/\s*$', l2, re.IGNORECASE):
                    break
            break
    if i_sal is None:
        raise ValueError('no &SALGEB namelist found')
    info['cup'] = (nml_value(salgeb, 'CUP') or 'LS').upper()
    mxvorb = nml_value(salgeb, 'MXVORB')
    info['mxvorb'] = int(mxvorb) if mxvorb else None
    mstart = nml_value(salgeb + sminim, 'MSTART')
    info['mstart'] = int(mstart) if mstart else None

    # orbital list = line(s) after &SALGEB: pairs of n l
    orbs = []
    if info['mxvorb'] and info['mxvorb'] > 0:
        j = i_sal + salgeb.count('\n')
        toks = []
        while len(toks) < 2 * info['mxvorb'] and j < len(header):
            toks += header[j].split(); j += 1
        try:
            v = list(map(int, toks[:2 * info['mxvorb']]))
            orbs = [(v[2*k], v[2*k+1]) for k in range(info['mxvorb'])]
        except ValueError:
            W.append('could not read the orbital list after &SALGEB')
    info['orbitals'] = orbs

    # NLAM
    nlam = nml_value(sminim, 'NLAM')
    info['nlam'] = int(nlam) if nlam else None
    if info['nlam'] is None:
        W.append('NLAM is NOT set in &SMINIM. AUTOSTRUCTURE will then not read the '
                 'lambdas the optimiser writes. auto_opt_par will insert NLAM=<number of lambdas> '
                 'automatically, but check this is what you want.')
    elif info['nlam'] < 0:
        W.append(f'NLAM={info["nlam"]} is negative (special AS meaning); the optimiser '
                 f'assumes one lambda per line, |NLAM| values.')

    # lambda values: numeric tokens after &SMINIM until the next namelist
    lam = []
    for l in lines[i_sm:]:
        st = l.strip()
        if not st:
            continue
        if st.startswith('&'):
            break
        try:
            lam += [float(t.replace('D', 'E').replace('d', 'e')) for t in st.split()]
        except ValueError:
            W.append(f'non-numeric line among the lambdas: {st!r}')
            break
    sradcon = None
    for l in lines:
        if l.strip().upper().startswith('&SRADCON'):
            sradcon = l.rstrip('\n')
            break
    info['lambdas'] = lam
    info['sradcon'] = sradcon

    n_expected = abs(info['nlam']) if info['nlam'] else None
    if n_expected is not None and len(lam) != n_expected:
        W.append(f'NLAM={info["nlam"]} but {len(lam)} lambda values follow &SMINIM. '
                 f'AS will read {n_expected} values, so the template das is inconsistent. '
                 f'Missing values are padded with 1.0 / extras dropped in the JSON.')
    if info['mxvorb'] and n_expected and n_expected != info['mxvorb']:
        W.append(f'NLAM={n_expected} differs from MXVORB={info["mxvorb"]} '
                 f'(usually one lambda per orbital)')
    if info['mstart'] == 5:
        W.append('MSTART=5: every run needs a RESTART file -> give --restart')
    if sradcon is None:
        W.append('no &SRADCON line found; auto_opt_par default sradcon_line will be used')
    return info


# --------------------------------------------------------------------------
# oic level-block detection
# --------------------------------------------------------------------------
def _is_level_line(line):
    """Level line written with FORMAT(7I5,F15.6,I10) (or the 1X-separated variant)."""
    t = line.split()
    if len(t) >= 8:
        try:
            [int(x) for x in t[:7]]
            if '.' in t[7]:
                float(t[7])
                return True
        except ValueError:
            pass
    if len(line) >= 50:                              # fixed width, fields running together
        try:
            [int(line[5*k:5*k+5]) for k in range(7)]
            float(line[35:50])
            return True
        except ValueError:
            pass
    return False


def scan_oic(path):
    with open(path) as f:
        lines = f.readlines()
    blocks, start = [], None
    for i, l in enumerate(lines + ['']):
        if _is_level_line(l):
            if start is None:
                start = i
        elif start is not None:
            blocks.append((start, i - start)); start = None
    if not blocks:
        raise ValueError(f'no level lines (7I5,F15.6,I10) found in {path}')
    return blocks


def levels_from_oic(oic_path):
    blocks = scan_oic(oic_path)
    first, nlev = blocks[0]
    ncsf = first - 7                    # auto_opt_par calls read_oic(oic, num_csf_in_as + 7, nlev)
    if len(blocks) > 1:
        warn(f'{len(blocks)} level-like blocks found in oic (sizes {[b[1] for b in blocks]}); '
             f'using the first one (line {first+1}, {nlev} levels)')
    if ncsf < 0:
        warn(f'level block starts at line {first+1}, before the 7 header lines read_oic expects')

    # cross-check with read_oic
    try:
        from read_oic import read_oic
        cwd = os.getcwd()
        os.chdir(os.path.dirname(os.path.abspath(oic_path)))
        try:
            lv, en, gw, eb, e1, ierr = read_oic(os.path.basename(oic_path), ncsf + 7, nlev)
        finally:
            os.chdir(cwd)
        lv = np.asarray(lv)
        if ierr != 0:
            warn(f'read_oic returned ierr={ierr} with skip={ncsf+7}, nlev={nlev}')
        elif len(lv) != nlev:
            warn(f'read_oic returned {len(lv)} levels, scan found {nlev}')
        else:
            print(f'  read_oic check OK: {nlev} levels, E(1..3) = {np.asarray(en)[:3]}, E1/RY = {e1}')
    except ImportError:
        warn('read_oic not importable here; level count not cross-checked')
    return nlev, ncsf


def run_template(cfg_dict):
    """One AS run with the das exactly as auto_opt_par writes it; returns path to oic."""
    cfg = auto_opt_par.Config(**cfg_dict)
    cfg.cost_mode = 'binding'           # skip read_oic inside the runner
    cfg.keep_scratch = True
    cfg.scratch_dir = 'as_scratch_setup'
    runner = auto_opt_par.Runner(cfg)
    print(f'  running AUTOSTRUCTURE once in {cfg.scratch_dir}/ ...')
    res = runner.run(np.asarray(cfg.starting_point_lamda, float))
    if not res['ok']:
        raise RuntimeError(f"test run failed: {res['error']}\n(see {res['workdir']})")
    print(f"  done in {res['wall']:.1f}s, E1/RY = {res['bind']}  ({res['workdir']})")
    return os.path.join(res['workdir'], 'oic'), res['workdir']


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('das', help='template das file')
    ap.add_argument('-o', '--out', default='opt.json')
    ap.add_argument('--nist', default='opt.dat', help='NIST data file (E[Ry] lv); default opt.dat')
    ap.add_argument('--opt', default='all',
                    help="lambda indices to optimise (0-based), e.g. '0,1,2' or '0-3,5'; default all")
    ap.add_argument('--bounds', nargs=2, type=float, metavar=('LO', 'HI'),
                    help='same [LO,HI] bound for every optimised lambda')
    ap.add_argument('--exe', help='AUTOSTRUCTURE executable (default: auto_opt_par default)')
    ap.add_argument('--restart', default='', help='RESTART file (needed if MSTART=5)')
    ap.add_argument('--oic', help='existing oic from this das: skip the test run')
    ap.add_argument('--no-run', action='store_true',
                    help='do not run AS; leave num_levels/num_csf for you to fill in')
    ap.add_argument('--workers', type=int, help='n_workers (default: n_opt + 1)')
    args = ap.parse_args()

    print(f'== parsing {args.das}')
    info = parse_das(args.das)
    print(f"  CUP={info['cup']}  MXVORB={info['mxvorb']}  MSTART={info['mstart']}  "
          f"NLAM={info['nlam']}  lambda values found={len(info['lambdas'])}")
    for w in info['warnings']:
        warn(w)

    # number of lambdas and their values
    n_total = abs(info['nlam']) if info['nlam'] else len(info['lambdas'])
    if n_total == 0:
        sys.exit('no lambdas: set NLAM or list the lambda values after &SMINIM')
    lam = (info['lambdas'] + [1.0] * n_total)[:n_total]

    if args.opt == 'all':
        opt = list(range(n_total))
    else:
        opt = []
        for part in args.opt.split(','):
            if '-' in part:
                a, b = map(int, part.split('-')); opt += list(range(a, b + 1))
            else:
                opt.append(int(part))
        opt = sorted(set(opt))
        if opt and (opt[0] < 0 or opt[-1] >= n_total):
            sys.exit(f'--opt indices must be in 0..{n_total-1}')
    remaining = [lam[i] for i in range(n_total) if i not in opt]

    print('  lambda map:')
    for i in range(n_total):
        orb = ''
        if i < len(info['orbitals']):
            n, l = info['orbitals'][i]
            orb = f'{n}{L_LETTERS[l] if 0 <= l < len(L_LETTERS) else "?"}'
        print(f"    [{i:2d}] {orb:4s} {lam[i]:10.6f}  {'OPTIMISE' if i in opt else 'fixed'}")

    if info['mstart'] == 5 and not args.restart and not (args.oic or args.no_run):
        sys.exit('MSTART=5: give --restart <file> (or --oic / --no-run)')

    cfg = auto_opt_par.Config()
    d = asdict(cfg)
    d.update(path_to_nist_data=args.nist,
             total_lam=n_total,
             orbital_indices_to_be_optimized=opt,
             starting_point_lamda=[lam[i] for i in opt],
             remaining_lambda=remaining,
             old_das=os.path.abspath(args.das),
             ic=info['cup'].startswith('IC'),
             restart_file=os.path.abspath(args.restart) if args.restart else '',
             n_workers=args.workers or (len(opt) + 1))
    if info['sradcon']:
        d['sradcon_line'] = info['sradcon']
    if args.exe:
        d['exe'] = args.exe
    if args.bounds:
        d['bounds'] = [list(args.bounds)] * len(opt)

    # levels
    if args.no_run:
        warn('--no-run: set num_levels_in_as and num_csf_in_as by hand')
    else:
        print('== finding number of levels')
        if args.oic:
            oic = args.oic
        else:
            oic, wd = run_template(d)
        nlev, ncsf = levels_from_oic(oic)
        d['num_levels_in_as'] = nlev
        d['num_csf_in_as'] = ncsf
        print(f'  num_levels_in_as = {nlev}, num_csf_in_as = {ncsf} '
              f'(level block starts at oic line {ncsf + 8})')
        if not info['cup'].startswith('IC'):
            warn(f"CUP={info['cup']}: check the oic holds the levels you want to fit")
        if args.nist and os.path.isfile(args.nist):
            nist = np.atleast_2d(np.loadtxt(args.nist))
            bad = [int(v) for v in nist[:, 1] if int(v) > nlev or int(v) < 1]
            if bad:
                warn(f'NIST file refers to level indices outside 1..{nlev}: {bad}')
            else:
                print(f'  NIST file: {len(nist)} levels, all within 1..{nlev}')
        if not args.oic:
            shutil.rmtree(wd, ignore_errors=True)

    if not os.path.isfile(args.nist):
        warn(f'NIST file {args.nist!r} not found (relative to where auto_opt_par runs): '
             f'fix path_to_nist_data before using levels/weighted modes')
    lm = d['level_map_file']
    print(f"  level labels: {lm} {'found' if os.path.isfile(lm) else 'not found (summary will have no configuration labels)'}")
    nb = 2 * len(opt) + 1 if d['fd_scheme'] == '3-point' else len(opt) + 1
    print(f"  cost_mode={d['cost_mode']} weights={d['cost_weights']} fd_step={d['fd_step']} "
          f"fd_scheme={d['fd_scheme']}: {nb} runs per gradient, n_workers={d['n_workers']} "
          f"-> {-(-nb // d['n_workers'])} round(s) per batch")
    with open(args.out, 'w') as f:
        json.dump(d, f, indent=1)
    print(f'== wrote {args.out}')
    if info['warnings']:
        print(f"   ({len(info['warnings'])} warning(s) above -- read them before optimising)")


if __name__ == '__main__':
    main()