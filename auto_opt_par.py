#!/Users/leomulholland/miniforge3/bin/python3.12
"""
par_opt.py -- parallel external optimiser for AUTOSTRUCTURE lambda parameters.

Drop-in replacement for auto_opt.py + library.py:

    python3 par_opt.py                 # print a default JSON input
    python3 par_opt.py -f input.json   # fit (cost_mode from JSON, default 'trace')
    python3 par_opt.py -m input.json   # minimise E1/RY binding energy (old -m mode)
    python3 par_opt.py -f input.json -n 16   # override number of workers

Key differences from the serial version
--------------------------------------
* Every AUTOSTRUCTURE run happens in its own scratch directory, so many runs
  can execute at once without clobbering das_test / oic / TERMS / LEVELS.
* Runs are farmed out to a process pool (n_workers simultaneous runs).
* L-BFGS-B gets its gradient from a *batched* finite-difference stencil:
  f(x) and all f(x + h e_i) are evaluated simultaneously, so one gradient
  costs one AUTOSTRUCTURE wall-time instead of (n+1).
* Differential evolution ('de') evaluates a whole population per generation
  in parallel -- the best use of many cores for a global search.
* Results are cached: identical lambda vectors are never re-run.
* The two `os.system('sleep 1')` calls per evaluation are gone (2 s/eval).
  Ctrl-C still stops the run.
* Every evaluation is logged to `history_file`, and the best das so far is
  always kept in `das_best` (survives a kill / walltime limit).
"""
import os
import sys
import json
import time
import shutil
import re
import argparse
import datetime
import tempfile
import subprocess
from dataclasses import dataclass, field, asdict, fields
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import scipy.optimize


# --------------------------------------------------------------------------
# Input
# --------------------------------------------------------------------------
@dataclass
class Config:
    # ---- fields from the original Input class (old JSONs still work) ----
    path_to_nist_data: str = 'opt.dat'
    total_lam: int = 6
    orbital_indices_to_be_optimized: list = field(default_factory=lambda: [0, 1, 2])
    starting_point_lamda: list = field(default_factory=lambda: [1.0, 1.0, 1.0])
    remaining_lambda: list = field(default_factory=lambda: [1.0, 1.0, 1.0])
    old_das: str = ''
    ic: bool = False
    num_levels_in_as: int = 1
    num_csf_in_as: int = 1

    # ---- new: execution ----
    exe: str = '~/autostructureFork/numElecRadalOverride/asdeck30_lap_nelechack_cont.x'
    n_workers: int = 4              # simultaneous AUTOSTRUCTURE runs
    omp_num_threads: int = 1        # threads *per* run (OMP/BLAS); n_workers*this <= cores
    timeout: float = 0              # seconds per run, 0 = no limit
    scratch_dir: str = 'as_scratch'
    keep_scratch: bool = False      # keep every run directory (debugging)
    extra_files: list = field(default_factory=list)  # files each run needs in its cwd
    restart_file: str = ''          # symlinked as RESTART into each run dir if das has MSTART=5
    sradcon_line: str = ' &SRADCON MENG=-5  EMIN=0 EMAX=3 &END'

    # ---- new: optimisation ----
    optimizer: str = 'lbfgsb'       # 'lbfgsb' | 'de' | 'de+lbfgsb' | 'nelder-mead'
    cost_mode: str = 'weighted'     # 'trace' | 'levels' | 'levels+bind+trace' | 'binding' | 'weighted'
    # weights for cost_mode='weighted':
    #   cost = w_levels * L/L_ref + w_trace * T + w_bind * B
    #   L = sum of squared level differences (L/L_ref = 1 at the start point)
    #   T = <E>/|<E>_ref|,  B = E1/|E1_ref|   (both = -1 at the start point)
    cost_weights: dict = field(default_factory=lambda: {'levels': 1.0, 'trace': 0.0, 'bind': 300.0})
    levels_summary_file: str = 'best_levels.dat'
    level_map_file: str = 'map_levels.out'   # optional: config/term/J labels keyed by LV
    bounds: list = None             # [[lo,hi],...]; None -> (0, inf) for each lambda
    fd_step: float = 1e-3           # must change energies well above oic precision (1e-6 Ry)
    fd_scheme: str = '3-point'      # '2-point' (n+1 runs/grad) or '3-point' (2n+1, central)
    maxiter: int = 200
    de_popsize: int = 15            # DE population = de_popsize * n_params
    de_seed: int = None
    fail_cost: float = 1e10         # returned when a run crashes / oic unreadable
    history_file: str = 'opt_history.dat'


def load_config(path):
    with open(path) as f:
        raw = json.load(f)
    known = {f.name for f in fields(Config)}
    unknown = set(raw) - known
    if unknown:
        print(f'WARNING: ignoring unknown input keys: {sorted(unknown)}')
    return Config(**{k: v for k, v in raw.items() if k in known})


# --------------------------------------------------------------------------
# One AUTOSTRUCTURE run (executed inside worker processes)
# --------------------------------------------------------------------------
def _split_das(lines):
    """Return (lines before &SMINIM, full &SMINIM namelist text incl. continuation lines)."""
    for i, line in enumerate(lines):
        s = line.split()
        if s and s[0].upper() == '&SMINIM':
            nml = []
            for l in lines[i:]:
                nml.append(l if l.endswith('\n') else l + '\n')
                if re.search(r'&END|/\s*$', l, re.IGNORECASE):
                    break
            return lines[:i], ''.join(nml)
    raise ValueError('old_das has no &SMINIM namelist')


def _ensure_nlam(sminim, n_total, verbose=True):
    """Insert NLAM=n_total into the &SMINIM namelist if absent; error if it disagrees."""
    m = re.search(r'\bNLAM\s*=\s*(-?\d+)', sminim, re.IGNORECASE)
    if m:
        nlam = int(m.group(1))
        if nlam != n_total:
            raise ValueError(f'&SMINIM has NLAM={nlam} but the input gives {n_total} lambdas '
                             f'(optimised + remaining_lambda); these must agree')
        return sminim
    end = list(re.finditer(r'&END', sminim, re.IGNORECASE))
    if end:
        k = end[-1].start()
        sminim = sminim[:k].rstrip() + f' NLAM={n_total} ' + sminim[k:]
    else:                                      # '/'-terminated namelist
        k = sminim.rstrip().rfind('/')
        sminim = sminim[:k].rstrip() + f' NLAM={n_total} ' + sminim[k:]
    if verbose:
        print(f'WARNING: NLAM not found in &SMINIM of old_das; inserted NLAM={n_total}:\n  {sminim.strip()}')
    return sminim


class Runner:
    """Writes the das, runs AUTOSTRUCTURE in a private directory, parses oic."""

    def __init__(self, cfg: Config, verbose=True):
        self.cfg = cfg
        with open(cfg.old_das) as f:
            self.header, self.sminim = _split_das(f.readlines())
        self.exe = os.path.abspath(os.path.expanduser(cfg.exe))
        self.scratch = os.path.abspath(cfg.scratch_dir)
        if not os.access(self.exe, os.X_OK):
            raise FileNotFoundError(f'AUTOSTRUCTURE executable not found / not executable: {self.exe}')
        self.extra = [os.path.abspath(os.path.expanduser(p)) for p in cfg.extra_files]
        for p in self.extra:
            if not os.path.exists(p):
                raise FileNotFoundError(f'extra_files entry not found: {p}')
        self.opt_idx = list(cfg.orbital_indices_to_be_optimized)
        self.n_total = len(cfg.starting_point_lamda) + len(cfg.remaining_lambda)
        if len(self.opt_idx) != len(cfg.starting_point_lamda):
            raise ValueError('orbital_indices_to_be_optimized and starting_point_lamda differ in length')
        self.sminim = _ensure_nlam(self.sminim, self.n_total, verbose)
        # MSTART=5 -> every run needs the RESTART file from a previous run
        das_all = ''.join(self.header) + self.sminim
        self.restart = None
        if re.search(r'\bMSTART\s*=\s*5\b', das_all, re.IGNORECASE):
            if not cfg.restart_file:
                raise ValueError('old_das has MSTART=5 but no "restart_file" was given in the JSON')
            self.restart = os.path.abspath(os.path.expanduser(cfg.restart_file))
            if not os.path.isfile(self.restart):
                raise FileNotFoundError(f'restart_file not found: {self.restart}')
        self.need_levels = cfg.cost_mode != 'binding'
        if self.need_levels:
            from read_oic import read_oic   # your f2py/py reader
            self._read_oic = read_oic
        self.env = os.environ.copy()
        for var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
                    'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
            self.env[var] = str(cfg.omp_num_threads)

    def das_text(self, x):
        """Same layout as the old write_das()."""
        cfg = self.cfg
        out = list(self.header)
        out.append(cfg.sradcon_line.rstrip('\n') + '\n')
        out.append(self.sminim)
        c = r = 0
        for ii in range(len(x) + len(cfg.remaining_lambda)):
            if ii in self.opt_idx:
                out.append('{:10.8f}  \n'.format(x[c])); c += 1
            elif len(cfg.remaining_lambda) > 0:
                out.append('{:10.8f}  \n'.format(cfg.remaining_lambda[r])); r += 1
        out.append('&SRADWIN &END\n')
        return ''.join(out)

    def run(self, x):
        x = np.asarray(x, float)
        os.makedirs(self.scratch, exist_ok=True)
        wd = tempfile.mkdtemp(prefix='run_', dir=self.scratch)
        ok = False
        t0 = time.time()
        try:
            for p in self.extra:
                shutil.copy(p, wd)
            if self.restart:
                os.symlink(self.restart, os.path.join(wd, 'RESTART'))
            das = os.path.join(wd, 'das_test')
            with open(das, 'w') as f:
                f.write(self.das_text(x))
            with open(das) as fin, open(os.path.join(wd, 'aserr'), 'w') as ferr:
                subprocess.run([self.exe], stdin=fin, stdout=ferr,
                               stderr=subprocess.STDOUT, cwd=wd, env=self.env,
                               timeout=self.cfg.timeout or None)
            res = self.parse(wd)
            ok = True
        except subprocess.TimeoutExpired:
            res = {'error': 'timeout'}
        except Exception as e:                       # crashed run / bad oic
            msg = f'{type(e).__name__}: {e}'          # str() keeps the filename
            try:
                with open(os.path.join(wd, 'aserr')) as f:
                    tail = ''.join(f.readlines()[-15:])
                msg += f'\n--- files in run dir: {sorted(os.listdir(wd))}'
                msg += f'\n--- last lines of aserr:\n{tail}'
            except OSError:
                pass
            res = {'error': msg}
        finally:
            if ok and not self.cfg.keep_scratch:
                shutil.rmtree(wd, ignore_errors=True)
        res.update(ok=ok, workdir=wd, x=x, wall=time.time() - t0)
        return res

    def parse(self, wd):
        bind = None
        with open(os.path.join(wd, 'oic')) as f:       # replaces grep > bind.dat
            for line in f:
                if 'E1/RY=' in line:
                    bind = float(line.split()[-1])
                    break
        if bind is None:
            raise IOError('E1/RY= not found in oic')
        res = {'bind': bind}
        if self.need_levels:
            # read_oic is called with a bare 'oic' exactly as before; chdir is
            # safe because every worker is its own process.
            cwd = os.getcwd()
            os.chdir(wd)
            try:
                lv, energies, gweight, ebind, e1, ierr = self._read_oic(
                    'oic', self.cfg.num_csf_in_as + 7, self.cfg.num_levels_in_as)
            finally:
                os.chdir(cwd)
            if ierr != 0:
                raise IOError(f'read_oic failed with ierr={ierr}')
            res.update(lv=np.asarray(lv).astype(int),
                       energies=np.asarray(energies, float),
                       avE=float(np.average(ebind, weights=gweight)))
        return res


_RUNNER = None


def _init_worker(cfg_dict):
    global _RUNNER
    _RUNNER = Runner(Config(**cfg_dict), verbose=False)


def _worker_run(x):
    return _RUNNER.run(x)


# --------------------------------------------------------------------------
# Cost function (evaluated in the master process)
# --------------------------------------------------------------------------
class Cost:
    RY_TO_CM = 109737.31568

    def __init__(self, cfg: Config, ref):
        self.cfg = cfg
        nist = np.atleast_2d(np.loadtxt(cfg.path_to_nist_data))
        self.nist_E = nist[:, 0]
        self.nist_lv = nist[:, 1].astype(int)
        self.bind0 = abs(ref['bind'])
        self.avE0 = abs(ref['avE']) if 'avE' in ref else None
        self.ref = ref
        self.L0 = 1.0
        if cfg.cost_mode == 'weighted':
            w = cfg.cost_weights
            unknown = set(w) - {'levels', 'trace', 'bind'}
            if unknown:
                raise ValueError(f'unknown cost_weights keys: {sorted(unknown)}')
            L0 = self.levels_chisq(ref)
            if L0 > 0:
                self.L0 = L0
            else:
                print('WARNING: level chi^2 is 0 at the start point; levels term not normalised')

    def level_table(self, res):
        """Rows of (lv, E_nist, E_as, diff=E_as-E_nist); E_as=nan if level not in AS output."""
        lvmap = dict(zip(res['lv'], res['energies']))
        rows = []
        for E, lv in zip(self.nist_E, self.nist_lv):
            Eas = lvmap.get(lv, np.nan)
            rows.append((lv, E, Eas, Eas - E))
        return rows

    def levels_chisq(self, res):
        diff = np.zeros(len(self.nist_E))
        for i, (lv, E, Eas, d) in enumerate(self.level_table(res)):
            if np.isfinite(Eas):
                w = 1e6 if E == 0.0 else 1.0
                diff[i] = d * w
                #print(E, Eas, diff[i])
        return float(np.sum(diff ** 2))

    def __call__(self, res):
        if not res['ok']:
            return self.cfg.fail_cost, {}
        mode = self.cfg.cost_mode
        if mode == 'binding':
            return res['bind'], {'bind': res['bind']}

        terms = {'levels': self.levels_chisq(res),
                 'bind': res['bind'] / self.bind0,
                 'trace': res['avE'] / self.avE0}
        terms['levels_norm'] = terms['levels'] / self.L0
        if mode == 'trace':
            c = terms['trace']
        elif mode == 'levels':
            c = terms['levels']
        elif mode == 'levels+bind+trace':
            c = terms['levels'] + terms['bind'] + terms['trace']
        elif mode == 'weighted':
            w = self.cfg.cost_weights
            c = (w.get('levels', 0.0) * terms['levels_norm']
                 + w.get('trace', 0.0) * terms['trace']
                 + w.get('bind', 0.0) * terms['bind'])
        else:
            raise ValueError(f'unknown cost_mode {mode}')
        return c, terms

    def load_level_map(self):
        """Read map_levels.out (if present): {LV: (configuration, term, J, flag)}."""
        path = self.cfg.level_map_file
        if not path or not os.path.isfile(path):
            return {}
        labels = {}
        with open(path) as f:
            for line in f:
                if not line.strip() or line.lstrip().startswith('#'):
                    continue
                left = line.split('|')[0].split()
                flag = ''
                if left and left[-1] == 'f':
                    flag = 'f'; left = left[:-1]
                if len(left) < 7:
                    continue
                try:
                    lv = int(left[-2])
                except ValueError:
                    continue
                labels[lv] = (' '.join(left[2:-4]), left[-4], left[-3], flag)
        return labels

    def summary(self, best):
        """Level-by-level comparison against NIST: start point and best point."""
        R = self.RY_TO_CM
        labels = self.load_level_map()
        start_rows = {r[0]: r for r in self.level_table(self.ref)}
        best_rows = self.level_table(best)
        wcf = max([len(v[0]) for v in labels.values()] + [13])
        out = []
        out.append('# Level energies vs NIST; energies in input units (Ry), diff = E_AS - E_NIST')
        if labels:
            out.append(f'# labels from {os.path.abspath(self.cfg.level_map_file)} '
                       f'(f = level added to cover an orbital)')
        else:
            out.append(f'# ({self.cfg.level_map_file} not found: no configuration labels)')
        lab_hdr = f"{'configuration':<{wcf}s} {'term':5s} {'J':>4s} f " if labels else ''
        out.append(f"#   lv {lab_hdr}     E_NIST    E_AS(start)     E_AS(best)  "
                   f"d_start(cm-1)  d_best(cm-1)   d_best(Ry)")
        for lv, E, Eas, d in best_rows:
            lab = ''
            if labels:
                cf, term, J, fl = labels.get(lv, ('?', '?', '?', ''))
                lab = f"{cf:<{wcf}s} {term:5s} {J:>4s} {fl or ' '} "
            _, _, Eas0, d0 = start_rows[lv]
            if np.isfinite(Eas):
                out.append(f'{lv:6d} {lab}{E:12.8f} {Eas0:14.8f} {Eas:14.8f} '
                           f'{d0*R:14.1f} {d*R:13.1f} {d:12.4e}')
            else:
                out.append(f'{lv:6d} {lab}{E:12.8f}   (not in AS output)')
        missing = [lv for lv, *_ in best_rows if labels and lv not in labels]
        if missing:
            out.append(f'# LV not found in {self.cfg.level_map_file}: {missing}')

        def stats(rows):
            a = np.array([d for (lv, E, Eas, d) in rows if np.isfinite(Eas) and E != 0.0])
            if len(a) == 0:
                return 'n/a'
            return (f'rms {np.sqrt(np.mean(a**2))*R:8.1f} cm-1, mean {np.mean(a)*R:+8.1f} cm-1, '
                    f'max|d| {np.max(np.abs(a))*R:8.1f} cm-1')
        nmatch = sum(np.isfinite(r[2]) for r in best_rows)
        out.append(f'# matched {nmatch}/{len(self.nist_E)} NIST levels')
        out.append(f'# excited levels, start: {stats(self.level_table(self.ref))}')
        out.append(f'# excited levels, best : {stats(best_rows)}')
        out.append(f"# <E>   start {self.ref['avE']:.8f}  best {best['avE']:.8f}  "
                   f"(change {best['avE']-self.ref['avE']:+.3e} Ry)")
        out.append(f"# E1/RY start {self.ref['bind']:.8f}  best {best['bind']:.8f}  "
                   f"(change {best['bind']-self.ref['bind']:+.3e} Ry)")
        return '\n'.join(out)


# --------------------------------------------------------------------------
# Parallel, cached objective
# --------------------------------------------------------------------------
class ParallelObjective:
    def __init__(self, cfg, runner, pool, bounds):
        self.cfg = cfg
        self.runner = runner
        self.pool = pool
        self.lb = np.array([b[0] for b in bounds], float)
        self.ub = np.array([b[1] for b in bounds], float)
        self.cache = {}
        self.nfev = 0
        self.nbatch = 0
        self.best = (np.inf, None)
        self.best_res = None
        self.cost = None
        self.t0 = time.time()
        self.hist = open(cfg.history_file, 'w')
        self.hist.write('# nfev  batch  wall_s  cost  ok  L(levels chi2)  T(trace)  x...\n')

    @staticmethod
    def _key(x):
        return tuple(np.round(np.asarray(x, float), 12))

    def set_reference(self, x0):
        """Serial run at the start point; defines the normalisation constants."""
        res = self.runner.run(x0)
        if not res['ok']:
            raise RuntimeError(f"reference run failed: {res.get('error')} "
                               f"(see {res['workdir']}/aserr)")
        self.cost = Cost(self.cfg, res)
        self.best_terms = None
        self._record([res])
        if self.cfg.cost_mode == 'weighted':
            t = self.best_terms
            print(f"weighted cost at start: L={t['levels']:.6e} (L/L0=1), "
                  f"T={t['trace']:.8f}, B={t['bind']:.8f}, weights={self.cfg.cost_weights}")
        print(f"reference: E1/RY={res['bind']:.8f}"
              + (f"  <E>={res['avE']:.8f}" if 'avE' in res else '')
              + f"  ({res['wall']:.1f}s per run)")

    def _record(self, results):
        for res in results:
            c, terms = self.cost(res)
            k = self._key(res['x'])
            self.cache[k] = c
            self.nfev += 1
            xs = ' '.join(f'{v:12.8f}' for v in res['x'])
            L = terms.get('levels', np.nan); T = terms.get('trace', np.nan)
            self.hist.write(f"{self.nfev:6d} {self.nbatch:5d} {time.time()-self.t0:9.1f} "
                            f"{c:16.8e} {int(res['ok'])} {L:16.8e} {T:16.10f} {xs}\n")
            if not res['ok']:
                print(f"  !! run failed at x={res['x']}: {res.get('error')} "
                      f"(kept {res['workdir']})")
            if c < self.best[0]:
                self.best = (c, np.array(res['x']))
                self.best_res = res
                self.best_terms = terms
                with open('das_best', 'w') as f:
                    f.write(self.runner.das_text(res['x']))
        self.hist.flush()

    def map(self, X):
        """Evaluate a list of points; uncached ones run simultaneously."""
        X = [np.asarray(x, float) for x in X]
        keys = [self._key(x) for x in X]
        todo, seen = [], set()
        for k, x in zip(keys, X):
            if k not in self.cache and k not in seen:
                seen.add(k); todo.append(x)
        if todo:
            self.nbatch += 1
            if self.pool is None:
                results = [self.runner.run(x) for x in todo]
            else:
                results = list(self.pool.map(_worker_run, todo))
            self._record(results)
            extra = ''
            if self.cfg.cost_mode == 'weighted' and self.best_terms:
                extra = (f" (L/L0 {self.best_terms['levels_norm']:.4e}, "
                         f"T {self.best_terms['trace']:.8f})")
            print(f"batch {self.nbatch:4d}: {len(todo):3d} runs | nfev {self.nfev:5d} | "
                  f"best {self.best[0]:.8e}{extra} | {time.time()-self.t0:8.1f}s")
        return np.array([self.cache[k] for k in keys])

    def fun(self, x):
        return float(self.map([x])[0])

    def fun_and_grad(self, x):
        """f and finite-difference gradient from ONE parallel batch."""
        x = np.asarray(x, float)
        n, h = len(x), self.cfg.fd_step
        pts, plan = [x], []
        for i in range(n):
            e = np.zeros(n); e[i] = h
            up_ok, dn_ok = x[i] + h <= self.ub[i], x[i] - h >= self.lb[i]
            if self.cfg.fd_scheme == '3-point' and up_ok and dn_ok:
                plan.append(('c', len(pts), len(pts) + 1)); pts += [x + e, x - e]
            elif up_ok:
                plan.append(('f', len(pts))); pts.append(x + e)
            else:
                plan.append(('b', len(pts))); pts.append(x - e)
        f = self.map(pts)
        g = np.empty(n)
        for i, p in enumerate(plan):
            if p[0] == 'c':
                g[i] = (f[p[1]] - f[p[2]]) / (2 * h)
            elif p[0] == 'f':
                g[i] = (f[p[1]] - f[0]) / h
            else:
                g[i] = (f[0] - f[p[1]]) / h
        flat = [i for i in range(n) if g[i] == 0.0]
        if len(flat) == n:
            print(f'  !! WARNING: all finite-difference runs gave identical cost; '
                  f'fd_step={h} is probably below the oic output precision -- increase it')
        return float(f[0]), g

    def close(self):
        self.hist.close()


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------
def optimise(cfg: Config):
    x0 = np.asarray(cfg.starting_point_lamda, float)
    n = len(x0)
    bounds = cfg.bounds or [(0.0, np.inf)] * n
    if len(bounds) != n:
        raise ValueError('bounds must have one [lo,hi] per optimised lambda')
    bounds = [(float(lo), float(hi)) for lo, hi in bounds]

    runner = Runner(cfg)
    pool = None
    if cfg.n_workers > 1:
        pool = ProcessPoolExecutor(max_workers=cfg.n_workers,
                                   initializer=_init_worker,
                                   initargs=(asdict(cfg),))
    obj = ParallelObjective(cfg, runner, pool, bounds)
    if runner.restart:
        print(f'MSTART=5 found: linking RESTART -> {runner.restart}')
    print(f"optimizer={cfg.optimizer}  cost_mode={cfg.cost_mode}  "
          f"workers={cfg.n_workers}  params={n}")
    try:
        obj.set_reference(x0)
        opt = cfg.optimizer.lower()

        if opt in ('de', 'de+lbfgsb'):
            if not all(np.isfinite(b).all() for b in bounds):
                raise ValueError("DE needs finite bounds, e.g. \"bounds\": [[0.7,1.4],...]")
            result = scipy.optimize.differential_evolution(
                obj.fun, bounds, x0=x0,
                workers=lambda _f, xs: obj.map(list(xs)),   # whole population at once
                updating='deferred', popsize=cfg.de_popsize,
                maxiter=cfg.maxiter, seed=cfg.de_seed, polish=False)
            print(result)
            if opt == 'de+lbfgsb':
                x0 = result.x
                opt = 'lbfgsb'

        if opt == 'lbfgsb':
            result = scipy.optimize.minimize(
                obj.fun_and_grad, x0, jac=True, method='L-BFGS-B',
                bounds=bounds, options={'maxiter': cfg.maxiter})
        elif opt == 'nelder-mead':           # inherently serial; kept for -m parity
            result = scipy.optimize.minimize(
                obj.fun, x0, method='Nelder-Mead', bounds=bounds,
                options={'maxiter': cfg.maxiter})
        elif opt != 'de':
            raise ValueError(f'unknown optimizer {cfg.optimizer}')

        print(result)
    finally:
        obj.close()
        if pool is not None:
            pool.shutdown(cancel_futures=True)

    # save the best das (same naming as the old save_das)
    stamp = str(datetime.datetime.now()).replace(' ', '')
    shutil.copy('das_best', f'das_autoOptDas{stamp}')
    print(f"best cost {obj.best[0]:.8e} at {obj.best[1]} "
          f"-> das_best, das_autoOptDas{stamp}  ({obj.nfev} runs, {obj.nbatch} batches)")
    if cfg.cost_mode != 'binding' and obj.best_res is not None and obj.best_res['ok']:
        summ = obj.cost.summary(obj.best_res)
        print(summ)
        with open(cfg.levels_summary_file, 'w') as f:
            f.write(summ + '\n')
        print(f'level summary written to {cfg.levels_summary_file}')
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('-f', '--json', help='JSON input for fitting.')
    ap.add_argument('-m', '--min', help='JSON input for binding-energy minimising.')
    ap.add_argument('-n', '--workers', type=int, help='override n_workers')
    ap.add_argument('-o', '--optimizer', help='override optimizer')
    args = ap.parse_args()

    if not (args.json or args.min):
        print(json.dumps(asdict(Config()), indent=1))
        return
    cfg = load_config(args.min or args.json)
    if args.min:
        cfg.cost_mode = 'binding'
    if args.workers:
        cfg.n_workers = args.workers
    if args.optimizer:
        cfg.optimizer = args.optimizer
    optimise(cfg)


if __name__ == '__main__':
    main()