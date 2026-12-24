#!/usr/bin/env python3
import argparse, datetime as dt, json, os, shutil, sys, threading, time, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor
import eccodes
import numpy as np
BASE = 'https://noaa-gfs-bdp-pds.s3.amazonaws.com'
UA = {'User-Agent': 'gfs-tiles/1.0'}
HOURS = list(range(0, 121, 3)) + list(range(126, 385, 6))
LEVELS = (300, 250, 200)
WANT = [f'{v}:{l} mb' for l in LEVELS for v in ('UGRD', 'VGRD', 'HGT')] + ['CAPE:surface', 'GUST:surface']
NX, NY, TILE = (720, 360, 60)
FIELDS = ['shear', 'jet', 'cape', 'gust']
SCALE = [0.1, 1, 20, 0.5]
KT = 1.943844
MISSING = 255
DECODE = threading.Lock()

def get(url, rng=None, tries=4):
    headers = dict(UA)
    if rng:
        headers['Range'] = f'bytes={rng[0]}-{rng[1]}'
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                raise
            err = e
        except Exception as e:
            err = e
        time.sleep(2 * (k + 1))
    raise RuntimeError(f'{url} : {err}')

def exists(url):
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=UA, method='HEAD'), timeout=30):
            return True
    except Exception:
        return False

def path(cycle, fh):
    return f'{BASE}/gfs.{cycle:%Y%m%d}/{cycle:%H}/atmos/gfs.t{cycle:%H}z.pgrb2.0p50.f{fh:03d}'

def latest_cycle(now=None):
    now = now or dt.datetime.now(dt.timezone.utc)
    c = now.replace(minute=0, second=0, microsecond=0)
    c -= dt.timedelta(hours=c.hour % 6)
    for _ in range(8):
        if exists(path(c, HOURS[-1]) + '.idx'):
            return c
        c -= dt.timedelta(hours=6)
    raise RuntimeError('no complete GFS cycle in the last 48 hours')

def messages(cycle, fh):
    url = path(cycle, fh)
    lines = get(url + '.idx').decode().strip().split('\n')
    starts = [int(l.split(':')[1]) for l in lines]
    out = {}
    for i, l in enumerate(lines):
        p = l.split(':')
        key = f'{p[3]}:{p[4]}'
        if key not in WANT:
            continue
        end = starts[i + 1] - 1 if i + 1 < len(starts) else ''
        raw = get(url, (starts[i], end))
        with DECODE:
            out[key] = decode(raw, key)
    lack = [k for k in WANT if k not in out]
    if lack:
        raise RuntimeError(f'f{fh:03d} : missing fields {lack}')
    return out

def decode(raw, key):
    h = eccodes.codes_new_from_message(raw)
    try:
        ni, nj = (eccodes.codes_get(h, 'Ni'), eccodes.codes_get(h, 'Nj'))
        lat0, lon0 = (eccodes.codes_get(h, 'latitudeOfFirstGridPointInDegrees'), eccodes.codes_get(h, 'longitudeOfFirstGridPointInDegrees'))
        if (ni, nj, lat0, lon0) != (NX, NY + 1, 90.0, 0.0):
            raise RuntimeError(f'unexpected grid for {key} : {ni}×{nj}, origin {lat0},{lon0}')
        eccodes.codes_set(h, 'missingValue', 9.999e+20)
        v = eccodes.codes_get_values(h).reshape(nj, ni)
        return np.where(v > 9e+19, np.nan, v)
    finally:
        eccodes.codes_release(h)

def fields(m):

    def shear(a, b):
        dv = np.hypot(m[f'UGRD:{a} mb'] - m[f'UGRD:{b} mb'], m[f'VGRD:{a} mb'] - m[f'VGRD:{b} mb']) * KT
        dz = np.abs(m[f'HGT:{b} mb'] - m[f'HGT:{a} mb']) * 3.281 / 1000
        return np.where(dz > 0.5, dv / np.maximum(dz, 0.5), 0.0)
    sh = np.maximum(shear(300, 250), shear(250, 200))
    jet = np.hypot(m['UGRD:250 mb'], m['VGRD:250 mb']) * KT
    return [sh, jet, m['CAPE:surface'], m['GUST:surface'] * KT]

def pack(values):
    out = np.empty((4, NY + 1, NX + 1), dtype=np.uint8)
    for i, (v, s) in enumerate(zip(values, SCALE)):
        q = np.where(np.isnan(v), MISSING, np.clip(np.rint(v / s), 0, 254)).astype(np.uint8)
        out[i, :, :NX] = q
        out[i, :, NX] = q[:, 0]
    return out

def write_step(root, valid, packed):
    d = os.path.join(root, 'v1', f'{valid:%Y%m%d%H}')
    os.makedirs(d, exist_ok=True)
    for ty in range(NY // TILE):
        for tx in range(NX // TILE):
            with open(os.path.join(d, f'{ty}_{tx}.bin'), 'wb') as f:
                f.write(packed[:, ty * TILE:(ty + 1) * TILE + 1, tx * TILE:(tx + 1) * TILE + 1].tobytes())

def check(url):
    cycle = f'{latest_cycle():%Y%m%d%H}'
    try:
        online = json.loads(get(url.rstrip('/') + '/index.json', tries=2)).get('cycle')
    except Exception:
        online = None
    print(f'cycle={cycle}')
    print(f"current={('true' if online == cycle else 'false')}")

def fresh(folder, hours):
    cycle = json.load(open(os.path.join(folder, 'index.json')))['cycle']
    age = (dt.datetime.now(dt.timezone.utc) - dt.datetime.strptime(cycle, '%Y%m%d%H').replace(tzinfo=dt.timezone.utc)).total_seconds() / 3600
    print(f'cycle {cycle}, {age:.1f} h')
    if age > hours:
        raise RuntimeError(f'cycle {cycle} is {age:.0f} h (limit {hours:.0f} h)')

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--check', metavar='URL')
    ap.add_argument('--fresh', nargs=2, metavar=('FOLDER', 'HOURS'))
    ap.add_argument('--out', default='public')
    ap.add_argument('--cycle', help='YYYYMMDDHH (UTC), default: latest complete cycle')
    ap.add_argument('--steps', type=int, help='only the first N hours')
    ap.add_argument('--workers', type=int, default=6)
    a = ap.parse_args()
    if a.check:
        return check(a.check)
    if a.fresh:
        return fresh(a.fresh[0], float(a.fresh[1]))
    cycle = dt.datetime.strptime(a.cycle, '%Y%m%d%H').replace(tzinfo=dt.timezone.utc) if a.cycle else latest_cycle()
    hours = HOURS[:a.steps] if a.steps else HOURS
    tmp = a.out + '.tmp'
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    print(f'cycle {cycle:%Y-%m-%d %H} UTC, {len(hours)} hours', flush=True)

    def one(fh):
        valid = cycle + dt.timedelta(hours=fh)
        write_step(tmp, valid, pack(fields(messages(cycle, fh))))
        return f'{valid:%Y%m%d%H}'
    t0 = time.time()
    with ThreadPoolExecutor(a.workers) as ex:
        steps = list(ex.map(one, hours))
    index = {'v': 1, 'source': 'NOAA GFS 0.5°', 'cycle': f'{cycle:%Y%m%d%H}', 'made': dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'), 'res': 0.5, 'nx': NX, 'ny': NY, 'tile': TILE, 'edge': 1, 'fields': FIELDS, 'scale': SCALE, 'missing': MISSING, 'steps': steps}
    with open(os.path.join(tmp, 'index.json'), 'w') as f:
        json.dump(index, f, separators=(',', ':'))
    shutil.rmtree(a.out, ignore_errors=True)
    os.rename(tmp, a.out)
    size = sum((os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(a.out) for f in fs))
    print(f'wrote {len(steps)} hours, {size / 1000000.0:.1f} MB in {time.time() - t0:.0f} s', flush=True)
if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        print(f'FAILED: {e}', file=sys.stderr)
        sys.exit(1)
