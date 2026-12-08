"""Deterministic paired synthetic reflectors; separate observation and scoring calls."""
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
X = np.linspace(0., 1., 41)
T = np.linspace(0., 1., 96)
KNOWN = np.arange(0, len(X), 5)
MISSING = np.setdiff1d(np.arange(len(X)), KNOWN)
SEEDS = (42, 456)
COUNT = 20
STEPS = 3200
SNAPSHOTS = (800, 1600, 4000)
CHECKPOINTS = SNAPSHOTS
PRETRAIN_STEPS = 3200
GROUPS = ('straight', 'curvature_phase_stress', 'wavelet_moveout_mismatch')
BATCH = 96
LABELS = ("original","no_pretrain","observed_single","two_directions","reversed_counterterm","direct_prior","dual_dip")
NEURAL = LABELS[:3]
COORD = np.stack(np.meshgrid(X, T, indexing="ij"), axis=-1).reshape(-1, 2)
OBS_ID = (KNOWN[:, None]*len(T)+np.arange(len(T))).ravel()
MISS_ID = np.setdiff1d(np.arange(len(COORD)), OBS_ID)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_json(name, value):
    path = HERE/name
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    temp.replace(path)


def save_npz(name, **arrays):
    path = HERE/name
    temp = path.with_suffix(".tmp.npz")
    np.savez_compressed(temp, **arrays)
    temp.replace(path)


def verify_lock():
    frozen = json.loads((HERE/"protocol_lock.json").read_text(encoding="utf-8"))
    for name, digest in frozen.items():
        if sha(HERE/name) != digest:
            raise ValueError(f"Frozen source changed: {name}")


def scenario(group, index, smoke=False):
    rng = np.random.default_rng(np.random.SeedSequence((132901,group,index,int(smoke))))
    p = rng.uniform(.28, .58, size=2)
    p[1] *= -1
    if index % 2:
        p *= -1
    cross = (rng.uniform(.29,.71), rng.uniform(.41,.60))
    amp = np.array([rng.uniform(.85,1.2),rng.uniform(.085,.24)])*rng.choice((-1,1),2)
    params = dict(p=p,x_cross=cross[0],t_cross=cross[1],amp=amp,
                  variation=rng.uniform(-.18,.18,size=2),
                  bend=rng.uniform(-.13,.13,size=2) if group else np.zeros(2),
                  width=rng.uniform(.041,.080,size=2) if group else rng.uniform(.048,.058,size=2),
                  phi=rng.uniform(-.80,.80,size=2) if group else rng.uniform(-.12,.12,size=2))
    if group == 2:
        params.update(cubic=rng.uniform(.30,.72,size=2)*rng.choice((-1,1),2),
                      phase_drift=rng.uniform(1.2,2.8,size=2)*rng.choice((-1,1),2),
                      width_drift=rng.uniform(-.38,.38,size=2),
                      coda=rng.uniform(.20,.37,size=2)*rng.choice((-1,1),2),
                      coda_delay=rng.uniform(.051,.084,size=2))
    return params


def fields(spec, xx):
    shift = xx-spec["x_cross"]
    trajectory = spec["t_cross"]+spec["p"][:,None]*shift+spec["bend"][:,None]*shift**2
    width = np.broadcast_to(spec["width"][:,None],trajectory.shape)
    phi = np.broadcast_to(spec["phi"][:,None],trajectory.shape)
    if "cubic" in spec:
        trajectory += spec["cubic"][:,None]*shift**3
        phi = phi + spec["phase_drift"][:,None]*(xx-.5)
        width = width * (1.+spec["width_drift"][:,None]*(xx-.5))
    z = (T-trajectory[...,None])/width[...,None]
    envelope = np.exp(-z**2)
    ricker = (1-2*z**2)*envelope
    odd = np.sqrt(2*np.e)*z*envelope
    local_gain = spec["amp"][:,None]*(1+spec["variation"][:,None]*(xx-.5))
    templates = np.cos(phi[...,None])*ricker+np.sin(phi[...,None])*odd
    if "coda" in spec:
        later = z-spec["coda_delay"][:,None,None]/width[...,None]
        templates += spec["coda"][:,None,None]*(1-2*later**2)*np.exp(-later**2)
    return local_gain[...,None]*templates, templates, trajectory, local_gain


