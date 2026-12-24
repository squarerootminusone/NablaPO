"""BONES-SEED (bones-studio/seed on Hugging Face, gated; Motion Data by Bones Studio): conversion of the G1 retargets
to a compact reference library, and its loader.

The dataset is licensed for academic, non-commercial use and is never redistributed: the user downloads it with their
own access (scripts/download_bones_seed.sh) and converts it locally. Only counts and hashes of the converted library
ship with this package (EXPECTED), so a conversion can be checked without any data.

Conversion (`python -m nablapo.tasks.tracking.bones_seed convert --src g1.tar.gz --out DIR`): the CSVs are read
straight from the tarball (or an extracted g1/csv directory). Each CSV (120 fps; header Frame, root_translateX/Y/Z [cm,
Z up], root_rotateX/Y/Z [deg, Euler angles composed R = Rz Ry Rx], <joint>_dof [deg]) becomes LAFAN1-layout rows (root
xyz [m], quaternion xyzw, joints [rad] in actuator order) and is processed like a LAFAN1 clip (motion.
reference_qpos_qvel: 50 Hz, floor alignment, central-difference velocities). The library keeps the CSV's raw root
height (SuperMimic's and BlinkMimic 2's convention): z = aligned z - (aligned z at frame 0 - CSV z at frame 0).

Every clip is flagged, none dropped from the index: the SONIC name filter (NAME_FILTER, plus "box") and SuperMimic's
feasibility filter (its Appendix E: elevated support, ground penetration, floating feet; feasibility()). The packed
library holds the clips without any flag (SuperMimic's training set: 129,418 clips, 47,303,566 frames at 50 Hz) in a
fixed random order (random.Random(1) over the sorted paths).

Output DIR/bones_seed_raw_compact.npz, an uncompressed npz (members PACKED): qpos (F, 36) and qvel (F, 35) float32,
last (F,) int32, starts and lengths (C,) int64, names (C,), meta (JSON: format, fps, bodies, the fingerprint of the clip
layout, ref_height, z_sha1). DIR/bones_seed_index.json holds the per-clip flags, lengths and source frame counts.
"""

import argparse
import hashlib
import io
import json
import multiprocessing as mp
import os
import random
import subprocess
import tarfile
import threading
import time
import zipfile
import zlib
from pathlib import Path, PurePosixPath

import numpy as np

FPS_IN, FPS = 120.0, 50.0
LIBRARY_FILE = "bones_seed_raw_compact.npz"
INDEX_FILE = "bones_seed_index.json"
PACKED = ("qpos", "qvel", "last", "starts", "lengths", "names", "meta")
FLAGS = ("name_filtered", "elevated", "penetration", "floating")
# the converted library of revision 2f59b2077b9da34dd4e43618e705c7cb962c9a66 (scripts/bones_seed.sha256): counts and
# hashes only
EXPECTED = dict(csv=142220, clips=129418, frames=47303566, sha="22ee31f234de", z_sha1="cca7518c0d89")
# The BONES-SEED motion-name filter of SONIC (NVlabs/GR00T-WholeBodyControl, Apache License 2.0,
# gear_sonic/data_process/filter_and_copy_bones_data.py), copied, plus "box": 129,673 of the 142,220 names pass, against
# 129,667 after SuperMimic's name filter (its Table A.7).
NAME_FILTER = ("bed", "bike", "chair", "climb", "com_up_50cm", "sitting", "step_on", "seat", "table", "_sit_", "sit_",
               "ladder", "crutch", "_bed_", "_ride_", "scooter", "stepdown", "acrobatics_", "box_HSPU", "cartwheel",
               "50cm_box_", "on_box", "fall_from", "handstand_ff_", "on_1m", "form_box", "off_1m", "230m",
               "jump_over_obstacle_", "lift_crate_come_up_", "jump_to_shoulder_roll", "kozak_dance", "stair",
               "handstand", "box_jump", "monkey_jump", "safety_roll", "box_dips", "walking_on_edge", "push_obstacle",
               "box")  # "box": added here, not in SONIC's list

_M = None


def bones_seed_dir(data_dir=""):
    d = data_dir or os.environ.get("BONES_SEED_DIR", "")
    if not d:
        raise FileNotFoundError("no BONES-SEED directory: set task.data_dir or $BONES_SEED_DIR "
                                "(scripts/download_bones_seed.sh)")
    return Path(d)


def _model():
    global _M
    if _M is None:
        import mujoco

        from .task import scene_path
        _M = mujoco.MjModel.from_xml_path(str(scene_path()))
    return _M


from ...so3 import np_axis_quat as _axis_quat, np_qmul as _qmul


def read_raw(text):
    """One G1 CSV (its text) -> LAFAN1-layout rows (root xyz [m], quaternion xyzw, joints [rad]) at 120 fps, and the
    CSV's root height at frame 0 [m]."""
    m = _model()
    head, _, rest = text.partition("\n")
    cols = [c.strip() for c in head.split(",")]
    row0 = rest.partition("\n")[0].split(",")
    z0 = float(row0[cols.index("root_translateZ")]) * 0.01
    data = np.loadtxt(io.StringIO(rest), delimiter=",", ndmin=2)
    ix = {c: i for i, c in enumerate(cols)}
    pos = data[:, [ix["root_translateX"], ix["root_translateY"], ix["root_translateZ"]]] * 0.01
    rx, ry, rz = (np.deg2rad(data[:, ix[f"root_rotate{a}"]]) for a in "XYZ")
    q = _qmul(_qmul(_axis_quat(2, rz), _axis_quat(1, ry)), _axis_quat(0, rx))
    names = [m.joint(m.actuator_trnid[i, 0]).name for i in range(m.nu)]
    joints = np.deg2rad(data[:, [ix[n + "_dof"] for n in names]])
    return np.concatenate([pos, q[:, [1, 2, 3, 0]], joints], 1), z0


def feasibility(qpos):
    """SuperMimic's feasibility filter (its Appendix E) on the 50 Hz trajectory before floor alignment, floor at z = 0.
    z_min(t) is the lowest body-link origin. Flags: elevated support (z_min > 0.20 m for >= 0.6 s), ground penetration
    (z_min < -0.12 m, or < -0.08 m for > 80% of the clip), floating feet (both feet's collision geoms more than 0.02 m
    above the floor for >= 0.5 s while the pelvis is upright (gravity z > 0.9), at standing height (> 0.6 m) and nearly
    still (horizontal speed < 0.2 m/s); the paper does not give these last three gates, so they are our choice)."""
    import mujoco
    m = _model()
    d = mujoco.MjData(m)
    floor = next(i for i in range(m.ngeom) if m.geom_type[i] == mujoco.mjtGeom.mjGEOM_PLANE)
    feet = [[m.geom(f"{s}_foot{i}_collision").id for i in (1, 2, 3)] for s in ("left", "right")]
    n = len(qpos)
    zmin, gap = np.empty(n), np.empty((n, 2))
    ft = np.zeros(6)
    for t, qp in enumerate(qpos):
        d.qpos[:] = qp
        mujoco.mj_kinematics(m, d)
        zmin[t] = d.xpos[1:, 2].min()
        for k, gs in enumerate(feet):
            gap[t, k] = min(mujoco.mj_geomDistance(m, d, g, floor, 1.0, ft) for g in gs)
    _, x, y, _ = qpos[:, 3:7].T
    up = 1 - 2 * (x * x + y * y)  # world z of the pelvis z axis
    speed = np.r_[0.0, np.linalg.norm(np.diff(qpos[:, :2], axis=0), axis=1) * 50.0]

    def run(mask, frames):  # a run of at least `frames` consecutive true entries
        c = 0
        for v in mask:
            c = c + 1 if v else 0
            if c >= frames:
                return True
        return False

    stand = (up > 0.9) & (qpos[:, 2] > 0.6) & (speed < 0.2)
    return dict(elevated=run(zmin > 0.20, 30), penetration=bool(zmin.min() < -0.12 or (zmin < -0.08).mean() > 0.8),
                floating=run((gap.min(1) > 0.02) & stand, 25))


def convert_clip(name, text):
    """-> (flags, qpos, qvel, source frames): qpos / qvel float32 at raw height (None for a flagged clip)."""
    from .motion import _resample, reference_qpos_qvel
    raw, z0 = read_raw(text)
    if len(raw) < 2:
        raise ValueError("fewer than 2 frames")
    flags = dict(name_filtered=any(k.lower() in name.lower() for k in NAME_FILTER),
                 **feasibility(_resample(raw, FPS_IN, FPS)))
    qpos, qvel = reference_qpos_qvel(_model(), raw, FPS, FPS_IN)
    flags["length"] = len(qpos)
    if any(flags[f] for f in FLAGS):
        return flags, None, None, len(raw)
    qpos, qvel = qpos.astype(np.float32), qvel.astype(np.float32)
    # raw height, with the arithmetic of the reported library: the float32 aligned z, minus the float64 shift
    z = qpos[:, 2].astype(np.float64)
    z -= float(z[0] - z0)
    qpos[:, 2] = z.astype(np.float32)
    return flags, qpos, qvel, len(raw)


def _work(job):
    rel, text = job
    name = PurePosixPath(rel).stem
    try:
        return rel, convert_clip(name, text), None
    except Exception as e:  # noqa: BLE001 - a bad file is skipped and reported, not fatal
        return rel, None, repr(e)


def _csv_members(src, limit=0):
    """(relative path, text) of every *.csv under g1/csv of the tarball `src` (streamed; pigz when available), or of
    the directory `src`."""
    src = Path(src)
    n = 0
    if src.is_dir():
        for p in sorted(src.rglob("*.csv")):
            yield str(PurePosixPath("g1/csv") / p.relative_to(src).as_posix()), p.read_text()
            n += 1
            if limit and n >= limit:
                return
        return
    proc = None
    try:
        proc = subprocess.Popen(["pigz", "-dc", str(src)], stdout=subprocess.PIPE, bufsize=1 << 24)
        tf = tarfile.open(fileobj=proc.stdout, mode="r|")
    except FileNotFoundError:
        tf = tarfile.open(str(src), mode="r|gz")
    with tf:
        for ti in tf:
            if not (ti.isfile() and ti.name.endswith(".csv") and "/csv/" in f"/{ti.name}"):
                continue
            yield ti.name, tf.extractfile(ti).read().decode()
            n += 1
            if limit and n >= limit:
                break
    if proc is not None:
        proc.stdout.close()
        proc.wait()


def library_fingerprint(names, lengths):
    """dict(clips, frames, sha): sha = the first 12 hex digits of a SHA-1 over the clip names and lengths in order (the
    identity of a library's clip layout)."""
    h = hashlib.sha1()
    for nm, n in zip(names, lengths):
        h.update(f"{nm}:{int(n)};".encode())
    return dict(clips=len(names), frames=int(sum(int(n) for n in lengths)), sha=h.hexdigest()[:12])


def _write_array(zf, name, arr):
    with zf.open(f"{name}.npy", "w", force_zip64=True) as f:
        np.lib.format.write_array(f, np.asarray(arr), allow_pickle=False)


def _write_rows(zf, name, shape, chunks):
    with zf.open(f"{name}.npy", "w", force_zip64=True) as f:
        np.lib.format.write_array_header_1_0(f, dict(descr=np.lib.format.dtype_to_descr(np.dtype(np.float32)),
                                                     fortran_order=False, shape=tuple(shape)))
        rows = 0
        for c in chunks:
            f.write(np.ascontiguousarray(c, np.float32).tobytes())
            rows += len(c)
        assert rows == shape[0], f"{name}: {rows} rows written, {shape[0]} declared"


def _part_of(rel, nparts):
    return zlib.crc32(rel.encode()) % nparts


def _part_file(out_dir, part, nparts):
    return Path(out_dir) / "parts" / f"part_{part:03d}_of_{nparts:03d}.npz"


def _save_part(path, results, errors):
    rels = sorted(results)
    kept = [r for r in rels if results[r][1] is not None]
    lens = np.asarray([len(results[r][1]) for r in kept], np.int64)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}.npz")
    np.savez(tmp, rels=np.asarray(rels), kept=np.asarray(kept), lengths=lens,
             qpos=np.concatenate([results[r][1] for r in kept]) if kept else np.zeros((0, 36), np.float32),
             qvel=np.concatenate([results[r][2] for r in kept]) if kept else np.zeros((0, 35), np.float32),
             info=np.asarray(json.dumps({"flags": {r: [results[r][0], results[r][3]] for r in rels},
                                         "errors": errors})))
    os.replace(tmp, path)


def _load_parts(out_dir, nparts):
    results, errors = {}, {}
    for k in range(nparts):
        z = np.load(_part_file(out_dir, k, nparts))
        info = json.loads(str(z["info"]))
        errors.update(info["errors"])
        rows = {}
        off = 0
        for r, n in zip(z["kept"], z["lengths"]):
            rows[str(r)] = (off, int(n))
            off += int(n)
        qpos, qvel = z["qpos"], z["qvel"]
        for r in z["rels"]:
            r = str(r)
            flags, n_src = info["flags"][r]
            if r in rows:
                a, n = rows[r]
                results[r] = (flags, qpos[a:a + n], qvel[a:a + n], n_src)
            else:
                results[r] = (flags, None, None, n_src)
    return results, errors


def convert(src, out_dir, workers=None, limit=0, check=True, part=None, nparts=1):
    """Convert the CSVs of `src` (g1.tar.gz or an extracted g1/csv directory) into out_dir/LIBRARY_FILE and
    out_dir/INDEX_FILE; returns the library's meta. check: fail unless the counts and hashes are EXPECTED (off with
    limit). nparts > 1: the conversion in parts (CSVs split by a hash of their path), each a separate call with
    part = 0 .. nparts - 1 that writes out_dir/parts/part_K_of_N.npz (a finished part is not converted again), then a
    call with part = None that assembles the library from the parts."""
    from .env import BODIES
    t0 = time.time()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if nparts > 1 and part is None:
        missing = [k for k in range(nparts) if not _part_file(out_dir, k, nparts).exists()]
        if missing:
            raise SystemExit(f"parts {missing} of {nparts} are not converted yet")
        results, errors = _load_parts(out_dir, nparts)
        return _assemble(results, errors, out_dir, t0, check and not limit, BODIES)
    if nparts > 1 and _part_file(out_dir, part, nparts).exists():
        print(f"part {part} of {nparts} exists", flush=True)
        return None
    _model()  # load before forking
    workers = workers or os.cpu_count()
    results, errors = {}, {}
    gate = threading.BoundedSemaphore(4 * workers)  # backpressure: at most this many CSVs in flight

    def jobs():
        for job in _csv_members(src, limit):
            if nparts > 1 and _part_of(job[0], nparts) != part:
                continue
            gate.acquire()
            yield job

    with mp.get_context("fork").Pool(workers) as pool:
        for k, (rel, res, err) in enumerate(pool.imap_unordered(_work, jobs(), chunksize=4), 1):
            gate.release()
            if err is not None:
                errors[rel] = err
            else:
                results[rel] = res
            if k % 5000 == 0:
                print(f"{k} CSVs ({time.time() - t0:.0f} s)", flush=True)
    print(f"{len(results) + len(errors)} CSVs read, {len(errors)} failed ({time.time() - t0:.0f} s)", flush=True)
    if nparts > 1:
        (out_dir / "parts").mkdir(exist_ok=True)
        _save_part(_part_file(out_dir, part, nparts), results, errors)
        print(f"part {part} of {nparts} written ({time.time() - t0:.0f} s)", flush=True)
        return None
    return _assemble(results, errors, out_dir, t0, check and not limit, BODIES)


def _assemble(results, errors, out_dir, t0, check, BODIES):
    paths = sorted(PurePosixPath(p) for p in (*results, *errors))
    random.Random(1).shuffle(paths)  # the clip order of the reported library
    index, names, lengths = {}, [], []
    for p in paths:
        if str(p) in errors:
            continue
        flags, qpos, _, n_src = results[str(p)]
        index[p.stem] = dict(flags, source_frames=n_src)
        if qpos is not None:
            names.append(p.stem)
            lengths.append(len(qpos))
    lengths = np.asarray(lengths, np.int64)
    starts = np.concatenate([[0], np.cumsum(lengths)[:-1]]).astype(np.int64)
    F = int(lengths.sum())
    last = np.repeat((starts + lengths - 1).astype(np.int32), lengths)
    keep = [str(p) for p in paths if str(p) not in errors and results[str(p)][1] is not None]
    zsha = hashlib.sha1()
    for rel in keep:
        zsha.update(np.ascontiguousarray(results[rel][1][:, 2], np.float32).tobytes())
    meta = dict(format="nablapo compact library 1", dataset="bones_seed", fps=FPS, bodies=list(BODIES),
                **library_fingerprint(names, lengths), ref_height="raw", z_sha1=zsha.hexdigest()[:12],
                csv=len(paths), failed=len(errors))
    out = out_dir / LIBRARY_FILE
    tmp = out.with_name(out.name + f".tmp{os.getpid()}")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED, allowZip64=True) as zf:
        _write_rows(zf, "qpos", (F, 36), (results[r][1] for r in keep))
        _write_rows(zf, "qvel", (F, 35), (results[r][2] for r in keep))
        _write_array(zf, "last", last)
        _write_array(zf, "starts", starts)
        _write_array(zf, "lengths", lengths)
        _write_array(zf, "names", np.asarray(names))
        _write_array(zf, "meta", np.asarray(json.dumps(meta)))
    os.replace(tmp, out)
    (out_dir / INDEX_FILE).write_text(json.dumps(dict(fps=FPS, clips=index, failed=errors)))
    print(json.dumps(dict(out=str(out), bytes=out.stat().st_size, seconds=round(time.time() - t0), **meta)),
          flush=True)
    if check:
        bad = {k: (meta[k], v) for k, v in EXPECTED.items() if k != "csv" and meta[k] != v}
        if len(paths) != EXPECTED["csv"]:
            bad["csv"] = (len(paths), EXPECTED["csv"])
        if bad:
            raise SystemExit(f"the converted library differs from the reported one (got, expected): {bad}")
        print("counts and hashes match the reported library", flush=True)
    return meta


def load(data_dir="", path=None, verify=True):
    """The packed library as a compact MotionLibrary-like namespace: qpos (F, 36), qvel (F, 35) float32 and last (F,)
    int32 (host arrays), names, starts, lengths, fps, bodies, meta. verify: the layout fingerprint, the raw height and
    the z-column hash must be EXPECTED (a different dataset revision or conversion fails here)."""
    from types import SimpleNamespace
    path = Path(path) if path else bones_seed_dir(data_dir) / LIBRARY_FILE
    if not path.exists():
        raise FileNotFoundError(f"no converted BONES-SEED library at {path} (scripts/download_bones_seed.sh)")
    z = np.load(path)
    assert set(PACKED) <= set(z.files), f"{path}: not a packed compact library ({z.files})"
    meta = json.loads(str(z["meta"]))
    if verify:
        sha = meta.get("sha")
        bad = [k for k, v in (("sha", sha), ("clips", meta.get("clips")), ("frames", meta.get("frames")),
                              ("z_sha1", meta.get("z_sha1"))) if v != EXPECTED[k]]
        if meta.get("ref_height") != "raw" or bad:
            raise ValueError(f"{path}: not the reported BONES-SEED library (ref_height {meta.get('ref_height')}, "
                             f"differs in {bad}); convert again with scripts/download_bones_seed.sh")
    lengths = z["lengths"].astype(np.int64)
    return SimpleNamespace(qpos=z["qpos"], qvel=z["qvel"], last=z["last"], names=[str(x) for x in z["names"]],
                           starts=z["starts"].astype(np.int64), lengths=lengths, fps=float(meta["fps"]),
                           bodies=tuple(meta["bodies"]), meta=meta, source={"bones_seed": meta.get("sha")})


def subset(lib, names):
    """The clips `names` of a loaded library (in the library's order) as a library of the same kind."""
    from types import SimpleNamespace
    want = set(names)
    missing = want - set(lib.names)
    if missing:
        raise KeyError(f"{len(missing)} clips are not in the library, e.g. {sorted(missing)[:3]}")
    keep = [i for i, nm in enumerate(lib.names) if nm in want]
    lengths = lib.lengths[keep]
    rows = np.concatenate([np.arange(lib.starts[i], lib.starts[i] + lib.lengths[i]) for i in keep])
    starts = np.concatenate([[0], np.cumsum(lengths)[:-1]]).astype(np.int64)
    last = np.repeat((starts + lengths - 1).astype(np.int32), lengths)
    return SimpleNamespace(qpos=np.asarray(lib.qpos[rows]), qvel=np.asarray(lib.qvel[rows]), last=last,
                           names=[lib.names[i] for i in keep], starts=starts, lengths=lengths, fps=lib.fps,
                           bodies=lib.bodies, meta={**lib.meta, "subset": len(keep)}, source=lib.source)


def compare(a, b):
    """Bitwise comparison of two packed libraries (member by member); prints only the result, no data."""
    za, zb = np.load(a), np.load(b)
    out = {}
    for k in ("qpos", "qvel", "last", "starts", "lengths", "names"):
        x, y = za[k], zb[k]
        same = x.shape == y.shape and (np.array_equal(x, y) if x.dtype.kind in "iuU" else
                                       x.tobytes() == y.astype(x.dtype).tobytes())
        out[k] = dict(shape=list(x.shape), dtype=str(x.dtype), other_dtype=str(y.dtype), equal=bool(same))
        if not same and x.shape == y.shape and x.dtype.kind == "f":
            dif = np.abs(x.astype(np.float64) - y.astype(np.float64))
            out[k].update(max_abs=float(dif.max()), rows_differ=int((dif.max(axis=1) > 0).sum()))
    ma, mb = json.loads(str(za["meta"])), json.loads(str(zb["meta"]))
    out["meta"] = {k: (ma.get(k), mb.get(k)) for k in ("clips", "frames", "sha", "ref_height", "z_sha1")}
    print(json.dumps(out, indent=1), flush=True)
    return all(v["equal"] for k, v in out.items() if k != "meta")


def main():
    ap = argparse.ArgumentParser(prog="python -m nablapo.tasks.tracking.bones_seed")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("convert", help="g1.tar.gz (or g1/csv) -> the compact library and its index")
    c.add_argument("--src", required=True, help="g1.tar.gz of bones-studio/seed, or its extracted g1/csv directory")
    c.add_argument("--out", required=True, help="output directory (the library and its index)")
    c.add_argument("--workers", type=int, default=0, help="worker processes (0: all cores)")
    c.add_argument("--limit", type=int, default=0, help=">0: only the first N CSVs (a smoke; no hash check)")
    c.add_argument("--parts", type=int, default=1, help="convert in this many parts (separate calls, see --part)")
    c.add_argument("--part", type=int, default=None, help="with --parts N: convert part K (0..N-1); without --part: "
                                                          "assemble the library from the N parts")
    k = sub.add_parser("compare", help="bitwise comparison of two packed libraries (prints only the result)")
    k.add_argument("a")
    k.add_argument("b")
    a = ap.parse_args()
    if a.cmd == "convert":
        convert(a.src, a.out, a.workers or None, a.limit, part=a.part, nparts=a.parts)
    else:
        raise SystemExit(0 if compare(a.a, a.b) else 1)


if __name__ == "__main__":
    main()
