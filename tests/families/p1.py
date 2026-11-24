"""P1 as a job on two trees (ENG-492, R1; design D46): the script's digests on the tree before and the tree
after a change, compared key by key. Nothing is stored between runs, so no fixture can go missing after a
library bump, and a key on one side only fails as surely as a digest that moved.

    python tests/families/p1.py record --out FILE [--family F ...] [--perturb]
        each family's script in a process of its own, CPU only, with the family's CPU environment
        (TRITON_INTERPRET=1 for Triton kernels); FILE gets {"host", "torch", "families": {F: {"joint",
        "digests"}}}. Exit 1 when a family fails to run (its error is in FILE).
    python tests/families/p1.py compare BEFORE AFTER
        exit 1 on any difference: a family or a key on one side only, a digest that differs, another host
    python tests/families/p1.py job --before REV|DIR [--after DIR] --out DIR [--family F ...]
        the tree before (`git archive REV` of the after tree's repository, or a copy of DIR) and the tree
        after, each with this suite (tests/families/) put in, recorded one after the other and compared;
        DIR gets before.json, after.json and compare.txt
    python tests/families/p1.py one FAMILY [--perturb]
        one family in this process: its record as one JSON line on stdout (what `record` runs)

Standard library and the tree's own engine only; the tree is the one this file sits in.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
MARK = "P1JSON "


def _host() -> dict:
    import platform
    out = {"host": f"{platform.machine()}-{sys.platform}", "python": platform.python_version()}
    try:
        import torch
        out["torch"] = torch.__version__
    except ImportError:
        out["torch"] = None
    return out


def one(name: str, perturb: bool) -> dict:
    """One family's record in this process."""
    sys.path.insert(0, os.path.dirname(HERE))
    from families import base, script
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise SystemExit("P1 runs on the CPU: CUDA_VISIBLE_DEVICES must be empty")
    d = base.family(name).build(perturb=perturb)
    t0 = time.time()
    dig = script.digests(d)
    return {"joint": d.joint_kind, "digests": dig, "seconds": round(time.time() - t0, 1), "perturbed": perturb}


def record(families: list[str], perturb: bool = False, root: str = ROOT, timeout: int = 1800) -> dict:
    """Each family's record from its own process in `root`'s tree."""
    sys.path.insert(0, os.path.dirname(HERE))
    from families import base
    out = {**_host(), "root": root, "families": {}, "failed": {}}
    for name in families:
        env = {k: v for k, v in os.environ.items() if k in ("HOME", "PATH", "LANG", "TMPDIR", "USER")}
        env.update(PYTHONPATH=root, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1", TZ="Europe/Berlin",
                   **base.cpu_env(base.FAMILIES[name]))
        cmd = [sys.executable, "-u", os.path.join(root, "tests", "families", "p1.py"), "one", name]
        if perturb:
            cmd.append("--perturb")
        try:
            p = subprocess.run(cmd, cwd=root, env=env, timeout=timeout, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True)
            rc, log = p.returncode, p.stdout
        except subprocess.TimeoutExpired as e:
            rc, log = 124, e.stdout if isinstance(e.stdout, str) else (e.stdout or b"").decode()
        got = [ln[len(MARK):] for ln in log.splitlines() if ln.startswith(MARK)]
        if rc == 0 and got:
            out["families"][name] = json.loads(got[-1])
        else:
            out["failed"][name] = f"exit {rc}: " + log[-4000:]
    return out


def compare(before: dict, after: dict) -> list[str]:
    """Every difference between two records; empty when they agree key for key."""
    bad = []
    if before.get("host") != after.get("host") or before.get("torch") != after.get("torch"):
        bad.append(f"recorded on other hosts: {before.get('host')} torch {before.get('torch')} against "
                   f"{after.get('host')} torch {after.get('torch')}")
    for side, rec in (("before", before), ("after", after)):
        for name, why in sorted(rec.get("failed", {}).items()):
            bad.append(f"{name}: did not run on the tree {side}: {why.splitlines()[-1] if why else ''}")
    fb, fa = before.get("families", {}), after.get("families", {})
    for name in sorted(set(fb) | set(fa)):
        if name not in fb or name not in fa:
            bad.append(f"{name}: recorded only on the tree {'after' if name in fa else 'before'}")
            continue
        if fb[name].get("joint") != fa[name].get("joint"):
            bad.append(f"{name}: lanes ran {fb[name].get('joint')} before and {fa[name].get('joint')} after")
        db, da = fb[name]["digests"], fa[name]["digests"]
        for k in sorted(set(db) | set(da)):
            if k not in db or k not in da:
                bad.append(f"{name}: key {k} only on the tree {'after' if k in da else 'before'}")
            elif db[k] != da[k]:
                bad.append(f"{name}: {k} moved")
    return bad


def _tree_before(spec: str, after: str, into: str) -> str:
    """The tree before in `into`: an archive of revision `spec` of the after tree's repository, or a copy of
    the directory `spec`; then this suite's files over it."""
    dst = os.path.join(into, "before")
    if os.path.isdir(spec):
        shutil.copytree(spec, dst, ignore=shutil.ignore_patterns(".git", "__pycache__", "results", "*.pyc"))
    else:
        os.makedirs(dst)
        tar = os.path.join(into, "before.tar")
        with open(tar, "wb") as f:
            subprocess.run(["git", "-C", after, "archive", "--format=tar", spec], stdout=f, check=True)
        with tarfile.open(tar) as t:
            try:
                t.extractall(dst, filter="data")
            except TypeError:                         # a Python without extraction filters
                t.extractall(dst)
        os.remove(tar)
    suite = os.path.join(dst, "tests", "families")
    if os.path.isdir(suite):
        shutil.rmtree(suite)
    shutil.copytree(os.path.join(after, "tests", "families"), suite, ignore=shutil.ignore_patterns("__pycache__"))
    return dst


def job(before: str, after: str, out: str, families: list[str]) -> int:
    os.makedirs(out, exist_ok=True)
    tmp = tempfile.mkdtemp(prefix="p1-job-")
    try:
        tree = _tree_before(before, after, tmp)
        recs = {}
        for side, root in (("before", tree), ("after", after)):
            recs[side] = record(families, root=root)
            with open(os.path.join(out, f"{side}.json"), "w") as f:
                json.dump(recs[side], f, indent=1, sort_keys=True)
        bad = compare(recs["before"], recs["after"])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    n = sum(len(r["digests"]) for r in recs["after"]["families"].values())
    text = ("P1 equal: " + f"{len(recs['after']['families'])} families, {n} digests\n") if not bad else \
        ("P1 differs:\n" + "\n".join(bad) + "\n")
    with open(os.path.join(out, "compare.txt"), "w") as f:
        f.write(f"before {before}\nafter {after}\n{text}")
    print(text, end="")
    return 1 if bad else 0


def _families(args: list[str]) -> list[str]:
    sys.path.insert(0, os.path.dirname(HERE))
    from families import base
    got = [args[i + 1] for i, a in enumerate(args) if a == "--family"]
    return got or [f for f in base.FAMILIES if f not in base.MADE_UP]


def _opt(args: list[str], name: str, default=None):
    return args[args.index(name) + 1] if name in args else default


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__)
        return 2
    cmd, args = argv[0], argv[1:]
    if cmd == "one":
        print(MARK + json.dumps(one(args[0], "--perturb" in args), sort_keys=True))
        return 0
    if cmd == "record":
        rec = record(_families(args), perturb="--perturb" in args)
        with open(_opt(args, "--out"), "w") as f:
            json.dump(rec, f, indent=1, sort_keys=True)
        print(f"{len(rec['families'])} families recorded, {len(rec['failed'])} failed: {sorted(rec['failed'])}")
        return 1 if rec["failed"] else 0
    if cmd == "compare":
        with open(args[0]) as f:
            a = json.load(f)
        with open(args[1]) as f:
            b = json.load(f)
        bad = compare(a, b)
        print("P1 equal" if not bad else "P1 differs:\n" + "\n".join(bad))
        return 1 if bad else 0
    if cmd == "job":
        return job(_opt(args, "--before"), os.path.abspath(_opt(args, "--after", ROOT)), _opt(args, "--out"),
                   _families(args))
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
