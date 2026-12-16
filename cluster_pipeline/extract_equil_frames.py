"""extract_equil_frames.py — write restrained-equilibration frames as pipeline source PDBs.

Handles both halves of the reaction (--system):

  dmc : first half. Frames from {MD_Final/DMC}/{s}/MD/run/mdcrd_equil.nc (50 ns, 100 ps/frame,
        DON C1 / TPP / GLH / MG positionally restrained, so the substrate stays near attack),
        read by DMC_Full_Run.py. Residue numbering: TPP 557, MG 558, GLH 613, DON 1117.
  amc : second half. Frames from {MD_Final/AMC}/{s}/{s}_{s}/MD/run_guarded/ (the guarded 50 ns
        runs), read by Second_Half_Full_Run.py. Residue numbering: MG 557, GLH 612, spectator
        TPP 1114, MG 1115, INO 1116, ACC 1117 — the DMC numbering with the reacting cofactor
        moved to the end (see Second_Half_Full_Run._dmc_to_amc_resid).

Each frame is imaged with cpptraj and trimmed exactly as prep_systems/01c_equil_end_frame.py
trims equil.rst (build_trimmed_frame: protein + substrate/intermediate/MG [+ the spectator TPP
for amc] + waters within WATER_DISTANCE of protein, residues renumbered from 1), so the residue
numbers match the active-residue CSV the drivers cut their clusters with. That numbering is then
asserted (EXPECTED landmarks + the non-water residue count) before anything is written for use:
for amc in particular, dropping the spectator TPP would silently shift every residue above 1113.

--source picks what is read:
  rst  : equil.rst, the end-of-equilibration restart -> equil_end_{system,trimmed}.pdb
  traj : numbered frames of mdcrd_equil.nc -> equil_frames/equil_f{NNN}_{system,trimmed}.pdb

Output is read back by the drivers as:
    DMC_Full_Run.py          --md-head-dir {MD_HEAD_DIR} --source-pdb equil_frames/equil_f{NNN}_trimmed.pdb
    Second_Half_Full_Run.py  --md-head-dir {MD_HEAD_DIR} --source-pdb equil_end_trimmed.pdb

    python extract_equil_frames.py --system amc --source rst 6        # jupyter-md-env (cpptraj + MDAnalysis)
    python extract_equil_frames.py --system amc 6 200 300 400         # several frames (1-based cpptraj frames)
    python extract_equil_frames.py 6 500                              # dmc + traj, the original behavior
"""
import argparse
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, "/projects/p30041/gbf4422/Enzyme_Metadynamics_Scripts/prep_systems")
from prep_md_analysis import build_trimmed_frame
from utils import get_ino_indexes, get_substrate_aka_indexes

SOURCE_TRAJ = "mdcrd_equil.nc"
SOURCE_RST = "equil.rst"
FRAME_DIR = "equil_frames/"
WATER_DISTANCE = 10                  # Ang; same as 01b/01c
N_NONWATER_RESIDUES = 1117           # both systems, and the autoimage span below


def _dmc_diagnostics(u):
    """d1 and the two Glu613 contacts that say whether the frame is near attack."""
    # match names in Python: the selection parser does not take the primes in TPP names
    one = lambda r, n: next(a.position for a in u.select_atoms(f"resid {r}") if a.name == n)
    d = lambda a, b: float(np.linalg.norm(one(*a) - one(*b)))
    return (f"d1 (TPP C2-DON C1) {d((557, 'C2'), (1117, 'C1')):.2f}  "
            f"Glu613 HE2-N1' {d((613, 'HE2'), (557, 'N1' + chr(39))):.2f}  "
            f"Tyr447 OH-Glu613 OE2 {d((447, 'OH'), (613, 'OE2')):.2f}")


def _amc_diagnostics(u):
    """The two coordinates stage 14 will drive: the forming C-C bond and the O-H proton
    transfer. Located with the same getters the driver uses, so a frame this cannot measure
    is one stage 14 could not have scanned either."""
    ino = u.select_atoms("resid 1116")
    acc = u.select_atoms("resid 1117")
    i = get_ino_indexes(ino, with_hydrogen=True)
    a = get_substrate_aka_indexes(acc)
    if i is None or a is None:
        return ("WARNING: get_ino_indexes / get_substrate_aka_indexes could not resolve the "
                "INO C2/O1/H1 or ACC C2/O1 atoms — stage 14 cannot scan from this frame")
    d = lambda p, q: float(np.linalg.norm(p - q))
    return (f"forming C-C (INO C2-ACC C2) {d(ino[i['C2']].position, acc[a['C2']].position):.2f}  "
            f"proton transfer (INO H1-ACC O1) {d(ino[i['H1']].position, acc[a['O1']].position):.2f}")


SYSTEMS = {
    "dmc": dict(
        md_head="/projects/p30041/gbf4422/5EJ5/MD_Final/DMC/",
        md_subdir=lambda s: f"{s}/MD/", run="run",
        substrate="DON", intermediate="TPP", extra_resnames=(),
        expected={557: "TPP", 558: "MG", 613: "GLH", 1117: "DON"},
        diagnostics=_dmc_diagnostics),
    "amc": dict(
        md_head="/projects/p30041/gbf4422/5EJ5/MD_Final/AMC/",
        md_subdir=lambda s: f"{s}/{s}_{s}/MD/", run="run_guarded",
        substrate="ACC", intermediate="INO", extra_resnames=("TPP",),
        expected={557: "MG", 612: "GLH", 1114: "TPP", 1115: "MG", 1116: "INO", 1117: "ACC"},
        diagnostics=_amc_diagnostics),
}


def _assert_numbering(u, cfg, sub, where):
    """The residue numbering must be the one the active-residue CSV / residue map assumes."""
    n = len([r for r in u.select_atoms("not resname WAT").residues
             if int(r.resid) <= N_NONWATER_RESIDUES])
    if n != N_NONWATER_RESIDUES:
        raise ValueError(f"substrate {sub} {where}: {n} non-water residues in "
                         f"1..{N_NONWATER_RESIDUES}, expected {N_NONWATER_RESIDUES} — the "
                         f"trimmed selection kept the wrong residue set")
    for resid, resname in cfg["expected"].items():
        found = list(u.select_atoms(f"resid {resid}").residues.resnames)
        if found != [resname]:
            raise ValueError(f"substrate {sub} {where}: resid {resid} is {found}, expected "
                             f"{[resname]} — residue numbering differs from the active-residue "
                             f"CSV / DMC->AMC residue map")


def extract(system, sub, frame=None):
    """Image and trim one frame. frame=None reads equil.rst (the equilibration end)."""
    cfg = SYSTEMS[system]
    md_dir = f"{cfg['md_head']}{cfg['md_subdir'](sub)}{cfg['run']}/"
    if frame is None:
        tag = "equil_end"
        raw_pdb, trimmed_pdb = f"{tag}_system.pdb", f"{tag}_trimmed.pdb"
        trajin = f"trajin {SOURCE_RST}"
        src_desc = SOURCE_RST
    else:
        os.makedirs(md_dir + FRAME_DIR, exist_ok=True)
        tag = f"equil_f{frame:03d}"
        raw_pdb, trimmed_pdb = f"{FRAME_DIR}{tag}_system.pdb", f"{FRAME_DIR}{tag}_trimmed.pdb"
        trajin = f"trajin {SOURCE_TRAJ} {frame} {frame} 1"
        src_desc = f"{SOURCE_TRAJ} frame {frame} ({frame * 0.1:.1f} ns)"

    # per-invocation cpptraj input so concurrent array tasks never share a file
    cpptraj_in = f"{os.path.dirname(raw_pdb)}/cpptraj_{tag}.in".lstrip("/")
    with open(md_dir + cpptraj_in, "w") as f:
        f.write(f"parm complex_solvated.prmtop\n{trajin}\n"
                f"autoimage :1-{N_NONWATER_RESIDUES}\ntrajout {raw_pdb}\ngo\nquit\n")
    subprocess.run(["cpptraj", "-i", cpptraj_in], cwd=md_dir, check=True,
                   stdout=subprocess.DEVNULL)
    u = build_trimmed_frame(md_dir, raw_pdb, trimmed_pdb, cfg["substrate"],
                            cfg["intermediate"], WATER_DISTANCE,
                            extra_resnames=cfg["extra_resnames"])

    _assert_numbering(u, cfg, sub, trimmed_pdb)

    print(f"[{system}] substrate {sub} from {src_desc}: {md_dir}{trimmed_pdb}: "
          f"{u.atoms.n_atoms} atoms, {u.select_atoms('resname WAT').n_residues} waters")
    print(f"  {cfg['diagnostics'](u)}", flush=True)
    return md_dir + trimmed_pdb


def main():
    p = argparse.ArgumentParser(
        description="Image + trim equilibration frames into pipeline source PDBs.")
    p.add_argument("--system", choices=sorted(SYSTEMS), default="dmc",
                   help="which half's MD to read (default dmc)")
    p.add_argument("--source", choices=["rst", "traj"], default="traj",
                   help="rst = equil.rst (equilibration end), traj = numbered mdcrd_equil.nc "
                        "frames (default traj)")
    p.add_argument("substrate", help="substrate number, e.g. 6")
    p.add_argument("frames", nargs="*", type=int,
                   help="1-based cpptraj frame numbers (--source traj only)")
    args = p.parse_args()

    if args.source == "rst":
        if args.frames:
            sys.exit("--source rst reads equil.rst; do not pass frame numbers")
        extract(args.system, args.substrate, None)
    else:
        if not args.frames:
            sys.exit("--source traj needs at least one frame number")
        for frame in args.frames:
            extract(args.system, args.substrate, frame)


if __name__ == "__main__":
    main()
