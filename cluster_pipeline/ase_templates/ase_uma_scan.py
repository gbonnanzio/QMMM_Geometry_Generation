#!/projects/p30041/gbf4422/envs/uma-env/bin/python3
"""
Relaxed bond-distance scan with ASE + UMA (FAIRChem).

Atom 2 is translated along the atom1->atom2 vector to each target distance,
then the geometry is relaxed with that bond length held fixed and the frozen
atoms held in place. Indices are 0-based (same convention as ORCA/ASE).
"""

import os

import numpy as np
import matplotlib.pyplot as plt
from ase.io import read, write
from ase.constraints import FixAtoms, FixInternals
from ase.constraints.fix_bond_lengths import FixBondLengths
from ase.optimize import LBFGS

from fairchem.core import pretrained_mlip, FAIRChemCalculator

# ── scan definition (0-based atom indices) ──────────────────────────────
ATOM1, ATOM2 = __ATOM1__, __ATOM2__
R_START, R_END, N_POINTS = __R_START__, __R_END__, __N_POINTS__
FROZEN_ATOMS = __FROZEN_ATOMS__

# ── optional secondary bond: driven in lockstep with the primary bond ──
# When set, atom3->atom4 is scanned over the same N_POINTS steps, linearly
# interpolated from r_start2 to r_end2, and both bonds are held fixed
# together during each step's relaxation (e.g. a concerted C-C / O-H scan).
ATOM3, ATOM4 = __ATOM3__, __ATOM4__
R_START2, R_END2 = __R_START2__, __R_END2__

# ── optional secondary coordinate: drive an angle in step with the bond ──
# ANGLE_ATOMS = (i, j, k) with j the vertex (0-based). If set, the angle is
# driven linearly with the scanned distance from its starting value toward
# ANGLE_END (deg), reaching its goal when the bond hits ANGLE_TARGET_DIST (Ang),
# and the bond + angle are held jointly with a single FixInternals constraint.
# ASE cannot hold an angle at/near 180 deg (a planar angle is a singularity in
# the constraint's Cartesian derivative and the solver fails to converge above
# ~175 deg), so the driven target is capped at ANGLE_MAX -- essentially linear.
ANGLE_ATOMS = __ANGLE_ATOMS__
ANGLE_END = __ANGLE_END__
ANGLE_TARGET_DIST = __ANGLE_TARGET_DIST__
ANGLE_MAX = __ANGLE_MAX__               # deg, hard ceiling below the 180 singularity

CHARGE, MULT = __CHARGE__, __MULT__
INPUT_STRUCTURE = "__INPUT_STRUCTURE__"
OUTPUT_STRUCTURE = "__OUTPUT_STRUCTURE__"    # last scan frame, as a PDB
MODEL = "uma-s-1p2"
DEVICE = "__DEVICE__"                    # "cuda" (GPU node) or "cpu" (CPU node)
FMAX = __FMAX__                          # eV/Ang, optimizer convergence
MAXSTEP = __MAXSTEP__                     # Ang, cap on LBFGS per-iteration displacement
ALPHA = __ALPHA__                        # LBFGS initial inverse-Hessian curvature
MAX_STEPS = 500
BOND_TOLERANCE = 1e-6                    # FixBondLength's default 1e-13 never
                                          # converges against noisy MLIP forces

LIVE_TRAJ_XYZ = "live_trajectory.xyz"   # grows as the run progresses


def set_bond_length(atoms, i, j, target):
    """Move atom j along the i->j vector so |r_j - r_i| == target."""
    vec = atoms.positions[j] - atoms.positions[i]
    unit = vec / np.linalg.norm(vec)
    atoms.positions[j] = atoms.positions[i] + unit * target


def write_plain_xyz(path, atoms_or_images, append=False):
    """Write a minimal XYZ: count, an 'energy=<E>' comment, then 'element x y z'.

    Per-atom rows carry only element + coordinates (no forces/extra columns). The
    comment line carries the potential energy when it is already cached on the
    calculator (read-only — never triggers a fresh evaluation), else blank.
    Accepts a single Atoms or a list of images; append=True adds frame(s).
    """
    images = (atoms_or_images if isinstance(atoms_or_images, (list, tuple))
              else [atoms_or_images])
    with open(path, "a" if append else "w") as f:
        for atoms in images:
            comment = ""
            calc = atoms.calc
            if calc is not None:
                try:
                    if not calc.calculation_required(atoms, ["energy"]):
                        comment = f"energy={atoms.get_potential_energy():.8f}"
                except Exception:
                    comment = ""
            symbols = atoms.get_chemical_symbols()
            positions = atoms.get_positions()
            f.write(f"{len(atoms)}\n{comment}\n")
            for s, (x, y, z) in zip(symbols, positions):
                f.write(f"{s:<2s} {x:18.8f} {y:18.8f} {z:18.8f}\n")


def main():
    atoms = read(INPUT_STRUCTURE)
    # a PDB may carry a bogus 1x1x1 CRYST1 cell; UMA omol is molecular (no PBC),
    # and a tiny periodic cell makes the FixBondLengths solver fail to converge
    atoms.set_pbc(False)
    atoms.set_cell([0.0, 0.0, 0.0])
    atoms.info["charge"] = CHARGE
    atoms.info["spin"] = MULT

    # Drop PDB-derived per-atom arrays so the trajectory / per-step .xyz files
    # stay clean (otherwise ASE writes occupancy/bfactor/residuenames/etc. into
    # the extended-XYZ header and as extra columns). The final PDB re-reads
    # INPUT_STRUCTURE as its template, so this doesn't affect that output.
    for key in ("occupancy", "bfactor", "residuenames",
                "atomtypes", "residuenumbers"):
        if key in atoms.arrays:
            del atoms.arrays[key]

    predictor = pretrained_mlip.get_predict_unit(MODEL, device=DEVICE)
    atoms.calc = FAIRChemCalculator(predictor, task_name="omol")

    # fresh trajectory each run — the per-step frames below are appended to it
    # as they're computed, so a stale file from a prior run can't leave
    # orphaned frames mixed in
    if os.path.exists("scan_trj.xyz"):
        os.remove("scan_trj.xyz")

    distances = np.linspace(R_START, R_END, N_POINTS)

    # second bond's per-step targets (if a secondary bond is being driven)
    distances2 = None
    if ATOM3 is not None:
        distances2 = np.linspace(R_START2, R_END2, N_POINTS)

    # build the per-step angle schedule (if a secondary angle is being driven).
    # np.interp clamps outside [R_START, ANGLE_TARGET_DIST] to the endpoints, so
    # once the bond passes ANGLE_TARGET_DIST the angle simply stays at ANGLE_END.
    angle_targets = None
    if ANGLE_ATOMS is not None:
        angle_start = atoms.get_angle(*ANGLE_ATOMS)
        # cap the goal below the 180 deg planar singularity ASE can't hold
        angle_goal = min(ANGLE_END, ANGLE_MAX)
        angle_targets = np.interp(distances,
                                  [R_START, ANGLE_TARGET_DIST],
                                  [angle_start, angle_goal])
        angle_targets = np.clip(angle_targets, None, ANGLE_MAX)
        print(f"Driving angle {tuple(ANGLE_ATOMS)} from {angle_start:.1f} to "
              f"{angle_goal:.1f} deg (capped at {ANGLE_MAX:.1f}), reaching goal "
              f"at r={ANGLE_TARGET_DIST:.2f} Ang", flush=True)

    results = []
    for step, target in enumerate(distances):
        set_bond_length(atoms, ATOM1, ATOM2, target)

        bond_pairs = [(ATOM1, ATOM2)]
        bond_targets = [target]
        target2 = None
        if ATOM3 is not None:
            target2 = distances2[step]
            set_bond_length(atoms, ATOM3, ATOM4, target2)
            bond_pairs.append((ATOM3, ATOM4))
            bond_targets.append(target2)

        if ANGLE_ATOMS is None:
            atoms.set_constraint([
                FixAtoms(indices=list(FROZEN_ATOMS)),
                FixBondLengths(bond_pairs, tolerance=BOND_TOLERANCE),
            ])
        else:
            # pre-position the angle so the optimizer starts near the constraint,
            # then hold bond(s) + angle jointly (they share the vertex atom, so a
            # single FixInternals solves the coupled constraint correctly).
            atoms.set_angle(*ANGLE_ATOMS, angle_targets[step])
            atoms.set_constraint([
                FixAtoms(indices=list(FROZEN_ATOMS)),
                FixInternals(
                    bonds=[[t, list(p)] for t, p in zip(bond_targets, bond_pairs)],
                    angles_deg=[[angle_targets[step], list(ANGLE_ATOMS)]],
                    epsilon=BOND_TOLERANCE,
                ),
            ])

        opt = LBFGS(atoms, logfile=f"step{step:02d}.log",
                    maxstep=MAXSTEP, alpha=ALPHA)
        opt.attach(lambda: write_plain_xyz(LIVE_TRAJ_XYZ, atoms, append=True),
                   interval=1)
        opt.run(fmax=FMAX, steps=MAX_STEPS)

        energy = atoms.get_potential_energy()
        r = atoms.get_distance(ATOM1, ATOM2)
        r2 = atoms.get_distance(ATOM3, ATOM4) if ATOM3 is not None else None
        results.append((r, r2, energy))
        write_plain_xyz(f"step{step:02d}_r{target:.3f}.xyz", atoms)
        write_plain_xyz("scan_trj.xyz", atoms, append=True)
        bond2_msg = ""
        if ATOM3 is not None:
            bond2_msg = f"  r2_target={target2:.4f}  r2_actual={r2:.4f}"
        angle_msg = ""
        if ANGLE_ATOMS is not None:
            angle_msg = (f"  angle_target={angle_targets[step]:.1f}"
                         f"  angle_actual={atoms.get_angle(*ANGLE_ATOMS):.1f}")
        print(f"[{step+1:2d}/{N_POINTS}] target={target:.4f}  "
              f"actual={r:.4f}  E={energy:.6f} eV{bond2_msg}{angle_msg}", flush=True)

    with open("scan_summary.dat", "w") as f:
        if ATOM3 is not None:
            f.write("# distance1(Ang)   distance2(Ang)   energy(eV)\n")
            for r, r2, e in results:
                f.write(f"{r:12.6f}  {r2:12.6f}  {e:16.8f}\n")
        else:
            f.write("# distance(Ang)   energy(eV)\n")
            for r, r2, e in results:
                f.write(f"{r:12.6f}  {e:16.8f}\n")

    # plot energy against the primary bond distance
    rs = np.array([r for r, r2, e in results])
    es = np.array([e for r, r2, e in results])
    # normalize energy to first coordinate and convert to kcal/mol
    es_norm = [(e-es[0])*23.06 for e in es]
    plt.figure(dpi=300)
    plt.plot(rs, es_norm, marker="o")
    plt.xlabel(f"Atomic Distance r({ATOM1+1}-{ATOM2+1}) [Ang]")
    plt.ylabel("Energy [kcal/mol]")
    plt.tight_layout()
    plt.savefig("scan_energy.png")

    # write the final scan frame back into the input PDB as a template so
    # residue/atom names, chain IDs, etc. are preserved in the output.
    template = read(INPUT_STRUCTURE)
    template.set_positions(atoms.get_positions())
    write(OUTPUT_STRUCTURE, template)


if __name__ == "__main__":
    main()
