#!/projects/p30041/gbf4422/envs/uma-env/bin/python3
"""
Constrained geometry optimization with ASE + UMA (FAIRChem).

The structure is relaxed with a set of atoms held fixed in place. Frozen-atom
indices are 0-based (same convention as ORCA/ASE).

This is a template: the __TOKEN__ placeholders are filled in by the pipeline
(e.g. 03_prepare_DMC_from_MD.py) when the file is copied into a job directory.
"""

from ase.io import read, write
from ase.constraints import FixAtoms
from ase.optimize import LBFGS

from fairchem.core import pretrained_mlip, FAIRChemCalculator

# ── optimization definition (0-based atom indices) ──────────────────────
FROZEN_ATOMS = __FROZEN_ATOMS__

CHARGE, MULT = __CHARGE__, __MULT__
INPUT_STRUCTURE = "__INPUT_STRUCTURE__"
OUTPUT_STRUCTURE = "__OUTPUT_STRUCTURE__"
MODEL = "uma-s-1p2"
DEVICE = "__DEVICE__"                    # "cuda" (GPU node) or "cpu" (CPU node)
FMAX = __FMAX__                         # eV/Ang, optimizer convergence
MAXSTEP = __MAXSTEP__                    # Ang, cap on LBFGS per-iteration displacement
ALPHA = __ALPHA__                       # LBFGS initial inverse-Hessian curvature
MAX_STEPS = 2000

TRAJ_XYZ = "opt_trajectory.xyz"         # grows as the optimization progresses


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
    # UMA omol is molecular (no PBC); force a non-periodic, cell-free system
    atoms.set_pbc(False)
    atoms.set_cell([0.0, 0.0, 0.0])
    atoms.info["charge"] = CHARGE
    atoms.info["spin"] = MULT

    # Drop PDB-derived per-atom arrays so the trajectory .xyz stays clean
    # (otherwise ASE writes occupancy/bfactor/residuenames/etc. into the
    # extended-XYZ header and as extra columns).
    for key in ("occupancy", "bfactor", "residuenames",
                "atomtypes", "residuenumbers"):
        if key in atoms.arrays:
            del atoms.arrays[key]

    if DEVICE == "cuda":
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError(
                "DEVICE='cuda' but torch.cuda.is_available() is False — "
                "no GPU visible to this process (check the SLURM gres request)."
            )
        print(f"Running UMA on GPU: {torch.cuda.get_device_name(0)}", flush=True)

    predictor = pretrained_mlip.get_predict_unit(MODEL, device=DEVICE)
    atoms.calc = FAIRChemCalculator(predictor, task_name="omol")

    atoms.set_constraint(FixAtoms(indices=list(FROZEN_ATOMS)))

    opt = LBFGS(atoms, logfile="opt.log", maxstep=MAXSTEP, alpha=ALPHA)
    opt.attach(lambda: write_plain_xyz(TRAJ_XYZ, atoms, append=True), interval=1)
    converged = opt.run(fmax=FMAX, steps=MAX_STEPS)

    energy = atoms.get_potential_energy()
    # Write the optimized coordinates back into the input PDB as a template so
    # residue/atom names, chain IDs, etc. are preserved in the output.
    template = read(INPUT_STRUCTURE)
    template.set_positions(atoms.get_positions())
    write(OUTPUT_STRUCTURE, template)
    print(f"Converged={converged}  steps={opt.get_number_of_steps()}  "
          f"E={energy:.6f} eV", flush=True)


if __name__ == "__main__":
    main()
