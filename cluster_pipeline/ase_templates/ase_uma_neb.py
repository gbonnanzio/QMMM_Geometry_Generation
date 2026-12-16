#!/projects/p30041/gbf4422/envs/uma-env/bin/python3
"""
Climbing-image NEB (NEB-TS) between two stationary points with ASE + UMA
(FAIRChem).

INITIAL_STRUCTURE is the reactant, FINAL_STRUCTURE the product; both must share
an identical atom ordering (same topology, atom-for-atom) or the interpolation
is meaningless. The band is seeded with an IDPP interpolation, relaxed, then
run climbing-image to drive the top image onto the transition state. The
highest-energy image is written to OUTPUT_STRUCTURE as a TS guess (a PDB, using
INITIAL_STRUCTURE as the topology template).

FROZEN_ATOMS (0-based, same convention as ORCA/ASE) are held fixed in every
image, matching the backbone atoms frozen in the endpoint optimizations.

This is a template: the __TOKEN__ placeholders are filled in by the pipeline
(09_prepare_neb_for_ts1.py) when the file is copied into a job directory.
"""

from ase.io import read, write
from ase.constraints import FixAtoms
from ase.mep import NEB, NEBTools
from ase.optimize import FIRE

from fairchem.core import pretrained_mlip, FAIRChemCalculator

# ── NEB definition (0-based atom indices) ───────────────────────────────
INITIAL_STRUCTURE = "__INITIAL_STRUCTURE__"     # reactant endpoint
FINAL_STRUCTURE = "__FINAL_STRUCTURE__"         # product endpoint
FROZEN_ATOMS = __FROZEN_ATOMS__
N_IMAGES = __N_IMAGES__                          # moving images between endpoints

CHARGE, MULT = __CHARGE__, __MULT__
OUTPUT_STRUCTURE = "__OUTPUT_STRUCTURE__"        # TS-guess image, as a PDB
MODEL = "uma-s-1p2"
DEVICE = "__DEVICE__"                            # "cuda" (GPU node) or "cpu"
FMAX = __FMAX__                                  # eV/Ang, optimizer convergence
MAX_STEPS = __MAX_STEPS__
CLIMB = True                                     # climbing-image after relaxation

NEB_TRAJ = "neb.traj"
LIVE_TRAJ_XYZ = "neb_live_path.xyz"              # rewritten each optimizer step


def _clean_pdb_arrays(atoms):
    # Drop PDB-derived per-atom arrays so the trajectory / per-step .xyz files
    # stay clean (otherwise ASE writes occupancy/bfactor/residuenames/etc. into
    # the extended-XYZ header). The final PDB re-reads INITIAL_STRUCTURE as its
    # template, so this doesn't affect that output.
    for key in ("occupancy", "bfactor", "residuenames",
                "atomtypes", "residuenumbers"):
        if key in atoms.arrays:
            del atoms.arrays[key]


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
    initial = read(INITIAL_STRUCTURE)
    final = read(FINAL_STRUCTURE)
    if len(initial) != len(final):
        raise ValueError(
            f"endpoint atom counts differ ({len(initial)} vs {len(final)}); "
            "NEB endpoints must share an identical atom ordering")

    if DEVICE == "cuda":
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError(
                "DEVICE='cuda' but torch.cuda.is_available() is False — "
                "no GPU visible to this process (check the SLURM gres request)."
            )
        print(f"Running UMA on GPU: {torch.cuda.get_device_name(0)}", flush=True)

    predictor = pretrained_mlip.get_predict_unit(MODEL, device=DEVICE)

    # one image per endpoint plus N_IMAGES movers in between; the movers start
    # as copies of the reactant and get overwritten by the IDPP interpolation.
    images = [initial] + [initial.copy() for _ in range(N_IMAGES)] + [final]
    for atoms in images:
        # UMA omol is molecular (no PBC); force a non-periodic, cell-free system
        atoms.set_pbc(False)
        atoms.set_cell([0.0, 0.0, 0.0])
        atoms.info["charge"] = CHARGE
        atoms.info["spin"] = MULT
        _clean_pdb_arrays(atoms)
        atoms.set_constraint(FixAtoms(indices=list(FROZEN_ATOMS)))
        atoms.calc = FAIRChemCalculator(predictor, task_name="omol")

    neb = NEB(images, climb=False, allow_shared_calculator=True)
    neb.interpolate(method="idpp")
    write_plain_xyz("neb_idpp_path.xyz", images)

    opt = FIRE(neb, trajectory=NEB_TRAJ, logfile="neb.log")
    opt.attach(lambda: write(LIVE_TRAJ_XYZ, images), interval=1)
    opt.run(fmax=FMAX, steps=MAX_STEPS)

    if CLIMB:
        neb.climb = True
        opt = FIRE(neb, trajectory=NEB_TRAJ, logfile="neb_ci.log",
                   append_trajectory=True)
        opt.attach(lambda: write_plain_xyz(LIVE_TRAJ_XYZ, images), interval=1)
        opt.run(fmax=FMAX, steps=MAX_STEPS)

    energies = [image.get_potential_energy() for image in images]
    e0 = energies[0]
    for i, e in enumerate(energies):
        print(f"image {i:2d}  E = {e:.6f} eV  (rel {e - e0:+.6f} eV)", flush=True)

    write_plain_xyz("neb_final_path.xyz", images)

    with open("neb_summary.dat", "w") as f:
        f.write("# image   energy(eV)   energy_rel(eV)\n")
        for i, e in enumerate(energies):
            f.write(f"{i:6d}  {e:16.8f}  {e - e0:16.8f}\n")

    nt = NEBTools(images)
    ef, de = nt.get_barrier()
    print(f"Forward barrier: {ef:.4f} eV, dE (final-initial): {de:.4f} eV",
          flush=True)

    fig = nt.plot_band()
    fig.savefig("neb_band.png")

    # write the highest-energy image (TS guess) back into the reactant PDB as a
    # template so residue/atom names, chain IDs, etc. are preserved.
    ts_index = max(range(len(energies)), key=lambda i: energies[i])
    template = read(INITIAL_STRUCTURE)
    template.set_positions(images[ts_index].get_positions())
    write(OUTPUT_STRUCTURE, template)
    print(f"TS guess = image {ts_index} written to {OUTPUT_STRUCTURE}",
          flush=True)


if __name__ == "__main__":
    main()
