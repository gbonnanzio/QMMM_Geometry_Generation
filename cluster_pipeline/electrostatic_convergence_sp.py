"""electrostatic_convergence_sp.py — trim the optimized 12 A cluster to a range
of smaller radii and run in-process UMA single points to test how converged the
energetics are with cluster size.

The DMC pipeline (DMC_Full_Run.py) optimizes the first mechanistic step
(reactant DMC -> product int1) as a QM cluster built with a 12 A shell. To see
how converged the reaction energetics are with respect to that shell radius, we
take the *same* already-optimized 12 A geometry, trim it down to a range of
radii (8, 9, 10, 11, 12 A), recompute the net charge for each trimmed system,
and run a UMA single point on each. Nothing is re-optimized and no SLURM job is
submitted (the UMA single point runs in this same process, like the pipeline's
ASE backend).

For each substrate, radius r, and structure (reactant, product):

    1. keep residues whose resid is in the r-A active-residue CSV
       (First_Half_Active_Residues/DMC_r_{r}_active_residues.csv, waters excluded,
       DMC numbering) plus the reactive core (DON+TPP reactant / INI product)
       plus a water shell within r A of the substrate taken once from the DMC
       reactant geometry and reused for the product (identical water set -> a
       well-defined reaction energy).
    2. recompute the net charge: full-cluster charge (-5, from the stage's
       ORCA_Opt_params.py) minus the RESIDUE_CHARGE_DICT charge of every removed
       residue. The reactive core is never removed, so its charge is preserved
       without special-casing.
    3. write {name}.r{r}.pdb, run a UMA single point on it, and record the energy.

Outputs go under OUT_DIR (5EJ5/electrostatic_sensitivity/); the source stage
dirs are read-only. A per-substrate electrostatic_convergence.csv summarizes the
reactant/product energies and dE across radii.

    python electrostatic_convergence_sp.py                 # full run (needs uma-env + GPU)
    python electrostatic_convergence_sp.py --dry-run       # trim + charge only, no UMA
    python electrostatic_convergence_sp.py --radii 8,12    # subset of radii
"""

import argparse
import csv
import os
import sys
import warnings

import MDAnalysis as mda

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils import (write_universe, edit_protein_files, read_uma_opt_params,
                   load_uma_predictor, _prime_atoms)

warnings.filterwarnings("ignore", category=UserWarning, module="MDAnalysis")

# eV -> kcal/mol
EV_TO_KCAL = 23.060547830619026


# ---------------------------------------------------------------------------
# CONFIG — mirrors DMC_Full_Run.py
# ---------------------------------------------------------------------------
HEAD_DIR = "/projects/p30041/gbf4422/5EJ5/distance_sensitivity/12/"   # read-only inputs
OUT_DIR = "/projects/p30041/gbf4422/5EJ5/electrostatic_sensitivity/"  # all outputs
CSV_DIR = ("/projects/p30041/gbf4422/Generate_QMMM_Geometries/5EJ5/"
           "First_Half_Active_Residues/")
CSV_TMPL = "DMC_r_{r}_active_residues.csv"

SUBSTRATES = ["6"]
RADII = [8, 9, 10, 11, 12]        # 12 = untrimmed reference
SUBSTRATE = "DON"                  # resname the water shell is measured from
UMA_DEVICE = "auto"               # "cuda", "cpu", or "auto"

RESIDUE_CHARGE_DICT = {
    "ARG": 1, "LYS": 1, "HIP": 1, "ASP": -1, "GLU": -1, "MG": 2, "TPP": -3,
}

# hetero residues that need a TER record in the written PDB
TER_RESNAMES = ["TPP", "INI", "MG"]

# name -> (stage dir relative to {HEAD_DIR}{sub}/, final pdb, core resnames)
STRUCTURES = {
    "reactant": ("01_DMC/opt_from_scan", "DMC.final.pdb", ["DON", "TPP"]),
    "product":  ("03_int1",              "int1.final.pdb", ["INI"]),
}


def resolve_device(device):
    """Map 'auto' to 'cuda' when a GPU is visible, else 'cpu'."""
    if device != "auto":
        return device
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def load_active_resids(radius):
    """The r-A active-residue list (resids in DMC numbering, waters excluded)."""
    csv_path = os.path.join(CSV_DIR, CSV_TMPL.format(r=radius))
    with open(csv_path, newline="") as f:
        for row in csv.reader(f):
            if row and row[0] == "ACTIVE RESIDUES":
                return set(int(x) for x in row[1:])
    raise ValueError(f"no 'ACTIVE RESIDUES' row in {csv_path}")


def water_shell_resids(dmc_pdb, radius):
    """Resids of whole waters within `radius` A of the substrate in the DMC geom.

    Taken once from the reactant DMC final structure and reused for the product,
    since waters are carried through unchanged (same resids); this keeps an
    identical water set at both endpoints so the reaction energy is well-defined.
    """
    u = mda.Universe(dmc_pdb)
    shell = u.select_atoms(
        f"byres (resname WAT and around {radius} resname {SUBSTRATE})")
    return set(int(r) for r in shell.residues.resids)


def trimmed_charge(full_universe, kept_atoms, full_charge):
    """full_charge minus the RESIDUE_CHARGE_DICT charge of every removed residue."""
    kept = set(kept_atoms.residues.ix)
    removed = [res for res in full_universe.residues if res.ix not in kept]
    return full_charge - sum(RESIDUE_CHARGE_DICT.get(res.resname, 0) for res in removed)


def uma_single_point(predictor, pdb_path, charge, mult):
    """UMA single-point energy (eV) of an already-written trimmed PDB."""
    from ase.io import read
    from fairchem.core import FAIRChemCalculator

    atoms = read(pdb_path)
    _prime_atoms(atoms, charge, mult)
    atoms.calc = FAIRChemCalculator(predictor, task_name="omol")
    return atoms.get_potential_energy()


def trim_structure(sub, name, radius, keep_resids, water_resids):
    """Trim one structure to (keep_resids | water_resids | core) and write the PDB.

    Returns (trimmed_pdb_path, base_dir, n_full_atoms, n_kept_atoms, charge, mult).
    """
    stage_dir, final_name, core_resnames = STRUCTURES[name]
    base = os.path.join(HEAD_DIR, sub, stage_dir)
    final_pdb = os.path.join(base, final_name)
    if not os.path.exists(final_pdb):
        raise FileNotFoundError(f"{final_pdb} missing")

    u = mda.Universe(final_pdb)
    resid_str = " ".join(str(r) for r in sorted(keep_resids | water_resids))
    core_str = " ".join(core_resnames)
    kept = u.select_atoms(f"resid {resid_str} or resname {core_str}")

    params = read_uma_opt_params(base)
    charge = trimmed_charge(u, kept, params["charge"])
    mult = params["mult"]

    out_sub = os.path.join(OUT_DIR, sub, f"r{radius}", name)
    trimmed_name = final_name.replace(".final.pdb", f".r{radius}.pdb")
    trimmed_path = os.path.join(out_sub, trimmed_name)

    write_universe(trimmed_path, kept)
    edit_protein_files(trimmed_path, extra_resnames=TER_RESNAMES)

    return trimmed_path, out_sub, len(u.atoms), len(kept.atoms), charge, mult


def main():
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--substrates", default=",".join(SUBSTRATES))
    p.add_argument("--radii", default=",".join(str(r) for r in RADII))
    p.add_argument("--structures", default=",".join(STRUCTURES))
    p.add_argument("--device", default=UMA_DEVICE)
    p.add_argument("--dry-run", action="store_true",
                   help="trim + charge + write PDBs, skip the UMA single points")
    args = p.parse_args()

    substrates = [s.strip() for s in args.substrates.split(",") if s.strip()]
    radii = [int(r) for r in args.radii.split(",") if r.strip()]
    names = [n.strip() for n in args.structures.split(",") if n.strip()]

    predictor = None
    if not args.dry_run:
        device = resolve_device(args.device)
        print(f"Loading UMA predictor on device={device} ...", flush=True)
        predictor = load_uma_predictor(device=device)

    for sub in substrates:
        dmc_pdb = os.path.join(HEAD_DIR, sub, STRUCTURES["reactant"][0],
                               STRUCTURES["reactant"][1])
        if not os.path.exists(dmc_pdb):
            print(f"[{sub}] reactant DMC final missing ({dmc_pdb}) — cannot "
                  f"define water shell, skipping substrate")
            continue

        rows = []
        for radius in radii:
            keep_resids = load_active_resids(radius)
            water_resids = water_shell_resids(dmc_pdb, radius)
            print(f"[{sub}] r={radius}: {len(keep_resids)} CSV resids + "
                  f"{len(water_resids)} waters within {radius} A", flush=True)

            row = {"radius": radius}
            for name in names:
                try:
                    (trimmed_path, out_sub, n_full, n_kept, charge,
                     mult) = trim_structure(sub, name, radius, keep_resids,
                                            water_resids)
                except FileNotFoundError as e:
                    print(f"  [{sub}] r={radius} {name}: {e} — skipping")
                    continue

                energy = None
                if not args.dry_run:
                    energy = uma_single_point(predictor, trimmed_path, charge, mult)
                    with open(os.path.join(out_sub, "sp_energy.txt"), "w") as f:
                        f.write(f"charge {charge}\nmult {mult}\n"
                                f"energy_eV {energy:.8f}\n")

                e_str = f"{energy:.6f} eV" if energy is not None else "(dry-run)"
                print(f"  [{sub}] r={radius} {name}: {n_full}->{n_kept} atoms, "
                      f"charge {charge} mult {mult}  E={e_str}  ->  {out_sub}",
                      flush=True)
                row[f"n_atoms_{name}"] = n_kept
                row[f"charge_{name}"] = charge
                row[f"E_{name}_eV"] = energy
            rows.append(row)

        # per-substrate summary
        summary_path = os.path.join(OUT_DIR, sub, "electrostatic_convergence.csv")
        os.makedirs(os.path.dirname(summary_path), exist_ok=True)
        fields = ["radius"]
        for name in names:
            fields += [f"n_atoms_{name}", f"charge_{name}", f"E_{name}_eV"]
        has_re_pr = "reactant" in names and "product" in names
        if has_re_pr:
            fields.append("dE_kcal_per_mol")
        with open(summary_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for row in rows:
                if has_re_pr:
                    er, ep = row.get("E_reactant_eV"), row.get("E_product_eV")
                    row["dE_kcal_per_mol"] = (
                        (ep - er) * EV_TO_KCAL
                        if er is not None and ep is not None else None)
                w.writerow(row)
        print(f"[{sub}] wrote {summary_path}", flush=True)

    if args.dry_run:
        print("Dry run complete — PDBs + charges written, no UMA single points run.")
    else:
        print("Done. Energies in each sp_energy.txt and the per-substrate "
              "electrostatic_convergence.csv.")


if __name__ == "__main__":
    main()
