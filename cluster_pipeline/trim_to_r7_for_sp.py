"""trim_to_r7_for_sp.py — trim the r=12 final geometries to r=7 and render ORCA
single points.

The DMC pipeline (DMC_Full_Run.py) optimizes/scans clusters built with a 12 Å
shell. Running high-level ORCA single points on those full clusters is
expensive, so this script trims the already-optimized final structures of stages
03/05/07/08 down to a 7 Å region and writes a ready-to-run ORCA single-point job
per stage. Nothing is re-optimized and no SLURM job is submitted.

For each substrate and stage:

    1. keep residues whose resid is in the stage-02 CSV (DMC_r_7_active_residues.csv,
       waters excluded, DMC numbering) plus the reactive core (DON+TPP in stage 03,
       INI/INO/INH in 05/07/08) plus a fixed 7 Å water shell taken once from the
       DMC final geometry.
    2. recompute the net charge: full-cluster charge (from the stage's UMA_Opt.py)
       minus the RESIDUE_CHARGE_DICT charge of every removed residue. The reactive
       core is never removed, so its charge is preserved without special-casing.
    3. write {name}.r7.pdb + sp.inp + submit_sp.sh into {stage_dir}/sp_r7/.

    python trim_to_r7_for_sp.py                          # all substrates in CONFIG
    python trim_to_r7_for_sp.py --substrates 0           # dry run on substrate 0
    python trim_to_r7_for_sp.py --stages 03,05
"""

import argparse
import csv
import os
import sys
import warnings

import MDAnalysis as mda

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils import (get_substrate_aka_indexes, read_uma_opt_params,
                   write_universe, edit_protein_files, write_orca_input,
                   write_sbatch_script)

warnings.filterwarnings("ignore", category=UserWarning, module="MDAnalysis")


# ---------------------------------------------------------------------------
# CONFIG — mirrors DMC_Full_Run.py
# ---------------------------------------------------------------------------
HEAD_DIR = "/projects/p30041/gbf4422/5EJ5/cluster_distance_plus_tests/12/"
CSV_PATH = ("/projects/p30041/gbf4422/Generate_QMMM_Geometries/5EJ5/"
            "DMC_r_7_active_residues.csv")

SUBSTRATES = [6]
WATER_RADIUS = 7.0        # Angstroms, water shell taken from the DMC final geom
SUBSTRATE = "DON"
RESIDUE_CHARGE_DICT = {
    "ARG": 1, "LYS": 1, "HIP": 1, "ASP": -1, "GLU": -1, "MG": 2, "TPP": -3,
}

# ORCA single point (custom CPCM epsilon)
ORCA_FIRST_LINE = "! wB97M-V def2-SVP CPCM"
ORCA_EPSILON = 10
ORCA_NPROCS = 32
ORCA_MAXCORE = 3000

# stage key -> (stage dir relative to {HEAD_DIR}{s}/, final pdb, core resnames)
STAGE_SPEC = {
    "03": ("01_DMC/initial_opt", "DMC.final.pdb",   ["DON", "TPP"]),
    "05": ("03_int1",            "int1.final.pdb",  ["INI"]),
    "07": ("05_int2",            "int2.final.pdb",  ["INO"]),
    "08": ("06_int2H",           "int2H.final.pdb", ["INH"]),
}
DEFAULT_STAGES = ["03", "05", "07", "08"]

# extra_resnames handed to edit_protein_files so hetero residues get TER records
TER_RESNAMES = ["TPP", "INI", "INO", "INH", "MG"]


def load_keep_resids(csv_path):
    """The stage-02 active-residue list (resids in DMC numbering)."""
    with open(csv_path, newline="") as f:
        for row in csv.reader(f):
            if row and row[0] == "ACTIVE RESIDUES":
                return set(int(x) for x in row[1:])
    raise ValueError(f"no 'ACTIVE RESIDUES' row in {csv_path}")


def water_shell_resids(dmc_pdb, radius):
    """Resids of whole waters within `radius` of the DON C2 in the DMC geometry.

    Taken once from the DMC final structure; the same waters (same resids) are
    reused for every stage since waters are carried through unchanged.
    """
    u = mda.Universe(dmc_pdb)
    don_u = u.select_atoms(f"resname {SUBSTRATE}")
    c2_local = get_substrate_aka_indexes(don_u)["C2"]
    c2_index = don_u.atoms[c2_local].index
    shell = u.select_atoms(f"byres (resname WAT and around {radius} index {c2_index})")
    return set(int(r) for r in shell.residues.resids)


def trimmed_charge(full_universe, kept_atoms, full_charge):
    """full_charge minus the RESIDUE_CHARGE_DICT charge of every removed residue."""
    kept = set(kept_atoms.residues.ix)
    removed = [res for res in full_universe.residues if res.ix not in kept]
    return full_charge - sum(RESIDUE_CHARGE_DICT.get(res.resname, 0) for res in removed)


def process_stage(sub, stage, keep_resids, water_resids):
    stage_dir, final_name, core_resnames = STAGE_SPEC[stage]
    base = os.path.join(HEAD_DIR, sub, stage_dir)
    final_pdb = os.path.join(base, final_name)
    if not os.path.exists(final_pdb):
        print(f"  [{sub}] stage {stage}: {final_pdb} missing — skipping")
        return

    u = mda.Universe(final_pdb)
    resid_str = " ".join(str(r) for r in sorted(keep_resids | water_resids))
    core_str = " ".join(core_resnames)
    kept = u.select_atoms(f"resid {resid_str} or resname {core_str}")

    params = read_uma_opt_params(base)
    charge = trimmed_charge(u, kept, params["charge"])
    mult = params["mult"]

    sp_dir = os.path.join(base, "sp_r7")
    os.makedirs(sp_dir, exist_ok=True)
    trimmed_name = final_name.replace(".final.pdb", ".r7.pdb")
    trimmed_path = os.path.join(sp_dir, trimmed_name)

    write_universe(trimmed_path, kept)
    edit_protein_files(trimmed_path, extra_resnames=TER_RESNAMES)

    write_orca_input(
        output_path=sp_dir + "/", file_name="sp.inp",
        first_line=ORCA_FIRST_LINE, charge=charge, multiplicity=mult,
        nprocs=ORCA_NPROCS, maxcore=ORCA_MAXCORE,
        input_filename=trimmed_name, solvent_epsilon=ORCA_EPSILON)

    write_sbatch_script(
        output_path=sp_dir + "/", inp_files=["sp.inp"], filename="submit_sp.sh",
        job_name=f"sp{stage}-{sub}", output="sp.out",
        ntasks=ORCA_NPROCS, time="04:00:00")

    print(f"  [{sub}] stage {stage}: {len(u.atoms)}->{len(kept.atoms)} atoms, "
          f"charge {params['charge']}->{charge} mult {mult}  ->  {sp_dir}")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--substrates", default=",".join(str(s) for s in SUBSTRATES))
    p.add_argument("--stages", default=",".join(DEFAULT_STAGES))
    p.add_argument("--csv", default=CSV_PATH)
    p.add_argument("--radius", type=float, default=WATER_RADIUS)
    args = p.parse_args()

    substrates = [s.strip() for s in args.substrates.split(",") if s.strip()]
    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    keep_resids = load_keep_resids(args.csv)

    for sub in substrates:
        dmc_pdb = os.path.join(HEAD_DIR, sub, STAGE_SPEC["03"][0], STAGE_SPEC["03"][1])
        if not os.path.exists(dmc_pdb):
            print(f"[{sub}] DMC final missing ({dmc_pdb}) — cannot define water "
                  f"shell, skipping substrate")
            continue
        water_resids = water_shell_resids(dmc_pdb, args.radius)
        print(f"[{sub}] {len(keep_resids)} CSV resids + {len(water_resids)} "
              f"waters within {args.radius} A")
        for stage in stages:
            process_stage(sub, stage, keep_resids, water_resids)

    print("Done. Review the sp_r7/ dirs, then submit submit_sp.sh yourself.")


if __name__ == "__main__":
    main()
