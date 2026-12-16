"""setup_qmqm2_r7.py — set up ORCA QM/QM2 single points on the *full* r=12
clusters, with the r=7 region treated at wB97M-V/def2-SVP and the remainder at
XTB (GFN2).

This is the multiscale sibling of trim_to_r7_for_sp.py. Rather than *trimming*
the r=12 final geometries down to r=7 and running a plain single point, this
script keeps every atom and instead partitions the system:

    * high-level (QMAtoms)  -> wB97M-V def2-SVP   (the r=7 region)
    * low-level  (QM2)      -> XTB / GFN2         (everything else)

So the same r=7 selection that trim_to_r7_for_sp.py *keeps* is here used to
define the high-level ORCA `QMAtoms` list; nothing is discarded.

For each substrate and stage:

    1. build the r=7 selection: residues whose resid is in the stage-02 CSV
       (DMC_r_7_active_residues.csv, waters excluded, DMC numbering) plus the
       reactive core (DON+TPP in stage 03, INI/INO/INH in 05/07/08) plus a fixed
       7 Å water shell taken once from the DMC final geometry. Its 0-based atom
       indices become the ORCA high-level QMAtoms.
    2. charges: the whole-cluster charge (from the stage's UMA_Opt.py) is the
       QM/QM2 total charge; the charge of just the r=7 region (full charge minus
       the RESIDUE_CHARGE_DICT charge of every atom left in the XTB layer) is the
       charge ORCA needs for the high-level QM region.
    3. write {name}.qmqm2.pdb + qmqm2_sp.inp + submit_qmqm2.sh into
       {stage_dir}/qmqm2_r7/. Nothing is re-optimized and no SLURM job is
       submitted.

    python setup_qmqm2_r7.py                          # all substrates in CONFIG
    python setup_qmqm2_r7.py --substrates 0           # dry run on substrate 0
    python setup_qmqm2_r7.py --stages 03,05
"""

import argparse
import csv
import os
import sys
import warnings

import MDAnalysis as mda

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils import (get_substrate_aka_indexes, read_uma_opt_params,
                   write_universe, edit_protein_files, write_sbatch_script,
                   simplify_integer_list)

warnings.filterwarnings("ignore", category=UserWarning, module="MDAnalysis")


# ---------------------------------------------------------------------------
# CONFIG — mirrors trim_to_r7_for_sp.py / DMC_Full_Run.py
# ---------------------------------------------------------------------------
HEAD_DIR = "/projects/p30041/gbf4422/5EJ5/cluster_distance_plus_tests/12/"
# The active-residue CSV and the water shell both follow the region radius, so
# {radius} selects a self-consistent high-level region (protein residues +
# waters) and a matching output dir. Precomputed CSVs exist for r=6..12.
CSV_DIR = "/projects/p30041/gbf4422/Generate_QMMM_Geometries/5EJ5"
CSV_TEMPLATE = "DMC_r_{r}_active_residues.csv"

SUBSTRATES = [6]
REGION_RADIUS = 7.0       # Angstroms; drives the CSV, water shell, and out-dir
SUBSTRATE = "DON"
RESIDUE_CHARGE_DICT = {
    "ARG": 1, "LYS": 1, "HIP": 1, "ASP": -1, "GLU": -1, "MG": 2, "TPP": -3,
}

# ORCA QM/QM2 single point.
#   ORCA_FIRST_LINE  -> the high-level (QMAtoms) method
#   ORCA_QM2_METHOD  -> the QM2 (low-level) method for everything else.
#                       "XTB" is GFN2-xTB in ORCA; use "XTB1"/"XTB0" for GFN1/0.
# The %QMMM block carrying QM2CUSTOMMETHOD + QMAtoms is what switches ORCA into
# the additive QM/QM2 scheme — do NOT add "QMMM" to the simple-input line (that
# is for forcefield QM/MM).
ORCA_FIRST_LINE = "! wB97M-V def2-SVP CPCM"
ORCA_QM2_METHOD = "XTB"
ORCA_EPSILON = 10
ORCA_NPROCS = 32
ORCA_MAXCORE = 3000

# stage key -> (stage dir relative to {HEAD_DIR}{s}/, final pdb, core resnames)
STAGE_SPEC = {
    "03": ("01_DMC/opt_from_scan", "DMC.final.pdb",  ["DON", "TPP"]),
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


def qm_region_charge(full_universe, qm_atoms, full_charge):
    """Charge of just the high-level (r=7) region.

    full_charge minus the RESIDUE_CHARGE_DICT charge of every residue pushed to
    the XTB layer. Identical bookkeeping to trim_to_r7_for_sp.trimmed_charge —
    the removed residues are simply the atoms outside the QM region here.
    """
    kept = set(qm_atoms.residues.ix)
    xtb_layer = [res for res in full_universe.residues if res.ix not in kept]
    return full_charge - sum(RESIDUE_CHARGE_DICT.get(res.resname, 0)
                             for res in xtb_layer)


def write_orca_qmqm2_input(output_path, file_name, first_line, qm_atoms,
                           qm_charge, qm_mult, total_charge, total_mult,
                           qm2_method, nprocs, maxcore, input_filename,
                           solvent_epsilon=None):
    """Write an ORCA additive QM/QM2 single-point input.

    qm_atoms       : 0-based indices of the high-level region (list or range str)
    qm_charge/mult : charge & multiplicity of the high-level QM region (these go
                     on the coordinate line, per ORCA's QM/QM2 convention)
    total_charge/mult : charge & multiplicity of the whole system (Charge_Total /
                     Mult_Total)
    """
    os.makedirs(output_path, exist_ok=True)
    if isinstance(qm_atoms, list):
        qm_atoms = simplify_integer_list([int(i) for i in qm_atoms])

    content = f"""{first_line}
% PAL NPROCS {nprocs} end
% Maxcore {maxcore}
%QMMM
    QM2CUSTOMMETHOD "{qm2_method}"
    QMAtoms {{{qm_atoms}}} end
    Charge_Total {total_charge}
    Mult_Total {total_mult}
end
"""
    if solvent_epsilon is not None:
        content += f"% CPCM\n\tepsilon = {solvent_epsilon}\nend\n"

    # Coordinate-line charge/mult refer to the high-level QM region in QM/QM2.
    if input_filename.endswith(".xyz"):
        content += f"* xyzfile {qm_charge} {qm_mult} {input_filename}\n"
    elif input_filename.endswith(".pdb"):
        content += f"* pdbfile {qm_charge} {qm_mult} {input_filename}\n"
    else:
        raise ValueError("input_filename must end with .xyz or .pdb")

    full_path = os.path.join(output_path, file_name)
    with open(full_path, "w") as f:
        f.write(content)
    print(f"ORCA QM/QM2 input written to {full_path}")


def radius_tag(radius):
    """'7' for 7.0, '6.5' for 6.5 — used in CSV names and output dir names."""
    return str(int(radius)) if float(radius).is_integer() else str(radius)


def process_stage(sub, stage, keep_resids, water_resids, out_tag):
    stage_dir, final_name, core_resnames = STAGE_SPEC[stage]
    base = os.path.join(HEAD_DIR, sub, stage_dir)
    final_pdb = os.path.join(base, final_name)
    if not os.path.exists(final_pdb):
        print(f"  [{sub}] stage {stage}: {final_pdb} missing — skipping")
        return

    u = mda.Universe(final_pdb)
    resid_str = " ".join(str(r) for r in sorted(keep_resids | water_resids))
    core_str = " ".join(core_resnames)
    # the r=7 region is the ORCA high-level QM region (nothing is discarded)
    qm = u.select_atoms(f"resid {resid_str} or resname {core_str}")
    qm_indices = [int(i) for i in qm.atoms.indices]  # 0-based ORCA indices

    params = read_uma_opt_params(base)
    total_charge = params["charge"]
    qm_charge = qm_region_charge(u, qm, total_charge)
    mult = params["mult"]

    out_dir = os.path.join(base, f"qmqm2_r{out_tag}")
    os.makedirs(out_dir, exist_ok=True)
    pdb_name = final_name.replace(".final.pdb", ".qmqm2.pdb")
    pdb_path = os.path.join(out_dir, pdb_name)

    # write the FULL geometry — QMAtoms indices reference this file's atom order
    write_universe(pdb_path, u.atoms)
    edit_protein_files(pdb_path, extra_resnames=TER_RESNAMES)

    write_orca_qmqm2_input(
        output_path=out_dir, file_name="qmqm2_sp.inp",
        first_line=ORCA_FIRST_LINE, qm_atoms=qm_indices,
        qm_charge=qm_charge, qm_mult=mult,
        total_charge=total_charge, total_mult=mult,
        qm2_method=ORCA_QM2_METHOD, nprocs=ORCA_NPROCS, maxcore=ORCA_MAXCORE,
        input_filename=pdb_name, solvent_epsilon=ORCA_EPSILON)

    write_sbatch_script(
        output_path=out_dir + "/", inp_files=["qmqm2_sp.inp"],
        filename="submit_qmqm2.sh", job_name=f"qq{stage}-{sub}",
        output="qmqm2_sp.out", ntasks=ORCA_NPROCS, time="12:00:00")

    print(f"  [{sub}] stage {stage}: {len(u.atoms)} atoms "
          f"({len(qm.atoms)} high-level / {len(u.atoms) - len(qm.atoms)} XTB), "
          f"QM charge {qm_charge}, total charge {total_charge}, mult {mult}  ->  {out_dir}")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--substrates", default=",".join(str(s) for s in SUBSTRATES))
    p.add_argument("--stages", default=",".join(DEFAULT_STAGES))
    p.add_argument("--radius", type=float, default=REGION_RADIUS,
                   help="high-level region radius; picks the CSV, water shell, "
                        "and qmqm2_r{radius}/ output dir")
    p.add_argument("--csv", default=None,
                   help="override the active-residue CSV (defaults to the r=radius file)")
    args = p.parse_args()

    substrates = [s.strip() for s in args.substrates.split(",") if s.strip()]
    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    tag = radius_tag(args.radius)
    csv_path = args.csv or os.path.join(CSV_DIR, CSV_TEMPLATE.format(r=tag))
    keep_resids = load_keep_resids(csv_path)

    for sub in substrates:
        dmc_pdb = os.path.join(HEAD_DIR, sub, STAGE_SPEC["03"][0], STAGE_SPEC["03"][1])
        if not os.path.exists(dmc_pdb):
            print(f"[{sub}] DMC final missing ({dmc_pdb}) — cannot define water "
                  f"shell, skipping substrate")
            continue
        water_resids = water_shell_resids(dmc_pdb, args.radius)
        print(f"[{sub}] r={tag}: {len(keep_resids)} CSV resids + {len(water_resids)} "
              f"waters within {args.radius} A define the high-level region")
        for stage in stages:
            process_stage(sub, stage, keep_resids, water_resids, tag)

    print(f"Done. Review the qmqm2_r{tag}/ dirs, then submit submit_qmqm2.sh yourself.")


if __name__ == "__main__":
    main()
