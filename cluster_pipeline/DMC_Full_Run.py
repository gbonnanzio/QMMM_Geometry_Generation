"""DMC_Full_Run.py — single-process driver for the full DMC pipeline (03-10).

This script can prepare and execute each stage of the first half reaction. 

    1. prep : build the geometry with MDAnalysis (reads the previous stage's
       *.final.pdb) and render the UMA job files into the stage dir. 
       Also records frozen atoms / charge / mult in UMA_Opt.py 
       so a later stage can recover them with read_uma_opt_params.
    2. calc : run the opt / scan / neb IN-PROCESS, using the UMA potential
       via either Ase or Orca (its own ExtOpt/Scan/NEB-TS, run as a blocking
       subprocess against a shared UMA_server.py) — see BACKEND below.

This whole script is meant to run as one SLURM GPU or CPU job (run_pipeline.sh): 
the UMA model is loaded once and reused across every stage, so there is no
re-queueing and no repeated model loads.

Stage order and I/O (H = HEAD_DIR, s = substrate):
    03 DMC opt    MD frame                 -> {H}/{s}/DMC/opt.final.pdb
    04 ts1 scan   DMC/opt.final.pdb        -> {H}/{s}/02_ts1/01_fwd_scan/scan.final.pdb
    05 int1 opt   02_ts1/01_fwd_scan/scan.final.pdb  -> {H}/{s}/03_int1/01_initial_opt/int1.final.pdb
    05b ts1 rev.  03_int1/01_initial_opt/int1.final.pdb -> {H}/{s}/02_ts1/02_rvrs_scan/reverse_scan.final.pdb
    05c ts1 min   02_ts1/02_rvrs_scan/*       -> {H}/{s}/01_DMC/02_opt_from_rvrs_scan/DMC.final.pdb
    05e ts1 scan2 01_DMC/02_opt_from_rvrs_scan/*   -> {H}/{s}/02_ts1/03_secondary_fwd_scan/scan.final.pdb
    05f int1_b    02_ts1/03_secondary_fwd_scan/scan.final.pdb -> {H}/{s}/03_int1/02_opt_from_secondary_fwd_scan/int1.final.pdb
    05d int1H opt int1/int1.final.pdb      -> {H}/{s}/int1H/int1H.final.pdb
       (protonate Int1's O1 alkoxide -> residue ING, +1 charge)
    06 ts2 scan       int1/int1.final.pdb        -> {H}/{s}/04_ts2/alkoxide/01_fwd_scan/scan.final.pdb
    06c ts2 endpt     04_ts2/alkoxide/01_fwd_scan/*     -> {H}/{s}/04_ts2/alkoxide/02_end_point_opt/decarboxylation.final.pdb
    06e ts2 reverse   04_ts2/alkoxide/02_end_point_opt/*     -> {H}/{s}/04_ts2/alkoxide/03_rvrs_scan/reverse_scan.final.pdb
    06f ts2 min       04_ts2/alkoxide/03_rvrs_scan/*      -> {H}/{s}/04_ts2/alkoxide/04_opt_from_rvrs_scan/int1.final.pdb
       (lowest reverse-scan point with C2-C3 < REVERSE2_MIN_MAX_DIST, free opt)
    06g/i             06/06c again from 04_ts2/alkoxide/04_opt_from_rvrs_scan -> 04_ts2/alkoxide/{05_secondary_fwd_scan,06_secondary_end_point_opt}
    06a ts2 alcohol PT  int1/int1.final.pdb       -> {H}/{s}/04_ts2/alcohol/01_proton_transfer_scan/scan.final.pdb
       (move the N4' NH2 hydrogen nearest O1 onto O1; 06a2 frees the endpoint -> 02_proton_transfer_opt/int1.final.pdb)
    A06 A06c A06e A06f A06g A06i   06 06c 06e 06f 06g 06i again on the alcohol int1 -> 04_ts2/alcohol/{03_fwd_scan..08_secondary_end_point_opt}
    06d ts2H scan     int1H/int1H.final.pdb      -> {H}/{s}/ts2H/scan/scan.final.pdb
       (decarboxylation scan from the protonated Int1)
    07 int2 opt   ts2/scan/scan.final.pdb  -> {H}/{s}/int2/int2.final.pdb
    08 int2H opt  int2/int2.final.pdb      -> {H}/{s}/int2H/int2H.final.pdb
    09 ts1 NEB    DMC + int1 finals        -> {H}/{s}/02_ts1/neb/ts1.guess.pdb
    10 ts2 NEB    int1 + ts2 product endpoint -> {H}/{s}/04_ts2/alkoxide/neb/ts2.guess.pdb

    python DMC_Full_Run.py                 # run the whole pipeline
    python DMC_Full_Run.py --stages 03,04  # only these stages
    python DMC_Full_Run.py --substrates 6,11 # select substrates 
    python DMC_Full_Run.py --prep-only     # build geometries only, no model/calc
"""

import argparse
import csv
import os
import sys
import warnings
from dataclasses import dataclass, field

import numpy as np
import MDAnalysis as mda

# make sure utils.py (next to this file) is importable regardless of cwd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils import *  # noqa: F401,F403 — get_*_indexes, write/run_ase_uma_*, etc.
from utils import _resolve_device, _available_cpus  # underscore-prefixed: not covered by import *

warnings.filterwarnings("ignore", category=UserWarning, module="MDAnalysis")
# ---------------------------------------------------------------------------
# CONFIG — set once, can be set from the command line 
# ---------------------------------------------------------------------------
R_FIXED = 5 # distance from TPP, DON, or MG atoms where protein residues are included
R_FREE = 5 # distance from TPP, DON, or MG where residues (and, in WATER_FREE_MODE
           # "distance", waters) are active
# --- water handling: two independent controls ------------------------------
# (1) INCLUSION — which waters are part of the cluster model (see _cluster_water_selection):
#   "distance" — waters within R_WATER_SELECTION of the reactive core (DON/TPP/MG)
#   "residues" — waters within R_WATER_SELECTION of ANY cluster residue
WATER_SELECTION_MODE = "distance"
R_WATER_SELECTION = 10  # Ang; radius used by WATER_SELECTION_MODE
# (2) MOBILITY — which included waters may move (see _free_water_resids):
#   "all"      — every water in the cluster is free (default)
#   "none"     — every water is frozen
#   "distance" — waters within R_FREE of the reactive core are free
WATER_FREE_MODE = "all"
# how Cα atoms in the free region are frozen:
#   "terminal" — only free residues at a one-sided boundary with the fixed shell (default)
#   "all"      — every Cα of every free protein residue
CA_FREEZE_MODE = "terminal"
# if set to an int X, keep only the X waters closest to the substrate C2 atom and
# remove all other waters from the system; None keeps every water selected by
# WATER_SELECTION_MODE (the default). Applied once at stage 03 (prep_dmc).
N_CLOSEST_WATERS = None
HEAD_DIR = f"/projects/p30041/gbf4422/5EJ5/metadynamics/" # where the pipeline will be run
MD_HEAD_DIR = "/projects/p30041/gbf4422/5EJ5/MD_Equilibration/DMC/" # where we read the MD structures from for stage 03
SOURCE_PDB = "prod_min_energy_frame_trimmed.pdb" # MD frame stage 03 reads, relative to {MD_HEAD_DIR}{s}/MD/run/
ACTIVE_RESIDUES_FILEPATH = f"/projects/p30041/gbf4422/Generate_QMMM_Geometries/5EJ5/First_Half_Active_Residues/R_Fixed_0{R_FIXED}/DMC_rfixed_{R_FIXED}_rfree_{R_FREE}_active_residues.csv"
# combined active-site H-bond pairs (from analyze_active_site_hbonds.py): any pair
# with >50% occupancy in at least one substrate. When a residue already in the
# cutoff (CLUSTER_RESIDS) H-bonds a partner just outside it, that partner is pulled
# into the cluster so the H-bond is captured whole. See _augment_cluster_with_hbond_partners.
COMBINED_HBOND_CSV = "/projects/p30041/gbf4422/5EJ5/MD_Equilibration/hbond_results/combined_over50_hbond_pairs.csv"
INCLUDE_HBOND_PARTNERS = True   # master toggle for the H-bond-partner augmentation
HBOND_PARTNERS_FREE = True     # False: pulled-in partners join the frozen fixed shell
                                # (in CLUSTER, not FREE); True: also make them active
SUBSTRATES = [6] # donor substrates to run
UMA_DEVICE = "auto" # "cpu", "gpu", or "auto" (uses gpu if CUDA is visible, else cpu)

# ---------------------------------------------------------------------------
# CONSTANTS
# ---------------------------------------------------------------------------
intermediate_resid = 557 # need to specify if there is more than one TPP in the system
Mg_resid = 558 # need to specify if there is more than one MG in the system
reference_sel = f"resname DON or resid {intermediate_resid} or resid {Mg_resid}"
# Orca + UMA paths — cluster-specific
ORCA_PATH = "/gpfs/projects/p30041/gbf4422/packages/orca_6_1_1/orca"
ORCA_MODULE_LOAD = "module load mpi/openmpi-4.1.7-gcc-12.4.0"
UMA_WRAPPER_DIR = "/projects/p30041/gbf4422/packages/ORCA_wrapper_UMA"
UMA_PYTHON = "/projects/p30041/gbf4422/envs/uma-env/bin/python3"
# which driver each job type uses to run the UMA potential
BACKEND = {"opt": "orca", "scan": "ase", "neb": "orca"}
ORCA_NPROCS = "auto"
ORCA_MAXCORE = 3000    # MB per core for Orca jobs
# chemistry constants (shared across stages, from scripts 03–10)
SUBSTRATE = "DON"
DONOR_BASE_CHARGE = -1 # every donor carries a CO2 group
EXTRA_NEG_SUBSTRATES = {"4", "6", "11", "16"}  # carry an additional -1 charge
RESIDUE_CHARGE_DICT = {
    "ARG": 1, "LYS": 1, "HIP": 1, "ASP": -1, "GLU": -1, "MG": 2, "TPP": -3,
}
TS1_CC_END = 1.53   # Angstroms, C–C bond fully formed
TS1_SCAN_O1_HN4A = False # optional second coordinate on the ts1 scan
TS1_O1_HN4A_END = 1.7   # Angstroms, target O1...HN4A distance at scan end
TS2_CC_END = 3.5    # Angstroms, C–C bond broken / CO2 released
PT_OH_END = 1.0    # Angstroms, 06a proton-transfer scan end O1...H distance
PT_SCAN_GLH_N1 = True   # 06a: scan GLH613 HE2 -> INI N1' in lockstep with the N4'-H -> O1 transfer
PT_N1_HE2_END = 1.05    # Angstroms, 06a target N1'...HE2 distance at scan end (N-H bond)
TS2_REVERSE_END = None  # Angstroms, 06e reverse scan end C2-C3 distance; None = int1's own C2-C3
REVERSE2_MIN_MAX_DIST = 2.0  # Angstroms; 06f start = lowest-energy ts2 reverse-scan point with C2-C3 below this
SCAN_STEP = 0.1    # Angstroms per relaxed-scan step (finer = stays in-basin)
N_IMAGES = 18     # moving NEB images between endpoints
NEB_MAX_STEPS = 300
NEB_FMAX = 0.03     # eV/Ang, NEB-only convergence 
NEB_METHOD = "NEB-CI" # or NEB-TS
NEB_MAXITER = None

# --- UMA optimizer settings (conservative: limit basin-hopping on the MLIP PES) ---
FMAX    = 0.02      # eV/Ang optimizer convergence (was 0.02)
FMAX_SCAN = None    # eV/Ang per scan point; None = FMAX
MAXSTEP = 0.05      # Ang, cap on the LBFGS per-iteration displacement (ASE default 0.2)
ALPHA   = 100.0     # LBFGS initial inverse-Hessian curvature (default 70; higher = smaller steps)
# For tighter still: FMAX=0.005, MAXSTEP=0.03
MAX_STEPS_OPT  = 2000   # LBFGS step cap for Ase stationary opts
MAX_STEPS_SCAN = 500    # LBFGS step cap per Ase scan point
UMA_MODEL = "uma-s-1p2" # predictor loaded for the Ase backend
UMA_INFERENCE = "default" # fairchem inference preset for that predictor

# --- prebuilt cluster (the metadynamics build: Enzyme_Metadynamics_Scripts/prep_systems 02/03) ---
# When set (--prebuilt-cluster), stage 03 optimizes that cluster PDB as built instead of cutting one
# from the MD frame. Nothing is frozen; every protein Calpha carries the same two-tier harmonic tether
# the metadynamics driver uses (fragment-end Calpha k_TERMINAL, interior k_INTERIOR), always pulled
# toward its position in the built PDB (copied to {H}/{s}/cluster_reference.pdb), in every stage.
PREBUILT_CLUSTER = None
CA_TETHER_K_TERMINAL = 10.0   # kcal/mol/A^2; prep_systems CA_RESTRAINT_K_TERMINAL
CA_TETHER_K_INTERIOR = 2.0    # kcal/mol/A^2; prep_systems CA_RESTRAINT_K_INTERIOR
TETHER_REFERENCE = None       # {H}/{s}/cluster_reference.pdb, set per substrate in run_pipeline
ION_CHARGE_DICT = {"NA": 1, "CL": -1}   # counterions the metadynamics build adds

# load the residue sets once. CLUSTER_RESIDS build the QM region; FREE_RESIDS are allowed to
# move; FIXED_RESIDS (the rest of the shell) are frozen in every stationary optimization.
def _load_residue_sets():
    csv_data = {}
    with open(ACTIVE_RESIDUES_FILEPATH, newline="") as f:
        for row in csv.reader(f):
            if row:
                csv_data[row[0]] = [int(x) for x in row[1:]]
    return csv_data["CLUSTER RESIDUES"], csv_data["FREE RESIDUES"]


def _augment_cluster_with_hbond_partners(cluster_resids, free_resids):
    """Pull H-bond partners of cutoff residues into the cluster.

    Reads COMBINED_HBOND_CSV (produced by analyze_active_site_hbonds.py: every
    protein-protein residue pair with >50% H-bond occupancy in at least one
    substrate). For each pair where exactly ONE residue is already in
    ``cluster_resids`` (the R_FIXED cutoff set) and the other is not, the outside
    partner is added to the cluster so the H-bond is represented whole. A single
    pass over the original cluster membership — added residues do not recursively
    pull in their own partners.

    Added residues join CLUSTER only (hence the frozen fixed shell) unless
    HBOND_PARTNERS_FREE, in which case they are also added to FREE (active).
    Returns (cluster_resids, free_resids, added) where ``added`` maps each added
    resid -> (label, in-cluster partner resid, partner label, max_occupancy_pct).
    Prints exactly which residues were pulled in.
    """
    if not INCLUDE_HBOND_PARTNERS:
        return list(cluster_resids), list(free_resids), {}
    if not os.path.exists(COMBINED_HBOND_CSV):
        raise FileNotFoundError(
            f"combined H-bond CSV not found: {COMBINED_HBOND_CSV}\n"
            f"Generate it with analyze_active_site_hbonds.py or set "
            f"INCLUDE_HBOND_PARTNERS = False.")

    cluster = set(int(r) for r in cluster_resids)
    added = {}
    with open(COMBINED_HBOND_CSV, newline="") as f:
        for row in csv.DictReader(f):
            ra, rb = int(row["resid_A"]), int(row["resid_B"])
            la, lb = row["resA"], row["resB"]
            occ = row.get("max_occupancy_pct", "")
            a_in, b_in = ra in cluster, rb in cluster
            if a_in and not b_in:
                added.setdefault(rb, (lb, ra, la, occ))
            elif b_in and not a_in:
                added.setdefault(ra, (la, rb, lb, occ))

    if added:
        print(f"[hbond] pulled {len(added)} residue(s) into the cluster via "
              f"combined H-bond CSV ({os.path.basename(COMBINED_HBOND_CSV)}):")
        for rid in sorted(added):
            label, _pid, plabel, occ = added[rid]
            print(f"  + {label} (resid {rid}) — H-bonds {plabel}, max occ {occ}%")
    else:
        print("[hbond] no out-of-cutoff H-bond partners to pull into the cluster.")

    new_cluster = sorted(cluster | set(added))
    if HBOND_PARTNERS_FREE:
        new_free = sorted(set(int(r) for r in free_resids) | set(added))
    else:
        new_free = list(free_resids)
    return new_cluster, new_free, added


CLUSTER_RESIDS, FREE_RESIDS = _load_residue_sets()
CLUSTER_RESIDS, FREE_RESIDS, HBOND_ADDED_RESIDS = _augment_cluster_with_hbond_partners(
    CLUSTER_RESIDS, FREE_RESIDS)
FIXED_RESIDS = sorted(set(CLUSTER_RESIDS) - set(FREE_RESIDS))


# ---------------------------------------------------------------------------
# a single stage's calc, ready to run in-process
# ---------------------------------------------------------------------------
@dataclass
class CalcSpec:
    kind: str            # "opt"|"scan"|"neb"|"orca_opt"|"orca_scan"|"orca_neb"
                          # — selects the RUNNERS entry to run this calc
    output_dir: str      # dir the calc runs in / writes into
    output_file: str     # absolute path expected once the calc succeeds
    kwargs: dict = field(default_factory=dict)  # run_ase_uma_<kind> arguments


def _frozen_ca_indices(universe):
    """0-based indices of the free-region Cα atoms to freeze, per ``CA_FREEZE_MODE``:

        "terminal" — only free residues at a one-sided boundary with the fixed shell,
                     anchoring the dangling ends of the free region (the default)
        "all"      — every Cα of every free protein residue, pinning the whole backbone

    In both modes the empty-selection case is guarded: with no residues to freeze the
    join would yield the malformed selection "protein and name CA and resid "
    (MDAnalysis reads the missing value as 'None' and raises a SelectionError). For
    "terminal" this is reachable when the free region is fully interior/contiguous so no
    free residue sits at a one-sided boundary; for "all" when no free protein residue is
    present in the frame.
    """
    protein_resids = set(int(r) for r in universe.select_atoms("protein").residues.resids)
    free_in_frame = protein_resids & set(FREE_RESIDS)
    if CA_FREEZE_MODE == "terminal":
        resids = [r for r in free_in_frame
                  if (r - 1) not in protein_resids or (r + 1) not in protein_resids]
    elif CA_FREEZE_MODE == "all":
        resids = sorted(free_in_frame)
    else:
        raise ValueError(
            f"unknown CA_FREEZE_MODE {CA_FREEZE_MODE!r} — expected 'terminal' or 'all'")

    if not resids:
        return []
    ca = universe.select_atoms(
        "protein and name CA and resid " + " ".join(str(r) for r in resids))
    return [int(a.index) for a in ca]


def _ca_tethers(structure_path):
    """Two-tier Calpha tethers for a stage's input structure (prebuilt-cluster mode only):
    [(index, k kcal/mol/A^2, reference position), ...] with indices in this structure's atom
    order (mda.Merge reorders atoms between stages) and positions from TETHER_REFERENCE, matched
    by resid. A Calpha whose resid lacks a sequence neighbour in the cluster is a fragment end
    (k_TERMINAL), as in prep_systems' _restrained_ca_indices; every other one is interior."""
    u = mda.Universe(structure_path)
    ref = mda.Universe(TETHER_REFERENCE)
    ref_pos = {int(a.resid): a.position.copy() for a in ref.select_atoms("protein and name CA")}
    ca = u.select_atoms("protein and name CA")
    resids = set(int(r) for r in ca.resids)
    tethers = []
    for a in ca:
        r = int(a.resid)
        terminal = (r - 1) not in resids or (r + 1) not in resids
        k = CA_TETHER_K_TERMINAL if terminal else CA_TETHER_K_INTERIOR
        tethers.append((int(a.index), k, [float(x) for x in ref_pos[r]]))
    n_term = sum(1 for _, k, _ in tethers if k == CA_TETHER_K_TERMINAL)
    print(f"[tether] {len(tethers)} Calpha: {n_term} x k {CA_TETHER_K_TERMINAL:g}, "
          f"{len(tethers) - n_term} x k {CA_TETHER_K_INTERIOR:g} kcal/mol/A^2 "
          f"-> {os.path.basename(TETHER_REFERENCE)}")
    return tethers


def _cluster_water_selection():
    """MDAnalysis selection for which waters are INCLUDED in the cluster model, per
    ``WATER_SELECTION_MODE`` (radius ``R_WATER_SELECTION``):

        "distance" — waters within R_WATER_SELECTION of the reactive core
                     (reference_sel = DON/TPP/MG)
        "residues" — waters within R_WATER_SELECTION of ANY cluster residue. The
                     reactive core is itself in CLUSTER_RESIDS, so it is covered too.

    Used only at stage 03 (prep_dmc), where the waters are pulled into the cluster once;
    later stages inherit that set. Independent of mobility (WATER_FREE_MODE) — an
    included water may still be frozen.
    """
    if WATER_SELECTION_MODE == "distance":
        return f"resname WAT and byres (around {R_WATER_SELECTION} ({reference_sel}))"
    elif WATER_SELECTION_MODE == "residues":
        cluster_ids = " ".join(str(r) for r in CLUSTER_RESIDS)
        return (f"resname WAT and byres (around {R_WATER_SELECTION} "
                f"(resid {cluster_ids} and not resname WAT))")
    raise ValueError(
        f"unknown WATER_SELECTION_MODE {WATER_SELECTION_MODE!r} — "
        f"expected 'distance' or 'residues'")


def _free_water_resids(universe, working_dir, build=False):
    """Resids of the waters allowed to move, defined ONCE and reused unchanged by every
    later stage so the active region is stage-invariant.

    Which waters are free is set by ``WATER_FREE_MODE`` (independent of which waters are
    *included* in the cluster — that is WATER_SELECTION_MODE, see _cluster_water_selection):
        "all"      — every water in the cluster is free (the default)
        "none"     — no water (returns an empty list -> every water frozen)
        "distance" — cluster waters within R_FREE of the reactive core are free

    The set is computed from the *stage-03* reference geometry — at stage 03
    (prep_dmc, the first stationary stage), which passes ``build=True`` — and persisted to
    ``{working_dir}free_water_resids.dat``. Every later stage loads it verbatim
    (``build=False``) and **raises if the file is missing** rather than regenerating it,
    so the free/frozen water partition can never silently drift between stages. Water
    resids are stable across mda.Merge (only atom ordering changes), so pinning the free
    waters by resid keeps the partition identical across stages — unlike a per-structure
    distance query, which drifts as waters move in and out of the R_FREE shell.

    Stage 03 always (re)builds and overwrites the file so that rerunning it picks up a
    changed geometry or a changed WATER_FREE_MODE / R_FREE; only the later
    (``build=False``) stages read the cache. Checking the cache *before* ``build`` would
    make stage 03 silently reuse a stale list and ignore those parameters on a rerun.

    The reactive core is referenced as ``not protein and not resname WAT`` so the build
    is stage-agnostic (DON+TPP+MG at stage 03, INI/INO/INH+MG after the merges).
    """
    path = os.path.join(working_dir, "free_water_resids.dat")
    if not build:
        if os.path.exists(path):
            with open(path) as f:
                return [int(x) for x in f.read().split()]
        raise FileNotFoundError(
            f"canonical free-water list not found: {path}\n"
            f"It is built once at stage 03 (prep_dmc); run stage 03 for this "
            f"substrate/head-dir before any later stage.")
    if WATER_FREE_MODE == "none":
        free_wat = universe.atoms[0:0]
    elif WATER_FREE_MODE == "all":
        free_wat = universe.select_atoms("resname WAT")
    elif WATER_FREE_MODE == "distance":
        free_wat = universe.select_atoms(
            f"resname WAT and (byres (around {R_FREE} (not protein and not resname WAT)))")
    else:
        raise ValueError(
            f"unknown WATER_FREE_MODE {WATER_FREE_MODE!r} — "
            f"expected 'all', 'none', or 'distance'")
    resids = sorted(set(int(r) for r in free_wat.residues.resids))
    os.makedirs(working_dir, exist_ok=True)
    with open(path, "w") as f:
        f.write(" ".join(str(r) for r in resids) + "\n")
    print(f"[free-water] built canonical free-water set (mode={WATER_FREE_MODE!r}, "
          f"{len(resids)} waters) -> {path}")
    return resids


def _fixed_shell_indices(universe, working_dir, build_free_waters=False):
    """0-based atom indices frozen in every stationary optimization.

    Under the fixed-shell / free-region scheme this is: every atom of the protein
    residues in the fixed shell (CLUSTER minus FREE), plus whichever of the waters
    pulled into the cluster (prep_dmc pulls in the waters selected by
    WATER_SELECTION_MODE / R_WATER_SELECTION — see _cluster_water_selection) are not in
    the canonical free-water set, plus
    the free-region CA atoms selected by CA_FREEZE_MODE (see _frozen_ca_indices):
    either the CA of FREE residues at a one-sided boundary with the fixed shell, or
    every CA of every FREE residue. Recomputed per stage because mda.Merge reorders
    atoms between stages; protein resids are stable and the free waters are pinned by a
    persisted resid list (see _free_water_resids), so the free/frozen partition stays
    consistent across stages.

    The ``protein and`` filter guarantees the reactive core is never frozen even if a
    core resid slips into FIXED_RESIDS.

    A prebuilt (metadynamics-built) cluster freezes nothing: its Calpha are tethered instead
    (_ca_tethers).
    """
    if PREBUILT_CLUSTER:
        return []
    # guard the empty case: with no fixed residues the join would yield the malformed
    # selection "protein and resid " (a parse error). Reachable when R_FIXED and R_FREE
    # pick the same residue set, so CLUSTER - FREE is empty.
    fixed_prot = universe.atoms[0:0]
    if FIXED_RESIDS:
        fixed_prot = universe.select_atoms(
            "protein and resid " + " ".join(str(r) for r in FIXED_RESIDS))
    # waters not in the canonical free-water set are frozen; the empty free list guard
    # avoids the malformed "resname WAT and not resid " selection.
    free_wat_resids = _free_water_resids(universe, working_dir, build=build_free_waters)
    if free_wat_resids:
        frozen_wat = universe.select_atoms(
            "resname WAT and not resid " + " ".join(str(r) for r in free_wat_resids))
    else:
        frozen_wat = universe.select_atoms("resname WAT")
    frozen_ca = _frozen_ca_indices(universe)
    return sorted(set(int(a.index) for a in (fixed_prot + frozen_wat)) | set(frozen_ca))


def _write_active_region(universe, frozen_indices, output_dir, label):
    """Write just the active (free) region of `universe` to active_region.pdb in
    output_dir and print an active/frozen/total atom count, so the moving region of
    each stage can be inspected at a glance. The active set is the complement of
    frozen_indices — the same partition the ORCA fragment-freeze inputs use (fragment 1
    = active, fragment 2 = frozen), so this PDB shows exactly what fragment 1 contains.
    """
    n_total = len(universe.atoms)
    active = sorted(set(range(n_total)) - set(int(i) for i in frozen_indices))
    universe.atoms[active].write(os.path.join(output_dir, "active_region.pdb"))
    print(f"[{label}] active={len(active)} frozen={n_total - len(active)} "
          f"total={n_total} -> {output_dir}active_region.pdb")


def _mg_ini_hybrid_hess(universe):
    """Hybrid_Hess atom spec for an Orca NEB's %Geom block: the catalytic
    Mg2+ plus the full span of the INI intermediate/substrate residue —
    matches the manually-built precedent at .../5EJ5/distance_sensitivity/
    04/6/02_ts1/neb/neb1_neb.inp (Mg index + one contiguous INI range).
    """
    mg_index = int(universe.select_atoms("resname MG").atoms[0].index)
    ini_indices = universe.select_atoms("resname INI").indices
    return [mg_index, (int(ini_indices.min()), int(ini_indices.max()))]


def _ini_ts_mode_bond(universe, key1, key2):
    """Global atom indices of an INI-residue bond (by get_ini_indexes key,
    e.g. "C1"/"C2") for use as an Orca NEB's TS_Mode. `universe` must be a
    geometry where that bond is actually formed at bond-length distance
    (get_ini_indexes locates atoms by measured distance), e.g. the ts1 NEB's
    product (Int1, where the new C-C bond is formed) or the ts2 NEB's
    reactant (Int1, where the to-be-broken C-C bond is still intact).
    """
    ini_u = universe.select_atoms("resname INI")
    ini_indexes = get_ini_indexes(ini_u)
    return (int(ini_u.atoms[ini_indexes[key1]].index),
           int(ini_u.atoms[ini_indexes[key2]].index))


def _orca_nprocs():
    """Resolve ORCA_NPROCS ("auto" or an explicit int) to a core count.

    Always caps at _available_cpus(): a GPU allocation can have as few as 1
    CPU task (see submit_first_half_gpu.sh's --ntasks-per-node=1), so a fixed
    "GPU runs get N cores" guess risks the same oversubscription this was
    meant to avoid on CPU runs.
    """
    if ORCA_NPROCS != "auto":
        return min(ORCA_NPROCS, _available_cpus())
    return _available_cpus()


# ---------------------------------------------------------------------------
# per-job-type Ase/Orca dispatch — each prep_* stage calls one of these
# instead of write_ase_uma_record/write_orca_uma_* directly, so BACKEND[...] is
# the single place that decides which driver runs the UMA potential
# ---------------------------------------------------------------------------
def _write_ase_record(kind, output_dir, job_name, run_kwargs):
    """Render UMA_{Opt,Scan,NEB}.py for an Ase stage from the very kwargs the
    in-process runner gets (called after tethers are added), so the script in the
    stage dir reproduces the run — see utils.write_ase_uma_record."""
    write_ase_uma_record(kind, output_dir=output_dir, device=UMA_DEVICE,
                         job_name=job_name, model=UMA_MODEL,
                         inference_settings=UMA_INFERENCE, **run_kwargs)


def _do_opt(output_dir, frozen_atoms, charge, mult, input_structure,
           output_structure, job_name, label):
    if BACKEND["opt"] == "orca":
        run_kwargs = dict(frozen_atoms=frozen_atoms, charge=charge, mult=mult,
                          input_structure=input_structure,
                          output_structure=output_structure, label=label,
                          nprocs=_orca_nprocs(), maxcore=ORCA_MAXCORE,
                          orca_path=ORCA_PATH, orca_module_load=ORCA_MODULE_LOAD)
        write_orca_uma_opt(output_dir=output_dir, device=UMA_DEVICE,
                           job_name=job_name, uma_wrapper_dir=UMA_WRAPPER_DIR,
                           uma_python=UMA_PYTHON, **run_kwargs)
        kind = "orca_opt"
    else:
        run_kwargs = dict(frozen_atoms=frozen_atoms, charge=charge, mult=mult,
                          input_structure=input_structure,
                          output_structure=output_structure,
                          fmax=FMAX, maxstep=MAXSTEP, alpha=ALPHA,
                          max_steps=MAX_STEPS_OPT)
        if PREBUILT_CLUSTER:
            run_kwargs["tethers"] = _ca_tethers(os.path.join(output_dir, input_structure))
        _write_ase_record("opt", output_dir, job_name, run_kwargs)
        kind = "opt"
    return CalcSpec(kind, output_dir,
                    os.path.join(output_dir, output_structure), run_kwargs)


def _do_scan(output_dir, atom1, atom2, r_start, r_end, n_points, frozen_atoms,
            charge, mult, input_structure, output_structure, job_name, label,
            atom3=None, atom4=None, r_start2=None, r_end2=None,
            angle_atoms=None, angle_start=None, angle_end=None,
            angle_target_dist=None):
    """angle_start is only used by the Orca path (its Scan block needs an
    explicit start value baked into the .inp); the Ase path measures its own
    starting angle at run time (see run_ase_uma_scan's angle_target_dist).

    atom3/atom4/r_start2/r_end2 : optional second bond scanned in lockstep
    with atom1/atom2 (all four must be given together) — see
    run_ase_uma_scan / write_orca_uma_scan.
    """
    if BACKEND["scan"] == "orca":
        run_kwargs = dict(atom1=atom1, atom2=atom2, r_start=r_start, r_end=r_end,
                          n_points=n_points, frozen_atoms=frozen_atoms,
                          charge=charge, mult=mult, input_structure=input_structure,
                          output_structure=output_structure, label=label,
                          atom3=atom3, atom4=atom4, r_start2=r_start2, r_end2=r_end2,
                          angle_atoms=angle_atoms,
                          angle_start=angle_start, angle_end=angle_end,
                          nprocs=_orca_nprocs(), maxcore=ORCA_MAXCORE,
                          orca_path=ORCA_PATH, orca_module_load=ORCA_MODULE_LOAD)
        write_orca_uma_scan(output_dir=output_dir, device=UMA_DEVICE,
                            job_name=job_name, uma_wrapper_dir=UMA_WRAPPER_DIR,
                            uma_python=UMA_PYTHON, **run_kwargs)
        kind = "orca_scan"
    else:
        run_kwargs = dict(atom1=atom1, atom2=atom2, r_start=r_start, r_end=r_end,
                          n_points=n_points, frozen_atoms=frozen_atoms,
                          charge=charge, mult=mult, input_structure=input_structure,
                          output_structure=output_structure,
                          atom3=atom3, atom4=atom4, r_start2=r_start2, r_end2=r_end2,
                          angle_atoms=angle_atoms,
                          angle_end=angle_end, angle_target_dist=angle_target_dist,
                          fmax=FMAX if FMAX_SCAN is None else FMAX_SCAN,
                          maxstep=MAXSTEP, alpha=ALPHA, max_steps=MAX_STEPS_SCAN)
        if PREBUILT_CLUSTER:
            run_kwargs["tethers"] = _ca_tethers(os.path.join(output_dir, input_structure))
        _write_ase_record("scan", output_dir, job_name, run_kwargs)
        kind = "scan"
    return CalcSpec(kind, output_dir,
                    os.path.join(output_dir, output_structure), run_kwargs)


def _do_neb(output_dir, initial_structure, final_structure, frozen_atoms,
           charge, mult, output_structure, job_name, label,
           hybrid_hess_atoms=None, ts_mode_bond=None, ts_guess_structure=None,
           neb_method=NEB_METHOD):
    """hybrid_hess_atoms/ts_mode_bond/ts_guess_structure/neb_method are
    Orca-only (baked into the .inp at write time, see write_orca_uma_neb) —
    the Ase NEB has no Hessian/mode/TS-guess concept to steer, and is always
    climbing-image regardless of neb_method (see ase_uma_neb.py's CLIMB).
    """
    if BACKEND["neb"] == "orca":
        run_kwargs = dict(initial_structure=initial_structure,
                          final_structure=final_structure,
                          frozen_atoms=frozen_atoms, charge=charge, mult=mult,
                          output_structure=output_structure, label=label,
                          nprocs=_orca_nprocs(), maxcore=ORCA_MAXCORE,
                          orca_path=ORCA_PATH, orca_module_load=ORCA_MODULE_LOAD,
                          neb_method=neb_method)
        write_orca_uma_neb(output_dir=output_dir, device=UMA_DEVICE,
                           job_name=job_name, uma_wrapper_dir=UMA_WRAPPER_DIR,
                           uma_python=UMA_PYTHON,
                           hybrid_hess_atoms=hybrid_hess_atoms,
                           ts_mode_bond=ts_mode_bond,
                           ts_structure=ts_guess_structure,
                           n_images=N_IMAGES, neb_maxiter=NEB_MAXITER,
                           **run_kwargs)
        kind = "orca_neb"
    else:
        run_kwargs = dict(initial_structure=initial_structure,
                          final_structure=final_structure,
                          frozen_atoms=frozen_atoms, charge=charge, mult=mult,
                          output_structure=output_structure,
                          n_images=N_IMAGES if N_IMAGES is not None else 8,
                          fmax=NEB_FMAX, max_steps=NEB_MAX_STEPS)
        if PREBUILT_CLUSTER:
            run_kwargs["tethers"] = _ca_tethers(os.path.join(output_dir, initial_structure))
        _write_ase_record("neb", output_dir, job_name, run_kwargs)
        kind = "neb"
    return CalcSpec(kind, output_dir,
                    os.path.join(output_dir, output_structure), run_kwargs)


# ---------------------------------------------------------------------------
# lowest-energy endpoint selection (forward / reverse / forward scans give several
# candidate reactants and products; the NEBs and step 2 use the lowest of each)
# ---------------------------------------------------------------------------
FMAX_WARN = 0.005   # eV/Ang; a chosen candidate above this is flagged as possibly unconverged


HARTREE_TO_EV = 27.211386245988


def _final_opt_energy(opt_dir):
    """(energy eV, fmax eV/Ang or None) for a completed stationary opt, or None.

    Ase backend: the last LBFGS line of {opt_dir}/opt.log, which carries both the
    energy (eV) and fmax. Orca backend: run_orca_uma_opt writes no opt.log, so the
    energy is read from the "... E <hartree>" comment on line 2 of {label}_opt.xyz
    and converted to eV; fmax is None there (Orca reports gradients in Eh/Bohr, not
    an Ase fmax). Without this fallback every Orca-backend candidate returns None
    and _pick_lowest silently degrades to "first existing candidate".
    """
    path = os.path.join(opt_dir, "opt.log")
    if os.path.exists(path):
        last = None
        with open(path) as f:
            for line in f:
                if line.startswith("LBFGS"):
                    last = line.split()
        if last is not None and len(last) >= 5:
            return float(last[3]), float(last[4])

    import glob
    for xyz in sorted(glob.glob(os.path.join(opt_dir, "*_opt.xyz"))):
        with open(xyz) as f:
            f.readline()                      # atom count
            comment = f.readline().split()
        # "Coordinates from ORCA-job <label>_opt E -24248.893611913878"
        if len(comment) >= 2 and comment[-2] == "E":
            return float(comment[-1]) * HARTREE_TO_EV, None
    return None


def _pick_lowest(candidates, what, log_path=None):
    """candidates: [(label, opt_dir, pdb_path)]. Returns (label, opt_dir, pdb_path) of the
    lowest-energy candidate whose pdb exists (energies from each opt_dir's opt.log); prints
    the table and appends it to log_path. Candidates without an energy are only used when
    none has one (first existing)."""
    rows = []
    for label, d, pdb in candidates:
        if os.path.exists(pdb):
            rows.append((label, d, pdb, _final_opt_energy(d)))
    if not rows:
        raise FileNotFoundError(f"no {what} candidate found among "
                                f"{[c[2] for c in candidates]}")
    with_e = [r for r in rows if r[3] is not None]
    best = min(with_e, key=lambda r: r[3][0]) if with_e else rows[0]
    lines = [f"[lowest {what}]"]
    for label, d, pdb, ef in rows:
        if ef is None:
            lines.append(f"    {label:<16} no opt.log / *_opt.xyz energy")
        else:
            rel = (ef[0] - best[3][0]) * 23.0605 if best[3] else float("nan")
            # fmax is None on the Orca backend (no Ase fmax is reported there)
            flag = "  <-- fmax above tolerance" if (ef[1] is not None and ef[1] > FMAX_WARN) else ""
            fmax_txt = "n/a" if ef[1] is None else f"{ef[1]:.4f}"
            lines.append(f"    {label:<16} E={ef[0]:.6f} eV  dE={rel:7.2f} kcal/mol  fmax={fmax_txt}{flag}"
                         f"{'   [chosen]' if label == best[0] else ''}")
    text = "\n".join(lines)
    print(text, flush=True)
    if log_path:
        with open(log_path, "a") as f:
            f.write(text + "\n")
    return best[0], best[1], best[2]


def _select_int1(working_dir):
    """Directory (with a trailing /) of the lowest-energy int1: 03_int1/01_initial_opt or, when stage 05f has
    run, 03_int1/02_opt_from_secondary_fwd_scan. Step 2 and the ts1 NEB product both use it."""
    cands = [("01_initial_opt", f"{working_dir}03_int1/01_initial_opt/", f"{working_dir}03_int1/01_initial_opt/int1.final.pdb"),
             ("02_opt_from_secondary_fwd_scan", f"{working_dir}03_int1/02_opt_from_secondary_fwd_scan/", f"{working_dir}03_int1/02_opt_from_secondary_fwd_scan/int1.final.pdb")]
    return _pick_lowest(cands, "int1")[1]


# ts2 branches under 04_ts2/: "alkoxide" decarboxylates the alkoxide int1 directly;
# "alcohol" first moves an H from the TPP N4' amino group onto the alkoxide O1
# (06a / 06a2) and then repeats the same ts2 steps from that alcohol "int1".
TS2_DIRS = {
    "alkoxide": dict(fwd="01_fwd_scan", endpt="02_end_point_opt", rvrs="03_rvrs_scan",
                     rmin="04_opt_from_rvrs_scan", fwd2="05_secondary_fwd_scan",
                     endpt2="06_secondary_end_point_opt"),
    "alcohol": dict(pt_scan="01_proton_transfer_scan", pt_opt="02_proton_transfer_opt",
                    fwd="03_fwd_scan", endpt="04_end_point_opt", rvrs="05_rvrs_scan",
                    rmin="06_opt_from_rvrs_scan", fwd2="07_secondary_fwd_scan",
                    endpt2="08_secondary_end_point_opt"),
}


def _ts2_dir(working_dir, branch, key):
    return f"{working_dir}04_ts2/{branch}/{TS2_DIRS[branch][key]}/"


def _ts2_int1_dir(working_dir, branch):
    """Directory holding the branch's int1.final.pdb + UMA_Opt.py record."""
    if branch == "alcohol":
        return _ts2_dir(working_dir, "alcohol", "pt_opt")
    return _select_int1(working_dir)


def _ts2_index_pdb(working_dir, branch, default_pdb):
    """PDB used to locate the INI atoms by get_ini_indexes. The alcohol branch always
    uses the alkoxide int1 (its C-O bond is the one get_ini_indexes' distance
    thresholds expect); atom order is identical, so indices carry over directly."""
    if branch == "alcohol":
        return f"{_select_int1(working_dir)}int1.final.pdb"
    return default_pdb


# ---------------------------------------------------------------------------
# STAGE 03 — DMC stationary opt from the MD frame
# ---------------------------------------------------------------------------
def prep_dmc(substrate):
    intermediate = "TPP"
    md_dir = f"{MD_HEAD_DIR}{substrate}/MD/run/"
    output_dir = f"{HEAD_DIR}{substrate}/01_DMC/01_initial_opt/"

    if PREBUILT_CLUSTER:
        return _prep_prebuilt_dmc(substrate, output_dir)

    trimmed_complex = mda.Universe(f"{md_dir}{SOURCE_PDB}")

    # per-substrate net charge of the donor (fresh dict copy so it isn't mutated
    # across substrates)
    charge_dict = dict(RESIDUE_CHARGE_DICT)
    additional_charge = -1 if substrate in EXTRA_NEG_SUBSTRATES else 0
    charge_dict[SUBSTRATE] = DONOR_BASE_CHARGE + additional_charge

    # the QM region is the whole CLUSTER set from the CSV (built in stage 02) plus the
    # cofactors and the waters chosen by WATER_SELECTION_MODE / R_WATER_SELECTION
    # (see _cluster_water_selection). Which of those waters are frozen vs. mobile is a
    # separate control (WATER_FREE_MODE); _fixed_shell_indices freezes the frozen ones.
    protein_substrate_cofactors_sel = "resid " + " ".join(str(r) for r in CLUSTER_RESIDS)
    if N_CLOSEST_WATERS is None:
        water_sel = _cluster_water_selection()
    else:
        # keep only the N_CLOSEST_WATERS waters nearest the substrate C2 atom (the donor
        # carbonyl carbon of the reactive C-C bond); every other water is dropped. C2 is
        # located the same way prep_ts1_scan does (get_substrate_aka_indexes).
        don_u = trimmed_complex.select_atoms(f"resname {SUBSTRATE}")
        c2_pos = don_u[get_substrate_aka_indexes(don_u)["C2"]].position
        water_res = trimmed_complex.select_atoms("resname WAT").residues
        ranked = sorted(
            water_res,
            key=lambda res: np.linalg.norm(res.atoms.positions - c2_pos, axis=1).min())
        keep_resids = sorted(int(res.resid) for res in ranked[:N_CLOSEST_WATERS])
        print(f"[n-closest-waters] keeping {len(keep_resids)}/{len(water_res)} waters "
              f"closest to substrate C2 (requested {N_CLOSEST_WATERS})")
        # guard the empty case (X=0 or no waters): the malformed "resname WAT and resid "
        # selection raises a SelectionError, so match nothing explicitly instead.
        water_sel = ("resname WAT and resid " + " ".join(str(r) for r in keep_resids)
                     if keep_resids else "resname WAT and not resname WAT")
    cluster_universe = trimmed_complex.select_atoms(
        f"({protein_substrate_cofactors_sel}) or ({water_sel})")

    total_qm_charge = sum(charge_dict.get(res.resname, 0)
                          for res in cluster_universe.residues)

    write_universe(f"{output_dir}initial_cluster.pdb", cluster_universe)
    edit_protein_files(f"{output_dir}initial_cluster.pdb",
                       extra_resnames=[intermediate, "MG"])
    cluster_universe = mda.Universe(f"{output_dir}initial_cluster.pdb")

    # cap terminal backbone N/C, then re-annotate TER records
    protonated_universe = add_backbone_terminal_caps(universe=cluster_universe)
    write_universe(f"{output_dir}protonated_cluster.pdb", protonated_universe)
    edit_protein_files(f"{output_dir}protonated_cluster.pdb",
                       extra_resnames=[intermediate, "MG"])

    final_cluster_universe = mda.Universe(f"{output_dir}protonated_cluster.pdb")
    frozen_indices = _fixed_shell_indices(final_cluster_universe, f"{HEAD_DIR}{substrate}/",
                                          build_free_waters=True)
    _write_active_region(final_cluster_universe, frozen_indices, output_dir, "dmc")

    return _do_opt(output_dir=output_dir, frozen_atoms=frozen_indices,
                   charge=total_qm_charge, mult=1,
                   input_structure="protonated_cluster.pdb",
                   output_structure="DMC.final.pdb", job_name=f"DMC-{substrate}",
                   label="dmc")


def _prep_prebuilt_dmc(substrate, output_dir):
    """Stage 03 on a metadynamics-built cluster (PREBUILT_CLUSTER, from prep_systems 02/03):
    no cutting or capping here, the PDB is optimized as built. It is copied to
    {H}/{s}/cluster_reference.pdb, the fixed Calpha tether reference for every stage. The charge
    counts the counterions too, so it matches 03's run charge."""
    import shutil
    os.makedirs(output_dir, exist_ok=True)
    shutil.copy(PREBUILT_CLUSTER, TETHER_REFERENCE)
    shutil.copy(PREBUILT_CLUSTER, os.path.join(output_dir, "protonated_cluster.pdb"))
    cluster_u = mda.Universe(os.path.join(output_dir, "protonated_cluster.pdb"))

    charge_dict = dict(RESIDUE_CHARGE_DICT, **ION_CHARGE_DICT)
    additional_charge = -1 if substrate in EXTRA_NEG_SUBSTRATES else 0
    charge_dict[SUBSTRATE] = DONOR_BASE_CHARGE + additional_charge
    total_charge = sum(charge_dict.get(res.resname, 0) for res in cluster_u.residues)
    print(f"[prebuilt] {PREBUILT_CLUSTER}: {cluster_u.atoms.n_atoms} atoms, "
          f"{cluster_u.select_atoms('resname WAT').n_residues} waters, "
          f"{cluster_u.select_atoms('resname NA CL').n_atoms} ions, charge {total_charge}")

    frozen_indices = _fixed_shell_indices(cluster_u, f"{HEAD_DIR}{substrate}/")
    _write_active_region(cluster_u, frozen_indices, output_dir, "dmc")
    return _do_opt(output_dir=output_dir, frozen_atoms=frozen_indices,
                   charge=total_charge, mult=1,
                   input_structure="protonated_cluster.pdb",
                   output_structure="DMC.final.pdb", job_name=f"DMC-{substrate}",
                   label="dmc")


# ---------------------------------------------------------------------------
# STAGE 04 — ts1 relaxed scan (C–C bond formation) from the DMC opt
# ---------------------------------------------------------------------------
def prep_ts1_scan(substrate, input_dir=None, output_dir=None):
    import shutil
    intermediate = "TPP"
    rxn_dir = f"{HEAD_DIR}{substrate}/"
    input_dir = input_dir or f"{rxn_dir}01_DMC/01_initial_opt/"
    output_dir = output_dir or f"{rxn_dir}02_ts1/01_fwd_scan/"
    os.makedirs(output_dir, exist_ok=True)

    dmc_file = f"{input_dir}DMC.final.pdb"
    if not os.path.exists(dmc_file):
        raise FileNotFoundError(f"{dmc_file} not found — run the DMC opt (03) first")
    dmc_u = mda.Universe(dmc_file)

    # primary TPP: C1 forms the new C–C bond
    tpp_resnum = dmc_u.select_atoms("resname " + intermediate).residues[0].resnum
    tpp_u = dmc_u.select_atoms(f"resnum {tpp_resnum}")
    tpp_indexes = get_ThDP_indexes(tpp_u)
    tpp_c_index = tpp_u[tpp_indexes["C1"]].index
    tpp_c_position = tpp_u[tpp_indexes["C1"]].position

    # donor C2 is the other end of the forming bond
    don_u = dmc_u.select_atoms("resname DON")
    don_indexes = get_substrate_aka_indexes(don_u)
    donor_c_index = don_u[don_indexes["C2"]].index
    donor_c_position = don_u[don_indexes["C2"]].position

    c_c_distance = round(np.linalg.norm(donor_c_position - tpp_c_position), 3)
    num_steps = int((c_c_distance - TS1_CC_END) / SCAN_STEP) + 1

    # optional second lockstep coordinate: donor carbonyl O1 -> TPP HN4A
    second_bond_kwargs = {}
    if TS1_SCAN_O1_HN4A:
        o1_index = don_u[don_indexes["O1"]].index
        o1_position = don_u[don_indexes["O1"]].position
        hn4a_atoms = tpp_u.select_atoms("name HN4A")
        if len(hn4a_atoms) != 1:
            raise ValueError(
                f"expected exactly 1 HN4A atom on TPP resnum {tpp_resnum}, "
                f"found {len(hn4a_atoms)}")
        hn4a_index = hn4a_atoms[0].index
        hn4a_position = hn4a_atoms[0].position
        o1_hn4a_distance = round(np.linalg.norm(o1_position - hn4a_position), 3)
        second_bond_kwargs = dict(atom3=o1_index, atom4=hn4a_index,
                                  r_start2=o1_hn4a_distance, r_end2=TS1_O1_HN4A_END)

    # reuse frozen atoms + charge/mult from the DMC opt
    opt_params = read_uma_opt_params(input_dir)
    _write_active_region(dmc_u, opt_params["frozen_atoms"], output_dir, "ts1_scan")

    # bring the optimized geometry into the scan dir; ASE reads it there
    shutil.copy(dmc_file, os.path.join(output_dir, "DMC.final.pdb"))

    return _do_scan(output_dir=output_dir, atom1=donor_c_index, atom2=tpp_c_index,
                    r_start=c_c_distance, r_end=TS1_CC_END, n_points=num_steps,
                    frozen_atoms=opt_params["frozen_atoms"],
                    charge=opt_params["charge"], mult=opt_params["mult"],
                    input_structure="DMC.final.pdb",
                    output_structure="scan.final.pdb", job_name=f"ts1-{substrate}",
                    label="ts1", **second_bond_kwargs)


# ---------------------------------------------------------------------------
# STAGE 05 — int1 stationary opt from the final ts1 scan frame
# ---------------------------------------------------------------------------
def prep_int1(substrate, scan_dir=None, output_dir=None, params_dir=None):
    starting_intermediate = "TPP"
    ending_intermediate = "INI"
    working_dir = f"{HEAD_DIR}{substrate}/"
    dmc_dir = params_dir or f"{working_dir}01_DMC/01_initial_opt/"
    scan_dir = scan_dir or f"{working_dir}02_ts1/01_fwd_scan/"
    output_dir = output_dir or f"{working_dir}03_int1/01_initial_opt/"
    os.makedirs(output_dir, exist_ok=True)

    scan_final_pdb = f"{scan_dir}scan.final.pdb"
    if not os.path.exists(scan_final_pdb):
        raise FileNotFoundError(f"{scan_final_pdb} not found — run the ts1 scan first")

    # final scan frame = C–C bond formed = Int1
    complex_u = mda.Universe(scan_final_pdb)
    ini_u = complex_u.select_atoms(
        f"resname {starting_intermediate} or resname {SUBSTRATE}")
    receptor_u = complex_u.select_atoms(
        f"not (resname {starting_intermediate} or resname {SUBSTRATE})")

    for atom in ini_u.atoms:
        atom.residue.resid = 1
        atom.residue.resname = ending_intermediate

    int1_u = mda.Merge(receptor_u, ini_u)
    write_universe(f"{output_dir}int1.initial.pdb", int1_u)

    # frozen CAs recomputed on the merged ordering; charge/mult reused from DMC
    frozen_indices = _fixed_shell_indices(int1_u, working_dir)
    _write_active_region(int1_u, frozen_indices, output_dir, "int1")
    opt_params = read_uma_opt_params(dmc_dir)
    print(f"Charge {opt_params['charge']}, multiplicity {opt_params['mult']}")

    return _do_opt(output_dir=output_dir, frozen_atoms=frozen_indices,
                   charge=opt_params["charge"], mult=opt_params["mult"],
                   input_structure="int1.initial.pdb",
                   output_structure="int1.final.pdb", job_name=f"i1-{substrate}",
                   label="int1")


# ---------------------------------------------------------------------------
# STAGE 05b — ts1 reverse scan (C–C bond re-broken) from int1, back to the
# original pre-formation distance the forward ts1 scan (04) started from
# ---------------------------------------------------------------------------
REVERSE_SCAN_END_DIST = 3.5   # Ang; ts1 reverse scan (05b) always runs from int1 out to this C-C distance


def prep_ts1_reverse_scan(substrate):
    import shutil
    intermediate = "TPP"
    ending_intermediate = "INI"
    working_dir = f"{HEAD_DIR}{substrate}/"
    dmc_dir = f"{working_dir}01_DMC/01_initial_opt/"
    int1_dir = f"{working_dir}03_int1/01_initial_opt/"
    output_dir = f"{working_dir}02_ts1/02_rvrs_scan/"
    os.makedirs(output_dir, exist_ok=True)

    int1_file = "int1.final.pdb"
    int1_final_pdb = f"{int1_dir}{int1_file}"
    if not os.path.exists(int1_final_pdb):
        raise FileNotFoundError(f"{int1_final_pdb} not found — run the Int1 opt (05) first")
    int1_u = mda.Universe(int1_final_pdb)

    # the C-C bond formed in the forward ts1 scan is now INI's C1 (former TPP
    # carbanion) - C2 (former donor carbonyl carbon)
    ini_resnum = int1_u.select_atoms(f"resname {ending_intermediate}").residues[0].resnum
    ini_u = int1_u.select_atoms(f"resnum {ini_resnum}")
    ini_indexes = get_ini_indexes(ini_u)
    tpp_c_index = ini_u[ini_indexes["C1"]].index
    tpp_c_position = ini_u[ini_indexes["C1"]].position
    donor_c_index = ini_u[ini_indexes["C2"]].index
    donor_c_position = ini_u[ini_indexes["C2"]].position

    current_c_c_distance = round(np.linalg.norm(donor_c_position - tpp_c_position), 3)

    # original (pre-bond-formation) C-C distance the forward ts1 scan (04) started
    # from — recomputed from the DMC opt the same way prep_ts1_scan computes it
    dmc_file = f"{dmc_dir}DMC.final.pdb"
    if not os.path.exists(dmc_file):
        raise FileNotFoundError(f"{dmc_file} not found — run the DMC opt (03) first")
    dmc_u = mda.Universe(dmc_file)
    dmc_tpp_resnum = dmc_u.select_atoms("resname " + intermediate).residues[0].resnum
    dmc_tpp_u = dmc_u.select_atoms(f"resnum {dmc_tpp_resnum}")
    dmc_tpp_indexes = get_ThDP_indexes(dmc_tpp_u)
    dmc_tpp_c_position = dmc_tpp_u[dmc_tpp_indexes["C1"]].position
    dmc_don_u = dmc_u.select_atoms("resname " + SUBSTRATE)
    dmc_don_indexes = get_substrate_aka_indexes(dmc_don_u)
    dmc_donor_c_position = dmc_don_u[dmc_don_indexes["C2"]].position
    original_c_c_distance = round(
        np.linalg.norm(dmc_donor_c_position - dmc_tpp_c_position), 3)

    # the reverse scan always ends at REVERSE_SCAN_END_DIST (user rule 12-14), not at the forward scan start
    num_steps = int((REVERSE_SCAN_END_DIST - current_c_c_distance) / SCAN_STEP) + 1

    # reuse frozen atoms + charge/mult from the Int1 opt (same atom ordering
    # as int1.final.pdb, which this scan reads directly)
    opt_params = read_uma_opt_params(int1_dir)

    shutil.copy(int1_final_pdb, os.path.join(output_dir, int1_file))

    return _do_scan(output_dir=output_dir, atom1=donor_c_index, atom2=tpp_c_index,
                    r_start=current_c_c_distance, r_end=REVERSE_SCAN_END_DIST,
                    n_points=num_steps,
                    frozen_atoms=opt_params["frozen_atoms"],
                    charge=opt_params["charge"], mult=opt_params["mult"],
                    input_structure=int1_file,
                    output_structure="reverse_scan.final.pdb",
                    job_name=f"ts1rev-{substrate}", label="ts1_reverse")


# ---------------------------------------------------------------------------
# STAGE 05c — reactant-side minimum from the ts1 reverse scan: locate the
# first local minimum past the ts1 barrier in the reverse-scan energy profile
# (rather than blindly using the scan's raw endpoint, which may have
# overshot it), free-optimize that frame, and split its merged INI residue
# back into separate TPP + DON residues so it matches the plain DMC opt's
# layout. Written to 01_DMC/02_opt_from_rvrs_scan/, which stage 09's NEB ts1 prep
# already prefers over the plain initial DMC opt when present.
# ---------------------------------------------------------------------------
REVERSE_MIN_MIN_DIST = 2.5   # Ang; 05c start = lowest-energy reverse-scan point beyond this C-C distance


def prep_ts1_reverse_min(substrate):
    working_dir = f"{HEAD_DIR}{substrate}/"
    scan_dir = f"{working_dir}02_ts1/02_rvrs_scan/"
    int1_dir = f"{working_dir}03_int1/01_initial_opt/"
    output_dir = f"{working_dir}01_DMC/02_opt_from_rvrs_scan/"
    os.makedirs(output_dir, exist_ok=True)

    if BACKEND["scan"] != "ase":
        raise RuntimeError("prep_ts1_reverse_min requires BACKEND['scan'] == 'ase' "
                            "(scan_summary.dat is only written by the Ase scan path)")

    summary_path = f"{scan_dir}scan_summary.dat"
    template_pdb = f"{scan_dir}int1.final.pdb"   # 05b's own scan template copy
    for path in (summary_path, template_pdb):
        if not os.path.exists(path):
            raise FileNotFoundError(f"{path} not found — run the ts1 reverse scan (05b) first")

    distances, energies = read_scan_summary(scan_dir)
    # lowest-energy reverse-scan point with C-C distance above REVERSE_MIN_MIN_DIST (user rule 12-14)
    far = [i for i, d in enumerate(distances) if d > REVERSE_MIN_MIN_DIST]
    if far:
        idx = min(far, key=lambda i: energies[i])
    else:
        idx = len(distances) - 1
        print(f"[05c] WARNING: no reverse-scan point above {REVERSE_MIN_MIN_DIST} Ang, using the endpoint")
    print(f"[05c] picked reverse-scan frame {idx}/{len(distances)-1} "
          f"(r={distances[idx]:.3f} Ang, E={energies[idx]:.6f} eV)")

    picked_pdb = f"{output_dir}reverse_min.picked.pdb"
    extract_scan_frame_pdb(scan_dir, idx, template_pdb, picked_pdb)

    # split the merged INI residue back into TPP + DON: guess bonds so the
    # now-broken C1-C2 bond leaves two disconnected fragments, then relabel
    # each through its own file-backed Universe (relabeling fragment
    # AtomGroups in place corrupts both -- they share one Residue object,
    # since the round-tripped PDB parses the INI block as a single residue)
    u = mda.Universe(picked_pdb, guess_bonds=True)
    ini_atoms = u.select_atoms("resname INI")
    receptor_u = u.select_atoms("not resname INI")
    frags = ini_atoms.fragments
    if len(frags) != 2:
        raise ValueError(f"expected 2 disconnected fragments in INI, got {len(frags)}")
    tpp_frag, don_frag = (frags if any(t in ("S", "P") for t in frags[0].types)
                           else (frags[1], frags[0]))
    tpp_frag.atoms.write(f"{output_dir}tpp_fragment.pdb")
    don_frag.atoms.write(f"{output_dir}don_fragment.pdb")
    u_tpp = mda.Universe(f"{output_dir}tpp_fragment.pdb")
    u_don = mda.Universe(f"{output_dir}don_fragment.pdb")
    for atom in u_tpp.atoms:
        atom.residue.resname, atom.residue.resid = "TPP", 1
    for atom in u_don.atoms:
        atom.residue.resname, atom.residue.resid = "DON", 2

    dmc_u = mda.Merge(receptor_u, u_tpp.atoms, u_don.atoms)
    write_universe(f"{output_dir}DMC.initial.pdb", dmc_u)

    # frozen CAs recomputed on the re-merged ordering; charge/mult reused from Int1
    frozen_indices = _fixed_shell_indices(dmc_u, working_dir)
    _write_active_region(dmc_u, frozen_indices, output_dir, "ts1_reverse_min")
    opt_params = read_uma_opt_params(int1_dir)
    print(f"Charge {opt_params['charge']}, multiplicity {opt_params['mult']}")

    return _do_opt(output_dir=output_dir, frozen_atoms=frozen_indices,
                   charge=opt_params["charge"], mult=opt_params["mult"],
                   input_structure="DMC.initial.pdb",
                   output_structure="DMC.final.pdb", job_name=f"dmcmin-{substrate}",
                   label="ts1_reverse_min")


# ---------------------------------------------------------------------------
# STAGE 05d — protonate int1 (add H to the O1 oxygen located by
# get_ini_indexes) then stationary opt. Mirror of stage 08's int2 protonation,
# applied to Int1's INI residue: add an H off O1 along the C1->C2 direction,
# relabel the residue ING, and re-optimize with +1 net charge. Written to int1H/.
# ---------------------------------------------------------------------------
def prep_int1H(substrate):
    starting_intermediate = "INI"
    ending_intermediate = "ING"
    working_dir = f"{HEAD_DIR}{substrate}/"
    int1_dir = f"{working_dir}03_int1/01_initial_opt/"
    output_dir = f"{working_dir}int1H/"
    os.makedirs(output_dir, exist_ok=True)

    int1_final_pdb = f"{int1_dir}int1.final.pdb"
    if not os.path.exists(int1_final_pdb):
        raise FileNotFoundError(f"{int1_final_pdb} not found — run the Int1 opt (05) first")

    complex_u = mda.Universe(int1_final_pdb)
    ini_u = complex_u.select_atoms(f"resname {starting_intermediate}")
    receptor_u = complex_u.select_atoms(f"not (resname {starting_intermediate})")

    ini_atom_indices = get_ini_indexes(ini_u)
    c1_index = ini_u.atoms[ini_atom_indices["C1"]].index  # ThDP carbanion carbon
    c2_index = ini_u.atoms[ini_atom_indices["C2"]].index  # carbonyl carbon
    o1_index = ini_u.atoms[ini_atom_indices["O1"]].index  # oxygen to protonate
    c1_coords = complex_u.atoms[c1_index].position
    c2_coords = complex_u.atoms[c2_index].position
    o1_coords = complex_u.atoms[o1_index].position

    # place the new H off O1 along the C1->C2 direction
    unit_vector = (c2_coords - c1_coords) / np.linalg.norm(c2_coords - c1_coords)
    guess_h1_coords = o1_coords + unit_vector * bond_dists["O-H"]

    h_u = mda.Universe.empty(1, n_residues=1, trajectory=True)
    h_count = np.count_nonzero(ini_u.atoms.types == "H")
    h_u.add_TopologyAttr("name", ["H" + str(h_count)])
    h_u.add_TopologyAttr("type", ["H"])
    # carry an explicit element: mda.Merge keeps only attrs common to every
    # merged universe, so without this the PDB gets a blank element column and
    # ASE mis-guesses elements from atom names -> UMA element-table crash.
    h_u.add_TopologyAttr("element", ["H"])
    h_u.add_TopologyAttr("resname", [ending_intermediate])
    h_u.add_TopologyAttr("resid", [ini_u.resids[0]])
    h_u.atoms.positions = [guess_h1_coords]

    int1h_u = mda.Merge(ini_u.atoms, h_u.atoms)
    for atom in int1h_u.atoms:
        atom.residue.resid = ini_u.resids[0]
        atom.residue.resname = ending_intermediate

    final_u = mda.Merge(receptor_u, int1h_u.atoms)
    write_universe(f"{output_dir}int1H.initial.pdb", final_u)

    frozen_indices = _fixed_shell_indices(final_u, working_dir)
    _write_active_region(final_u, frozen_indices, output_dir, "int1h")
    # protonation adds +1 to the net charge
    opt_params = read_uma_opt_params(int1_dir)
    total_charge = opt_params["charge"] + 1
    print(f"Charge {total_charge}, multiplicity {opt_params['mult']}")

    return _do_opt(output_dir=output_dir, frozen_atoms=frozen_indices,
                   charge=total_charge, mult=opt_params["mult"],
                   input_structure="int1H.initial.pdb",
                   output_structure="int1H.final.pdb", job_name=f"i1H-{substrate}",
                   label="int1h")


# ---------------------------------------------------------------------------
# STAGE 06 — ts2 relaxed scan (C–C break / CO2 release) from int1
# ---------------------------------------------------------------------------
def prep_ts2_scan(substrate, input_dir=None, output_dir=None, branch="alkoxide"):
    import shutil
    intermediate = "INI"
    input_file = "int1.final.pdb"
    rxn_dir = f"{HEAD_DIR}{substrate}/"
    input_dir = input_dir or _ts2_int1_dir(rxn_dir, branch)
    output_dir = output_dir or _ts2_dir(rxn_dir, branch, "fwd")
    os.makedirs(output_dir, exist_ok=True)

    int1_file = f"{input_dir}{input_file}"
    if not os.path.exists(int1_file):
        raise FileNotFoundError(f"{int1_file} not found — run the Int1 opt (05) first")
    int1_u = mda.Universe(int1_file)

    index_u = mda.Universe(_ts2_index_pdb(rxn_dir, branch, int1_file))
    ini_resnum = index_u.select_atoms("resname " + intermediate).residues[0].resnum
    ini_u = index_u.select_atoms(f"resnum {ini_resnum}")
    ini_indexes = get_ini_indexes(ini_u)

    # indices come from index_u, positions from the structure actually scanned
    # (the same file unless branch == "alcohol")
    c2_index = ini_u[ini_indexes["C2"]].index          # ketone carbon
    c2_position = int1_u.atoms[c2_index].position
    c3_index = ini_u[ini_indexes["C3"]].index          # leaving-CO2 carbon
    c3_position = int1_u.atoms[c3_index].position

    # drive the CO2 O–C3–O angle toward linear in step with the C2–C3 scan
    o1_co2_index = ini_u[ini_indexes["CO2_0"]].index
    o1_co2_position = int1_u.atoms[o1_co2_index].position
    o2_co2_index = ini_u[ini_indexes["CO2_1"]].index
    o2_co2_position = int1_u.atoms[o2_co2_index].position
    co2_angle_atoms = (o1_co2_index, c3_index, o2_co2_index)  # C3 = vertex
    # only needed by the Orca path, whose Scan block needs an explicit start
    # value baked into the .inp (the Ase path measures its own start at run time)
    co2_angle_start = round(get_angle(o1_co2_position, c3_position, o2_co2_position), 2)

    c_c_distance = round(np.linalg.norm(c2_position - c3_position), 3)
    num_steps = int(abs(c_c_distance - TS2_CC_END) / SCAN_STEP) + 1

    opt_params = read_uma_opt_params(input_dir)
    _write_active_region(int1_u, opt_params["frozen_atoms"], output_dir, "ts2_scan")
    shutil.copy(int1_file, os.path.join(output_dir, input_file))

    return _do_scan(output_dir=output_dir, atom1=c2_index, atom2=c3_index,
                    r_start=c_c_distance, r_end=TS2_CC_END, n_points=num_steps,
                    frozen_atoms=opt_params["frozen_atoms"],
                    charge=opt_params["charge"], mult=opt_params["mult"],
                    input_structure=input_file, output_structure="scan.final.pdb",
                    angle_atoms=co2_angle_atoms, angle_start=co2_angle_start,
                    angle_end=180.0, angle_target_dist=TS2_CC_END,
                    job_name=f"ts2-{substrate}", label="ts2")


# ---------------------------------------------------------------------------
# STAGE 06c — ts2 scan endpoint stationary opt: drop the scan's
# distance constraint and let the decarboxylation product relax freely (used
# as the NEB product endpoint in stage 10 when present, in place of the raw
# scan frame)
# ---------------------------------------------------------------------------
def prep_ts2_endpoint_opt(substrate, int1_dir=None, scan_dir=None, output_dir=None,
                          branch="alkoxide"):
    import shutil
    working_dir = f"{HEAD_DIR}{substrate}/"
    int1_dir = int1_dir or _ts2_int1_dir(working_dir, branch)
    scan_dir = scan_dir or _ts2_dir(working_dir, branch, "fwd")
    output_dir = output_dir or _ts2_dir(working_dir, branch, "endpt")
    os.makedirs(output_dir, exist_ok=True)

    scan_final_pdb = f"{scan_dir}scan.final.pdb"
    if not os.path.exists(scan_final_pdb):
        raise FileNotFoundError(
            f"{scan_final_pdb} not found — run the ts2 scan (06) first")

    # the scan endpoint keeps int1's atom ordering (06 copied int1.final.pdb in
    # as its own scan template, and the endpoint opt chains off that), so int1's
    # frozen CAs / charge / mult still apply
    input_file = "scan.final.pdb"
    shutil.copy(scan_final_pdb, os.path.join(output_dir, input_file))
    opt_params = read_uma_opt_params(int1_dir)
    _write_active_region(mda.Universe(scan_final_pdb), opt_params["frozen_atoms"],
                         output_dir, "ts2_endpoint_opt")
    print(f"Charge {opt_params['charge']}, multiplicity {opt_params['mult']}")

    return _do_opt(output_dir=output_dir, frozen_atoms=opt_params["frozen_atoms"],
                   charge=opt_params["charge"], mult=opt_params["mult"],
                   input_structure=input_file,
                   output_structure="decarboxylation.final.pdb",
                   job_name=f"ts2end-{substrate}", label="ts2_endpoint_opt")


# ---------------------------------------------------------------------------
# STAGE 06d — ts2 relaxed scan (C–C break / CO2 release) from the protonated
# Int1 (int1H). Same decarboxylation coordinate as stage 06, driven from the
# ING residue produced by stage 05d, written under ts2H/scan/. Charge/mult and
# frozen atoms come from int1H's opt record (already +1 from the protonation).
# ---------------------------------------------------------------------------
def prep_ts2H_scan(substrate):
    import shutil
    intermediate = "ING"
    input_file = "int1H.final.pdb"
    rxn_dir = f"{HEAD_DIR}{substrate}/"
    input_dir = f"{rxn_dir}int1H/"
    output_dir = f"{rxn_dir}ts2H/scan/"
    os.makedirs(output_dir, exist_ok=True)

    int1h_file = f"{input_dir}{input_file}"
    if not os.path.exists(int1h_file):
        raise FileNotFoundError(
            f"{int1h_file} not found — run the Int1H protonation (05d) first")
    int1h_u = mda.Universe(int1h_file)

    ini_resnum = int1h_u.select_atoms("resname " + intermediate).residues[0].resnum
    ini_u = int1h_u.select_atoms(f"resnum {ini_resnum}")
    ini_indexes = get_ini_indexes(ini_u)

    c2_index = ini_u[ini_indexes["C2"]].index          # ketone carbon
    c2_position = ini_u[ini_indexes["C2"]].position
    c3_index = ini_u[ini_indexes["C3"]].index          # leaving-CO2 carbon
    c3_position = ini_u[ini_indexes["C3"]].position

    # drive the CO2 O–C3–O angle toward linear in step with the C2–C3 scan
    o1_co2_index = ini_u[ini_indexes["CO2_0"]].index
    o1_co2_position = ini_u[ini_indexes["CO2_0"]].position
    o2_co2_index = ini_u[ini_indexes["CO2_1"]].index
    o2_co2_position = ini_u[ini_indexes["CO2_1"]].position
    co2_angle_atoms = (o1_co2_index, c3_index, o2_co2_index)  # C3 = vertex
    # only needed by the Orca path, whose Scan block needs an explicit start
    # value baked into the .inp (the Ase path measures its own start at run time)
    co2_angle_start = round(get_angle(o1_co2_position, c3_position, o2_co2_position), 2)

    c_c_distance = round(np.linalg.norm(c2_position - c3_position), 3)
    num_steps = int(abs(c_c_distance - TS2_CC_END) / SCAN_STEP) + 1

    opt_params = read_uma_opt_params(input_dir)
    _write_active_region(int1h_u, opt_params["frozen_atoms"], output_dir, "ts2h")
    shutil.copy(int1h_file, os.path.join(output_dir, input_file))

    return _do_scan(output_dir=output_dir, atom1=c2_index, atom2=c3_index,
                    r_start=c_c_distance, r_end=TS2_CC_END, n_points=num_steps,
                    frozen_atoms=opt_params["frozen_atoms"],
                    charge=opt_params["charge"], mult=opt_params["mult"],
                    input_structure=input_file, output_structure="scan.final.pdb",
                    angle_atoms=co2_angle_atoms, angle_start=co2_angle_start,
                    angle_end=180.0, angle_target_dist=TS2_CC_END,
                    job_name=f"ts2H-{substrate}", label="ts2h")


# ---------------------------------------------------------------------------
# STAGE 07 — int2 stationary opt (drop CO2) from the final ts2 scan frame
# ---------------------------------------------------------------------------
def prep_int2(substrate):
    starting_intermediate = "INI"
    ending_intermediate = "INO"
    working_dir = f"{HEAD_DIR}{substrate}/"
    int1_dir = f"{working_dir}03_int1/01_initial_opt/"
    scan_dir = f"{working_dir}04_ts2/alkoxide/01_fwd_scan/"
    output_dir = f"{working_dir}05_int2/"
    os.makedirs(output_dir, exist_ok=True)

    scan_final_pdb = f"{scan_dir}scan.final.pdb"
    if not os.path.exists(scan_final_pdb):
        raise FileNotFoundError(f"{scan_final_pdb} not found — run the ts2 scan first")

    complex_u = mda.Universe(scan_final_pdb)
    ini_u = complex_u.select_atoms(f"resname {starting_intermediate}")
    receptor_u = complex_u.select_atoms(f"not (resname {starting_intermediate})")

    # strip the released CO2 (C3 + its two oxygens)
    co2 = get_linear_CO2_indexes(ini_u)
    indices_to_remove = [ini_u.atoms[co2["C3"]].index,
                         ini_u.atoms[co2["CO2_0"]].index,
                         ini_u.atoms[co2["CO2_1"]].index]
    mask = ~np.isin(ini_u.atoms.indices, indices_to_remove)
    ino_universe = mda.Merge(ini_u.atoms[mask])

    for atom in ino_universe.atoms:
        atom.residue.resid = ini_u.resids[0]
        atom.residue.resname = ending_intermediate

    int2_u = mda.Merge(receptor_u, ino_universe.atoms)
    write_universe(f"{output_dir}int2.initial.pdb", int2_u)

    frozen_indices = _fixed_shell_indices(int2_u, working_dir)
    _write_active_region(int2_u, frozen_indices, output_dir, "int2")
    opt_params = read_uma_opt_params(int1_dir)
    print(f"Charge {opt_params['charge']}, multiplicity {opt_params['mult']}")

    return _do_opt(output_dir=output_dir, frozen_atoms=frozen_indices,
                   charge=opt_params["charge"], mult=opt_params["mult"],
                   input_structure="int2.initial.pdb",
                   output_structure="int2.final.pdb", job_name=f"i2-{substrate}",
                   label="int2")


# ---------------------------------------------------------------------------
# STAGE 08 — protonate int2 (add H to the alkoxide) then stationary opt
# ---------------------------------------------------------------------------
def prep_int2H(substrate):
    starting_intermediate = "INO"
    ending_intermediate = "INH"
    working_dir = f"{HEAD_DIR}{substrate}/"
    int2_dir = f"{working_dir}05_int2/"
    output_dir = f"{working_dir}06_int2H/"
    os.makedirs(output_dir, exist_ok=True)

    int2_final_pdb = f"{int2_dir}int2.final.pdb"
    if not os.path.exists(int2_final_pdb):
        raise FileNotFoundError(f"{int2_final_pdb} not found — run the int2 opt first")

    complex_u = mda.Universe(int2_final_pdb)
    ino_u = complex_u.select_atoms(f"resname {starting_intermediate}")
    receptor_u = complex_u.select_atoms(f"not (resname {starting_intermediate})")

    ino_atom_indices = get_ino_indexes(ino_u)
    c1_index = ino_u.atoms[ino_atom_indices["C1"]].index  # carbanion
    c2_index = ino_u.atoms[ino_atom_indices["C2"]].index  # carbonyl
    o1_index = ino_u.atoms[ino_atom_indices["O1"]].index  # alkoxide
    c1_coords = complex_u.atoms[c1_index].position
    c2_coords = complex_u.atoms[c2_index].position
    o1_coords = complex_u.atoms[o1_index].position

    # place the new H off O1 along the C1->C2 direction
    unit_vector = (c2_coords - c1_coords) / np.linalg.norm(c2_coords - c1_coords)
    guess_h1_coords = o1_coords + unit_vector * bond_dists["O-H"]

    h_u = mda.Universe.empty(1, n_residues=1, trajectory=True)
    h_count = np.count_nonzero(ino_u.atoms.types == "H")
    h_u.add_TopologyAttr("name", ["H" + str(h_count)])
    h_u.add_TopologyAttr("type", ["H"])
    # carry an explicit element: mda.Merge keeps only attrs common to every
    # merged universe, so without this the PDB gets a blank element column and
    # ASE mis-guesses elements from atom names -> UMA element-table crash.
    h_u.add_TopologyAttr("element", ["H"])
    h_u.add_TopologyAttr("resname", [ending_intermediate])
    h_u.add_TopologyAttr("resid", [ino_u.resids[0]])
    h_u.atoms.positions = [guess_h1_coords]

    int2h_u = mda.Merge(ino_u.atoms, h_u.atoms)
    for atom in int2h_u.atoms:
        atom.residue.resid = ino_u.resids[0]
        atom.residue.resname = ending_intermediate

    final_u = mda.Merge(receptor_u, int2h_u.atoms)
    write_universe(f"{output_dir}int2.initial.pdb", final_u)

    frozen_indices = _fixed_shell_indices(final_u, working_dir)
    _write_active_region(final_u, frozen_indices, output_dir, "int2h")
    # protonation adds +1 to the net charge
    opt_params = read_uma_opt_params(int2_dir)
    total_charge = opt_params["charge"] + 1
    print(f"Charge {total_charge}, multiplicity {opt_params['mult']}")

    return _do_opt(output_dir=output_dir, frozen_atoms=frozen_indices,
                   charge=total_charge, mult=opt_params["mult"],
                   input_structure="int2.initial.pdb",
                   output_structure="int2H.final.pdb", job_name=f"i2H-{substrate}",
                   label="int2h")


# ---------------------------------------------------------------------------
# STAGE 09 — climbing-image NEB for ts1 (DMC -> Int1)
# ---------------------------------------------------------------------------
def prep_neb_ts1(substrate):
    import shutil
    starting_intermediate = "TPP"
    ending_intermediate = "INI"
    working_dir = f"{HEAD_DIR}{substrate}/"
    output_dir = f"{working_dir}02_ts1/neb/"
    os.makedirs(output_dir, exist_ok=True)
    choice_log = f"{output_dir}endpoint_choice.txt"

    # NEB endpoints = the lowest-energy reactant (03 initial opt vs the 05c opt from the reverse
    # scan) and the lowest-energy product (05 int1 vs the 05f int1 from the second forward scan)
    _, dmc_dir, dmc_final_pdb = _pick_lowest(
        [("01_initial_opt", f"{working_dir}01_DMC/01_initial_opt/",
          f"{working_dir}01_DMC/01_initial_opt/DMC.final.pdb"),
         ("02_opt_from_rvrs_scan", f"{working_dir}01_DMC/02_opt_from_rvrs_scan/",
          f"{working_dir}01_DMC/02_opt_from_rvrs_scan/DMC.final.pdb")],
        "ts1 reactant", choice_log)
    _, int1_dir, int1_final_pdb = _pick_lowest(
        [("01_initial_opt", f"{working_dir}03_int1/01_initial_opt/", f"{working_dir}03_int1/01_initial_opt/int1.final.pdb"),
         ("02_opt_from_secondary_fwd_scan", f"{working_dir}03_int1/02_opt_from_secondary_fwd_scan/", f"{working_dir}03_int1/02_opt_from_secondary_fwd_scan/int1.final.pdb")],
        "ts1 product", choice_log)
    for path in (dmc_final_pdb, int1_final_pdb):
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"{path} not found — run the DMC opt (03) and Int1 opt (05) first")

    # reorder the DMC geometry into Int1's atom ordering (replay stage 05's
    # Merge(receptor, ini)) so the two NEB endpoints line up atom-for-atom
    dmc_u = mda.Universe(dmc_final_pdb)
    ini_u = dmc_u.select_atoms(
        f"resname {starting_intermediate} or resname {SUBSTRATE}")
    receptor_u = dmc_u.select_atoms(
        f"not (resname {starting_intermediate} or resname {SUBSTRATE})")
    for atom in ini_u.atoms:
        atom.residue.resid = 1
        atom.residue.resname = ending_intermediate
    reactant_u = mda.Merge(receptor_u, ini_u)

    product_u = mda.Universe(int1_final_pdb)
    if len(reactant_u.atoms) != len(product_u.atoms):
        raise ValueError(f"endpoint atom counts differ "
                         f"({len(reactant_u.atoms)} vs {len(product_u.atoms)})")
    if list(reactant_u.atoms.types) != list(product_u.atoms.types):
        raise ValueError("reordered DMC and Int1 have mismatched element "
                         "sequences — endpoint atom orderings do not agree")

    write_universe(os.path.join(output_dir, "reactant.pdb"), reactant_u)
    shutil.copy(int1_final_pdb, os.path.join(output_dir, "product.pdb"))

    # frozen CAs on the reordered (Int1-ordered) universe; charge/mult from DMC
    frozen_indices = _fixed_shell_indices(reactant_u, working_dir)
    _write_active_region(reactant_u, frozen_indices, output_dir, "neb1")
    opt_params = read_uma_opt_params(dmc_dir)
    print(f"Charge {opt_params['charge']}, multiplicity {opt_params['mult']}")

    # Hybrid_Hess (Mg + INI) / TS_Mode (the C-C bond formed by the ts1 scan);
    # product_u (Int1) is where that bond is actually formed, so it's what
    # get_ini_indexes needs to locate C1/C2 by distance — reactant_u and
    # product_u share atom ordering (asserted above), so the indices apply to both
    hybrid_hess_atoms = _mg_ini_hybrid_hess(reactant_u)
    ts_mode_bond = _ini_ts_mode_bond(product_u, "C1", "C2")

    # optional TS guess: the highest-energy frame from the ts1 reverse scan
    # (05b) traverses the same C-C barrier this NEB is bracketing, so feed it
    # to Orca's NEB-TS as an explicit initial TS image (TS_PDBFile) instead of
    # leaving NEB-TS to interpolate one from the endpoints alone. Only
    # available when 05b has actually run with the Ase scan backend (only
    # that path writes scan_summary.dat); silently skipped otherwise, falling
    # back to plain endpoint-interpolated NEB-TS.
    ts_guess_structure = None
    reverse_scan_dir = f"{working_dir}02_ts1/02_rvrs_scan/"
    reverse_summary = f"{reverse_scan_dir}scan_summary.dat"
    reverse_template = f"{reverse_scan_dir}int1.final.pdb"  # 05b's own scan template copy
    if BACKEND["neb"] == "orca" and os.path.exists(reverse_summary) \
            and os.path.exists(reverse_template):
        reverse_distances, reverse_energies = read_scan_summary(reverse_scan_dir)
        ts_idx = find_barrier_max_index(reverse_distances, reverse_energies)
        ts_guess_pdb = os.path.join(output_dir, "ts_guess.pdb")
        extract_scan_frame_pdb(reverse_scan_dir, ts_idx, reverse_template, ts_guess_pdb)
        ts_guess_structure = "ts_guess.pdb"
        print(f"[09] TS guess = reverse-scan frame {ts_idx}/{len(reverse_energies)-1} "
              f"(E={reverse_energies[ts_idx]:.6f} eV)")

    return _do_neb(output_dir=output_dir, initial_structure="reactant.pdb",
                   final_structure="product.pdb", frozen_atoms=frozen_indices,
                   charge=opt_params["charge"], mult=opt_params["mult"],
                   output_structure="ts1.guess.pdb", job_name=f"neb1-{substrate}",
                   label="neb1", hybrid_hess_atoms=hybrid_hess_atoms,
                   ts_mode_bond=ts_mode_bond, ts_guess_structure=ts_guess_structure)


# ---------------------------------------------------------------------------
# STAGE 10 — climbing-image NEB for ts2 (Int1 -> ts2 scan endpoint)
# ---------------------------------------------------------------------------
def prep_neb_ts2(substrate):
    import shutil
    working_dir = f"{HEAD_DIR}{substrate}/"
    output_dir = f"{working_dir}04_ts2/alkoxide/neb/"
    os.makedirs(output_dir, exist_ok=True)
    choice_log = f"{output_dir}endpoint_choice.txt"

    # reactant = lowest-energy int1: the step-1 candidates (03_int1/01_initial_opt, 03_int1/02_opt_from_secondary_fwd_scan) and the ts2
    # reverse-scan minimum (06f, 04_ts2/alkoxide/04_opt_from_rvrs_scan)
    _, int1_dir, int1_final_pdb = _pick_lowest(
        [("01_initial_opt", f"{working_dir}03_int1/01_initial_opt/", f"{working_dir}03_int1/01_initial_opt/int1.final.pdb"),
         ("02_opt_from_secondary_fwd_scan", f"{working_dir}03_int1/02_opt_from_secondary_fwd_scan/", f"{working_dir}03_int1/02_opt_from_secondary_fwd_scan/int1.final.pdb"),
         ("04_opt_from_rvrs_scan", f"{working_dir}04_ts2/alkoxide/04_opt_from_rvrs_scan/",
          f"{working_dir}04_ts2/alkoxide/04_opt_from_rvrs_scan/int1.final.pdb")],
        "ts2 reactant", choice_log)
    # NEB product endpoint, most- to least-preferred:
    #   06c: re-optimized decarboxylation endpoint (04_ts2/alkoxide/02_end_point_opt)
    #   06:  raw ts2 scan endpoint (04_ts2/alkoxide/01_fwd_scan), angle-constrained at TS2_CC_END
    endpoint_pdb = f"{working_dir}04_ts2/alkoxide/02_end_point_opt/decarboxylation.final.pdb"
    raw_scan_pdb = f"{working_dir}04_ts2/alkoxide/01_fwd_scan/scan.final.pdb"
    endpoint2_pdb = f"{working_dir}04_ts2/alkoxide/06_secondary_end_point_opt/decarboxylation.final.pdb"
    if os.path.exists(endpoint_pdb) or os.path.exists(endpoint2_pdb):
        # lowest-energy decarboxylation product: first path (06c) vs second forward scan (06i)
        _, _, product_final_pdb = _pick_lowest(
            [("02_end_point_opt", f"{working_dir}04_ts2/alkoxide/02_end_point_opt/", endpoint_pdb),
             ("06_secondary_end_point_opt", f"{working_dir}04_ts2/alkoxide/06_secondary_end_point_opt/", endpoint2_pdb)],
            "ts2 product", choice_log)
    else:
        product_final_pdb = raw_scan_pdb
    for path in (int1_final_pdb, product_final_pdb):
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"{path} not found — run the Int1 opt (05) and ts2 scan (06) first")

    # both endpoints already share int1's ordering (stage 06 copied int1.final.pdb
    # as the scan template); just sanity-check the atom-for-atom match
    reactant_u = mda.Universe(int1_final_pdb)
    product_u = mda.Universe(product_final_pdb)
    if len(reactant_u.atoms) != len(product_u.atoms):
        raise ValueError(f"endpoint atom counts differ "
                         f"({len(reactant_u.atoms)} vs {len(product_u.atoms)})")
    if list(reactant_u.atoms.types) != list(product_u.atoms.types):
        raise ValueError("Int1 and ts2 scan endpoint have mismatched element "
                         "sequences — endpoint atom orderings do not agree")

    shutil.copy(int1_final_pdb, os.path.join(output_dir, "reactant.pdb"))
    shutil.copy(product_final_pdb, os.path.join(output_dir, "product.pdb"))

    # frozen atoms + charge/mult straight from the Int1 opt (shared ordering)
    opt_params = read_uma_opt_params(int1_dir)
    _write_active_region(reactant_u, opt_params["frozen_atoms"], output_dir, "neb2")
    print(f"Charge {opt_params['charge']}, multiplicity {opt_params['mult']}")

    # Hybrid_Hess (Mg + INI) / TS_Mode (the C-C bond broken by the ts2 scan);
    # reactant_u (Int1) is where that bond is still intact, so it's what
    # get_ini_indexes needs to locate C2/C3 by distance — reactant_u and
    # product_u share atom ordering (asserted above), so the indices apply to both
    hybrid_hess_atoms = _mg_ini_hybrid_hess(reactant_u)
    ts_mode_bond = _ini_ts_mode_bond(reactant_u, "C2", "C3")

    return _do_neb(output_dir=output_dir, initial_structure="reactant.pdb",
                   final_structure="product.pdb",
                   frozen_atoms=opt_params["frozen_atoms"],
                   charge=opt_params["charge"], mult=opt_params["mult"],
                   output_structure="ts2.guess.pdb", job_name=f"neb2-{substrate}",
                   label="neb2", hybrid_hess_atoms=hybrid_hess_atoms,
                   ts_mode_bond=ts_mode_bond)


# ---------------------------------------------------------------------------
# STAGE 05e / 05f — second ts1 forward scan from the 05c reactant minimum, then a
# free opt of its last frame (a second int1 candidate, 03_int1/02_opt_from_secondary_fwd_scan)
# ---------------------------------------------------------------------------
def prep_ts1_scan2(substrate):
    w = f"{HEAD_DIR}{substrate}/"
    return prep_ts1_scan(substrate, input_dir=f"{w}01_DMC/02_opt_from_rvrs_scan/",
                         output_dir=f"{w}02_ts1/03_secondary_fwd_scan/")


def prep_int1_b(substrate):
    w = f"{HEAD_DIR}{substrate}/"
    return prep_int1(substrate, scan_dir=f"{w}02_ts1/03_secondary_fwd_scan/", output_dir=f"{w}03_int1/02_opt_from_secondary_fwd_scan/",
                     params_dir=f"{w}01_DMC/02_opt_from_rvrs_scan/")


# ---------------------------------------------------------------------------
# STAGE 06e — ts2 reverse scan: from the relaxed decarboxylation product (06c) the
# C2-C3 distance is driven back in to int1's own C2-C3 distance (TS2_REVERSE_END),
# no angle constraint
# ---------------------------------------------------------------------------
def prep_ts2_reverse_scan(substrate, branch="alkoxide"):
    import shutil
    working_dir = f"{HEAD_DIR}{substrate}/"
    int1_dir = _ts2_int1_dir(working_dir, branch)
    product_pdb = f"{_ts2_dir(working_dir, branch, 'endpt')}decarboxylation.final.pdb"
    output_dir = _ts2_dir(working_dir, branch, "rvrs")
    os.makedirs(output_dir, exist_ok=True)
    if not os.path.exists(product_pdb):
        raise FileNotFoundError(f"{product_pdb} not found — run the ts2 endpoint opt (06c) first")

    # C2/C3 indices from int1 (bond intact there; get_ini_indexes cannot find them on the product)
    int1_u = mda.Universe(f"{int1_dir}int1.final.pdb")
    index_u = mda.Universe(_ts2_index_pdb(working_dir, branch, f"{int1_dir}int1.final.pdb"))
    ini_resnum = index_u.select_atoms("resname INI").residues[0].resnum
    ini_u = index_u.select_atoms(f"resnum {ini_resnum}")
    ini_indexes = get_ini_indexes(ini_u)
    c2_index = ini_u[ini_indexes["C2"]].index
    c3_index = ini_u[ini_indexes["C3"]].index
    int1_cc = round(float(np.linalg.norm(int1_u.atoms[c2_index].position
                                         - int1_u.atoms[c3_index].position)), 3)

    prod_u = mda.Universe(product_pdb)
    start_cc = round(float(np.linalg.norm(prod_u.atoms[c2_index].position
                                          - prod_u.atoms[c3_index].position)), 3)
    end_cc = TS2_REVERSE_END if TS2_REVERSE_END is not None else int1_cc
    num_steps = int(abs(start_cc - end_cc) / SCAN_STEP) + 1
    print(f"[06e] ts2 reverse scan {start_cc:.3f} -> {end_cc:.3f} Ang ({num_steps} points)")

    opt_params = read_uma_opt_params(int1_dir)
    _write_active_region(prod_u, opt_params["frozen_atoms"], output_dir, "ts2_reverse")
    input_file = "decarboxylation.final.pdb"
    shutil.copy(product_pdb, os.path.join(output_dir, input_file))

    return _do_scan(output_dir=output_dir, atom1=c2_index, atom2=c3_index,
                    r_start=start_cc, r_end=end_cc, n_points=num_steps,
                    frozen_atoms=opt_params["frozen_atoms"],
                    charge=opt_params["charge"], mult=opt_params["mult"],
                    input_structure=input_file, output_structure="reverse_scan.final.pdb",
                    job_name=f"ts2rev-{substrate}", label="ts2_reverse")


# ---------------------------------------------------------------------------
# STAGE 06f — int1-side minimum from the ts2 reverse scan: the lowest-energy point
# with C2-C3 below REVERSE2_MIN_MAX_DIST, free-optimized (a reactant candidate for
# the ts2 NEB and the start of the second ts2 forward scan). 04_ts2/alkoxide/04_opt_from_rvrs_scan/
# ---------------------------------------------------------------------------
def prep_ts2_reverse_min(substrate, branch="alkoxide"):
    import shutil
    working_dir = f"{HEAD_DIR}{substrate}/"
    int1_dir = _ts2_int1_dir(working_dir, branch)
    scan_dir = _ts2_dir(working_dir, branch, "rvrs")
    output_dir = _ts2_dir(working_dir, branch, "rmin")
    os.makedirs(output_dir, exist_ok=True)

    if BACKEND["scan"] != "ase":
        raise RuntimeError("prep_ts2_reverse_min requires BACKEND['scan'] == 'ase'")
    template_pdb = f"{scan_dir}decarboxylation.final.pdb"
    for path in (f"{scan_dir}scan_summary.dat", template_pdb):
        if not os.path.exists(path):
            raise FileNotFoundError(f"{path} not found — run the ts2 reverse scan (06e) first")

    distances, energies = read_scan_summary(scan_dir)
    near = [i for i, d in enumerate(distances) if d < REVERSE2_MIN_MAX_DIST]
    if near:
        idx = min(near, key=lambda i: energies[i])
    else:
        idx = len(distances) - 1
        print(f"[06f] WARNING: no reverse-scan point below {REVERSE2_MIN_MAX_DIST} Ang, using the endpoint")
    print(f"[06f] picked reverse-scan frame {idx}/{len(distances)-1} "
          f"(r={distances[idx]:.3f} Ang, E={energies[idx]:.6f} eV)")

    # same atom ordering as int1, so the picked frame is optimized as an int1 geometry
    initial_pdb = f"{output_dir}int1.initial.pdb"
    extract_scan_frame_pdb(scan_dir, idx, template_pdb, initial_pdb)
    opt_params = read_uma_opt_params(int1_dir)
    _write_active_region(mda.Universe(initial_pdb), opt_params["frozen_atoms"],
                         output_dir, "ts2_reverse_min")
    print(f"Charge {opt_params['charge']}, multiplicity {opt_params['mult']}")

    return _do_opt(output_dir=output_dir, frozen_atoms=opt_params["frozen_atoms"],
                   charge=opt_params["charge"], mult=opt_params["mult"],
                   input_structure="int1.initial.pdb", output_structure="int1.final.pdb",
                   job_name=f"ts2min-{substrate}", label="ts2_reverse_min")


# ---------------------------------------------------------------------------
# STAGE 06g / 06i — the 06 / 06c recipe again from the 06f minimum
# ---------------------------------------------------------------------------
def prep_ts2_scan2(substrate, branch="alkoxide"):
    w = f"{HEAD_DIR}{substrate}/"
    return prep_ts2_scan(substrate, input_dir=_ts2_dir(w, branch, "rmin"),
                         output_dir=_ts2_dir(w, branch, "fwd2"), branch=branch)


def prep_ts2_endpoint_opt2(substrate, branch="alkoxide"):
    w = f"{HEAD_DIR}{substrate}/"
    return prep_ts2_endpoint_opt(substrate, int1_dir=_ts2_dir(w, branch, "rmin"),
                                 scan_dir=_ts2_dir(w, branch, "fwd2"),
                                 output_dir=_ts2_dir(w, branch, "endpt2"), branch=branch)


# ---------------------------------------------------------------------------
# STAGE 06a / 06a2 — alcohol branch entry: the TPP N4' amino hydrogen closest to
# the alkoxide O1 is transferred to O1. 06a scans O1...H down to PT_OH_END (the
# N4'-H bond follows freely); 06a2 frees the endpoint. Net charge/multiplicity and
# atom order are unchanged (the H stays in the INI residue; only its position
# moves), so int1's frozen atoms and charge carry over. 06a2 writes int1.final.pdb
# so the downstream alcohol stages read it like an int1.
# ---------------------------------------------------------------------------
def _closest_n4_hydrogen(ini_u, o1_index):
    """Index of the amino hydrogen (bonded to N4') nearest O1, plus its O1 distance."""
    n4 = ini_u.select_atoms("name N4'")
    if len(n4) != 1:
        raise ValueError(f"expected exactly 1 N4' atom in INI, found {len(n4)}")
    hs = [a for a in ini_u.atoms if a.name.startswith("H")
          and np.linalg.norm(a.position - n4[0].position) < 1.3]
    if not hs:
        raise ValueError("no hydrogens bonded to N4' found")
    o1_pos = ini_u.universe.atoms[o1_index].position
    dists = [float(np.linalg.norm(a.position - o1_pos)) for a in hs]
    best = int(np.argmin(dists))
    print(f"[06a] N4' hydrogens: "
          + ", ".join(f"{a.name}={d:.2f}A" for a, d in zip(hs, dists))
          + f" -> transferring {hs[best].name}")
    return hs[best].index, dists[best]


def prep_ts2_pt_scan(substrate):
    import shutil
    input_file = "int1.final.pdb"
    working_dir = f"{HEAD_DIR}{substrate}/"
    int1_dir = _select_int1(working_dir)
    output_dir = _ts2_dir(working_dir, "alcohol", "pt_scan")
    os.makedirs(output_dir, exist_ok=True)

    int1_file = f"{int1_dir}{input_file}"
    if not os.path.exists(int1_file):
        raise FileNotFoundError(f"{int1_file} not found — run the Int1 opt (05) first")
    int1_u = mda.Universe(int1_file)
    ini_resnum = int1_u.select_atoms("resname INI").residues[0].resnum
    ini_u = int1_u.select_atoms(f"resnum {ini_resnum}")
    ini_indexes = get_ini_indexes(ini_u)
    o1_index = ini_u[ini_indexes["O1"]].index          # alkoxide oxygen
    h_index, oh_distance = _closest_n4_hydrogen(ini_u, o1_index)
    oh_distance = round(oh_distance, 3)
    num_steps = int(abs(oh_distance - PT_OH_END) / SCAN_STEP) + 1

    # optional second lockstep coordinate: GLH613 HE2 -> INI N1' (same number of points)
    second_bond_kwargs = {}
    if PT_SCAN_GLH_N1:
        he2 = int1_u.select_atoms("resname GLH and resnum 613 and name HE2")
        if len(he2) != 1:
            raise ValueError(f"expected exactly 1 GLH613 HE2 atom, found {len(he2)}")
        n1 = ini_u.select_atoms("name N1'")      # pyrimidine N1' (get_ini_indexes' "N1" is the thiazolium N)
        if len(n1) != 1:
            raise ValueError(f"expected exactly 1 N1' atom in INI, found {len(n1)}")
        n1_index = n1[0].index
        n1_he2_distance = round(float(np.linalg.norm(he2[0].position - n1[0].position)), 3)
        second_bond_kwargs = dict(atom3=he2[0].index, atom4=n1_index,
                                  r_start2=n1_he2_distance, r_end2=PT_N1_HE2_END)
        print(f"[06a] HE2(GLH613)...N1' {n1_he2_distance:.3f} -> {PT_N1_HE2_END:.3f} Ang "
              f"(lockstep with O1...H)")

    opt_params = read_uma_opt_params(int1_dir)
    _write_active_region(int1_u, opt_params["frozen_atoms"], output_dir, "ts2_pt_scan")
    shutil.copy(int1_file, os.path.join(output_dir, input_file))
    print(f"[06a] O1...H {oh_distance:.3f} -> {PT_OH_END:.3f} Ang ({num_steps} points), "
          f"charge {opt_params['charge']}, multiplicity {opt_params['mult']}")

    return _do_scan(output_dir=output_dir, atom1=o1_index, atom2=h_index,
                    r_start=oh_distance, r_end=PT_OH_END, n_points=num_steps,
                    frozen_atoms=opt_params["frozen_atoms"],
                    charge=opt_params["charge"], mult=opt_params["mult"],
                    input_structure=input_file, output_structure="scan.final.pdb",
                    job_name=f"ts2pt-{substrate}", label="ts2_pt_scan",
                    **second_bond_kwargs)


def prep_ts2_pt_opt(substrate):
    import shutil
    working_dir = f"{HEAD_DIR}{substrate}/"
    int1_dir = _select_int1(working_dir)
    scan_dir = _ts2_dir(working_dir, "alcohol", "pt_scan")
    output_dir = _ts2_dir(working_dir, "alcohol", "pt_opt")
    os.makedirs(output_dir, exist_ok=True)

    scan_final_pdb = f"{scan_dir}scan.final.pdb"
    if not os.path.exists(scan_final_pdb):
        raise FileNotFoundError(f"{scan_final_pdb} not found — run the proton-transfer scan (06a) first")
    input_file = "scan.final.pdb"
    shutil.copy(scan_final_pdb, os.path.join(output_dir, input_file))
    opt_params = read_uma_opt_params(int1_dir)
    _write_active_region(mda.Universe(scan_final_pdb), opt_params["frozen_atoms"],
                         output_dir, "ts2_pt_opt")
    print(f"Charge {opt_params['charge']}, multiplicity {opt_params['mult']}")

    return _do_opt(output_dir=output_dir, frozen_atoms=opt_params["frozen_atoms"],
                   charge=opt_params["charge"], mult=opt_params["mult"],
                   input_structure=input_file, output_structure="int1.final.pdb",
                   job_name=f"ts2ptopt-{substrate}", label="ts2_pt_opt")


# alcohol-branch variants of 06 / 06c / 06e / 06f / 06g / 06i
def _alcohol(prep):
    def run(substrate):
        return prep(substrate, branch="alcohol")
    run.__name__ = prep.__name__ + "_alcohol"
    return run


# ordered pipeline: (numeric key, label, prep fn)
STAGES = [
    ("03", "DMC",     prep_dmc),
    ("04", "ts1_scan", prep_ts1_scan),
    ("05", "int1",    prep_int1),
    ("05b", "ts1_reverse_scan", prep_ts1_reverse_scan),
    ("05c", "ts1_reverse_min", prep_ts1_reverse_min),
    ("05e", "ts1_scan2", prep_ts1_scan2),
    ("05f", "int1_b",   prep_int1_b),
    ("05d", "int1H",   prep_int1H),
    ("06", "ts2_scan", prep_ts2_scan),
    ("06c", "ts2_endpoint_opt", prep_ts2_endpoint_opt),
    ("06e", "ts2_reverse_scan", prep_ts2_reverse_scan),
    ("06f", "ts2_reverse_min", prep_ts2_reverse_min),
    ("06g", "ts2_scan2", prep_ts2_scan2),
    ("06i", "ts2_endpoint_opt2", prep_ts2_endpoint_opt2),
    ("06a", "ts2_pt_scan", prep_ts2_pt_scan),
    ("06a2", "ts2_pt_opt", prep_ts2_pt_opt),
    ("A06", "alcohol_ts2_scan", _alcohol(prep_ts2_scan)),
    ("A06c", "alcohol_ts2_endpoint_opt", _alcohol(prep_ts2_endpoint_opt)),
    ("A06e", "alcohol_ts2_reverse_scan", _alcohol(prep_ts2_reverse_scan)),
    ("A06f", "alcohol_ts2_reverse_min", _alcohol(prep_ts2_reverse_min)),
    ("A06g", "alcohol_ts2_scan2", _alcohol(prep_ts2_scan2)),
    ("A06i", "alcohol_ts2_endpoint_opt2", _alcohol(prep_ts2_endpoint_opt2)),
    ("06d", "ts2H_scan", prep_ts2H_scan),
    ("07", "int2",    prep_int2),
    ("08", "int2H",   prep_int2H),
    ("09", "neb_ts1", prep_neb_ts1),
    ("10", "neb_ts2", prep_neb_ts2),
]

# spec.kind -> in-process runner from utils. The conservative optimizer settings
# (fmax/maxstep/alpha) live in each spec's kwargs — set once in the prep so they
# feed both the rendered UMA_*.py record and this in-process run. The three
# orca_* kinds share their runners across opt/scan/neb since the actual
# per-kind difference is already baked into the rendered .inp file.
RUNNERS = {
    "opt": run_ase_uma_opt,
    "scan": run_ase_uma_scan,
    "neb": run_ase_uma_neb,
    "orca_opt": run_orca_uma_opt,
    "orca_scan": run_orca_uma_scan,
    "orca_neb": run_orca_uma_neb,
}


# ---------------------------------------------------------------------------
# driver — load shared resources once (ASE predictor and/or the UMA server
# for Orca), then prep + calc each stage in-process
# ---------------------------------------------------------------------------
def run_pipeline(stages, substrates, prep_only):
    global TETHER_REFERENCE
    needs_ase = any(v == "ase" for v in BACKEND.values())
    needs_orca = any(v == "orca" for v in BACKEND.values())

    predictor = None
    uma_server = None
    try:
        if not prep_only:
            if needs_ase:
                _, ase_device = _resolve_device(UMA_DEVICE)
                print(f"Loading UMA model once (device={ase_device}) ...", flush=True)
                predictor = load_uma_predictor(model=UMA_MODEL, device=ase_device,
                                               inference_settings=UMA_INFERENCE)
            if needs_orca:
                uma_server, _ = start_uma_server(UMA_DEVICE, uma_python=UMA_PYTHON,
                                                 uma_wrapper_dir=UMA_WRAPPER_DIR)

        for substrate in substrates:
            sub = str(substrate)
            TETHER_REFERENCE = f"{HEAD_DIR}{sub}/cluster_reference.pdb"
            if PREBUILT_CLUSTER and "03" not in [k for k, _, _ in stages] \
                    and not os.path.exists(TETHER_REFERENCE):
                raise FileNotFoundError(f"{TETHER_REFERENCE} not found — run stage 03 with "
                                        f"--prebuilt-cluster first")
            for key, label, prep_fn in stages:
                print(f"\n=== [{sub}] stage {key} [{label}] : prep ===", flush=True)
                spec = prep_fn(sub)

                if prep_only:
                    print(f"  [prep-only] rendered {spec.kind} job in {spec.output_dir}",
                          flush=True)
                    continue

                print(f"=== [{sub}] stage {key} [{label}] : calc ({spec.kind}) ===",
                      flush=True)
                RUNNERS[spec.kind](predictor, spec.output_dir, **spec.kwargs)

                if not (os.path.exists(spec.output_file)
                        and os.path.getsize(spec.output_file) > 0):
                    raise RuntimeError(
                        f"stage {key} [{label}] for substrate {sub} produced no "
                        f"output: {spec.output_file}")
                print(f"  ok -> {spec.output_file}", flush=True)
    finally:
        if uma_server is not None:
            stop_uma_server(uma_server)

    print("\nPrep-only complete." if prep_only else "\nAll stages complete!",
          flush=True)


def parse_args():
    keys = [k for k, _, _ in STAGES]
    p = argparse.ArgumentParser(description="Run the full DMC pipeline (03-10) in-process.")
    p.add_argument("--stages", default=",".join(keys),
                   help=f"comma list of stage keys to run (default all: {','.join(keys)})")
    p.add_argument("--substrates", default=",".join(str(s) for s in SUBSTRATES),
                   help="comma list of donor substrates (default from CONFIG)")
    p.add_argument("--r-fixed", type=int, default=None,
                   help="override R_FIXED, the fixed-shell inclusion radius "
                        f"(default from CONFIG, currently {R_FIXED}); also "
                        "recomputes HEAD_DIR and ACTIVE_RESIDUES_FILEPATH")
    p.add_argument("--r-free", type=int, default=None,
                   help="override R_FREE, the active-region radius "
                        f"(default from CONFIG, currently {R_FREE}); also "
                        "recomputes HEAD_DIR and ACTIVE_RESIDUES_FILEPATH")
    p.add_argument("--prep-only", action="store_true",
                   help="build geometries + render jobs only; skip model load and calc")
    p.add_argument("--device", choices=["cpu", "gpu", "auto"], default=None,
                   help="override UMA_DEVICE (default from CONFIG, currently "
                        f"{UMA_DEVICE!r}) — pass explicitly from a submit "
                        "script so it doesn't rely on implicit CUDA detection")
    p.add_argument("--head-dir", default=None,
                   help="override HEAD_DIR, the root output directory "
                        f"(default {HEAD_DIR!r})")
    p.add_argument("--water-selection-mode", choices=["distance", "residues"],
                   default=None,
                   help="which waters are INCLUDED in the cluster (default from CONFIG, "
                        f"currently {WATER_SELECTION_MODE!r}): 'distance' = waters within "
                        "R_WATER_SELECTION of the reactive core, 'residues' = waters "
                        "within R_WATER_SELECTION of any cluster residue")
    p.add_argument("--r-water-selection", type=int, default=None,
                   help="override R_WATER_SELECTION, the water-inclusion radius "
                        f"(default from CONFIG, currently {R_WATER_SELECTION})")
    p.add_argument("--water-free-mode", choices=["all", "none", "distance"],
                   default=None,
                   help="which included waters are MOBILE (default from CONFIG, "
                        f"currently {WATER_FREE_MODE!r}): 'all' = every cluster water "
                        "free, 'none' = every water frozen, 'distance' = waters within "
                        "R_FREE of the reactive core free")
    p.add_argument("--n-closest-waters", type=int, default=None,
                   help="keep only the X waters closest to the substrate C2 atom and "
                        "remove all others (applied once at stage 03); default "
                        f"(currently {N_CLOSEST_WATERS!r}) keeps every water selected by "
                        "WATER_SELECTION_MODE")
    p.add_argument("--ca-freeze-mode", choices=["terminal", "all"], default=None,
                   help="how free-region Cα atoms are frozen (default from CONFIG, "
                        f"currently {CA_FREEZE_MODE!r}): 'terminal' = only free residues "
                        "at a one-sided boundary with the fixed shell, 'all' = every Cα "
                        "of every free protein residue")
    p.add_argument("--md-head-dir", default=None,
                   help=f"override MD_HEAD_DIR, where stage 03 reads MD frames (default {MD_HEAD_DIR!r})")
    p.add_argument("--source-pdb", default=None,
                   help="MD frame stage 03 reads, relative to {MD_HEAD_DIR}{s}/MD/run/ "
                        f"(default {SOURCE_PDB!r})")
    p.add_argument("--prebuilt-cluster", default=None,
                   help="stage 03 optimizes this cluster PDB (built by prep_systems 02/03, the "
                        "metadynamics build) instead of cutting one from the MD frame; nothing "
                        "is frozen and every Calpha is two-tier tethered in every stage. Pass it "
                        "on every run, including resumes")
    p.add_argument("--ase-only", action="store_true",
                   help="run every job type (opt/scan/neb) with the Ase backend")
    p.add_argument("--model", default=None,
                   help=f"UMA model for the Ase backend (default {UMA_MODEL!r})")
    p.add_argument("--inference-settings", default=None,
                   help=f"fairchem inference preset for the Ase backend (default {UMA_INFERENCE!r})")
    p.add_argument("--fmax", type=float, default=None,
                   help=f"Ase optimizer convergence, eV/Ang (default {FMAX})")
    p.add_argument("--maxstep", type=float, default=None,
                   help=f"cap on the LBFGS per-iteration displacement, Ang (default {MAXSTEP})")
    p.add_argument("--max-steps-opt", type=int, default=None,
                   help=f"LBFGS step cap for stationary opts (default {MAX_STEPS_OPT})")
    p.add_argument("--max-steps-scan", type=int, default=None,
                   help=f"LBFGS step cap per scan point (default {MAX_STEPS_SCAN})")
    p.add_argument("--fmax-scan", type=float, default=None,
                   help="Ase convergence per scan point, eV/Ang (default: --fmax)")
    p.add_argument("--n-images", type=int, default=None,
                   help=f"moving NEB images between endpoints (default {N_IMAGES})")
    p.add_argument("--neb-fmax", type=float, default=None,
                   help=f"NEB convergence, eV/Ang (default {NEB_FMAX})")
    p.add_argument("--neb-max-steps", type=int, default=None,
                   help=f"FIRE step cap per NEB phase (no-climb, climb) (default {NEB_MAX_STEPS})")
    return p.parse_args()


def main():
    global UMA_DEVICE, R_FIXED, R_FREE, HEAD_DIR, WATER_FREE_MODE, CA_FREEZE_MODE
    global WATER_SELECTION_MODE, R_WATER_SELECTION
    global N_CLOSEST_WATERS
    global ACTIVE_RESIDUES_FILEPATH, CLUSTER_RESIDS, FREE_RESIDS, FIXED_RESIDS
    global HBOND_ADDED_RESIDS
    global MD_HEAD_DIR, SOURCE_PDB, UMA_MODEL, FMAX, MAXSTEP, MAX_STEPS_OPT, MAX_STEPS_SCAN
    global PREBUILT_CLUSTER, UMA_INFERENCE
    global FMAX_SCAN, N_IMAGES, NEB_FMAX, NEB_MAX_STEPS
    args = parse_args()
    if args.prebuilt_cluster is not None:
        PREBUILT_CLUSTER = os.path.abspath(args.prebuilt_cluster)
        print(f"Prebuilt cluster: {PREBUILT_CLUSTER} (no frozen atoms, two-tier Calpha tethers "
              f"k {CA_TETHER_K_TERMINAL:g}/{CA_TETHER_K_INTERIOR:g})")
    if args.device is not None:
        UMA_DEVICE = args.device
    if args.md_head_dir is not None:
        MD_HEAD_DIR = args.md_head_dir.rstrip("/") + "/"
    if args.source_pdb is not None:
        SOURCE_PDB = args.source_pdb
    print(f"Stage 03 MD frame: {MD_HEAD_DIR}<s>/MD/run/{SOURCE_PDB}")
    if args.ase_only:
        for job_type in BACKEND:
            BACKEND[job_type] = "ase"
    print(f"Backends: {BACKEND}")
    if args.model is not None:
        UMA_MODEL = args.model
    if args.inference_settings is not None:
        UMA_INFERENCE = args.inference_settings
    if args.fmax is not None:
        FMAX = args.fmax
    if args.maxstep is not None:
        MAXSTEP = args.maxstep
    if args.max_steps_opt is not None:
        MAX_STEPS_OPT = args.max_steps_opt
    if args.max_steps_scan is not None:
        MAX_STEPS_SCAN = args.max_steps_scan
    if args.fmax_scan is not None:
        FMAX_SCAN = args.fmax_scan
    if args.n_images is not None:
        N_IMAGES = args.n_images
    if args.neb_fmax is not None:
        NEB_FMAX = args.neb_fmax
    if args.neb_max_steps is not None:
        NEB_MAX_STEPS = args.neb_max_steps
    print(f"Ase optimizer: model={UMA_MODEL} ({UMA_INFERENCE}) fmax opt/scan={FMAX}/"
          f"{FMAX if FMAX_SCAN is None else FMAX_SCAN} maxstep={MAXSTEP} "
          f"max_steps opt/scan={MAX_STEPS_OPT}/{MAX_STEPS_SCAN}")
    print(f"NEB: {N_IMAGES} images, fmax {NEB_FMAX}, max_steps {NEB_MAX_STEPS} per phase")
    if args.water_selection_mode is not None:
        WATER_SELECTION_MODE = args.water_selection_mode
        print(f"Water inclusion: WATER_SELECTION_MODE={WATER_SELECTION_MODE}")
    if args.r_water_selection is not None:
        R_WATER_SELECTION = args.r_water_selection
        print(f"Water inclusion radius: R_WATER_SELECTION={R_WATER_SELECTION}")
    if args.water_free_mode is not None:
        WATER_FREE_MODE = args.water_free_mode
        print(f"Water mobility: WATER_FREE_MODE={WATER_FREE_MODE}")
    if args.ca_freeze_mode is not None:
        CA_FREEZE_MODE = args.ca_freeze_mode
        print(f"Free-region Cα freezing: CA_FREEZE_MODE={CA_FREEZE_MODE}")
    if args.n_closest_waters is not None:
        N_CLOSEST_WATERS = args.n_closest_waters
        print(f"Water selection: N_CLOSEST_WATERS={N_CLOSEST_WATERS} "
              f"(only these many waters closest to substrate C2 are kept)")
    if args.r_fixed is not None or args.r_free is not None:
        if args.r_fixed is not None:
            R_FIXED = args.r_fixed
        if args.r_free is not None:
            R_FREE = args.r_free
        # R_FIXED/R_FREE feed these module-level paths + residue sets, which were
        # computed at import from the CONFIG defaults — recompute them now so the
        # CLI override actually takes effect everywhere they're used.
        HEAD_DIR = (f"/projects/p30041/gbf4422/5EJ5/cluster_cutoff_all_waters_active/"
                    f"R_Fixed_0{R_FIXED}/R_Free_0{R_FREE}/")
        ACTIVE_RESIDUES_FILEPATH = (
            f"/projects/p30041/gbf4422/Generate_QMMM_Geometries/5EJ5/"
            f"First_Half_Active_Residues/R_Fixed_0{R_FIXED}/"
            f"DMC_rfixed_{R_FIXED}_rfree_{R_FREE}_active_residues.csv")
        CLUSTER_RESIDS, FREE_RESIDS = _load_residue_sets()
        CLUSTER_RESIDS, FREE_RESIDS, HBOND_ADDED_RESIDS = \
            _augment_cluster_with_hbond_partners(CLUSTER_RESIDS, FREE_RESIDS)
        FIXED_RESIDS = sorted(set(CLUSTER_RESIDS) - set(FREE_RESIDS))
        print(f"R_FIXED={R_FIXED}, R_FREE={R_FREE}")
        print(f"Active residues: ACTIVE_RESIDUES_FILEPATH={ACTIVE_RESIDUES_FILEPATH}")
        print(f"Pipeline will be run in: HEAD_DIR={HEAD_DIR}")
    if args.head_dir is not None:
        # override HEAD_DIR
        HEAD_DIR = args.head_dir.rstrip("/") + "/"
        print(f"Pipeline will be run in: HEAD_DIR={HEAD_DIR}")

    wanted = [k.strip() for k in args.stages.split(",") if k.strip()]
    stages = [s for s in STAGES if s[0] in wanted]
    if not stages:
        sys.exit(f"no valid stages in --stages={args.stages!r}")
    substrates = [s.strip() for s in args.substrates.split(",") if s.strip()]

    run_pipeline(stages, substrates, prep_only=args.prep_only)


if __name__ == "__main__":
    main()
