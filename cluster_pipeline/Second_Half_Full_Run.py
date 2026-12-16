"""Second_Half_Full_Run.py — single-process driver for the AMC pipeline (13-19).

Combines the per-stage prep scripts 13-17 (plus ts3/ts4 NEB stages 18-19) into
one run, the same way DMC_Full_Run.py combines 03-10. Each stage:

    1. prep : build the geometry with MDAnalysis (reads the previous stage's
       *.final.pdb) and render the UMA job files into the stage dir. Also records
       frozen atoms / charge / mult in UMA_Opt.py so a later stage can recover
       them (read_uma_opt_params).
    2. calc : run the opt / scan / neb IN-PROCESS, using the UMA potential via
       either Ase (in-process, reusing a single model loaded once for the
       whole run) or Orca (its own ExtOpt/Scan/NEB-TS, run as a blocking
       subprocess against a shared UMA_server.py) — see BACKEND below.

This whole script is meant to run as one SLURM job: the UMA model is loaded once
and reused across every stage, so there is no re-queueing and no repeated model
loads. Nothing runs on the login node and there is no polling.

The cluster is cut from the SAME residues as the first half. The DMC
active-residue CSV and the DMC H-bond CSV are loaded in DMC numbering, augmented
exactly as DMC_Full_Run does, and only then mapped into AMC numbering
(_dmc_to_amc_resid): the two MD systems differ only in where the reacting
cofactor sits. Second_Half_Active_Residues/ and hbond_results_AMC/ are no longer
read — both halves must share a pocket for their barriers to be comparable.

Stage 13 reads a trimmed frame from the guarded 50 ns runs under
{MD_HEAD_DIR}{s}/{s}_{s}/MD/{MD_RUN_SUBDIR}/. Those dirs ship equil.rst and
mdcrd_equil.nc but no trimmed PDB, so produce one first with
    python extract_equil_frames.py --system amc --source rst <substrate>
Scripts 04/05 (the tleap build and the completed-MD post-processing) are
intentionally not part of this driver, for the same reason DMC_Full_Run excludes
01/02: an external Amber MD job has to run in between.

Only homo-coupled pairs (donor == acceptor == substrate) are handled, matching
scripts 13-17's own "if donor_substrate != acceptor_substrate: continue" filter.

Charge fix vs. script 13: the original script crosses the ACC/INO base charges
and checks the plural `acceptor_substrates` list (always False) instead of the
singular `acceptor_substrate` when deciding the acceptor's extra -1. This
driver assigns each residue its own base charge plus its own extra-negative
charge (ACC from the acceptor substrate, INO from the donor substrate) — see
prep_amc below.

ts4 note: unlike the first half's ts2, ts4 is NOT a decarboxylation. It is the
C1-C2 adduct cleaving to release the product and regenerate the TPP ylide, so it
is a plain C-C scan with no CO2 angle coordinate and no extended scan.

Stage order and I/O (H = HEAD_DIR, s = substrate). 17 precedes 16e because the
ts4 reverse scan starts from the relaxed Int4 that 17 produces:

    13 AMC opt    MD frame                    -> {H}/{s}/07_AMC/initial_opt/AMC.final.pdb
    14 ts3 scan   07_AMC/initial_opt/...pdb   -> {H}/{s}/08_ts3/scan/scan.final.pdb
                  (C-C plus, by default, the concerted O-H proton transfer)
    15 int3 opt   08_ts3/scan/scan.final.pdb  -> {H}/{s}/09_int3/int3.final.pdb
    15b ts3 rev.  09_int3/int3.final.pdb      -> {H}/{s}/08_ts3/reverse_scan/reverse_scan.final.pdb
                  (C-C only: the O-H transfer is deliberately not reversed, so the
                  15c minimum may be the proton-transferred isomer — see _proton_state)
    15c ts3 min   08_ts3/reverse_scan/*       -> {H}/{s}/07_AMC/opt_from_scan/AMC.final.pdb
                  (lowest reverse-scan point with C-C > REVERSE_MIN_MIN_DIST, free opt)
    15e ts3 scan2 07_AMC/opt_from_scan/*      -> {H}/{s}/08_ts3/scan2/scan.final.pdb
    15f int3_b    08_ts3/scan2/scan.final.pdb -> {H}/{s}/09_int3_b/int3.final.pdb
    16 ts4 scan   lowest int3                 -> {H}/{s}/10_ts4/scan/scan.final.pdb
    17 int4 opt   10_ts4/scan/scan.final.pdb  -> {H}/{s}/11_int4/int4.final.pdb
    16e ts4 rev.  11_int4/int4.final.pdb      -> {H}/{s}/10_ts4/reverse_scan/reverse_scan.final.pdb
    16f ts4 min   10_ts4/reverse_scan/*       -> {H}/{s}/10_ts4/opt_from_scan/int3.final.pdb
                  (lowest reverse-scan point with C1-C2 < REVERSE4_MIN_MAX_DIST, free opt)
    16g ts4 scan2 10_ts4/opt_from_scan/*      -> {H}/{s}/10_ts4/scan2/scan.final.pdb
    16h int4_b    10_ts4/scan2/scan.final.pdb -> {H}/{s}/11_int4_b/int4.final.pdb
    18 ts3 NEB    lowest AMC + lowest int3    -> {H}/{s}/08_ts3/neb/ts3.guess.pdb
       (endpoints chosen by energy, logged to endpoint_choice.txt; also feeds
       ts3/reverse_scan's highest-energy frame to Orca as a TS_PDBFile guess,
       when 15b has run with the Ase scan backend)
    19 ts4 NEB    lowest int3 + lowest int4   -> {H}/{s}/10_ts4/neb/ts4.guess.pdb

    python Second_Half_Full_Run.py                 # run the whole pipeline
    python Second_Half_Full_Run.py --stages 13,14   # only these stages
    python Second_Half_Full_Run.py --substrates 6
    python Second_Half_Full_Run.py --prep-only      # build geometries only, no model/calc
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
# CONFIG — set once for the whole run
# ---------------------------------------------------------------------------
# Fixed-shell / free-region scheme (mirrors DMC_Full_Run.py): R_FIXED is the constant outer
# cluster radius (the QM region), R_FREE the swept radius of the region allowed to move.
# CLUSTER_RESIDS build the QM region, FREE_RESIDS move, FIXED = CLUSTER - FREE are frozen.
R_FIXED = 5 # distance from ACC, INO, or MG atoms where residues are included (whole cluster)
R_FREE = 5  # distance from ACC, INO, or MG where residues are active (allowed to move)
# --- water handling: two independent controls ------------------------------
# (1) INCLUSION — which waters are part of the cluster model (see _cluster_water_selection):
#   "distance" — waters within R_WATER_SELECTION of the reactive core (ACC/INO/MG)
#   "residues" — waters within R_WATER_SELECTION of ANY cluster residue
WATER_SELECTION_MODE = "distance"
R_WATER_SELECTION = 10  # Ang; radius used by WATER_SELECTION_MODE
# (2) MOBILITY — which included waters may move (see _free_water_resids):
#   "distance" — cluster waters within R_FREE of the reactive core are free
#   "all"      — every water in the cluster is free (the default)
#   "none"     — every water is frozen
WATER_FREE_MODE = "all"
# how Cα atoms in the free region are frozen:
#   "terminal" — only free residues at a one-sided boundary with the fixed shell (default)
#   "all"      — every Cα of every free protein residue
CA_FREEZE_MODE = "terminal"
# if set to an int X, keep only the X waters closest to the acceptor C2 atom and
# remove all other waters from the system; None keeps every water selected by
# WATER_SELECTION_MODE (the default). Applied once at stage 13 (prep_amc).
N_CLOSEST_WATERS = None

HEAD_DIR = "/projects/p30041/gbf4422/5EJ5/metadynamics/second_half/"
# the guarded 50 ns AMC runs (prep_systems 04 -> Amber); stage 13 reads SOURCE_PDB from
# {MD_HEAD_DIR}{s}/{s}_{s}/{MD_RUN_SUBDIR}/. Those dirs ship equil.rst / mdcrd_equil.nc but
# no trimmed frame — produce one with extract_equil_frames.py --system amc.
MD_HEAD_DIR = "/projects/p30041/gbf4422/5EJ5/MD_Final/AMC/"
MD_RUN_SUBDIR = "run_guarded"          # "run" for the older MD_Equilibration layout
SOURCE_PDB = "equil_end_trimmed.pdb"   # relative to the run dir


def _head_dir(r_fixed, r_free):
    """--r-fixed / --r-free output root, mirroring DMC_Full_Run's own override layout but
    under a second_half/ segment so the two halves can never write into the same tree."""
    return ("/projects/p30041/gbf4422/5EJ5/cluster_cutoff_all_waters_active/"
            f"second_half/R_Fixed_0{r_fixed}/R_Free_0{r_free}/")


# AMC numbering throughout — these index AMC frames directly and are NOT mapped.
# They must stay defined above _build_residue_sets, which uses intermediate_resid as the
# image of DMC's reacting TPP (see _dmc_to_amc_resid).
intermediate_resid = 1116 # need to specify if there is more than one INO in the system
Mg_resid = 557 # need to specify if there is more than one MG in the system
reference_sel = f"resname ACC or resid {intermediate_resid} or resid {Mg_resid}"


# The cluster is cut from the SAME residues as the first half: the DMC active-residue CSV
# and the DMC H-bond CSV are loaded in DMC numbering, augmented exactly as DMC_Full_Run does,
# and only then mapped into AMC numbering (see _dmc_to_amc_resid). Second_Half_Active_Residues/
# and hbond_results_AMC/ are no longer used — the two halves must share a pocket for their
# barriers to be comparable.
def _dmc_active_residues_csv(r_fixed, r_free):
    return ("/projects/p30041/gbf4422/Generate_QMMM_Geometries/5EJ5/"
            f"First_Half_Active_Residues/R_Fixed_0{r_fixed}/"
            f"DMC_rfixed_{r_fixed}_rfree_{r_free}_active_residues.csv")


ACTIVE_RESIDUES_FILEPATH = _dmc_active_residues_csv(R_FIXED, R_FREE)

# combined active-site H-bond pairs (from analyze_active_site_hbonds.py): any pair
# with >50% occupancy in at least one substrate. When a residue already in the
# cutoff (CLUSTER_RESIDS) H-bonds a partner just outside it, that partner is pulled
# into the cluster so the H-bond is captured whole. See _augment_cluster_with_hbond_partners.
# This is the DMC (first-half) CSV, read in DMC numbering before the mapping step.
COMBINED_HBOND_CSV = "/projects/p30041/gbf4422/5EJ5/MD_Equilibration/hbond_results/combined_over50_hbond_pairs.csv"
INCLUDE_HBOND_PARTNERS = True   # master toggle for the H-bond-partner augmentation
HBOND_PARTNERS_FREE = True      # False: pulled-in partners join the frozen fixed shell
                                # (in CLUSTER, not FREE); True: also make them active

SUBSTRATES = [6]        # homo-coupled donor==acceptor substrates to run
UMA_DEVICE = "cpu"      # "cpu", "gpu", or "auto" (uses gpu if CUDA is visible, else cpu)

# Orca + UMA paths — cluster-specific, override these when running on a
# different cluster (defaults below match DMC_Full_Run.py's own Quest
# fallbacks; see that file's comment for why ORCA_PATH points at a manual
# orca_6_1_1 install rather than the orca/6.1.0 module: 6.1.0 has a "Cannot
# open hostnames" bug in NEB/ExtOpt runs that 6.1.1 fixes)
ORCA_PATH = "/gpfs/projects/p30041/gbf4422/packages/orca_6_1_1/orca"
ORCA_MODULE_LOAD = "module load mpi/openmpi-4.1.7-gcc-12.4.0"
UMA_WRAPPER_DIR = "/projects/p30041/gbf4422/packages/ORCA_wrapper_UMA"
UMA_PYTHON = "/projects/p30041/gbf4422/envs/uma-env/bin/python3"

# which driver each job type uses to run the UMA potential: "ase" (in-process,
# default) or "orca" (ORCA's own ExtOpt/Scan/NEB-TS, run as a blocking
# subprocess against a shared UMA_server.py — see utils.write_orca_uma_*).
# All-"ase" matches how the first half is actually run in production (see
# 5EJ5/Shots_on_Goal/substrate_4/submit_sog_sub4.sh, which passes --ase-only).
# Note PREBUILT_CLUSTER requires all-"ase": Calpha tethers only reach the Ase
# runners, so an Orca stage would be both unfrozen and untethered (see main).
BACKEND = {"opt": "ase", "scan": "ase", "neb": "ase"}
# cores per Orca job: an int, or "auto" (all cores available to this SLURM
# allocation — avoids guessing a count that could oversubscribe or undersize
# a standalone resubmission)
ORCA_NPROCS = "auto"
ORCA_MAXCORE = 3000    # MB per core for Orca jobs
# Orca NEB flavor (Ase-backend NEBs are unaffected — they're always
# climbing-image, see ase_uma_neb.py's CLIMB): "NEB-TS" runs the
# climbing-image band and then, if a barrier is found, a real TS
# optimization from the CI image; "NEB-CI" stops after the CI band (cheaper,
# but the TS guess is never Hessian-refined). See write_orca_uma_neb.
NEB_METHOD = "NEB-CI"
# Orca-only NEB iteration cap (%neb Maxiter). None leaves Orca's own default
# in place; has no effect on the Ase backend (see NEB_MAX_STEPS below).
NEB_MAXITER = None

# chemistry constants (shared across stages, from scripts 13-17)
SUBSTRATE = "ACC"                          # acceptor residue name
INTERMEDIATE = "INO"                       # TPP-derived intermediate residue name
ACC_BASE_CHARGE = -1                       # acceptor carries a CO2 group
INO_BASE_CHARGE = -3                       # INO with the alkoxide protonated
EXTRA_NEG_SUBSTRATES = {"4", "6", "11", "16"}  # carry an additional -1 charge
RESIDUE_CHARGE_DICT = {
    "ARG": 1, "LYS": 1, "HIP": 1, "ASP": -1, "GLU": -1, "MG": 2, "TPP": -3,
}
TS3_CC_END = 1.53      # Angstroms, C-C bond fully formed
TS3_STEP = 0.1         # Angstroms per relaxed-scan step (= DMC's SCAN_STEP)
TS3_INCLUDE_H_SCAN = True   # drive the O-H proton transfer with the C-C scan
TS3_OH_END = 1.0       # Angstroms, O-H bond fully formed
# ts4 is the adduct cleaving to release the product and REGENERATE the TPP ylide: a plain
# C1-C2 scan. There is no CO2 here (that happened in the first half, at ts2), so unlike
# DMC_Full_Run's ts2 there is no O-C3-O angle to drive toward linear and no extended scan.
TS4_CC_END = 3.5       # Angstroms, C1-C2 adduct bond broken
TS4_STEP = 0.1         # Angstroms per relaxed-scan step
# 15b always scans out to this C-C distance rather than back to the forward scan's start
REVERSE_SCAN_END_DIST = 3.5  # Angstroms
# 15c start = lowest-energy ts3 reverse-scan point with C-C ABOVE this
REVERSE_MIN_MIN_DIST = 2.5   # Angstroms
# 16e reverse-scan end C1-C2 distance; None = Int3's own C1-C2
TS4_REVERSE_END = None
# 16f start = lowest-energy ts4 reverse-scan point with C1-C2 BELOW this
REVERSE4_MIN_MAX_DIST = 2.0  # Angstroms
N_IMAGES = 8           # moving NEB images between endpoints (excludes the
                       # two endpoints). None leaves Orca's own default in
                       # place; the Ase backend falls back to 8 when unset.
# Iteration cap for each NEB (applied to BOTH the band relaxation and the
# climbing-image phase, so worst case is 2x this many force-eval sweeps). The
# NEB only has to shape the band enough to pick the highest-energy image as a
# TS guess (later refined by a real TS opt), so it does not need to fully
# converge; 300 stops a pathological run without truncating a healthy one.
NEB_MAX_STEPS = 300
# NEB only needs a TS guess (highest-energy image), later refined by a real TS
# opt, so it converges to a looser force tolerance than the stationary-point opts
NEB_FMAX = 0.03        # eV/Ang, NEB-only convergence (opts still use FMAX)

# --- UMA optimizer settings ---
# These are the values the first half is actually run with in production
# (5EJ5/Shots_on_Goal/substrate_4/submit_sog_sub4.sh), not DMC_Full_Run.py's own looser
# module defaults, so a second-half run is comparable to a first-half run out of the box.
FMAX    = 0.005     # eV/Ang optimizer convergence
FMAX_SCAN = 0.01    # eV/Ang per scan point; None = FMAX
MAXSTEP = 0.03      # Ang, cap on the LBFGS per-iteration displacement (ASE default 0.2)
ALPHA   = 100.0     # LBFGS initial inverse-Hessian curvature (default 70; higher = smaller steps)
MAX_STEPS_OPT  = 10000  # LBFGS step cap for Ase stationary opts
MAX_STEPS_SCAN = 3000   # LBFGS step cap per Ase scan point
UMA_MODEL = "uma-s-1p2p1"   # predictor loaded for the Ase backend
UMA_INFERENCE = "batch"     # fairchem inference preset (FP32, no compile)

# --- prebuilt cluster (the metadynamics build: Enzyme_Metadynamics_Scripts/prep_systems) ---
# When set (--prebuilt-cluster), stage 13 optimizes that cluster PDB as built instead of cutting
# one from the MD frame. Nothing is frozen; every protein Calpha carries the same two-tier
# harmonic tether the metadynamics driver uses (fragment-end Calpha k_TERMINAL, interior
# k_INTERIOR), always pulled toward its position in the built PDB (copied to
# {H}/{s}/cluster_reference.pdb), in every stage. Requires an all-"ase" BACKEND.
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

    Reads COMBINED_HBOND_CSV (produced by analyze_active_site_hbonds_AMC.py: every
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
            f"Generate it with analyze_active_site_hbonds_AMC.py or set "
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


# ---------------------------------------------------------------------------
# DMC -> AMC residue renumbering
# ---------------------------------------------------------------------------
# The first- and second-half MD systems both have exactly 1117 non-water residues, in the
# same order apart from where the reacting cofactor sits. Verified resname-for-resname over
# all 1117 residues for substrates 4/6/11/16, on both the MD_Equilibration trimmed frames
# and MD_Final/AMC/.../prep/unsolvated_complex.pdb — 0 mismatches:
#
#   DMC 1-556      protein A         -> AMC 1-556      (identity)
#   DMC 557  TPP   reacting cofactor -> AMC 1116 INO   (moved to the end of the system)
#   DMC 558  MG    reacting Mg       -> AMC 557  MG    \
#   DMC 559-1114   protein B         -> AMC 558-1113    | everything in between
#   DMC 1115 TPP   spectator         -> AMC 1114 TPP    | shifts down by one
#   DMC 1116 MG    spectator         -> AMC 1115 MG    /
#   DMC 1117 DON   donor slot        -> AMC 1117 ACC   (identity)
#
# Independent check: run_guarded/guards_start.txt references Arg 664, which is DMC's Arg665.
N_NONWATER_RESIDUES = 1117
DMC_REACTING_COFACTOR_RESID = 557          # TPP, in DMC numbering
AMC_LANDMARKS = {557: "MG", 1114: "TPP", 1115: "MG", 1116: "INO", 1117: "ACC"}


def _dmc_to_amc_resid(r):
    """Map one DMC-numbered residue id into AMC numbering (see the table above)."""
    r = int(r)
    if r < 1 or r > N_NONWATER_RESIDUES:
        raise ValueError(f"resid {r} is outside 1..{N_NONWATER_RESIDUES} — not a non-water "
                         f"residue of the first-half MD system, so it has no AMC image")
    if r < DMC_REACTING_COFACTOR_RESID:
        return r
    if r == DMC_REACTING_COFACTOR_RESID:
        return intermediate_resid              # 1116, the AMC INO
    if r == N_NONWATER_RESIDUES:
        return N_NONWATER_RESIDUES             # 1117, the DON slot -> ACC
    return r - 1


def _map_resids_dmc_to_amc(resids, what):
    """Map a DMC-numbered resid list into AMC numbering, refusing any collision."""
    mapped, seen = [], {}
    for r in resids:
        a = _dmc_to_amc_resid(r)
        if a in seen:
            raise ValueError(f"{what}: DMC resids {seen[a]} and {r} both map to AMC {a} — "
                             f"the DMC->AMC residue mapping is not injective")
        seen[a] = int(r)
        mapped.append(a)
    return sorted(mapped)


def _build_residue_sets():
    """Load the DMC CLUSTER/FREE sets, run the H-bond augmentation on them (all in DMC
    numbering, so the H-bond CSV's own residue ids and labels stay mutually consistent),
    then map the whole result into AMC numbering.

    Called once at import and again on any --r-fixed / --r-free override, so the override
    path can never skip the augmentation — which it silently did before.
    """
    dmc_cluster, dmc_free = _load_residue_sets()
    dmc_cluster, dmc_free, added_dmc = _augment_cluster_with_hbond_partners(
        dmc_cluster, dmc_free)
    cluster = _map_resids_dmc_to_amc(dmc_cluster, "CLUSTER RESIDUES")
    free = _map_resids_dmc_to_amc(dmc_free, "FREE RESIDUES")

    # the AMC reactive core must have survived the mapping
    for resid, role in ((Mg_resid, "MG"), (intermediate_resid, "INO"),
                        (N_NONWATER_RESIDUES, "ACC")):
        if resid not in cluster:
            raise ValueError(
                f"AMC resid {resid} ({role}) is not in the mapped CLUSTER set — check that "
                f"{ACTIVE_RESIDUES_FILEPATH} contains DMC 557 (TPP), 558 (MG) and 1117 (DON)")

    print(f"[resid-map] source {ACTIVE_RESIDUES_FILEPATH}")
    print(f"[resid-map] DMC->AMC: {len(cluster)} cluster / {len(free)} free residues; "
          f"reactive core AMC {Mg_resid} MG, {intermediate_resid} INO, "
          f"{N_NONWATER_RESIDUES} ACC (from DMC {DMC_REACTING_COFACTOR_RESID} TPP, 558 MG, "
          f"{N_NONWATER_RESIDUES} DON)")
    return cluster, free, added_dmc


def _assert_amc_landmarks(universe, source):
    """Fail loudly if a frame's residue numbering is not the one the DMC->AMC map assumes.

    Cheap, and it runs once per substrate at stage 13. The usual cause of a failure is a
    trimmed frame built without the spectator TPP: dropping it shifts every residue above
    1113 down by one, and the cut cluster then silently picks up the wrong residues.
    """
    nonwater = universe.select_atoms("not resname WAT").residues
    n = len([r for r in nonwater if int(r.resid) <= N_NONWATER_RESIDUES])
    if n != N_NONWATER_RESIDUES:
        raise ValueError(f"{source}: {n} non-water residues in 1..{N_NONWATER_RESIDUES}, "
                         f"expected {N_NONWATER_RESIDUES}")
    for resid, resname in AMC_LANDMARKS.items():
        found = list(universe.select_atoms(f"resid {resid}").residues.resnames)
        if found != [resname]:
            raise ValueError(
                f"{source}: resid {resid} is {found}, expected [{resname!r}] — this frame's "
                f"numbering does not match the DMC->AMC residue map. Re-extract it with "
                f"extract_equil_frames.py --system amc (the spectator TPP must be KEPT, or "
                f"everything above resid 1113 shifts by one).")


# HBOND_ADDED_RESIDS_DMC stays in DMC numbering: it is print-only (never used as a
# selection). Named explicitly so it is not mistaken for an AMC-numbered set.
CLUSTER_RESIDS, FREE_RESIDS, HBOND_ADDED_RESIDS_DMC = _build_residue_sets()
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
                     (reference_sel = ACC/INO/MG)
        "residues" — waters within R_WATER_SELECTION of ANY cluster residue. The
                     reactive core is itself in CLUSTER_RESIDS, so it is covered too.

    Used only at stage 13 (prep_amc), where the waters are pulled into the cluster once;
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
        "distance" — cluster waters within R_FREE of the reactive core
        "all"      — every water in the cluster (the default)
        "none"     — no water (returns an empty list -> every water frozen)

    The set is computed from the *stage-13* reference geometry — at stage 13
    (prep_amc, the first stationary stage), which passes ``build=True`` — and persisted to
    ``{working_dir}free_water_resids.dat``. Every later stage loads it verbatim
    (``build=False``) and **raises if the file is missing** rather than regenerating it,
    so the free/frozen water partition can never silently drift between stages. Water
    resids are stable across mda.Merge (only atom ordering changes), so pinning the free
    waters by resid keeps the partition identical across stages — unlike a per-structure
    distance query, which drifts as waters move in and out of the R_FREE shell.

    Stage 13 always (re)builds and overwrites the file so that rerunning it picks up a
    changed geometry or a changed WATER_FREE_MODE / R_FREE; only the later
    (``build=False``) stages read the cache. Checking the cache *before* ``build`` would
    make stage 13 silently reuse a stale list and ignore those parameters on a rerun.

    The reactive core excludes the spectator TPP cofactor (``not protein and not resname
    WAT and not resname TPP``) — unlike DMC_Full_Run, TPP is present in this half but does
    not react, so waters near it must not count as free. This matches script 12's
    reference_sel (ACC + INO + MG, TPP excluded).
    """
    path = os.path.join(working_dir, "free_water_resids.dat")
    if not build:
        if os.path.exists(path):
            with open(path) as f:
                return [int(x) for x in f.read().split()]
        raise FileNotFoundError(
            f"canonical free-water list not found: {path}\n"
            f"It is built once at stage 13 (prep_amc); run stage 13 for this "
            f"substrate/head-dir before any later stage.")
    if WATER_FREE_MODE == "none":
        free_wat = universe.atoms[0:0]
    elif WATER_FREE_MODE == "all":
        free_wat = universe.select_atoms("resname WAT")
    elif WATER_FREE_MODE == "distance":
        free_wat = universe.select_atoms(
            f"resname WAT and (byres (around {R_FREE} "
            f"(not protein and not resname WAT and not resname TPP)))")
    else:
        raise ValueError(
            f"unknown WATER_FREE_MODE {WATER_FREE_MODE!r} — "
            f"expected 'distance', 'all', or 'none'")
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
    pulled into the cluster (prep pulls in the waters selected by WATER_SELECTION_MODE /
    R_WATER_SELECTION — see _cluster_water_selection) are not in the canonical
    free-water set, plus the
    free-region CA atoms selected by CA_FREEZE_MODE (see _frozen_ca_indices): either the
    CA of FREE residues at a one-sided boundary with the fixed shell, or every CA of
    every FREE residue. Recomputed per stage because mda.Merge reorders atoms between
    stages; protein resids are stable and the free waters are pinned by a persisted
    resid list (see _free_water_resids), so the free/frozen partition stays consistent
    across stages.

    The spectator TPP cofactor is excluded from the reactive core inside
    _free_water_resids (``not protein and not resname WAT and not resname TPP``) so the
    water split matches script 12's reference_sel (ACC + INO + MG). The ``protein and``
    filter guarantees the core is never frozen even if a core resid slips into
    FIXED_RESIDS.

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


def _amc_inp_hybrid_hess(universe):
    """Hybrid_Hess atom spec for an Orca NEB's %Geom block: the catalytic
    Mg2+ plus the full span of the INP intermediate/substrate residue —
    mirrors DMC_Full_Run.py's _mg_ini_hybrid_hess for the ts1/ts2 INI residue.
    """
    mg_index = int(universe.select_atoms("resname MG").atoms[0].index)
    inp_indices = universe.select_atoms("resname INP").indices
    return [mg_index, (int(inp_indices.min()), int(inp_indices.max()))]


def _inp_ts_mode_bond(universe, key1, key2):
    """Global atom indices of an INP-residue bond (by get_inp_indexes key,
    e.g. "C1"/"C2") for use as an Orca NEB's TS_Mode. `universe` must be a
    geometry where that bond is actually formed at bond-length distance
    (get_inp_indexes locates atoms by measured distance), e.g. the ts4 NEB's
    reactant (Int3, where the to-be-broken C1-C2 ThDP bond is still intact).
    """
    inp_u = universe.select_atoms("resname INP")
    inp_indexes = get_inp_indexes(inp_u)
    return (int(inp_u.atoms[inp_indexes[key1]].index),
           int(inp_u.atoms[inp_indexes[key2]].index))


def _inp_new_cc_bond(universe, n_intermediate_atoms):
    """Global atom indices of the new C-C bond formed by the ts3 scan (14):
    INO's nucleophile carbon ("C2" in get_inp_indexes) and the acceptor's
    carbonyl carbon, inside a universe containing a merged INP residue.

    A geometric search for the acceptor carbon (bond distance from INO's C2)
    is ambiguous when INO's own structure branches at that carbon (e.g. a
    donor with its own substituent chain there), so instead this relies on
    merge order: 11_generate_hetero_AMC_for_MD.py builds the AMC complex as
    Merge(receptor, INO, ACC), and every later merge (prep_int3, this NEB's
    reactant_u) preserves that relative order. Slicing the INP residue at
    n_intermediate_atoms therefore isolates the acceptor's own atoms, on
    which get_substrate_aka_indexes finds C2 exactly as it does pre-merge.
    """
    inp_u = universe.select_atoms("resname INP")
    inp_indexes = get_inp_indexes(inp_u)
    donor_index = int(inp_u.atoms[inp_indexes["C2"]].index)
    acceptor_atoms = inp_u.atoms[n_intermediate_atoms:]
    acceptor_indexes = get_substrate_aka_indexes(acceptor_atoms)
    acceptor_index = int(acceptor_atoms.atoms[acceptor_indexes["C2"]].index)
    return donor_index, acceptor_index


def _orca_nprocs():
    """Resolve ORCA_NPROCS ("auto" or an explicit int) to a core count.

    Always caps at _available_cpus(): a GPU allocation can have as few as 1
    CPU task, so a fixed "GPU runs get N cores" guess risks the same
    oversubscription this was meant to avoid on CPU runs.
    """
    if ORCA_NPROCS != "auto":
        return min(ORCA_NPROCS, _available_cpus())
    return _available_cpus()


# ---------------------------------------------------------------------------
# per-job-type Ase/Orca dispatch — each prep_* stage calls one of these
# instead of write_ase_uma_*/write_orca_uma_* directly, so BACKEND[...] is
# the single place that decides which driver runs the UMA potential
# ---------------------------------------------------------------------------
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
                          fmax=FMAX, maxstep=MAXSTEP, alpha=ALPHA)
        write_ase_uma_opt(output_dir=output_dir, device=UMA_DEVICE,
                          job_name=job_name, **run_kwargs)
        # the step cap and Calpha tethers only reach the in-process runner (the
        # rendered record script keeps its template default and has no tethers)
        run_kwargs = dict(run_kwargs, max_steps=MAX_STEPS_OPT)
        if PREBUILT_CLUSTER:
            run_kwargs["tethers"] = _ca_tethers(os.path.join(output_dir, input_structure))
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
    starting angle at run time (see write_ase_uma_scan's angle_target_dist).

    atom3/atom4/r_start2/r_end2 : optional second bond scanned in lockstep
    with atom1/atom2 (all four must be given together) — see
    write_ase_uma_scan / write_orca_uma_scan.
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
                          maxstep=MAXSTEP, alpha=ALPHA)
        write_ase_uma_scan(output_dir=output_dir, device=UMA_DEVICE,
                           job_name=job_name, **run_kwargs)
        run_kwargs = dict(run_kwargs, max_steps=MAX_STEPS_SCAN)
        if PREBUILT_CLUSTER:
            run_kwargs["tethers"] = _ca_tethers(os.path.join(output_dir, input_structure))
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
        write_ase_uma_neb(output_dir=output_dir, device=UMA_DEVICE,
                          job_name=job_name, **run_kwargs)
        if PREBUILT_CLUSTER:
            run_kwargs = dict(run_kwargs, tethers=_ca_tethers(
                os.path.join(output_dir, initial_structure)))
        kind = "neb"
    return CalcSpec(kind, output_dir,
                    os.path.join(output_dir, output_structure), run_kwargs)


# ---------------------------------------------------------------------------
# lowest-energy endpoint selection (forward / reverse / forward scans give several
# candidate reactants and products; the NEBs and the ts4 chain use the lowest of each)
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
    lowest-energy candidate whose pdb exists (energies from each opt_dir, see
    _final_opt_energy); prints the table and appends it to log_path. Candidates without an
    energy are only used when none has one (first existing)."""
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
            lines.append(f"    {label:<20} no opt.log / *_opt.xyz energy")
        else:
            rel = (ef[0] - best[3][0]) * 23.0605 if best[3] else float("nan")
            # fmax is None on the Orca backend (no Ase fmax is reported there)
            flag = "  <-- fmax above tolerance" if (ef[1] is not None and ef[1] > FMAX_WARN) else ""
            fmax_txt = "n/a" if ef[1] is None else f"{ef[1]:.4f}"
            lines.append(f"    {label:<20} E={ef[0]:.6f} eV  dE={rel:7.2f} kcal/mol  "
                         f"fmax={fmax_txt}{flag}"
                         f"{'   [chosen]' if label == best[0] else ''}")
    text = "\n".join(lines)
    print(text, flush=True)
    if log_path:
        with open(log_path, "a") as f:
            f.write(text + "\n")
    return best[0], best[1], best[2]


def _select_int3(working_dir):
    """Directory (with a trailing /) of the lowest-energy int3: 09_int3 or, when stage 15f has
    run, 09_int3_b. The ts4 scan's input and the ts3 NEB's product both use it.

    The ts4 reverse minimum (10_ts4/opt_from_scan) is deliberately NOT a candidate here: it is
    an *output* of the ts4 chain, so feeding it back as stage 16's input would make 16 and 16g
    the same calculation. Stage 19 adds it as a third reactant candidate.
    """
    cands = [("09_int3", f"{working_dir}09_int3/", f"{working_dir}09_int3/int3.final.pdb"),
             ("09_int3_b", f"{working_dir}09_int3_b/", f"{working_dir}09_int3_b/int3.final.pdb")]
    return _pick_lowest(cands, "int3")[1]


def _assert_single_bond_summary(scan_dir, stage):
    """scan_summary.dat must be a single-bond (2-column) summary here: these stages pick a
    frame by energy, and a two-bond scan's third column makes the layout ambiguous to any
    downstream reader even though read_scan_summary itself handles it."""
    with open(os.path.join(scan_dir, "scan_summary.dat")) as f:
        header = f.readline()
    if "distance2" in header:
        raise RuntimeError(f"[{stage}] {scan_dir}scan_summary.dat is a two-bond scan; this "
                           f"stage expects a single-bond (C-C only) reverse scan")


# ---------------------------------------------------------------------------
# STAGE 13 — AMC stationary opt from the MD frame
# ---------------------------------------------------------------------------
def prep_amc(substrate):
    md_dir = f"{MD_HEAD_DIR}{substrate}/{substrate}_{substrate}/MD/{MD_RUN_SUBDIR}/"
    output_dir = f"{HEAD_DIR}{substrate}/07_AMC/initial_opt/"

    if PREBUILT_CLUSTER:
        return _prep_prebuilt_amc(substrate, output_dir)

    source = f"{md_dir}{SOURCE_PDB}"
    if not os.path.exists(source):
        raise FileNotFoundError(
            f"{source} not found — the guarded AMC runs ship equil.rst / mdcrd_equil.nc but "
            f"no trimmed frame. Produce one first:\n"
            f"    python extract_equil_frames.py --system amc --source rst {substrate}")
    trimmed_complex = mda.Universe(source)
    # the cluster below is cut by resid, so the frame's numbering must be the one the
    # DMC->AMC map assumes; this is the only structural check of that assumption
    _assert_amc_landmarks(trimmed_complex, source)

    # per-substrate net charges (fresh dict copy so it isn't mutated across
    # substrates). Corrected vs. script 13: ACC gets its own base charge (+extra
    # if the acceptor is in the extra-negative set) and INO gets its own base
    # charge (+extra if the donor is in the extra-negative set) — homo-coupled
    # here, so donor == acceptor == substrate, but kept as separate lookups for
    # clarity / future heterocoupled use.
    charge_dict = dict(RESIDUE_CHARGE_DICT)
    acceptor_extra = -1 if substrate in EXTRA_NEG_SUBSTRATES else 0
    donor_extra = -1 if substrate in EXTRA_NEG_SUBSTRATES else 0
    charge_dict[SUBSTRATE] = ACC_BASE_CHARGE + acceptor_extra
    charge_dict[INTERMEDIATE] = INO_BASE_CHARGE + donor_extra

    # the QM region is the whole CLUSTER set from the CSV (built in stage 12 by the
    # fixed-shell radius + proline rules); prep only adds the cofactors and the waters
    # selected by WATER_SELECTION_MODE / R_WATER_SELECTION (see _cluster_water_selection).
    # _fixed_shell_indices later freezes whichever of those waters sit beyond R_FREE.
    protein_substrate_cofactors_sel = "resid " + " ".join(str(r) for r in CLUSTER_RESIDS)
    if N_CLOSEST_WATERS is None:
        water_sel = _cluster_water_selection()
    else:
        # keep only the N_CLOSEST_WATERS waters nearest the acceptor C2 atom (the acceptor
        # carbon of the reactive C-C bond); every other water is dropped. C2 is located the
        # same way prep_ts3_scan does (get_substrate_aka_indexes).
        acc_u = trimmed_complex.select_atoms(f"resname {SUBSTRATE}")
        c2_pos = acc_u[get_substrate_aka_indexes(acc_u)["C2"]].position
        water_res = trimmed_complex.select_atoms("resname WAT").residues
        ranked = sorted(
            water_res,
            key=lambda res: np.linalg.norm(res.atoms.positions - c2_pos, axis=1).min())
        keep_resids = sorted(int(res.resid) for res in ranked[:N_CLOSEST_WATERS])
        print(f"[n-closest-waters] keeping {len(keep_resids)}/{len(water_res)} waters "
              f"closest to acceptor C2 (requested {N_CLOSEST_WATERS})")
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
                       extra_resnames=[INTERMEDIATE, "MG"])
    cluster_universe = mda.Universe(f"{output_dir}initial_cluster.pdb")

    # cap terminal backbone N/C, then re-annotate TER records
    protonated_universe = add_backbone_terminal_caps(universe=cluster_universe)
    write_universe(f"{output_dir}protonated_cluster.pdb", protonated_universe)
    edit_protein_files(f"{output_dir}protonated_cluster.pdb",
                       extra_resnames=[INTERMEDIATE, "MG"])

    final_cluster_universe = mda.Universe(f"{output_dir}protonated_cluster.pdb")
    frozen_indices = _fixed_shell_indices(final_cluster_universe, f"{HEAD_DIR}{substrate}/",
                                          build_free_waters=True)
    _write_active_region(final_cluster_universe, frozen_indices, output_dir, "amc")

    return _do_opt(output_dir=output_dir, frozen_atoms=frozen_indices,
                   charge=total_qm_charge, mult=1,
                   input_structure="protonated_cluster.pdb",
                   output_structure="AMC.final.pdb", job_name=f"AMC-{substrate}",
                   label="amc")


def _prep_prebuilt_amc(substrate, output_dir):
    """Stage 13 on a metadynamics-built cluster (PREBUILT_CLUSTER, from prep_systems 06):
    no cutting or capping here, the PDB is optimized as built. It is copied to
    {H}/{s}/cluster_reference.pdb, the fixed Calpha tether reference for every stage. The charge
    counts the counterions too, so it matches 13's run charge."""
    import shutil
    os.makedirs(output_dir, exist_ok=True)
    shutil.copy(PREBUILT_CLUSTER, TETHER_REFERENCE)
    shutil.copy(PREBUILT_CLUSTER, os.path.join(output_dir, "protonated_cluster.pdb"))
    cluster_u = mda.Universe(os.path.join(output_dir, "protonated_cluster.pdb"))

    charge_dict = dict(RESIDUE_CHARGE_DICT, **ION_CHARGE_DICT)
    extra = -1 if str(substrate) in EXTRA_NEG_SUBSTRATES else 0
    charge_dict[SUBSTRATE] = ACC_BASE_CHARGE + extra
    charge_dict[INTERMEDIATE] = INO_BASE_CHARGE + extra
    total_charge = sum(charge_dict.get(res.resname, 0) for res in cluster_u.residues)
    print(f"[prebuilt] {PREBUILT_CLUSTER}: {cluster_u.atoms.n_atoms} atoms, "
          f"{cluster_u.select_atoms('resname WAT').n_residues} waters, "
          f"{cluster_u.select_atoms('resname NA CL').n_atoms} ions, charge {total_charge}")

    frozen_indices = _fixed_shell_indices(cluster_u, f"{HEAD_DIR}{substrate}/")
    _write_active_region(cluster_u, frozen_indices, output_dir, "amc")
    return _do_opt(output_dir=output_dir, frozen_atoms=frozen_indices,
                   charge=total_charge, mult=1,
                   input_structure="protonated_cluster.pdb",
                   output_structure="AMC.final.pdb", job_name=f"AMC-{substrate}",
                   label="amc")


# ---------------------------------------------------------------------------
# STAGE 14 — ts3 relaxed scan (C-C bond formation + O-H proton transfer)
# ---------------------------------------------------------------------------
def prep_ts3_scan(substrate, input_dir=None, output_dir=None):
    import shutil
    rxn_dir = f"{HEAD_DIR}{substrate}/"
    input_dir = input_dir or f"{rxn_dir}07_AMC/initial_opt/"
    output_dir = output_dir or f"{rxn_dir}08_ts3/scan/"
    os.makedirs(output_dir, exist_ok=True)

    amc_file = f"{input_dir}AMC.final.pdb"
    if not os.path.exists(amc_file):
        raise FileNotFoundError(f"{amc_file} not found — run the AMC opt (13) first")
    amc_u = mda.Universe(amc_file)

    # INO C2 forms the new C-C bond; its O1-H1 proton transfers to the acceptor
    ino_u = amc_u.select_atoms(f"resname {INTERMEDIATE}")
    ino_indexes = get_ino_indexes(ino_u, with_hydrogen=True)
    if ino_indexes is None:
        # with_hydrogen=True hard-requires exactly one H within 0.80-1.30 A of INO's O1,
        # so this is what a proton-transferred "AMC" geometry looks like (see _proton_state)
        raise ValueError(
            f"get_ino_indexes could not resolve INO C2/O1/H1 in {amc_file} — if this is "
            f"07_AMC/opt_from_scan/, the 15c minimum kept the transferred proton and cannot "
            f"start a forward ts3 scan (see the [proton-state] check in stage 15c)")
    donor_c_index = ino_u[ino_indexes["C2"]].index
    donor_c_position = ino_u[ino_indexes["C2"]].position
    donor_h_index = ino_u[ino_indexes["H1"]].index
    donor_h_position = ino_u[ino_indexes["H1"]].position

    # acceptor C2 is the other end of the forming C-C bond; its O1 accepts the H
    acc_u = amc_u.select_atoms(f"resname {SUBSTRATE}")
    acc_indexes = get_substrate_aka_indexes(acc_u)
    acceptor_c_index = acc_u[acc_indexes["C2"]].index
    acceptor_c_position = acc_u[acc_indexes["C2"]].position
    acceptor_o_index = acc_u[acc_indexes["O1"]].index
    acceptor_o_position = acc_u[acc_indexes["O1"]].position

    c_c_distance = round(np.linalg.norm(donor_c_position - acceptor_c_position), 3)
    num_steps = int((c_c_distance - TS3_CC_END) / TS3_STEP) + 1

    # optional concerted O-H proton-transfer coordinate, driven in lockstep
    # with the primary C-C bond over the same num_steps
    h_scan_kwargs = {}
    if TS3_INCLUDE_H_SCAN:
        o_h_distance = round(np.linalg.norm(donor_h_position - acceptor_o_position), 3)
        h_scan_kwargs = dict(atom3=acceptor_o_index, atom4=donor_h_index,
                             r_start2=o_h_distance, r_end2=TS3_OH_END)

    # reuse frozen atoms + charge/mult from the AMC opt
    opt_params = read_uma_opt_params(input_dir)
    _write_active_region(amc_u, opt_params["frozen_atoms"], output_dir, "ts3_scan")

    # bring the optimized geometry into the scan dir; ASE reads it there
    shutil.copy(amc_file, os.path.join(output_dir, "AMC.final.pdb"))

    return _do_scan(output_dir=output_dir, atom1=donor_c_index, atom2=acceptor_c_index,
                    r_start=c_c_distance, r_end=TS3_CC_END, n_points=num_steps,
                    frozen_atoms=opt_params["frozen_atoms"],
                    charge=opt_params["charge"], mult=opt_params["mult"],
                    input_structure="AMC.final.pdb",
                    output_structure="scan.final.pdb", job_name=f"ts3-{substrate}",
                    label="ts3", **h_scan_kwargs)


# ---------------------------------------------------------------------------
# STAGE 15 — int3 stationary opt from the final ts3 scan frame
# ---------------------------------------------------------------------------
def prep_int3(substrate, scan_dir=None, output_dir=None, params_dir=None):
    ending_intermediate = "INP"
    working_dir = f"{HEAD_DIR}{substrate}/"
    amc_dir = params_dir or f"{working_dir}07_AMC/initial_opt/"
    scan_dir = scan_dir or f"{working_dir}08_ts3/scan/"
    output_dir = output_dir or f"{working_dir}09_int3/"
    os.makedirs(output_dir, exist_ok=True)

    scan_final_pdb = f"{scan_dir}scan.final.pdb"
    if not os.path.exists(scan_final_pdb):
        raise FileNotFoundError(f"{scan_final_pdb} not found — run the ts3 scan first")

    # final scan frame = C-C bond formed = Int3
    complex_u = mda.Universe(scan_final_pdb)
    ini_u = complex_u.select_atoms(
        f"resname {INTERMEDIATE} or resname {SUBSTRATE}")
    receptor_u = complex_u.select_atoms(
        f"not (resname {INTERMEDIATE} or resname {SUBSTRATE})")

    for atom in ini_u.atoms:
        atom.residue.resid = 1
        atom.residue.resname = ending_intermediate

    int3_u = mda.Merge(receptor_u, ini_u)
    write_universe(f"{output_dir}int3.initial.pdb", int3_u)

    # frozen atoms recomputed on the merged ordering; charge/mult reused from AMC
    frozen_indices = _fixed_shell_indices(int3_u, working_dir)
    _write_active_region(int3_u, frozen_indices, output_dir, "int3")
    opt_params = read_uma_opt_params(amc_dir)
    print(f"Charge {opt_params['charge']}, multiplicity {opt_params['mult']}")

    return _do_opt(output_dir=output_dir, frozen_atoms=frozen_indices,
                   charge=opt_params["charge"], mult=opt_params["mult"],
                   input_structure="int3.initial.pdb",
                   output_structure="int3.final.pdb", job_name=f"i3-{substrate}",
                   label="int3")


# ---------------------------------------------------------------------------
# STAGE 15b — ts3 reverse scan (C-C bond re-broken, O-H proton transfer
# reversed) from int3, back to the original pre-reaction distances the
# forward ts3 scan (14) started from
# ---------------------------------------------------------------------------
def prep_ts3_reverse_scan(substrate):
    import shutil
    working_dir = f"{HEAD_DIR}{substrate}/"
    amc_dir = f"{working_dir}07_AMC/initial_opt/"
    int3_dir = f"{working_dir}09_int3/"
    output_dir = f"{working_dir}08_ts3/reverse_scan/"
    os.makedirs(output_dir, exist_ok=True)

    int3_file = "int3.final.pdb"
    int3_final_pdb = f"{int3_dir}{int3_file}"
    if not os.path.exists(int3_final_pdb):
        raise FileNotFoundError(f"{int3_final_pdb} not found — run the Int3 opt (15) first")
    int3_u = mda.Universe(int3_final_pdb)

    # original (pre-reaction) AMC geometry — needed both for the original C-C
    # distance the forward ts3 scan (14) started from, and for INO's atom
    # count (to locate the acceptor's atoms inside the merged INP residue)
    amc_file = f"{amc_dir}AMC.final.pdb"
    if not os.path.exists(amc_file):
        raise FileNotFoundError(f"{amc_file} not found — run the AMC opt (13) first")
    amc_u = mda.Universe(amc_file)
    ino_u = amc_u.select_atoms(f"resname {INTERMEDIATE}")
    ino_indexes = get_ino_indexes(ino_u, with_hydrogen=True)
    amc_donor_c_position = ino_u[ino_indexes["C2"]].position
    acc_u = amc_u.select_atoms(f"resname {SUBSTRATE}")
    acc_indexes = get_substrate_aka_indexes(acc_u)
    amc_acceptor_c_position = acc_u[acc_indexes["C2"]].position
    original_c_c_distance = round(
        np.linalg.norm(amc_acceptor_c_position - amc_donor_c_position), 3)

    # the C-C bond formed in the forward ts3 scan is now INP's C2 (former INO
    # nucleophile) - acceptor carbonyl carbon
    donor_c_index, acceptor_c_index = _inp_new_cc_bond(int3_u, len(ino_u))
    donor_c_position = int3_u.atoms[donor_c_index].position
    acceptor_c_position = int3_u.atoms[acceptor_c_index].position

    current_c_c_distance = round(np.linalg.norm(acceptor_c_position - donor_c_position), 3)

    # the reverse scan always ends at REVERSE_SCAN_END_DIST, not at the forward scan's start
    # (matching DMC's prep_ts1_reverse_scan). original_c_c_distance is still measured above,
    # both as a diagnostic and because that measurement validates the stage-13 geometry.
    if REVERSE_SCAN_END_DIST < original_c_c_distance:
        print(f"[15b] WARNING: REVERSE_SCAN_END_DIST {REVERSE_SCAN_END_DIST} is shorter than "
              f"the stage-13 AMC C-C distance {original_c_c_distance:.3f} Ang — the reverse "
              f"scan will stop short of the original reactant geometry")
    print(f"[15b] ts3 reverse scan {current_c_c_distance:.3f} -> {REVERSE_SCAN_END_DIST} Ang "
          f"(stage-13 AMC was {original_c_c_distance:.3f} Ang)")
    num_steps = int((REVERSE_SCAN_END_DIST - current_c_c_distance) / TS3_STEP) + 1

    # reuse frozen atoms + charge/mult from the Int3 opt (same atom ordering
    # as int3.final.pdb, which this scan reads directly)
    opt_params = read_uma_opt_params(int3_dir)
    _write_active_region(int3_u, opt_params["frozen_atoms"], output_dir, "ts3_reverse")

    shutil.copy(int3_final_pdb, os.path.join(output_dir, int3_file))

    # C-C only: the O-H proton transfer is deliberately NOT driven back (so this summary
    # stays single-bond, which 15c and stage 18's TS guess both rely on). The consequence
    # is checked by the [proton-state] report in 15c.
    return _do_scan(output_dir=output_dir, atom1=donor_c_index, atom2=acceptor_c_index,
                    r_start=current_c_c_distance, r_end=REVERSE_SCAN_END_DIST,
                    n_points=num_steps,
                    frozen_atoms=opt_params["frozen_atoms"],
                    charge=opt_params["charge"], mult=opt_params["mult"],
                    input_structure=int3_file,
                    output_structure="reverse_scan.final.pdb",
                    job_name=f"ts3rev-{substrate}", label="ts3_reverse")


# ---------------------------------------------------------------------------
# STAGE 15c — reactant-side minimum from the ts3 reverse scan: locate the
# first local minimum past the ts3 barrier in the reverse-scan energy profile
# (rather than blindly using the scan's raw endpoint, which may have
# overshot it), free-optimize that frame, and split its merged INP residue
# back into separate INO + ACC residues so it matches the plain AMC opt's
# layout. Written to 07_AMC/opt_from_scan/, which stage 18's NEB ts3 prep
# already prefers over the plain initial AMC opt when present.
# ---------------------------------------------------------------------------
def prep_ts3_reverse_min(substrate):
    working_dir = f"{HEAD_DIR}{substrate}/"
    scan_dir = f"{working_dir}08_ts3/reverse_scan/"
    int3_dir = f"{working_dir}09_int3/"
    output_dir = f"{working_dir}07_AMC/opt_from_scan/"
    os.makedirs(output_dir, exist_ok=True)

    if BACKEND["scan"] != "ase":
        raise RuntimeError("prep_ts3_reverse_min requires BACKEND['scan'] == 'ase' "
                            "(scan_summary.dat is only written by the Ase scan path)")

    summary_path = f"{scan_dir}scan_summary.dat"
    template_pdb = f"{scan_dir}int3.final.pdb"   # 15b's own scan template copy
    for path in (summary_path, template_pdb):
        if not os.path.exists(path):
            raise FileNotFoundError(f"{path} not found — run the ts3 reverse scan (15b) first")

    _assert_single_bond_summary(scan_dir, "15c")
    distances, energies = read_scan_summary(scan_dir)
    # lowest-energy reverse-scan point with C-C above REVERSE_MIN_MIN_DIST, matching DMC's
    # prep_ts1_reverse_min (replaces find_post_barrier_minimum_index's spline walk)
    far = [i for i, d in enumerate(distances) if d > REVERSE_MIN_MIN_DIST]
    if far:
        idx = min(far, key=lambda i: energies[i])
    else:
        idx = len(distances) - 1
        print(f"[15c] WARNING: no reverse-scan point above {REVERSE_MIN_MIN_DIST} Ang, "
              f"using the endpoint")
    print(f"[15c] picked reverse-scan frame {idx}/{len(distances)-1} "
          f"(r={distances[idx]:.3f} Ang, E={energies[idx]:.6f} eV)")

    picked_pdb = f"{output_dir}reverse_min.picked.pdb"
    extract_scan_frame_pdb(scan_dir, idx, template_pdb, picked_pdb)

    # split the merged INP residue back into INO + ACC: guess bonds so the
    # now-broken C1-C2 bond leaves two disconnected fragments, then relabel
    # each through its own file-backed Universe (relabeling fragment
    # AtomGroups in place corrupts both -- they share one Residue object,
    # since the round-tripped PDB parses the INP block as a single residue)
    u = mda.Universe(picked_pdb, guess_bonds=True)
    inp_atoms = u.select_atoms("resname INP")
    receptor_u = u.select_atoms("not resname INP")
    frags = inp_atoms.fragments
    if len(frags) != 2:
        raise ValueError(f"expected 2 disconnected fragments in INP, got {len(frags)}")
    ino_frag, acc_frag = (frags if any(t in ("S", "P") for t in frags[0].types)
                          else (frags[1], frags[0]))
    ino_frag.atoms.write(f"{output_dir}ino_fragment.pdb")
    acc_frag.atoms.write(f"{output_dir}acc_fragment.pdb")
    u_ino = mda.Universe(f"{output_dir}ino_fragment.pdb")
    u_acc = mda.Universe(f"{output_dir}acc_fragment.pdb")
    for atom in u_ino.atoms:
        atom.residue.resname, atom.residue.resid = INTERMEDIATE, 1
    for atom in u_acc.atoms:
        atom.residue.resname, atom.residue.resid = SUBSTRATE, 2

    amc_u = mda.Merge(receptor_u, u_ino.atoms, u_acc.atoms)
    write_universe(f"{output_dir}AMC.initial.pdb", amc_u)

    # frozen atoms recomputed on the re-merged ordering; charge/mult reused from Int3
    frozen_indices = _fixed_shell_indices(amc_u, working_dir)
    _write_active_region(amc_u, frozen_indices, output_dir, "ts3_reverse_min")
    opt_params = read_uma_opt_params(int3_dir)
    print(f"Charge {opt_params['charge']}, multiplicity {opt_params['mult']}")

    return _do_opt(output_dir=output_dir, frozen_atoms=frozen_indices,
                   charge=opt_params["charge"], mult=opt_params["mult"],
                   input_structure="AMC.initial.pdb",
                   output_structure="AMC.final.pdb", job_name=f"amcmin-{substrate}",
                   label="ts3_reverse_min")


# ---------------------------------------------------------------------------
# protonation state of the 15c reactant-side minimum
# ---------------------------------------------------------------------------
# The ts3 reverse scan (15b) drives C-C only, so the O-H proton transfer the forward scan
# performed is NOT reversed: the 15c minimum can come back with the proton sitting on the
# acceptor while the stage-13 AMC has it on INO. That is a different isomer at the same net
# charge, so it must not silently become a forward-scan start (15e) or a NEB endpoint (18).
PROTON_STATE_CHECK = "exclude"   # "exclude" | "warn" | "off"


def _proton_state(working_dir):
    """(d_INO_O1-H, d_ACC_O1-H, transferred) for 07_AMC/opt_from_scan/AMC.final.pdb, or None
    when 15c has not run.

    The three atom indices are resolved ONCE on 07_AMC/initial_opt/AMC.final.pdb, where the
    proton is by construction still on INO, and then applied to opt_from_scan by index:
    get_ino_indexes(with_hydrogen=True) hard-requires an H within 0.80-1.30 A of INO's O1 and
    returns None precisely on the transferred geometry we are trying to detect. Comparing the
    two O-H distances (rather than thresholding one) is scale-free and still gives a sensible
    answer for a shared/partially transferred proton.
    """
    init_pdb = f"{working_dir}07_AMC/initial_opt/AMC.final.pdb"
    scan_pdb = f"{working_dir}07_AMC/opt_from_scan/AMC.final.pdb"
    if not (os.path.exists(init_pdb) and os.path.exists(scan_pdb)):
        return None
    u0 = mda.Universe(init_pdb)
    ino = u0.select_atoms(f"resname {INTERMEDIATE}")
    acc = u0.select_atoms(f"resname {SUBSTRATE}")
    i = get_ino_indexes(ino, with_hydrogen=True)
    a = get_substrate_aka_indexes(acc)
    if i is None or a is None:
        raise ValueError(f"could not resolve the INO O1-H1 / ACC O1 atoms in {init_pdb}")
    h_idx, ino_o_idx, acc_o_idx = (int(ino[i["H1"]].index), int(ino[i["O1"]].index),
                                   int(acc[a["O1"]].index))

    u1 = mda.Universe(scan_pdb)
    if list(u0.atoms.types) != list(u1.atoms.types):
        raise ValueError(f"{scan_pdb} and {init_pdb} have mismatched element sequences — "
                         f"cannot compare protonation by atom index")
    p = u1.atoms.positions
    d_ino = float(np.linalg.norm(p[h_idx] - p[ino_o_idx]))
    d_acc = float(np.linalg.norm(p[h_idx] - p[acc_o_idx]))
    return d_ino, d_acc, (d_acc < d_ino)


def _report_proton_state(working_dir, strict, log_path=None):
    """Print/record the 15c protonation state. Returns True when the 15c minimum is usable
    as an AMC (proton still on INO). With strict=True a transferred proton raises instead."""
    st = _proton_state(working_dir)
    if st is None or PROTON_STATE_CHECK == "off":
        return True
    d_ino, d_acc, transferred = st
    msg = (f"[proton-state] 07_AMC/opt_from_scan: H...INO-O1 {d_ino:.2f} A, "
           f"H...ACC-O1 {d_acc:.2f} A -> proton on "
           f"{'the ACCEPTOR (transferred)' if transferred else 'INO (as at stage 13)'}")
    print(msg, flush=True)
    for path in (f"{working_dir}07_AMC/opt_from_scan/proton_state.txt", log_path):
        if path:
            with open(path, "a") as f:
                f.write(msg + "\n")
    if transferred and strict:
        raise RuntimeError(
            msg + "\n  The ts3 reverse scan (15b) drives C-C only, so the 15c minimum kept "
            "the transferred proton. A forward ts3 scan cannot start from it (get_ino_indexes "
            "needs the H on INO's O1). Either skip 15e/15f, or re-run 15b with the O-H "
            "coordinate reversed.")
    return not transferred


# ---------------------------------------------------------------------------
# STAGE 16 — ts4 relaxed scan from int3: the C1-C2 adduct bond breaks, releasing
# the product and regenerating the TPP ylide. A plain C-C scan — there is no CO2
# here (that was the first half's ts2), so no angle coordinate and no extended scan.
# ---------------------------------------------------------------------------
def prep_ts4_scan(substrate, input_dir=None, output_dir=None, index_pdb=None):
    """index_pdb : geometry used to RESOLVE the C1/C2 indices, defaulting to the input
    geometry itself. get_inp_indexes locates C2 as the unique carbon 1.28-1.78 A from C1, so
    it needs an intact adduct bond; stage 16g starts from a 16f minimum picked below
    REVERSE4_MIN_MAX_DIST (2.0 A) that may free-optimize outside that window. Passing the
    canonical 09_int3 geometry keeps the lookup reliable while the scan's start distance is
    still measured in the actual input geometry (the same split DMC uses for its ts2 stages)."""
    import shutil
    intermediate = "INP"
    input_file = "int3.final.pdb"
    rxn_dir = f"{HEAD_DIR}{substrate}/"
    input_dir = input_dir or _select_int3(rxn_dir)
    output_dir = output_dir or f"{rxn_dir}10_ts4/scan/"
    os.makedirs(output_dir, exist_ok=True)

    int3_file = f"{input_dir}{input_file}"
    if not os.path.exists(int3_file):
        raise FileNotFoundError(f"{int3_file} not found — run the Int3 opt (15) first")
    int3_u = mda.Universe(int3_file)

    # resolve C1/C2 on index_pdb (adduct bond intact), then measure in the input geometry.
    # All Int3-ordered geometries share one atom ordering, so the indices carry over.
    index_pdb = index_pdb or int3_file
    if index_pdb == int3_file:
        idx_u = int3_u
    else:
        idx_u = mda.Universe(index_pdb)
        # the indices are resolved in idx_u but applied to int3_u, so the two must agree
        # atom-for-atom (every Int3-ordered geometry does; assert rather than assume)
        if list(idx_u.atoms.types) != list(int3_u.atoms.types):
            raise ValueError(f"{index_pdb} and {int3_file} have mismatched element sequences "
                             f"— the C1/C2 indices resolved in the index source do not carry "
                             f"over to the scan input")
    inp_resnum = idx_u.select_atoms("resname " + intermediate).residues[0].resnum
    inp_u = idx_u.select_atoms(f"resnum {inp_resnum}")
    inp_indexes = get_inp_indexes(inp_u)
    if inp_indexes is None:
        raise ValueError(
            f"get_inp_indexes could not resolve the INP C1/C2 adduct bond in {index_pdb} — "
            f"it locates C2 as the unique carbon 1.28-1.78 A from C1, so the bond must be "
            f"intact in the index source. Pass index_pdb=09_int3/int3.final.pdb.")
    tpp_c_index = int(inp_u[inp_indexes["C1"]].index)
    donor_c_index = int(inp_u[inp_indexes["C2"]].index)

    c_c_distance = round(float(np.linalg.norm(
        int3_u.atoms[tpp_c_index].position - int3_u.atoms[donor_c_index].position)), 3)
    num_steps = int((TS4_CC_END - c_c_distance) / TS4_STEP) + 1
    print(f"[ts4] C1-C2 {c_c_distance:.3f} -> {TS4_CC_END} Ang ({num_steps} points), "
          f"indices from {os.path.basename(os.path.dirname(index_pdb.rstrip('/')))}")

    opt_params = read_uma_opt_params(input_dir)
    _write_active_region(int3_u, opt_params["frozen_atoms"], output_dir, "ts4_scan")
    shutil.copy(int3_file, os.path.join(output_dir, input_file))

    return _do_scan(output_dir=output_dir, atom1=donor_c_index, atom2=tpp_c_index,
                    r_start=c_c_distance, r_end=TS4_CC_END, n_points=num_steps,
                    frozen_atoms=opt_params["frozen_atoms"],
                    charge=opt_params["charge"], mult=opt_params["mult"],
                    input_structure=input_file, output_structure="scan.final.pdb",
                    job_name=f"ts4-{substrate}", label="ts4")


# ---------------------------------------------------------------------------
# STAGE 17 — int4 stationary opt from the final ts4 scan frame
# ---------------------------------------------------------------------------
def prep_int4(substrate, scan_dir=None, output_dir=None, params_dir=None):
    working_dir = f"{HEAD_DIR}{substrate}/"
    int3_dir = params_dir or _select_int3(working_dir)
    scan_dir = scan_dir or f"{working_dir}10_ts4/scan/"
    output_dir = output_dir or f"{working_dir}11_int4/"
    os.makedirs(output_dir, exist_ok=True)

    scan_final_pdb = f"{scan_dir}scan.final.pdb"
    if not os.path.exists(scan_final_pdb):
        raise FileNotFoundError(f"{scan_final_pdb} not found — run the ts4 scan first")

    # final scan frame = adduct broken (product + regenerated TPP ylide) = Int4. No residue
    # renaming here, unlike the other stages — script 17 carries the ts4 endpoint through
    # as-is, which is also what keeps Int4 in Int3's atom ordering for the 16e reverse scan.
    complex_u = mda.Universe(scan_final_pdb)
    write_universe(f"{output_dir}int4.initial.pdb", complex_u)

    frozen_indices = _fixed_shell_indices(complex_u, working_dir)
    _write_active_region(complex_u, frozen_indices, output_dir, "int4")
    opt_params = read_uma_opt_params(int3_dir)
    print(f"Charge {opt_params['charge']}, multiplicity {opt_params['mult']}")

    return _do_opt(output_dir=output_dir, frozen_atoms=frozen_indices,
                   charge=opt_params["charge"], mult=opt_params["mult"],
                   input_structure="int4.initial.pdb",
                   output_structure="int4.final.pdb", job_name=f"i4-{substrate}",
                   label="int4")


# ---------------------------------------------------------------------------
# STAGE 18 — climbing-image NEB for ts3 (AMC -> Int3)
# ---------------------------------------------------------------------------
def prep_neb_ts3(substrate):
    import shutil
    ending_intermediate = "INP"
    working_dir = f"{HEAD_DIR}{substrate}/"
    output_dir = f"{working_dir}08_ts3/neb/"
    os.makedirs(output_dir, exist_ok=True)
    choice_log = f"{output_dir}endpoint_choice.txt"

    # NEB endpoints = the lowest-energy reactant (13 initial opt vs the 15c opt from the
    # reverse scan) and the lowest-energy product (15 int3 vs the 15f int3 from the second
    # forward scan). The 15c minimum is only a candidate when it is still a genuine AMC:
    # 15b reverses C-C only, so it can come back as the proton-transferred isomer, which
    # would be ranked against the real AMC and could silently win (see _proton_state).
    amc_cands = [("initial_opt", f"{working_dir}07_AMC/initial_opt/",
                  f"{working_dir}07_AMC/initial_opt/AMC.final.pdb")]
    if _report_proton_state(working_dir, strict=False, log_path=choice_log):
        amc_cands.append(("opt_from_scan", f"{working_dir}07_AMC/opt_from_scan/",
                          f"{working_dir}07_AMC/opt_from_scan/AMC.final.pdb"))
    elif PROTON_STATE_CHECK == "exclude":
        with open(choice_log, "a") as f:
            f.write("    opt_from_scan excluded: proton transferred to the acceptor\n")
    else:
        amc_cands.append(("opt_from_scan", f"{working_dir}07_AMC/opt_from_scan/",
                          f"{working_dir}07_AMC/opt_from_scan/AMC.final.pdb"))
    _, amc_dir, amc_final_pdb = _pick_lowest(amc_cands, "ts3 reactant", choice_log)
    _, int3_dir, int3_final_pdb = _pick_lowest(
        [("09_int3", f"{working_dir}09_int3/", f"{working_dir}09_int3/int3.final.pdb"),
         ("09_int3_b", f"{working_dir}09_int3_b/", f"{working_dir}09_int3_b/int3.final.pdb")],
        "ts3 product", choice_log)
    for path in (amc_final_pdb, int3_final_pdb):
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"{path} not found — run the AMC opt (13) and Int3 opt (15) first")

    # reorder the AMC geometry into Int3's atom ordering (replay stage 15's
    # Merge(receptor, ini)) so the two NEB endpoints line up atom-for-atom
    amc_u = mda.Universe(amc_final_pdb)
    ini_u = amc_u.select_atoms(
        f"resname {INTERMEDIATE} or resname {SUBSTRATE}")
    receptor_u = amc_u.select_atoms(
        f"not (resname {INTERMEDIATE} or resname {SUBSTRATE})")
    for atom in ini_u.atoms:
        atom.residue.resid = 1
        atom.residue.resname = ending_intermediate
    reactant_u = mda.Merge(receptor_u, ini_u)

    product_u = mda.Universe(int3_final_pdb)
    if len(reactant_u.atoms) != len(product_u.atoms):
        raise ValueError(f"endpoint atom counts differ "
                         f"({len(reactant_u.atoms)} vs {len(product_u.atoms)})")
    if list(reactant_u.atoms.types) != list(product_u.atoms.types):
        raise ValueError("reordered AMC and Int3 have mismatched element "
                         "sequences — endpoint atom orderings do not agree")

    write_universe(os.path.join(output_dir, "reactant.pdb"), reactant_u)
    shutil.copy(int3_final_pdb, os.path.join(output_dir, "product.pdb"))

    # frozen atoms on the reordered (Int3-ordered) universe; charge/mult from AMC
    frozen_indices = _fixed_shell_indices(reactant_u, working_dir)
    _write_active_region(reactant_u, frozen_indices, output_dir, "neb")
    opt_params = read_uma_opt_params(amc_dir)
    print(f"Charge {opt_params['charge']}, multiplicity {opt_params['mult']}")

    # Hybrid_Hess (Mg + INP) / TS_Mode (the C-C bond formed by the ts3 scan);
    # product_u (Int3) is where that bond is actually formed, so it's what
    # _inp_new_cc_bond locates — reactant_u and product_u share atom ordering
    # (asserted above), so the indices apply to both
    hybrid_hess_atoms = _amc_inp_hybrid_hess(reactant_u)
    n_ino_atoms = len(amc_u.select_atoms(f"resname {INTERMEDIATE}"))
    ts_mode_bond = _inp_new_cc_bond(product_u, n_ino_atoms)

    # optional TS guess: the highest-energy frame from the ts3 reverse scan
    # (15b) traverses the same C-C/O-H barrier this NEB is bracketing, so
    # feed it to Orca's NEB-TS as an explicit initial TS image (TS_PDBFile)
    # instead of leaving NEB-TS to interpolate one from the endpoints alone.
    # Only available when 15b has actually run with the Ase scan backend
    # (only that path writes scan_summary.dat); silently skipped otherwise,
    # falling back to plain endpoint-interpolated NEB-TS.
    ts_guess_structure = None
    reverse_scan_dir = f"{working_dir}08_ts3/reverse_scan/"
    reverse_summary = f"{reverse_scan_dir}scan_summary.dat"
    reverse_template = f"{reverse_scan_dir}int3.final.pdb"  # 15b's own scan template copy
    if BACKEND["neb"] == "orca" and os.path.exists(reverse_summary) \
            and os.path.exists(reverse_template):
        reverse_distances, reverse_energies = read_scan_summary(reverse_scan_dir)
        ts_idx = find_barrier_max_index(reverse_distances, reverse_energies)
        ts_guess_pdb = os.path.join(output_dir, "ts_guess.pdb")
        extract_scan_frame_pdb(reverse_scan_dir, ts_idx, reverse_template, ts_guess_pdb)
        ts_guess_structure = "ts_guess.pdb"
        print(f"[18] TS guess = reverse-scan frame {ts_idx}/{len(reverse_energies)-1} "
              f"(E={reverse_energies[ts_idx]:.6f} eV)")

    return _do_neb(output_dir=output_dir, initial_structure="reactant.pdb",
                   final_structure="product.pdb", frozen_atoms=frozen_indices,
                   charge=opt_params["charge"], mult=opt_params["mult"],
                   output_structure="ts3.guess.pdb", job_name=f"neb3-{substrate}",
                   label="neb3", hybrid_hess_atoms=hybrid_hess_atoms,
                   ts_mode_bond=ts_mode_bond, ts_guess_structure=ts_guess_structure)


# ---------------------------------------------------------------------------
# STAGE 19 — climbing-image NEB for ts4 (Int3 -> ts4 scan endpoint)
# ---------------------------------------------------------------------------
def prep_neb_ts4(substrate):
    import shutil
    working_dir = f"{HEAD_DIR}{substrate}/"
    output_dir = f"{working_dir}10_ts4/neb/"
    os.makedirs(output_dir, exist_ok=True)
    choice_log = f"{output_dir}endpoint_choice.txt"

    # reactant = lowest-energy int3: the step-1 candidates (09_int3, 09_int3_b) and the ts4
    # reverse-scan minimum (16f, 10_ts4/opt_from_scan)
    _, int3_dir, int3_final_pdb = _pick_lowest(
        [("09_int3", f"{working_dir}09_int3/", f"{working_dir}09_int3/int3.final.pdb"),
         ("09_int3_b", f"{working_dir}09_int3_b/", f"{working_dir}09_int3_b/int3.final.pdb"),
         ("ts4_opt_from_scan", f"{working_dir}10_ts4/opt_from_scan/",
          f"{working_dir}10_ts4/opt_from_scan/int3.final.pdb")],
        "ts4 reactant", choice_log)
    # product endpoint: the relaxed Int4 (17) or its second-pass twin (16h), else the raw
    # ts4 scan endpoint
    int4_pdb = f"{working_dir}11_int4/int4.final.pdb"
    int4_b_pdb = f"{working_dir}11_int4_b/int4.final.pdb"
    if os.path.exists(int4_pdb) or os.path.exists(int4_b_pdb):
        _, _, scan_final_pdb = _pick_lowest(
            [("11_int4", f"{working_dir}11_int4/", int4_pdb),
             ("11_int4_b", f"{working_dir}11_int4_b/", int4_b_pdb)],
            "ts4 product", choice_log)
    else:
        scan_final_pdb = f"{working_dir}10_ts4/scan/scan.final.pdb"
    for path in (int3_final_pdb, scan_final_pdb):
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"{path} not found — run the Int3 opt (15) and ts4 scan (16) first")

    # both endpoints already share int3's ordering (stage 16 copied int3.final.pdb
    # as the scan template); just sanity-check the atom-for-atom match
    reactant_u = mda.Universe(int3_final_pdb)
    product_u = mda.Universe(scan_final_pdb)
    if len(reactant_u.atoms) != len(product_u.atoms):
        raise ValueError(f"endpoint atom counts differ "
                         f"({len(reactant_u.atoms)} vs {len(product_u.atoms)})")
    if list(reactant_u.atoms.types) != list(product_u.atoms.types):
        raise ValueError("Int3 and ts4 scan endpoint have mismatched element "
                         "sequences — endpoint atom orderings do not agree")

    shutil.copy(int3_final_pdb, os.path.join(output_dir, "reactant.pdb"))
    shutil.copy(scan_final_pdb, os.path.join(output_dir, "product.pdb"))

    # frozen atoms + charge/mult straight from the Int3 opt (shared ordering)
    opt_params = read_uma_opt_params(int3_dir)
    _write_active_region(reactant_u, opt_params["frozen_atoms"], output_dir, "neb4")
    print(f"Charge {opt_params['charge']}, multiplicity {opt_params['mult']}")

    # Hybrid_Hess (Mg + INP) / TS_Mode (the C-C bond broken by the ts4 scan);
    # reactant_u (Int3) is where that bond is still intact, so it's what
    # get_inp_indexes needs to locate C1/C2 by distance — reactant_u and
    # product_u share atom ordering (asserted above), so the indices apply to both
    hybrid_hess_atoms = _amc_inp_hybrid_hess(reactant_u)
    ts_mode_bond = _inp_ts_mode_bond(reactant_u, "C1", "C2")

    return _do_neb(output_dir=output_dir, initial_structure="reactant.pdb",
                   final_structure="product.pdb",
                   frozen_atoms=opt_params["frozen_atoms"],
                   charge=opt_params["charge"], mult=opt_params["mult"],
                   output_structure="ts4.guess.pdb", job_name=f"neb4-{substrate}",
                   label="neb4", hybrid_hess_atoms=hybrid_hess_atoms,
                   ts_mode_bond=ts_mode_bond)


# ---------------------------------------------------------------------------
# STAGE 15e / 15f — second ts3 forward scan from the 15c reactant minimum, then a
# free opt of its last frame (a second int3 candidate, 09_int3_b)
# ---------------------------------------------------------------------------
def prep_ts3_scan2(substrate):
    w = f"{HEAD_DIR}{substrate}/"
    # a proton-transferred 15c minimum is not an AMC and cannot start a forward ts3 scan
    _report_proton_state(w, strict=(PROTON_STATE_CHECK != "warn"))
    return prep_ts3_scan(substrate, input_dir=f"{w}07_AMC/opt_from_scan/",
                         output_dir=f"{w}08_ts3/scan2/")


def prep_int3_b(substrate):
    w = f"{HEAD_DIR}{substrate}/"
    return prep_int3(substrate, scan_dir=f"{w}08_ts3/scan2/",
                     output_dir=f"{w}09_int3_b/",
                     params_dir=f"{w}07_AMC/opt_from_scan/")


# ---------------------------------------------------------------------------
# STAGE 16e — ts4 reverse scan: from the relaxed Int4 (17) the C1-C2 adduct bond is
# driven back in to Int3's own C1-C2 distance (TS4_REVERSE_END)
# ---------------------------------------------------------------------------
def prep_ts4_reverse_scan(substrate):
    import shutil
    working_dir = f"{HEAD_DIR}{substrate}/"
    int3_dir = _select_int3(working_dir)
    product_pdb = f"{working_dir}11_int4/int4.final.pdb"
    output_dir = f"{working_dir}10_ts4/reverse_scan/"
    os.makedirs(output_dir, exist_ok=True)
    if not os.path.exists(product_pdb):
        raise FileNotFoundError(f"{product_pdb} not found — run the Int4 opt (17) first")

    # C1/C2 indices come from int3 (adduct intact there; get_inp_indexes cannot find them on
    # Int4, where the bond is broken). Int4 shares int3's atom ordering: stage 16 copies
    # int3.final.pdb as its scan template and 17 carries that frame through without renaming.
    int3_u = mda.Universe(f"{int3_dir}int3.final.pdb")
    inp_resnum = int3_u.select_atoms("resname INP").residues[0].resnum
    inp_u = int3_u.select_atoms(f"resnum {inp_resnum}")
    inp_indexes = get_inp_indexes(inp_u)
    if inp_indexes is None:
        raise ValueError(f"get_inp_indexes could not resolve C1/C2 in {int3_dir}int3.final.pdb")
    c1_index = int(inp_u[inp_indexes["C1"]].index)
    c2_index = int(inp_u[inp_indexes["C2"]].index)
    int3_cc = round(float(np.linalg.norm(int3_u.atoms[c1_index].position
                                        - int3_u.atoms[c2_index].position)), 3)

    prod_u = mda.Universe(product_pdb)
    if list(prod_u.atoms.types) != list(int3_u.atoms.types):
        raise ValueError(f"{product_pdb} and {int3_dir}int3.final.pdb have mismatched element "
                         f"sequences — the C1/C2 indices do not carry over")
    start_cc = round(float(np.linalg.norm(prod_u.atoms[c1_index].position
                                          - prod_u.atoms[c2_index].position)), 3)
    end_cc = TS4_REVERSE_END if TS4_REVERSE_END is not None else int3_cc
    num_steps = int(abs(start_cc - end_cc) / TS4_STEP) + 1
    print(f"[16e] ts4 reverse scan {start_cc:.3f} -> {end_cc:.3f} Ang ({num_steps} points)")

    opt_params = read_uma_opt_params(int3_dir)
    _write_active_region(prod_u, opt_params["frozen_atoms"], output_dir, "ts4_reverse")
    input_file = "int4.final.pdb"
    shutil.copy(product_pdb, os.path.join(output_dir, input_file))

    return _do_scan(output_dir=output_dir, atom1=c2_index, atom2=c1_index,
                    r_start=start_cc, r_end=end_cc, n_points=num_steps,
                    frozen_atoms=opt_params["frozen_atoms"],
                    charge=opt_params["charge"], mult=opt_params["mult"],
                    input_structure=input_file,
                    output_structure="reverse_scan.final.pdb",
                    job_name=f"ts4rev-{substrate}", label="ts4_reverse")


# ---------------------------------------------------------------------------
# STAGE 16f — int3-side minimum from the ts4 reverse scan: the lowest-energy point with
# C1-C2 below REVERSE4_MIN_MAX_DIST, free-optimized (a reactant candidate for the ts4 NEB
# and the start of the second ts4 forward scan). 10_ts4/opt_from_scan/
# ---------------------------------------------------------------------------
def prep_ts4_reverse_min(substrate):
    working_dir = f"{HEAD_DIR}{substrate}/"
    int3_dir = _select_int3(working_dir)
    scan_dir = f"{working_dir}10_ts4/reverse_scan/"
    output_dir = f"{working_dir}10_ts4/opt_from_scan/"
    os.makedirs(output_dir, exist_ok=True)

    if BACKEND["scan"] != "ase":
        raise RuntimeError("prep_ts4_reverse_min requires BACKEND['scan'] == 'ase'")
    template_pdb = f"{scan_dir}int4.final.pdb"   # 16e's own scan template copy
    for path in (f"{scan_dir}scan_summary.dat", template_pdb):
        if not os.path.exists(path):
            raise FileNotFoundError(f"{path} not found — run the ts4 reverse scan (16e) first")

    _assert_single_bond_summary(scan_dir, "16f")
    distances, energies = read_scan_summary(scan_dir)
    # NOTE: deliberately not find_post_barrier_minimum_index — this scan runs from ~3.5 Ang
    # DOWN to int3's ~1.53 Ang, and the spline helpers require strictly increasing x.
    near = [i for i, d in enumerate(distances) if d < REVERSE4_MIN_MAX_DIST]
    if near:
        idx = min(near, key=lambda i: energies[i])
    else:
        idx = len(distances) - 1
        print(f"[16f] WARNING: no reverse-scan point below {REVERSE4_MIN_MAX_DIST} Ang, "
              f"using the endpoint")
    print(f"[16f] picked reverse-scan frame {idx}/{len(distances)-1} "
          f"(r={distances[idx]:.3f} Ang, E={energies[idx]:.6f} eV)")

    # same atom ordering as int3, so the picked frame is optimized as an int3 geometry.
    # Written as int3.final.pdb so prep_ts4_scan can take this dir as an input_dir.
    initial_pdb = f"{output_dir}int3.initial.pdb"
    extract_scan_frame_pdb(scan_dir, idx, template_pdb, initial_pdb)
    opt_params = read_uma_opt_params(int3_dir)
    _write_active_region(mda.Universe(initial_pdb), opt_params["frozen_atoms"],
                         output_dir, "ts4_reverse_min")
    print(f"Charge {opt_params['charge']}, multiplicity {opt_params['mult']}")

    return _do_opt(output_dir=output_dir, frozen_atoms=opt_params["frozen_atoms"],
                   charge=opt_params["charge"], mult=opt_params["mult"],
                   input_structure="int3.initial.pdb", output_structure="int3.final.pdb",
                   job_name=f"ts4min-{substrate}", label="ts4_reverse_min")


# ---------------------------------------------------------------------------
# STAGE 16g / 16h — the 16 / 17 recipe again from the 16f minimum
# ---------------------------------------------------------------------------
def prep_ts4_scan2(substrate):
    w = f"{HEAD_DIR}{substrate}/"
    return prep_ts4_scan(substrate, input_dir=f"{w}10_ts4/opt_from_scan/",
                         output_dir=f"{w}10_ts4/scan2/",
                         index_pdb=f"{w}09_int3/int3.final.pdb")


def prep_int4_b(substrate):
    w = f"{HEAD_DIR}{substrate}/"
    return prep_int4(substrate, scan_dir=f"{w}10_ts4/scan2/",
                     output_dir=f"{w}11_int4_b/",
                     params_dir=f"{w}10_ts4/opt_from_scan/")


# ordered pipeline: (numeric key, label, prep fn)
# 17 deliberately precedes 16e: the ts4 reverse scan starts from the relaxed Int4 that 17
# produces. DMC's table is non-monotonic for the same reason (06c before 06e, 05e/05f
# before 05d).
STAGES = [
    ("13", "AMC",      prep_amc),
    ("14", "ts3_scan", prep_ts3_scan),
    ("15", "int3",     prep_int3),
    ("15b", "ts3_reverse_scan", prep_ts3_reverse_scan),
    ("15c", "ts3_reverse_min", prep_ts3_reverse_min),
    ("15e", "ts3_scan2", prep_ts3_scan2),
    ("15f", "int3_b",  prep_int3_b),
    ("16", "ts4_scan", prep_ts4_scan),
    ("17", "int4",     prep_int4),
    ("16e", "ts4_reverse_scan", prep_ts4_reverse_scan),
    ("16f", "ts4_reverse_min", prep_ts4_reverse_min),
    ("16g", "ts4_scan2", prep_ts4_scan2),
    ("16h", "int4_b",  prep_int4_b),
    ("18", "neb_ts3",  prep_neb_ts3),
    ("19", "neb_ts4",  prep_neb_ts4),
]

# spec.kind -> in-process runner from utils. The conservative optimizer
# settings (fmax/maxstep/alpha) live in each spec's kwargs — set once in the
# prep so they feed both the rendered UMA_*.py record and this in-process
# run. The three orca_* kinds share their runners across opt/scan/neb since
# the actual per-kind difference is already baked into the rendered .inp file.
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
            if PREBUILT_CLUSTER and "13" not in [k for k, _, _ in stages] \
                    and not os.path.exists(TETHER_REFERENCE):
                raise FileNotFoundError(f"{TETHER_REFERENCE} not found — run stage 13 with "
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
    p = argparse.ArgumentParser(description="Run the AMC pipeline (13-19) in-process.")
    p.add_argument("--stages", default=",".join(keys),
                   help=f"comma list of stage keys to run (default all: {','.join(keys)})")
    p.add_argument("--substrates", default=",".join(str(s) for s in SUBSTRATES),
                   help="comma list of homo-coupled substrates (default from CONFIG)")
    p.add_argument("--prep-only", action="store_true",
                   help="build geometries + render jobs only; skip model load and calc")
    p.add_argument("--device", choices=["cpu", "gpu", "auto"], default=None,
                   help="override UMA_DEVICE (default from CONFIG, currently "
                        f"{UMA_DEVICE!r}) — pass explicitly from a submit "
                        "script so it doesn't rely on implicit CUDA detection")
    p.add_argument("--r-fixed", type=int, default=None,
                   help="override R_FIXED, the fixed-shell inclusion radius "
                        f"(default from CONFIG, currently {R_FIXED}); also "
                        "recomputes HEAD_DIR and the DMC active-residues CSV")
    p.add_argument("--r-free", type=int, default=None,
                   help="override R_FREE, the active-region radius "
                        f"(default from CONFIG, currently {R_FREE}); also "
                        "recomputes HEAD_DIR and the DMC active-residues CSV")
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
    p.add_argument("--water-free-mode", choices=["all", "none", "distance"], default=None,
                   help="which included waters are MOBILE (default from CONFIG, "
                        f"currently {WATER_FREE_MODE!r}): 'all' = every cluster water "
                        "free, 'none' = every water frozen, 'distance' = waters within "
                        "R_FREE of the reactive core free")
    p.add_argument("--n-closest-waters", type=int, default=None,
                   help="keep only the X waters closest to the acceptor C2 atom and "
                        "remove all others (applied once at stage 13); default "
                        f"(currently {N_CLOSEST_WATERS!r}) keeps every water selected by "
                        "WATER_SELECTION_MODE")
    p.add_argument("--ca-freeze-mode", choices=["terminal", "all"], default=None,
                   help="how free-region Cα atoms are frozen (default from CONFIG, "
                        f"currently {CA_FREEZE_MODE!r}): 'terminal' = only free residues "
                        "at a one-sided boundary with the fixed shell, 'all' = every Cα "
                        "of every free protein residue")
    p.add_argument("--md-head-dir", default=None,
                   help=f"override MD_HEAD_DIR, where stage 13 reads MD frames (default {MD_HEAD_DIR!r})")
    p.add_argument("--md-run-subdir", default=None,
                   help="run directory under {MD_HEAD_DIR}{s}/{s}_{s}/MD/ that holds the "
                        f"frame (default {MD_RUN_SUBDIR!r}; use 'run' for the older "
                        "MD_Equilibration layout)")
    p.add_argument("--source-pdb", default=None,
                   help="MD frame stage 13 reads, relative to the run dir "
                        f"(default {SOURCE_PDB!r})")
    p.add_argument("--prebuilt-cluster", default=None,
                   help="stage 13 optimizes this cluster PDB (built by prep_systems 06, the "
                        "metadynamics build) instead of cutting one from the MD frame; nothing "
                        "is frozen and every Calpha is two-tier tethered in every stage. "
                        "Requires an all-Ase backend (--ase-only). Pass it on every run, "
                        "including resumes")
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
                   help=f"Ase convergence per scan point, eV/Ang (default {FMAX_SCAN})")
    p.add_argument("--n-images", type=int, default=None,
                   help=f"moving NEB images between endpoints (default {N_IMAGES})")
    p.add_argument("--neb-fmax", type=float, default=None,
                   help=f"NEB convergence, eV/Ang (default {NEB_FMAX})")
    p.add_argument("--neb-max-steps", type=int, default=None,
                   help=f"FIRE step cap per NEB phase (no-climb, climb) (default {NEB_MAX_STEPS})")
    p.add_argument("--write-mapped-csv", default=None,
                   help="write the AMC-numbered CLUSTER/FREE residue sets to this CSV and "
                        "exit, without running anything. The driver itself maps in memory, "
                        "but prep_systems/06_prepare_AMC_from_MD.py reads a CSV, so a "
                        "prebuilt AMC cluster needs the mapped sets on disk")
    return p.parse_args()


def _write_mapped_csv(path):
    """Emit the mapped sets in the same two-row layout _load_residue_sets reads."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["CLUSTER RESIDUES", *CLUSTER_RESIDS])
        w.writerow(["FREE RESIDUES", *FREE_RESIDS])
    print(f"[mapped-csv] {len(CLUSTER_RESIDS)} cluster / {len(FREE_RESIDS)} free AMC-numbered "
          f"residues -> {path}")
    print(f"[mapped-csv] mapped from {ACTIVE_RESIDUES_FILEPATH}")


def main():
    global UMA_DEVICE, R_FIXED, R_FREE, HEAD_DIR, WATER_FREE_MODE, CA_FREEZE_MODE
    global WATER_SELECTION_MODE, R_WATER_SELECTION
    global N_CLOSEST_WATERS
    global ACTIVE_RESIDUES_FILEPATH, CLUSTER_RESIDS, FREE_RESIDS, FIXED_RESIDS
    global HBOND_ADDED_RESIDS_DMC
    global MD_HEAD_DIR, MD_RUN_SUBDIR, SOURCE_PDB, UMA_MODEL, UMA_INFERENCE
    global FMAX, MAXSTEP, MAX_STEPS_OPT, MAX_STEPS_SCAN
    global PREBUILT_CLUSTER, FMAX_SCAN, N_IMAGES, NEB_FMAX, NEB_MAX_STEPS
    args = parse_args()
    if args.prebuilt_cluster is not None:
        PREBUILT_CLUSTER = os.path.abspath(args.prebuilt_cluster)
        print(f"Prebuilt cluster: {PREBUILT_CLUSTER} (no frozen atoms, two-tier Calpha tethers "
              f"k {CA_TETHER_K_TERMINAL:g}/{CA_TETHER_K_INTERIOR:g})")
    if args.device is not None:
        UMA_DEVICE = args.device
    if args.md_head_dir is not None:
        MD_HEAD_DIR = args.md_head_dir.rstrip("/") + "/"
    if args.md_run_subdir is not None:
        MD_RUN_SUBDIR = args.md_run_subdir.strip("/")
    if args.source_pdb is not None:
        SOURCE_PDB = args.source_pdb
    print(f"Stage 13 MD frame: {MD_HEAD_DIR}<s>/<s>_<s>/MD/{MD_RUN_SUBDIR}/{SOURCE_PDB}")
    if args.ase_only:
        for job_type in BACKEND:
            BACKEND[job_type] = "ase"
    print(f"Backends: {BACKEND}")
    # Calpha tethers only reach the in-process Ase runners (_do_opt/_do_scan/_do_neb pass
    # them through run_kwargs), while PREBUILT_CLUSTER makes _fixed_shell_indices return [].
    # An Orca stage would therefore be both unfrozen and untethered, and would look fine.
    if PREBUILT_CLUSTER and any(v != "ase" for v in BACKEND.values()):
        sys.exit("--prebuilt-cluster requires --ase-only: Calpha tethers are only applied by "
                 "the Ase runners, so an Orca stage would run completely unrestrained "
                 f"(BACKEND={BACKEND}).")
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
              f"(only these many waters closest to acceptor C2 are kept)")
    if args.r_fixed is not None or args.r_free is not None:
        if args.r_fixed is not None:
            R_FIXED = args.r_fixed
        if args.r_free is not None:
            R_FREE = args.r_free
        # R_FIXED/R_FREE feed these module-level paths + residue sets, which were computed
        # at import from the CONFIG defaults — recompute them now so the CLI override takes
        # effect everywhere. _build_residue_sets re-runs the H-bond augmentation and the
        # DMC->AMC mapping together, so neither can be skipped on this path.
        HEAD_DIR = _head_dir(R_FIXED, R_FREE)
        ACTIVE_RESIDUES_FILEPATH = _dmc_active_residues_csv(R_FIXED, R_FREE)
        CLUSTER_RESIDS, FREE_RESIDS, HBOND_ADDED_RESIDS_DMC = _build_residue_sets()
        FIXED_RESIDS = sorted(set(CLUSTER_RESIDS) - set(FREE_RESIDS))
        print(f"R_FIXED={R_FIXED} R_FREE={R_FREE}: {len(CLUSTER_RESIDS)} cluster / "
              f"{len(FREE_RESIDS)} free / {len(FIXED_RESIDS)} fixed residues")
        print(f"Pipeline will be run in: HEAD_DIR={HEAD_DIR}")
    if args.head_dir is not None:
        HEAD_DIR = args.head_dir.rstrip("/") + "/"
        print(f"Pipeline will be run in: HEAD_DIR={HEAD_DIR}")

    if args.write_mapped_csv is not None:
        # after the --r-fixed/--r-free handling above, so it emits the requested radii
        _write_mapped_csv(args.write_mapped_csv)
        return

    wanted = [k.strip() for k in args.stages.split(",") if k.strip()]
    stages = [s for s in STAGES if s[0] in wanted]
    if not stages:
        sys.exit(f"no valid stages in --stages={args.stages!r}")
    substrates = [s.strip() for s in args.substrates.split(",") if s.strip()]

    run_pipeline(stages, substrates, prep_only=args.prep_only)


if __name__ == "__main__":
    main()
