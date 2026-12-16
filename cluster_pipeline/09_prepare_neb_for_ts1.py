import os
import shutil
import MDAnalysis as mda
from utils import *
import warnings

# Suppress warnings specific to MDAnalysis
warnings.filterwarnings("ignore", category=UserWarning, module="MDAnalysis")

# Set up a climbing-image NEB (NEB-TS) for ts1 between the two ts1 stationary
# points: the DMC (reactant) and Int1 (product), both already relaxed with
# ASE + UMA (scripts 03 and 05). The band is written under {working_dir}ts1/neb/.
#
# NEB requires the two endpoints to share an identical atom ordering. Script 05
# built Int1 by mda.Merge(receptor, ini) -- receptor atoms first, then the
# TPP+DON atoms relabeled as a single INI residue -- which reorders the atoms
# relative to the DMC ordering. So here we apply that exact same transform to the
# DMC geometry to produce the reactant endpoint in Int1's ordering, guaranteeing
# the two endpoints line up atom-for-atom.

# INPUTS

UMA_DEVICE = "gpu"      # run the UMA NEB on "cpu" or "gpu"
N_IMAGES = 9            # moving images between the two endpoints
head_dir = '/projects/p30041/gbf4422/5EJ5/cluster_distance_plus_tests/07/'

# substrate residue names
substrate = 'DON'
starting_intermediate = 'TPP'
ending_intermediate = 'INI'

# iterate over susbtrates
donor_substrates = [str(i) for i in [6]]
for donor_substrate in donor_substrates:
    working_dir = f"{head_dir}{donor_substrate}/"
    dmc_dir = f"{working_dir}DMC/"
    int1_dir = f"{working_dir}int1/"
    output_dir = f"{working_dir}ts1/neb/"
    os.makedirs(output_dir, exist_ok=True)

    # DMC (reactant) and Int1 (product) stationary points from scripts 03 and 05
    dmc_final_pdb = f"{dmc_dir}opt.final.pdb"
    int1_final_pdb = f"{int1_dir}int1.final.pdb"
    for path in (dmc_final_pdb, int1_final_pdb):
        if not os.path.exists(path):
            raise FileNotFoundError(f"{path} not found — run the DMC opt (03) "
                                    "and the Int1 opt (05) first")

    # reorder the DMC geometry into Int1's atom ordering by replaying script 05's
    # transform: pull the TPP+DON atoms out, relabel them as one INI residue, and
    # Merge(receptor, ini) so the receptor comes first and INI last -- identical
    # to how int1.final.pdb is laid out.
    dmc_u = mda.Universe(dmc_final_pdb)
    ini_u = dmc_u.select_atoms(f"resname {starting_intermediate} or resname {substrate}")
    receptor_u = dmc_u.select_atoms(f"not (resname {starting_intermediate} or resname {substrate})")
    for atom in ini_u.atoms:
        atom.residue.resid = 1
        atom.residue.resname = ending_intermediate
    reactant_u = mda.Merge(receptor_u, ini_u)

    # product endpoint: the relaxed Int1 (already in receptor+INI ordering)
    product_u = mda.Universe(int1_final_pdb)

    # sanity check: the two endpoints must line up atom-for-atom or the NEB
    # interpolation is meaningless
    if len(reactant_u.atoms) != len(product_u.atoms):
        raise ValueError(f"endpoint atom counts differ "
                         f"({len(reactant_u.atoms)} vs {len(product_u.atoms)})")
    if list(reactant_u.atoms.types) != list(product_u.atoms.types):
        raise ValueError("reordered DMC and Int1 have mismatched element "
                         "sequences — endpoint atom orderings do not agree")

    # write both endpoints into the neb directory (ASE reads these directly)
    initial_structure = "reactant.pdb"
    final_structure = "product.pdb"
    write_universe(os.path.join(output_dir, initial_structure), reactant_u)
    shutil.copy(int1_final_pdb, os.path.join(output_dir, final_structure))

    # identify terminal residues: those missing a covalently adjacent residue
    # (resid-1 or resid+1) in the cluster -- same logic as script 05. Indices are
    # computed on the reordered (reactant) universe, which shares Int1's ordering.
    resids_in_cluster = set(reactant_u.select_atoms("protein").residues.resids)
    terminal_resids = [resid for resid in resids_in_cluster
                       if (resid - 1) not in resids_in_cluster
                       or (resid + 1) not in resids_in_cluster]
    protein_CA_atoms = reactant_u.select_atoms(
        "protein and name CA and resid " + " ".join(str(r) for r in terminal_resids))
    protein_CA_indices = [atom.index for atom in protein_CA_atoms]

    # charge/mult are order-independent, so reuse them straight from the DMC
    # stage's rendered UMA_Opt.py
    opt_params = read_uma_opt_params(dmc_dir)
    total_charge, multiplicity = opt_params["charge"], opt_params["mult"]
    print(f"Charge {total_charge}, multiplicity {multiplicity}")

    # write the ASE + UMA climbing-image NEB (CPU or GPU per UMA_DEVICE)
    write_ase_uma_neb(output_dir=output_dir,
                      initial_structure=initial_structure,
                      final_structure=final_structure,
                      frozen_atoms=protein_CA_indices,
                      charge=total_charge,
                      mult=multiplicity,
                      output_structure="ts1.guess.pdb",
                      device=UMA_DEVICE,
                      job_name=f"neb1-{donor_substrate}",
                      n_images=N_IMAGES)

print("All done!")
