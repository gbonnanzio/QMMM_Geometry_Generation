import os
import shutil
import MDAnalysis as mda
from utils import *
import warnings

# Suppress warnings specific to MDAnalysis
warnings.filterwarnings("ignore", category=UserWarning, module="MDAnalysis")

# Set up a climbing-image NEB (NEB-TS) for ts2 between Int1 (reactant) and the
# final frame of the ts2 relaxed scan (product), written under {working_dir}ts2/neb/.
#
# Unlike the ts1 NEB (script 09), no atom reordering is needed here: script 06
# set up the ts2 scan by copying int1.final.pdb as the scan input, and the scan
# writes scan.final.pdb back into that same template -- so int1.final.pdb and the
# ts2 scan endpoint already share an identical atom ordering. The frozen atoms and
# charge/mult are likewise reused straight from the Int1 opt (as script 06 does).

# INPUTS

UMA_DEVICE = "gpu"      # run the UMA NEB on "cpu" or "gpu"
N_IMAGES = 9            # moving images between the two endpoints
head_dir = '/projects/p30041/gbf4422/5EJ5/cluster_distance_plus_tests/07/'

# iterate over susbtrates
donor_substrates = [str(i) for i in [6]]
for donor_substrate in donor_substrates:
    working_dir = f"{head_dir}{donor_substrate}/"
    int1_dir = f"{working_dir}int1/"
    scan_dir = f"{working_dir}ts2/scan/"
    output_dir = f"{working_dir}ts2/neb/"
    os.makedirs(output_dir, exist_ok=True)

    # Int1 (reactant) and the ts2 scan endpoint (product) from scripts 05 and 06
    int1_final_pdb = f"{int1_dir}int1.final.pdb"
    scan_final_pdb = f"{scan_dir}scan.final.pdb"
    for path in (int1_final_pdb, scan_final_pdb):
        if not os.path.exists(path):
            raise FileNotFoundError(f"{path} not found — run the Int1 opt (05) "
                                    "and the ts2 scan (06) first")

    # both endpoints already share int1's atom ordering (see note above), so use
    # them directly; still sanity-check that they line up atom-for-atom
    reactant_u = mda.Universe(int1_final_pdb)
    product_u = mda.Universe(scan_final_pdb)
    if len(reactant_u.atoms) != len(product_u.atoms):
        raise ValueError(f"endpoint atom counts differ "
                         f"({len(reactant_u.atoms)} vs {len(product_u.atoms)})")
    if list(reactant_u.atoms.types) != list(product_u.atoms.types):
        raise ValueError("Int1 and ts2 scan endpoint have mismatched element "
                         "sequences — endpoint atom orderings do not agree")

    # write both endpoints into the neb directory (ASE reads these directly)
    initial_structure = "reactant.pdb"
    final_structure = "product.pdb"
    shutil.copy(int1_final_pdb, os.path.join(output_dir, initial_structure))
    shutil.copy(scan_final_pdb, os.path.join(output_dir, final_structure))

    # frozen atoms + charge/mult come straight from the Int1 opt's UMA_Opt.py; the
    # frozen (terminal-CA) indices are already in the shared int1 ordering, so no
    # recomputation is needed (same reuse as the ts2 scan setup in script 06)
    opt_params = read_uma_opt_params(int1_dir)
    fixed_atoms = opt_params["frozen_atoms"]
    total_charge, multiplicity = opt_params["charge"], opt_params["mult"]
    print(f"Charge {total_charge}, multiplicity {multiplicity}")

    # write the ASE + UMA climbing-image NEB (CPU or GPU per UMA_DEVICE)
    write_ase_uma_neb(output_dir=output_dir,
                      initial_structure=initial_structure,
                      final_structure=final_structure,
                      frozen_atoms=fixed_atoms,
                      charge=total_charge,
                      mult=multiplicity,
                      output_structure="ts2.guess.pdb",
                      device=UMA_DEVICE,
                      job_name=f"neb2-{donor_substrate}",
                      n_images=N_IMAGES)

print("All done!")
