import os
import MDAnalysis as mda
from utils import *
import warnings

# Suppress warnings specific to MDAnalysis
warnings.filterwarnings("ignore", category=UserWarning, module="MDAnalysis")

# Build Int1 (the C-C bond-formed intermediate) from the final frame of the ts1
# relaxed scan, then set up a stationary ASE + UMA optimization -- the same
# stationary-optimization pattern as script 03.

# INPUTS

UMA_DEVICE = "gpu"      # run the UMA optimization on "cpu" or "gpu"
head_dir = '/projects/p30041/gbf4422/5EJ5/cluster_distance_plus_tests/07/'

# substrate residue names
substrate = 'ACC'
starting_intermediate = 'INO'
ending_intermediate = 'INP'

# iterate over susbtrates 
donor_substrates = [str(i) for i in [6]]
acceptor_substrates = [str(i) for i in [6]]
for donor_substrate in donor_substrates:
    for acceptor_substrate in acceptor_substrates:
        # for homo-coupled pairs only 
        if donor_substrate != acceptor_substrate:
            continue
        working_dir = f"{head_dir}{donor_substrate}/"
        amc_dir = f"{working_dir}AMC/"
        scan_dir = f"{working_dir}ts3/scan/"
        output_dir = f"{working_dir}int3/"
        os.makedirs(output_dir, exist_ok=True)

        # the ts1 ASE+UMA scan writes a well-formed scan.final.pdb (final frame =
        # C-C bond fully formed = Int1), so use it directly as the Int1 geometry
        scan_final_pdb = f"{scan_dir}scan.final.pdb"
        if not os.path.exists(scan_final_pdb):
            raise FileNotFoundError(f"{scan_final_pdb} not found — you need to run the ts1 scan first")

        # read in int1 pdb
        complex_u = mda.Universe(scan_final_pdb)
        ini_u = complex_u.select_atoms(f"resname {starting_intermediate} or resname {substrate}")
        receptor_u = complex_u.select_atoms(f"not (resname {starting_intermediate} or resname {substrate})")

        # modify ini metadata
        for atom in ini_u.atoms:
            atom.residue.resid = 1
            atom.residue.resname = ending_intermediate

        int3_u = mda.Merge( receptor_u, ini_u)
        write_universe(f"{output_dir}int3.initial.pdb", int3_u)

        # identify terminal residues: those missing a covalently adjacent residue (resid-1 or resid+1) in the cluster
        resids_in_cluster = set(int3_u.select_atoms("protein").residues.resids)
        terminal_resids = [resid for resid in resids_in_cluster if (resid - 1) not in resids_in_cluster or (resid + 1) not in resids_in_cluster]

        # select alpha carbons (CA) of terminal residues only
        protein_CA_atoms = int3_u.select_atoms("protein and name CA and resid " + " ".join(str(r) for r in terminal_resids))
        # get atom indices of terminal CA atoms
        protein_CA_indices = [atom.index for atom in protein_CA_atoms]


        # charge/mult are order-independent, so reuse them straight from the DMC
        # stage's rendered UMA_Opt.py. The terminal-CA constraints, however, must be
        # recomputed above (protein_CA_indices) because mda.Merge reordered the atoms
        # relative to the DMC ordering that DMC's FROZEN_ATOMS were indexed against.
        opt_params = read_uma_opt_params(amc_dir)
        total_charge, multiplicity = opt_params["charge"], opt_params["mult"]
        print(f"Charge {total_charge}, multiplicity {multiplicity}")

        # stationary ASE + UMA optimization of Int1 (CPU or GPU per UMA_DEVICE)
        write_ase_uma_opt(output_dir=output_dir,
            frozen_atoms=protein_CA_indices,
            charge=total_charge,
            mult=multiplicity,
            input_structure="int3.initial.pdb",
            output_structure="int3.final.pdb",
            device=UMA_DEVICE,
            job_name=f'i3-{donor_substrate}')

print("All done!")
