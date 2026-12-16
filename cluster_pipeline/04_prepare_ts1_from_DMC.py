import MDAnalysis as mda
import numpy as np
import shutil
import os
from utils import *
import warnings

# Suppress warnings specific to MDAnalysis
warnings.filterwarnings("ignore", category=UserWarning, module="MDAnalysis")


# load receptor universe and extract the different parts of the protein int1 receptor
head_dir = '/projects/p30041/gbf4422/5EJ5/cluster_distance_plus_tests/07/'
intermediate = "TPP"
c_c_end_distance = 1.53 # angstroms
step_size = 0.1 # angstroms

# INPUTS TO SET
UMA_DEVICE = "gpu"      # run the UMA scan on "cpu" or "gpu"

donor_substrates = [str(i) for i in [6]]
for donor_substrate in donor_substrates:

    rxn_dir =  f"{head_dir}{donor_substrate}/"
    input_dir = f"{rxn_dir}DMC/"
    output_dir = f"{rxn_dir}ts1/scan/"
    # Check if the directory exists
    if not os.path.exists(output_dir):
        print(f"Directory '{output_dir}' does not exist. Creating it...")
        os.makedirs(output_dir)

    # the DMC ASE+UMA opt writes a well-formed opt.final.pdb (correct topology +
    # optimized coordinates), so use it directly — no ORCA opt.pdb rebuild needed
    dmc_file = f"{input_dir}opt.final.pdb"
    print(f"Using {dmc_file} for ts1")
    dmc_u = mda.Universe(dmc_file)

    # determine primary TPP and Mg
    TPP_residues = dmc_u.select_atoms("resname " + intermediate).residues
    primary_TPP_resnum = TPP_residues[0].resnum
    tpp_u = dmc_u.select_atoms(f"resnum {primary_TPP_resnum}")
    tpp_indexes = get_ThDP_indexes(tpp_u)

    # C1 carbon is what will be participating in the carbon-carbon bond with the donor
    c1_carbon_tpp_index = tpp_indexes['C1']
    tpp_c_index = tpp_u[c1_carbon_tpp_index].index
    tpp_c_position = tpp_u[c1_carbon_tpp_index].position

    # now get the carbon index for the donor
    don_u = dmc_u.select_atoms("resname DON")
    don_indexes = get_substrate_aka_indexes(don_u)
    c2_carbon_don_index = don_indexes['C2']
    donor_c_index = don_u[c2_carbon_don_index].index
    donor_c_position = don_u[c2_carbon_don_index].position

    # set up scan parameters
    c_c_distance = round(np.linalg.norm(donor_c_position - tpp_c_position),3)
    num_steps = int((c_c_distance - c_c_end_distance) / step_size) + 1

    # reuse the exact frozen atoms + charge/mult from the DMC opt's UMA_Opt.py
    opt_params = read_uma_opt_params(input_dir)
    fixed_atoms = opt_params["frozen_atoms"]
    charge, mult = opt_params["charge"], opt_params["mult"]

    # bring the optimized geometry into the scan directory; ASE reads it directly
    input_structure = "opt.final.pdb"
    shutil.copy(dmc_file, os.path.join(output_dir, input_structure))

    # write the ASE + UMA relaxed scan (CPU or GPU per UMA_DEVICE)
    write_ase_uma_scan(output_dir=output_dir,
                       atom1=donor_c_index,
                       atom2=tpp_c_index,
                       r_start=c_c_distance,
                       r_end=c_c_end_distance,
                       n_points=num_steps,
                       frozen_atoms=fixed_atoms,
                       charge=charge,
                       mult=mult,
                       input_structure=input_structure,
                       output_structure="scan.final.pdb",
                       device=UMA_DEVICE,
                       job_name=f"ts1-{donor_substrate}")

print("All done!")
