import MDAnalysis as mda
import numpy as np
import shutil
import os
from utils import *
import warnings

# Suppress warnings specific to MDAnalysis
warnings.filterwarnings("ignore", category=UserWarning, module="MDAnalysis")


# load the Int3 receptor and set up the ts4 (C-C bond-breaking / CO2 release)
# relaxed scan as an ASE + UMA job -- the same scan pattern as script 04.
head_dir = '/projects/p30041/gbf4422/5EJ5/cluster_distance_plus_tests/07/'
c_c_end_distance = 3.5 # angstroms
step_size = 0.1 # angstroms
protonated = False
input_file = "int3.final.pdb"

# INPUTS TO SET
UMA_DEVICE = "gpu"      # run the UMA scan on "cpu" or "gpu"

input_end_dir = "int3/"
output_end_dir = "ts4/scan/"
intermediate = "INP"

# iterate over susbtrates 
donor_substrates = [str(i) for i in [6]]
acceptor_substrates = [str(i) for i in [6]]
for donor_substrate in donor_substrates:
    for acceptor_substrate in acceptor_substrates:
        # for homo-coupled pairs only 
        if donor_substrate != acceptor_substrate:
            continue

        rxn_dir =  f"{head_dir}{donor_substrate}/"
        input_dir = f"{rxn_dir}{input_end_dir}"
        output_dir = f"{rxn_dir}{output_end_dir}"
    
        # Check if the directory exists
        if not os.path.exists(output_dir):
            print(f"Directory '{output_dir}' does not exist. Creating it...")
            os.makedirs(output_dir)
    
        # the Int3 ASE+UMA opt writes a well-formed opt.final.pdb (correct topology +
        # optimized coordinates), so use it directly -- no ORCA opt.pdb rebuild needed
        int3_file = f"{input_dir}{input_file}"
        print(f"Using {int3_file} for Int3")
        int3_u = mda.Universe(int3_file)

        # determine primary INI intermediate
        INP_residues = int3_u.select_atoms("resname " + intermediate).residues
        INP_resnum = INP_residues[0].resnum
        inp_u = int3_u.select_atoms(f"resnum {INP_resnum}")
        inp_indexes = get_inp_indexes(inp_u)

        # get the atom indexes and positions
        c1_carbon_index = inp_indexes['C1']
        tpp_c_index = inp_u[c1_carbon_index].index
        tpp_c_position = inp_u[c1_carbon_index].position
        c2_carbon_index = inp_indexes['C2']
        donor_c_index = inp_u[c2_carbon_index].index
        donor_c_position = inp_u[c2_carbon_index].position

        # set up scan parameters
        c_c_distance = round(np.linalg.norm(tpp_c_position - donor_c_position),3)
        num_steps = int((c_c_end_distance - c_c_distance) / step_size) + 1

        # reuse the exact frozen atoms + charge/mult from the Int1 opt's UMA_Opt.py
        opt_params = read_uma_opt_params(input_dir)
        fixed_atoms = opt_params["frozen_atoms"]
        charge, mult = opt_params["charge"], opt_params["mult"]

        # bring the optimized geometry into the scan directory; ASE reads it directly
        shutil.copy(int3_file, os.path.join(output_dir, input_file))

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
                           input_structure=input_file,
                           output_structure="scan.final.pdb",
                           device=UMA_DEVICE,
                           job_name=f"ts4-{donor_substrate}")

print("All done!")
