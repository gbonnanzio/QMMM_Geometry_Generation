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
input_file = "AMC.final.pdb"
intermediate = "INO"
c_c_end_distance = 1.53 # angstroms
step_size = 0.1 # angstroms
include_h_scan = True
o_h_end_distance = 1.0 # angstroms

# INPUTS TO SET
UMA_DEVICE = "gpu"      # run the UMA scan on "cpu" or "gpu"

donor_substrates = [str(i) for i in [6]]
acceptor_substrates = [str(i) for i in [6]]
for donor_substrate in donor_substrates:
    for acceptor_substrate in acceptor_substrates:
        # for homo-coupled pairs only 
        if donor_substrate != acceptor_substrate:
            continue
        
        rxn_dir =  f"{head_dir}{donor_substrate}/"
        input_dir = f"{rxn_dir}AMC/"
        output_dir = f"{rxn_dir}ts3/scan/"
        # Check if the directory exists
        if not os.path.exists(output_dir):
            print(f"Directory '{output_dir}' does not exist. Creating it...")
            os.makedirs(output_dir)

        # the DMC ASE+UMA opt writes a well-formed opt.final.pdb (correct topology +
        # optimized coordinates), so use it directly — no ORCA opt.pdb rebuild needed
        amc_file = f"{input_dir}{input_file}"
        print(f"Using {amc_file} for ts3")
        amc_u = mda.Universe(amc_file)

        ino_u = amc_u.select_atoms(f"resname {intermediate}")
        ino_indexes = get_ino_indexes(ino_u, with_hydrogen=True)

        # C2 carbon is what will be participating in the carbon-carbon bond with the acceptor
        c2_carbon_ino_index = ino_indexes['C2']
        donor_c_index = ino_u[c2_carbon_ino_index].index
        donor_c_position = ino_u[c2_carbon_ino_index].position
        # get the hydrogen index and position 
        h_ino_index = ino_indexes['H1']
        donor_h_index = ino_u[h_ino_index].index
        donor_h_position = ino_u[h_ino_index].position

        # now get the carbon index for the acceptor
        acc_u = amc_u.select_atoms("resname ACC")
        acc_indexes = get_substrate_aka_indexes(acc_u)
        c2_carbon_acc_index = acc_indexes['C2']
        acceptor_c_index = acc_u[c2_carbon_acc_index].index
        acceptor_c_position = acc_u[c2_carbon_acc_index].position
        # get the carbonyl oxygen index and position
        o_carbonyl_acc_index = acc_indexes['O1']
        acceptor_o_index = acc_u[o_carbonyl_acc_index].index
        acceptor_o_position = acc_u[o_carbonyl_acc_index].position

        # set up scan parameters
        c_c_distance = round(np.linalg.norm(donor_c_position - acceptor_c_position),3)
        num_steps = int((c_c_distance - c_c_end_distance) / step_size) + 1
        o_h_distance = round(np.linalg.norm(donor_h_position - acceptor_o_position),3)

        # optional second reaction coordinate: the O-H proton transfer, driven
        # in lockstep with the C-C bond over the same num_steps. The acceptor
        # oxygen is the reference (atom3); the donor hydrogen is the one that
        # translates toward it (atom4), consistent with set_bond_length's
        # "move the second atom toward the first" convention.
        h_scan_kwargs = {}
        if include_h_scan:
            h_scan_kwargs = dict(atom3=acceptor_o_index,
                                 atom4=donor_h_index,
                                 r_start2=o_h_distance,
                                 r_end2=o_h_end_distance)

        # reuse the exact frozen atoms + charge/mult from the DMC opt's UMA_Opt.py
        opt_params = read_uma_opt_params(input_dir)
        fixed_atoms = opt_params["frozen_atoms"]
        charge, mult = opt_params["charge"], opt_params["mult"]

        # bring the optimized geometry into the scan directory; ASE reads it directly
        shutil.copy(amc_file, os.path.join(output_dir, input_file))

        # write the ASE + UMA relaxed scan (CPU or GPU per UMA_DEVICE)
        write_ase_uma_scan(output_dir=output_dir,
                           atom1=donor_c_index,
                           atom2=acceptor_c_index,
                           r_start=c_c_distance,
                           r_end=c_c_end_distance,
                           n_points=num_steps,
                           frozen_atoms=fixed_atoms,
                           charge=charge,
                           mult=mult,
                           input_structure=input_file,
                           output_structure="scan.final.pdb",
                           device=UMA_DEVICE,
                           job_name=f"ts3-{donor_substrate}",
                           **h_scan_kwargs)

print("All done!")
