import MDAnalysis as mda
import numpy as np
import shutil
import glob
import os
import csv
from utils import *
import warnings 
import subprocess

# Suppress warnings specific to MDAnalysis
warnings.filterwarnings("ignore", category=UserWarning, module="MDAnalysis")

# load receptor universe and extract the different parts of the protein int1 receptor 
head_dir = '/expanse/lustre/projects/nwu118/gbonnanzio/5EJ5/final_workflow/AMC/'
intermediate = "INP"
c_c_end_distance = 4.0 # angstroms
step_size = 0.1 # angstroms

donor_substrates = [str(i) for i in [16]]
acceptor_substrates = [str(i) for i in [16]]
for donor_substrate in donor_substrates:
    for acceptor_substrate in acceptor_substrates:

        # for homo-coupled pairs only 
        if donor_substrate != acceptor_substrate:
            continue
    
        rxn_dir =  f"{head_dir}{donor_substrate}/{donor_substrate}_{acceptor_substrate}/"
        #rxn_dir =  f"{head_dir}B3LYP/"
        
        input_dir = f"{rxn_dir}int3/opt/"
        output_dir = f"{rxn_dir}ts4/scan/"
        # Check if the directory exists
        if not os.path.exists(output_dir):
            print(f"Directory '{output_dir}' does not exist. Creating it...")
            os.makedirs(output_dir)

        int3_u = mda.Universe(f"{input_dir}opt.pdb")

        # determine primary INO and Mg
        INP_residues = int3_u.select_atoms("resname " + intermediate).residues
        primary_INP_resnum = INP_residues[0].resnum
        inp_u = int3_u.select_atoms(f"resnum {primary_INP_resnum}")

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

        # create geometry input 
        geom_input = f"\tScan B {tpp_c_index} {donor_c_index} = {c_c_distance:.3f}, {c_c_end_distance}, {num_steps} end\n"

        # read in fixed atoms from sp.out
        QM_atoms, active_atoms, charge = extract_QM_input_info(f"{input_dir}opt.inp")
        fixed_atoms = extract_fixed_atoms(f"{input_dir}sp.out")

        # copy necessary files from opt to scan 
        shutil.copy(f"{input_dir}opt.pdb", f"{output_dir}opt.pdb")
        shutil.copy(f"{input_dir}qm_complex.ORCAFF.prms", f"{output_dir}qm_complex.ORCAFF.prms")
        

        write_orca_qmmm_input(output_path=f"{output_dir}",
                              file_name="scan.inp",
                              first_line="! QMMM XTB OPT",
                              qm_atoms=QM_atoms,
                              active_atoms=active_atoms,
                              fixed_atoms=fixed_atoms,
                              charge=charge,
                              pdb_filename="opt.pdb",
                              custom_geom_inputs=geom_input
                            )

        write_sbatch_script(output_path=f"{output_dir}",
                           inp_files=["scan.inp"],
                           job_name=f"{donor_substrate}-{acceptor_substrate}-ts3",
                           time="48:00:00",
                           system='Expanse'
                          )

        
        
        



