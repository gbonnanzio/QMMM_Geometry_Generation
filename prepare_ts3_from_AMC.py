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
#head_dir = '/expanse/lustre/projects/nwu118/gbonnanzio/5EJ5/final_workflow/AMC/'
head_dir = '/projects/p30041/gbf4422/5EJ5/S_enantiomer/AMC/'

intermediate = "INO"
c_c_end_distance = 1.53 # angstroms
step_size = 0.1 # angstroms
o_h_end_distance = 1.0 # angstroms
include_h_scan = False

donor_substrates = [str(i) for i in [2,5,6,11,16]]
acceptor_substrates = [str(i) for i in [2,5,6,11,16]]
for donor_substrate in donor_substrates:
    for acceptor_substrate in acceptor_substrates:

        # for homo-coupled pairs only 
        if donor_substrate != acceptor_substrate:
            continue
    
        #rxn_dir =  f"{head_dir}{donor_substrate}/{donor_substrate}_{acceptor_substrate}/"
        rxn_dir =  f"{head_dir}{donor_substrate}/{donor_substrate}_{acceptor_substrate}/QMMM/{donor_substrate}/{donor_substrate}_{acceptor_substrate}/"
        #rxn_dir =  f"{head_dir}B3LYP/"
        
        input_dir = f"{rxn_dir}AMC/opt/"
        output_dir = f"{rxn_dir}ts3/scan/"
        # Check if the directory exists
        if not os.path.exists(output_dir):
            print(f"Directory '{output_dir}' does not exist. Creating it...")
            os.makedirs(output_dir)

        # read in files from amc optimization 
        amc_files = glob.glob(os.path.join(input_dir, "opt*pdb"))
        amc_files.sort()
        amc_file = amc_files[-1] # last entry is scanTS.pdb but could be a TS, safer to use scanTS.00n.pdb
        print(f"Using {amc_file} for starting point for ts3 scan")
        amc_u = mda.Universe(amc_file)
        amc_pdb_file = os.path.basename(amc_file)

        # determine primary INO and Mg
        INO_residues = amc_u.select_atoms("resname " + intermediate).residues
        primary_INO_resnum = INO_residues[0].resnum
        ino_u = amc_u.select_atoms(f"resnum {primary_INO_resnum}")

        ino_indexes = get_ino_indexes(ino_u,with_hydrogen=True)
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

        # create geometry input 
        geom_input_line_1 = f"\tScan B {donor_c_index} {acceptor_c_index} = {c_c_distance:.3f}, {c_c_end_distance}, {num_steps} end\n"
        if include_h_scan == True:
            geom_input_line_2 = f"\tScan B {donor_h_index} {acceptor_o_index} = {o_h_distance:.3f}, {o_h_end_distance}, {num_steps} end\n\tSimul_Scan True"
        else:
            geom_input_line_2 = ""
        geom_input = geom_input_line_1 + geom_input_line_2 
        geom_input = geom_input + "\tTolE 1e-5\n\tTolRMSG 7e-4\n\tTolMaxG 2e-4\n\tTolRMSD 6e-3\n\tTolMaxD 3e-3\n"

        # read in fixed atoms from sp.out
        QM_atoms, active_atoms, charge = extract_QM_input_info(f"{input_dir}opt.inp")
        fixed_atoms = extract_fixed_atoms(f"{input_dir}sp.out")

        # copy necessary files from opt to scan 
        shutil.copy(f"{input_dir}{amc_pdb_file}", f"{output_dir}{amc_pdb_file}")
        shutil.copy(f"{input_dir}qm_complex.ORCAFF.prms", f"{output_dir}qm_complex.ORCAFF.prms")
        

        write_orca_qmmm_input(output_path=f"{output_dir}",
                              file_name="scan.inp",
                              first_line="! QMMM PBEh-3C OPT",
                              qm_atoms=QM_atoms,
                              active_atoms=active_atoms,
                              fixed_atoms=None,
                              charge=charge,
                              pdb_filename=amc_pdb_file,
                              custom_geom_inputs=geom_input
                            )

        write_sbatch_script(output_path=f"{output_dir}",
                           inp_files=["scan.inp"],
                           job_name=f"{donor_substrate}-{acceptor_substrate}-ts3",
                           time="48:00:00",
                           system='Quest'
                          )

        
        
        



