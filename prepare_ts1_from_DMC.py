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
head_dir = '/expanse/lustre/projects/nwu118/gbonnanzio/5EJ5/final_workflow/DMC/'
intermediate = "TPP"
c_c_end_distance = 1.53 # angstroms
step_size = 0.1 # angstroms

donor_substrates = [str(i) for i in [1]]
for donor_substrate in donor_substrates:

    rxn_dir =  f"{head_dir}{donor_substrate}/"
    #rxn_dir =  f"{head_dir}B3LYP/"
    
    input_dir = f"{rxn_dir}DMC/opt_PB/"
    output_dir = f"{rxn_dir}ts1/scan_PB/"
    # Check if the directory exists
    if not os.path.exists(output_dir):
        print(f"Directory '{output_dir}' does not exist. Creating it...")
        os.makedirs(output_dir)
    
    dmc_opt_files = glob.glob(os.path.join(input_dir, "opt*pdb"))
    dmc_opt_files.sort()
    dmc_file = dmc_opt_files[-1] # last entry should be optn.pdb
    print(f"Using {dmc_file} for ts1")
    dmc_u = mda.Universe(f"{dmc_file}")
    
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
    
    # create geometry input 
    geom_input = f"\tScan B {donor_c_index} {tpp_c_index} = {c_c_distance:.3f}, {c_c_end_distance}, {num_steps} end\n"

    # read in fixed atoms from sp.out
    QM_atoms, active_atoms, charge = extract_QM_input_info(f"{input_dir}opt.inp")
    fixed_atoms = extract_fixed_atoms(f"{input_dir}opt.out")
    # copy necessary files from opt to scan 
    shutil.copy(f"{input_dir}opt.pdb", f"{output_dir}opt.pdb")
    shutil.copy(f"{input_dir}qm_complex.ORCAFF.prms", f"{output_dir}qm_complex.ORCAFF.prms")
    
    write_orca_qmmm_input(output_path=f"{output_dir}",
                          file_name="scan.inp",
                          first_line="! QMMM PBEh-3C OPT",
                          qm_atoms=QM_atoms,
                          active_atoms=active_atoms,
                          fixed_atoms=fixed_atoms,
                          charge=charge,
                          pdb_filename="opt.pdb",
                          custom_geom_inputs=geom_input
                        )
    write_sbatch_script(output_path=f"{output_dir}",
                       inp_files=["scan.inp"],
                       job_name=f"ts1-{donor_substrate}",
                       time="48:00:00",
                       system='Expanse'
                      )

        
        
        



