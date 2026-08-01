import MDAnalysis as mda
import numpy as np
import shutil
import glob
import os
from utils import *
import warnings 

# Suppress warnings specific to MDAnalysis
warnings.filterwarnings("ignore", category=UserWarning, module="MDAnalysis")

# load receptor universe and extract the different parts of the protein int1 receptor 
head_dir = '/projects/p30041/gbf4422/5EJ5/final_workflow/DMC/'
c_c_end_distance = 3.5 # angstroms
step_size = 0.1 # angstroms
protonated = False

if protonated:
    input_end_dir = "int1H/opt_PB/"
    output_end_dir = "ts2H/scan_PB/"
    intermediate = "ING"
else:
    input_end_dir = "int1/opt_PB/"
    output_end_dir = "ts2/scan_PB/"
    intermediate = "INI"

donor_substrates = [str(i) for i in [4]]
for donor_substrate in donor_substrates:

    rxn_dir =  f"{head_dir}{donor_substrate}/"
    #rxn_dir =  f"{head_dir}B3LYP/"
    input_dir = f"{rxn_dir}{input_end_dir}"
    output_dir = f"{rxn_dir}{output_end_dir}"

    # Check if the directory exists
    if not os.path.exists(output_dir):
        print(f"Directory '{output_dir}' does not exist. Creating it...")
        os.makedirs(output_dir)
    
    # read in files from ts1 scan
    int1_files = glob.glob(os.path.join(input_dir, "opt*pdb"))
    int1_files.sort()
    int1_file = int1_files[-1] # last entry is scanTS.pdb but could be a TS, safer to use scanTS.00n.pdb
    print(f"Using {int1_file} for Int1")
    int1_u = mda.Universe(int1_file)
    int1_pdb_file = os.path.basename(int1_file)
    
    # determine primary TPP and Mg
    INI_residues = int1_u.select_atoms("resname " + intermediate).residues
    INI_resnum = INI_residues[0].resnum
    ini_u = int1_u.select_atoms(f"resnum {INI_resnum}")
    print(ini_u)
    ini_indexes = get_ini_indexes(ini_u)

    # C2 is the carbon of the ketone group of the donor atom 
    c2_donor_index = ini_indexes['C2']
    c2_index = ini_u[c2_donor_index].index
    c2_position = ini_u[c2_donor_index].position

    # C3 is the carbon of the leaving CO2
    c3_donor_index = ini_indexes['C3']
    c3_index = ini_u[c3_donor_index].index
    c3_position = ini_u[c3_donor_index].position
    
    # set up scan parameters
    c_c_distance = round(np.linalg.norm(c2_position - c3_position),3)
    num_steps = int(abs((c_c_distance - c_c_end_distance)) / step_size) + 1
    
    # create geometry input 
    geom_input = f"\tScan B {c2_index} {c3_index} = {c_c_distance:.3f}, {c_c_end_distance}, {num_steps} end\n"
    geom_input = geom_input + "\tTolE 1e-5\n\tTolRMSG 7e-4\n\tTolMaxG 2e-4\n\tTolRMSD 6e-3\n\tTolMaxD 3e-3\n"

    # read in fixed atoms from sp.out
    QM_atoms, active_atoms, charge = extract_QM_input_info(f"{input_dir}opt.inp")
    fixed_atoms = extract_fixed_atoms(f"{input_dir}opt.out")
    # copy necessary files from opt to scan 
    shutil.copy(f"{input_dir}{int1_pdb_file}", f"{output_dir}{int1_pdb_file}")
    shutil.copy(f"{input_dir}qm_complex.ORCAFF.prms", f"{output_dir}qm_complex.ORCAFF.prms")
    
    write_orca_qmmm_input(output_path=f"{output_dir}",
                          file_name="scan.inp",
                          first_line="! QMMM PBEh-3C ScanTS",
                          qm_atoms=QM_atoms,
                          active_atoms=active_atoms,
                          fixed_atoms=None,
                          charge=charge,
                          pdb_filename=int1_pdb_file,
                          custom_geom_inputs=geom_input
                        )
    if protonated:
        job_name = f"ts2H-{donor_substrate}"
    else:
        job_name = f"ts2-{donor_substrate}"

    write_sbatch_script(output_path=f"{output_dir}",
                       inp_files=["scan.inp"],
                       job_name=job_name,
                       time="48:00:00",
                       system='Quest'
                      )

        
        
        



