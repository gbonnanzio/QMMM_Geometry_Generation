import MDAnalysis as mda
import numpy as np
import shutil
import csv
from utils import *
import warnings 
import subprocess
import os
import glob
from pathlib import Path
import time

# Suppress warnings specific to MDAnalysis
warnings.filterwarnings("ignore", category=UserWarning, module="MDAnalysis")

# dictionary of charged protein residues with key being the Amber resname and the value being the net charge of that residue
residue_charge_dict = {'ARG':1,'LYS':1,'HIP':1,'ASP':-1,'GLU':-1,'MG':2,'TPP':-3}

# load receptor universe and extract the different parts of the protein int1 receptor 
head_dir = '/expanse/lustre/projects/nwu118/gbonnanzio/5EJ5/final_workflow/DMC/'

# TODO calculate protein charge automatically (or read it in from leap.log file)
ini_base_charge = -4 # -1 CO2, -1 carboxyl, -3 PP, +1 N
substrate = 'DON'
starting_intermediate = 'TPP'
ending_intermediate = 'INI'


donor_substrates = [str(i) for i in [0]]
for donor_substrate in donor_substrates:
    
    working_dir = f"{head_dir}{donor_substrate}/"
    #working_dir = f"{head_dir}functional_testing/XTB/"
    input_dir = working_dir + 'ts1/scan_PB/'
    # read in files from ts1 scan
    ts1_files = glob.glob(os.path.join(input_dir, "scan*pdb"))
    ts1_files.sort()
    int1_file = ts1_files[-1] # last entry is scanTS.pdb but could be a TS, safer to use scanTS.00n.pdb
    print(f"Using {int1_file} for Int1")

    prep_dir = working_dir + 'int1/prep/'
    run_dir = working_dir + 'int1/opt_PB/'

    # read in int1 pdb
    complex = mda.Universe(int1_file)

    # read in residues 
    resid_files = glob.glob(os.path.join(working_dir + 'DMC/prep/', "*csv"))
    # if we accidentally have multiple csv files use the newest one made 
    if len(resid_files) > 1:
        # convert working_dir to a Path object
        directory = Path(working_dir)
        # sort by modification time (newest first)
        files_sorted = sorted(
            directory.glob("*.csv"),
            key=lambda p: p.stat().st_mtime,
            reverse=True
        )
        resid_csv = files_sorted[0]
    else:
        resid_csv = resid_files[0]

    QM_resids, active_resids = read_resids_from_csv(resid_csv) 

    water = complex.select_atoms("resname WAT")
    don = complex.select_atoms(f"resname {substrate}")
    don_resnum = don.resids[0]

    # get index of first water atom
    first_water_idx = water.atoms[0].index
    print(f"First water index is {first_water_idx}")

    # find the correct TPP (there are two in the protein) should be bonded to DON
    tpp_atoms = complex.select_atoms(f"(resname {starting_intermediate}) and (around 2 resname DON)")
    tpp_resnum = tpp_atoms.resids[0]
    tpp = complex.select_atoms(f"resnum {tpp_resnum}")

    num_atoms_in_tpp = len(tpp_atoms)
    last_atom_in_tpp = tpp.atoms[-1].index
    print(f"Last atom in tpp {last_atom_in_tpp}")

    # get the complex atoms 
    ini = complex.select_atoms(f"resnum {tpp_resnum} or resname {substrate}")
    receptor = complex.select_atoms(f"not (resnum {tpp_resnum} or resname {substrate})")

    # output the receptor 
    write_universe(prep_dir,'receptor.pdb',receptor)
    edit_protein_files(prep_dir,'receptor.pdb',extra_resnames=["MG","TPP"])

    # modify ini metadata
    for atom in ini.atoms:
        atom.residue.resid = 1
        atom.residue.resname = ending_intermediate
    write_universe(prep_dir,f"{ending_intermediate}.pdb",ini)

    # copy TPP files from DMC to Int1 
    shutil.copy(working_dir + 'DMC/prep/TPP.mol2', prep_dir + 'TPP.mol2')
    shutil.copy(working_dir + 'DMC/prep/TPP.frcmod', prep_dir + 'TPP.frcmod')

    # Get the charge of INI
    if donor_substrate in ['4','6','11','16']:
        additional_charge = -1
    else:
        additional_charge = 0
    
    residue_charge_dict[ending_intermediate] = ini_base_charge + additional_charge

    # Run the bash script from the specified directory
    result = subprocess.run(
        ["bash", "/expanse/lustre/projects/nwu118/gbonnanzio/Generate_QMMM_Geometries/scripts/assemble_int1.sh", str(residue_charge_dict[ending_intermediate]), prep_dir, run_dir],
        cwd=head_dir,
        capture_output=True,
        text=True
    )

    if result.returncode != 0:
        print('ERROR WITH tleap')
        print(result.stderr)  # Print the error output
    else:
        print('tleap was successful')
        #print(result.stdout)  # Print the normal output

    # now we need to worry about renumbering residues 
    # read final complex back in 
    int1_complex = mda.Universe(run_dir + "qm_complex.pdb")

    # We need to renumber residues because DON + TPP = INI 
    eliminated_residue = min(don_resnum,tpp_resnum)
    # every residue above eliminated_residue needs to be shifted down one and eliminated_residue should be skipped
    updated_QM_resids = []
    for resid in QM_resids:
        if resid > eliminated_residue:
            updated_QM_resids.append(resid-1)
        elif resid < eliminated_residue:
            updated_QM_resids.append(resid)
    QM_resids = updated_QM_resids   

    updated_active_resids = []
    for resid in active_resids:
        if resid > eliminated_residue:
            updated_active_resids.append(resid-1)
        elif resid < eliminated_residue:
            updated_active_resids.append(resid)
    active_resids = updated_active_resids

    # get charge of the entire complex 
    MM_charge = 0
    for residue in int1_complex.residues:
        curr_resname = residue.resname
        if curr_resname in residue_charge_dict:
            MM_charge += residue_charge_dict[curr_resname]        
    print('\nCharge of entire system:',MM_charge)

    # calculate the charge of our QM system
    total_QM_charge = 0
    # get charge of QM region 
    for residue in QM_resids:
        resname = int1_complex.residues[residue-1].resname
        if resname in residue_charge_dict:
            total_QM_charge += residue_charge_dict[resname]
    print('\nCharge of QM Region:',total_QM_charge)

    QM_atoms_indexes = get_atoms_by_reslist(int1_complex,QM_resids)
    active_atoms_indexes = get_atoms_by_reslist(int1_complex,active_resids)
    QM_list = simplify_integer_list(QM_atoms_indexes)
    active_list = simplify_integer_list(active_atoms_indexes)

    write_resids_to_csv(prep_dir,f'QM_and_Active_residues.csv',QM_resids,active_resids)

    # fixed atoms is where it gets tricky we are going to just use atom coords to map these 
    int1_positions = int1_complex.atoms.positions 
    """
    fixed_atoms = extract_fixed_atoms(input_dir + 'scan.out') 
    fixed_atoms_updated = [] 
    for fixed_atom_index in fixed_atoms: 
        atom_pos = complex.atoms.positions[fixed_atom_index] 
        idx = np.where(np.all(np.isclose(int1_positions, atom_pos, atol=1e-5), axis=1))[0][0] 
        fixed_atoms_updated.append(idx)
    """
    write_orca_mm_input(output_path=run_dir,
                file_name='mm_opt.inp',
                first_line='! MM L-Opt',
                charge=MM_charge,
                pdb_filename='qm_complex.pdb',
                nprocs=64,
                maxcore=1500)

    write_orca_qmmm_input(output_path=run_dir,
                          file_name='opt.inp',
                          first_line='! QMMM PBEh-3C OPT',
                          pdb_filename="mm_opt.pdb",
                          qm_atoms=QM_atoms_indexes,
                          active_atoms=active_atoms_indexes,
                          fixed_atoms=None, #fixed_atoms_updated,
                          charge=total_QM_charge,
                          nprocs=64,
                          maxcore=1500)    

    write_orca_qmmm_input(output_path=run_dir,
                          file_name='sp.inp',
                          first_line='! QMMM wB97M-V def2-SVP',
                          pdb_filename="opt.pdb",
                          qm_atoms=QM_atoms_indexes,
                          active_atoms=active_atoms_indexes,
                          fixed_atoms=None, #fixed_atoms_updated,
                          charge=total_QM_charge,
                          nprocs=64,
                          maxcore=1500)
    write_sbatch_script(output_path=run_dir,inp_files=["mm_opt.inp","opt.inp","sp.inp"],job_name=f'i1-{donor_substrate}',time='48:00:00',system='Expanse')

