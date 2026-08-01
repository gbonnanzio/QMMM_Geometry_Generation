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
head_dir = '/expanse/lustre/projects/nwu118/gbonnanzio/5EJ5/final_workflow/AMC/'

# TODO calculate protein charge automatically (or read it in from leap.log file)
inp_base_charge = -4 # with O1 protonated
substrate = 'ACC'
intermediate = 'INO'
ending_intermediate = 'INP'


donor_substrates = [str(i) for i in [11]]
acceptor_substrates = [str(i) for i in [11]]
for donor_substrate in donor_substrates:
    for acceptor_substrate in acceptor_substrates:
    
        working_dir = f"{head_dir}{donor_substrate}/{donor_substrate}_{acceptor_substrate}/"
        #working_dir = f"{head_dir}functional_testing/B3LYP/"
        input_dir = working_dir + 'ts3/scan_PB/'
        # read in files from ts1 scan
        ts3_files = glob.glob(os.path.join(input_dir, "scan*pdb"))
        ts3_files.sort()
        int3_file = ts3_files[-1] # last entry is scanTS.pdb but could be a TS, safer to use scanTS.00n.pdb
        print(f"Using {int3_file} for Int3")

        prep_dir = working_dir + 'int3/prep/'
        run_dir = working_dir + 'int3/opt_PB/'

        # read in int1 pdb
        complex = mda.Universe(int3_file)

        # read in residues 
        resid_files = glob.glob(os.path.join(working_dir + 'AMC/prep/', "*csv"))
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
        acc = complex.select_atoms("resname ACC")
        acc_resnum = acc.resids[0]

        # find the correct TPP (there are two in the protein)
        ino_atoms = complex.select_atoms("resname INO")
        ino_resnum = ino_atoms.resids[0]
        ino = complex.select_atoms(f"resnum {ino_resnum}")

        # get the complex atoms 
        inp = complex.select_atoms(f"resnum {ino_resnum} or resname ACC")
        receptor = complex.select_atoms(f"not (resnum {ino_resnum} or resname ACC)")

        # output the receptor 
        write_universe(prep_dir,'receptor.pdb',receptor)
        edit_protein_files(prep_dir,'receptor.pdb',extra_resnames=["MG","TPP"])

        # modify ini metadata
        for atom in inp.atoms:
            atom.residue.resid = 1
            atom.residue.resname = 'INP'
        write_universe(prep_dir,'INP.pdb',inp)

        # copy TPP files from DMC to Int1 
        shutil.copy(working_dir + 'AMC/prep/TPP.mol2', prep_dir + 'TPP.mol2')
        shutil.copy(working_dir + 'AMC/prep/TPP.frcmod', prep_dir + 'TPP.frcmod')

        # Get the charge of INI
        if donor_substrate in ['4','6','11','16'] and acceptor_substrate in ['4','6','11','16']:
            additional_charge = -2
        elif donor_substrate in ['4','6','11','16'] or acceptor_substrate in ['4','6','11','16']:
            additional_charge = -1
        else:
            additional_charge = 0
        
        residue_charge_dict[ending_intermediate] = inp_base_charge + additional_charge

        # Run the bash script from the specified directory
        result = subprocess.run(
            ["bash", "/expanse/lustre/projects/nwu118/gbonnanzio/Generate_QMMM_Geometries/scripts/assemble_int3.sh", str(residue_charge_dict[ending_intermediate]), prep_dir],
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
        int3_complex = mda.Universe(run_dir + "qm_complex.pdb")

        # We need to renumber residues because DON + TPP = INI 
        eliminated_residue = min(acc_resnum,ino_resnum)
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
        for residue in int3_complex.residues:
            curr_resname = residue.resname
            if curr_resname in residue_charge_dict:
                MM_charge += residue_charge_dict[curr_resname]        
        print('\nCharge of entire system:',MM_charge)

        # calculate the charge of our QM system
        total_QM_charge = 0
        # get charge of QM region 
        for residue in QM_resids:
            resname = int3_complex.residues[residue-1].resname
            if resname in residue_charge_dict:
                total_QM_charge += residue_charge_dict[resname]
        print('\nCharge of QM Region:',total_QM_charge)

        QM_atoms_indexes = get_atoms_by_reslist(int3_complex,QM_resids)
        active_atoms_indexes = get_atoms_by_reslist(int3_complex,active_resids)
        QM_list = simplify_integer_list(QM_atoms_indexes)
        active_list = simplify_integer_list(active_atoms_indexes)

        write_resids_to_csv(prep_dir,f'QM_and_Active_residues.csv',QM_resids,active_resids)

        # fixed atoms is where it gets tricky we are going to just use atom coords to map these 
        int3_positions = int3_complex.atoms.positions
        fixed_atoms = extract_fixed_atoms(input_dir + 'scan.out')
        fixed_atoms_updated = []
        for fixed_atom_index in fixed_atoms:
            atom_pos = complex.atoms.positions[fixed_atom_index]
            idx = np.where(np.all(int3_positions == atom_pos, axis=1))[0][0]
            fixed_atoms_updated.append(idx)

        write_orca_mm_input(output_path=run_dir,
                    file_name='mm_opt.inp',
                    first_line='! MM L-Opt',
                    charge=MM_charge,
                    pdb_filename='qm_complex.pdb',
                    nprocs=64,
                    maxcore=1500)

        write_orca_qmmm_input(output_path=run_dir,
                              file_name='opt.inp',
                              first_line='! QMMM XTB OPT',
                              pdb_filename="mm_opt.pdb",
                              qm_atoms=QM_atoms_indexes,
                              active_atoms=active_atoms_indexes,
                              fixed_atoms=fixed_atoms_updated,
                              charge=total_QM_charge,
                              nprocs=64,
                              maxcore=1500)    

        write_orca_qmmm_input(output_path=run_dir,
                              file_name='sp.inp',
                              first_line='! QMMM wB97M-V def2-SVP',
                              pdb_filename="opt.pdb",
                              qm_atoms=QM_atoms_indexes,
                              active_atoms=active_atoms_indexes,
                              fixed_atoms=fixed_atoms_updated,
                              charge=total_QM_charge,
                              nprocs=64,
                              maxcore=1500)
        write_sbatch_script(output_path=run_dir,inp_files=["mm_opt.inp","opt.inp","sp.inp"],job_name=f'i3-{donor_substrate}-{acceptor_substrate}',time='48:00:00',system='Expanse')

