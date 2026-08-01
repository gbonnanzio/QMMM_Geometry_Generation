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
from MDAnalysis.topology.guessers import guess_bonds

# Suppress warnings specific to MDAnalysis
warnings.filterwarnings("ignore", category=UserWarning, module="MDAnalysis")

def get_bonds_from_prm_file(input_file,atoms_to_find_in_bonds):

    with open(input_file, 'r') as f:
        start_flag = False
        end_flad = False
        collected_bonds = []
        for line in f:
            if "$bonds" in line:
                start_flag = True 
                skip_a_line = True # want to skip the next line after "$bonds"
                continue
            elif "$angles" in line:
                break
            elif start_flag == True:
                if skip_a_line == True:
                    skip_a_line = False
                    continue
                else:
                    bond_info = line.strip().split(' ')
                    bond_info_cleaned = [x for x in bond_info if x != '']
                    atom1_in_bond = int(bond_info_cleaned[0])
                    atom2_in_bond = int(bond_info_cleaned[1])
                    if atom1_in_bond in atoms_to_find_in_bonds and atom2_in_bond in atoms_to_find_in_bonds:
                        collected_bonds.append((atom1_in_bond,atom2_in_bond))
        return collected_bonds

def get_molecular_fragments(all_atom_ids,all_bond_pairs):
    all_fragments = []
    for atom_id in all_atom_ids:
        # find bonds this atom is in 
        bonded_atoms = [j for j in all_bond_pairs if atom_id in j]
        bonded_atoms_condensed = set([x for t in bonded_atoms for x in t])
        
        new_fragments = [] # list of new fragments
        fragments_to_remove = [] # fragments that get merged into larger fragments
        for fragment in all_fragments:
            # does this fragment overlap our current atom set
            fragment_intersection = fragment.intersection(bonded_atoms_condensed)
            # yes there is overlap
            if len(fragment_intersection) > 0:
                # keep track of the combined fragment
                new_fragments.append(fragment.union(bonded_atoms_condensed))
                # remove the old one
                fragments_to_remove.append(fragment)
        # we didn't find any overlap with existing fragments
        if len(new_fragments) == 0:
            # current atom set gets added as a new fragment
            new_fragment = bonded_atoms_condensed
        else:
            # merge all of the found fragments together
            new_fragment = set().union(*new_fragments)
    
        # remove old fragments
        for fragment in fragments_to_remove:
            all_fragments.remove(fragment) 
        
        # add new fragment
        all_fragments.append(new_fragment)
                
    return all_fragments
    
# dictionary of charged protein residues with key being the Amber resname and the value being the net charge of that residue
residue_charge_dict = {'ARG':1,'LYS':1,'HIP':1,'ASP':-1,'GLU':-1,'MG':2,'TPP':-3}

# load receptor universe and extract the different parts of the protein int1 receptor 
#head_dir = '/expanse/lustre/projects/nwu118/gbonnanzio/5EJ5/final_workflow/AMC/'
head_dir = '/projects/p30041/gbf4422/5EJ5/final_workflow/AMC/'

# TODO calculate protein charge automatically (or read it in from leap.log file)
prd_base_charge = -1 
substrate = 'PRD'
intermediate = 'INP'
ending_intermediate = 'TPP'

donor_substrates = [str(i) for i in [6]]
acceptor_substrates = [str(i) for i in [6]]
for donor_substrate in donor_substrates:
    for acceptor_substrate in acceptor_substrates:
    
        working_dir = f"{head_dir}{donor_substrate}/{donor_substrate}_{acceptor_substrate}/"
        #working_dir = f"{head_dir}functional_testing/B3LYP/"
        input_dir = working_dir + 'ts4/scan_PB/'
        # read in files from ts1 scan
        ts4_files = glob.glob(os.path.join(input_dir, "scan*pdb"))
        ts4_files.sort()
        int4_file = ts4_files[-1] # last entry is scanTS.pdb but could be a TS, safer to use scanTS.00n.pdb
        print(f"Using {int4_file} for Int4")

        prep_dir = working_dir + 'int4/prep/'
        run_dir = working_dir + 'int4/opt_PB/'

        # read in int1 pdb
        complex = mda.Universe(int4_file)

        inp_u = complex.select_atoms("resname INP")
        water_u = complex.select_atoms("resname WAT")
        receptor = complex.select_atoms("not resname INP and not resname WAT")
        
        inp_atom_ids = [inp_u.atoms[i].id for i in range(0,len(inp_u.atoms))]
        
        # find major ThDP atoms
        thdp_indexes = get_ThDP_indexes(inp_u)
        C1_id = inp_u.atoms[thdp_indexes['C1']].id
        S1_id = inp_u.atoms[thdp_indexes['S1']].id
        N1_id = inp_u.atoms[thdp_indexes['N1']].id
        
        # get original bonds for INP
        all_bonds_in_inp = get_bonds_from_prm_file(input_dir + "qm_complex.ORCAFF.prms",inp_atom_ids)
        
        # remove the bond between TPP and our new PRD
        broken_bond_pair = [i for i in all_bonds_in_inp if C1_id in i and S1_id not in i and N1_id not in i][0]
        all_bonds_in_inp.remove(broken_bond_pair)
        
        # separate atom ids into fragments
        tpp_prd_fragments = get_molecular_fragments(inp_atom_ids,all_bonds_in_inp)
        tpp_fragment_atom_ids = tpp_prd_fragments[0] if len(tpp_prd_fragments[0]) == 41 else tpp_prd_fragments[1]
        tpp_prd_fragments.remove(tpp_fragment_atom_ids)
        prd_fragment_atom_ids = tpp_prd_fragments[0]
        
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
        
        tpp_u = inp_u.atoms.select_atoms("id " + " or id ".join(map(str,list(tpp_fragment_atom_ids)))) 
        prd_u = inp_u.atoms.select_atoms("id " + " or id ".join(map(str,list(prd_fragment_atom_ids)))) 
        
        tmp_u = mda.Merge(tpp_u, prd_u)
        tmp_u.residues[0].resname = "TPP"
        tmp_u.residues[0].resid = inp_u.residues[0].resid
        tmp_u.residues[1].resname = "PRD"
        tmp_u.residues[1].resid = inp_u.residues[0].resid + 1
        
        # output PRD
        prd_u = tmp_u.select_atoms("resname PRD")
        write_universe(prep_dir,'PRD.pdb',prd_u)

        # renumber all of the water residues 
        for residue in water_u.residues:
            residue.resid = residue.resid + 1
        
        new_u = mda.Merge(receptor.atoms, tmp_u.atoms,water_u.atoms)
        write_universe(prep_dir,'complex.pdb',new_u)
        edit_protein_files(prep_dir,'complex.pdb',extra_resnames=["MG","TPP","PRD"])

        # copy TPP files from AMC 
        shutil.copy(working_dir + 'AMC/prep/TPP.mol2', prep_dir + 'TPP.mol2')
        shutil.copy(working_dir + 'AMC/prep/TPP.frcmod', prep_dir + 'TPP.frcmod')
        
        # prepare amber files (antechamber for PRD)
        QM_atoms, active_atoms, QM_charge = extract_QM_input_info(f"{input_dir}scan.inp")

        # Get the charge of PRD
        if donor_substrate in ['4','6','11','16'] and acceptor_substrate in ['4','6','11','16']:
            additional_charge = -2
        elif donor_substrate in ['4','6','11','16'] or acceptor_substrate in ['4','6','11','16']:
            additional_charge = -1
        else:
            additional_charge = 0
            
        residue_charge_dict[substrate] = prd_base_charge + additional_charge

        # Run the bash script from the specified directory
        
        result = subprocess.run(
            ["bash", "/projects/p30041/gbf4422/Generate_QMMM_Geometries/scripts/assemble_int4.sh", str(residue_charge_dict[substrate]), prep_dir, run_dir],
            cwd=head_dir,
            capture_output=True,
            text=True
        )
        if result.returncode != 0:
            print('ERROR WITH tleap')
            print(result.stdout)
            print(result.stderr)  # Print the error output
        else:
            print('tleap was successful')
            #print(result.stdout)  # Print the normal output
        
            
        # read final complex back in 
        int4_complex = mda.Universe(run_dir + "qm_complex.pdb")
        
        # get charge of the entire complex 
        MM_charge = 0
        for residue in int4_complex.residues:
            curr_resname = residue.resname
            if curr_resname in residue_charge_dict:
                MM_charge += residue_charge_dict[curr_resname]        
        print('\nCharge of entire system:',MM_charge)
        
        write_orca_mm_input(output_path=run_dir,
                    file_name='mm_opt.inp',
                    first_line='! MM L-Opt',
                    charge=MM_charge,
                    pdb_filename='qm_complex.pdb',
                    nprocs=32,
                    maxcore=3000)

        write_orca_qmmm_input(output_path=run_dir,
                              file_name='opt.inp',
                              first_line='! QMMM PBEh-3C OPT',
                              pdb_filename="mm_opt.pdb",
                              qm_atoms=QM_atoms,
                              active_atoms=active_atoms,
                              charge=QM_charge,
                              nprocs=32,
                              maxcore=3000)    

        write_orca_qmmm_input(output_path=run_dir,
                              file_name='sp.inp',
                              first_line='! QMMM wB97M-V def2-SVP',
                              pdb_filename="opt.pdb",
                              qm_atoms=QM_atoms,
                              active_atoms=active_atoms,
                              charge=QM_charge,
                              nprocs=32,
                              maxcore=3000)
        
        write_orca_xyz_input(output_path=run_dir,
                  file_name='sp_solv.inp',
                  first_line='! wB97M-V def2-SVP CPCM',
                  xyz_filename="opt.QMRegion.xyz",
                  charge=QM_charge,
                  solvent_epsilon=4,
                  nprocs=32,
                  maxcore=3000)
    
        write_sbatch_script(output_path=run_dir,
                            inp_files=["mm_opt.inp","opt.inp","sp.inp","sp_solv.inp"],
                            job_name=f'{donor_substrate}-{acceptor_substrate}-i4',
                            time='48:00:00',
                            system='Quest',
                            partition='buyin',
                            account="b1039",
                            ntasks=32,
                            mem_per_cpu="4G")
