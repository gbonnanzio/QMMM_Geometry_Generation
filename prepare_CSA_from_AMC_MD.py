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

def extract_potential_energy(md_output_file_path):
    """
    Extracts the step numbers and potential energy (EPtot) values from an Amber output file (equil.out).
    Parameters:
        file_path (str): Path to the Amber output file.
    Returns:
        tuple: Two lists - one with step numbers and one with potential energies.
    """
    steps = []
    potential_energies = []

    # Regular expression to match the relevant lines
    step_pattern = re.compile(r"NSTEP\s+=\s+(\d+)")
    energy_pattern = re.compile(r"EPtot\s+=\s+([\-\d\.]+)")

    with open(md_output_file_path, 'r') as file:
        step = None
        for line in file:
            # Check for step number
            step_match = step_pattern.search(line)
            if step_match:
                step = int(step_match.group(1))

            # Check for potential energy
            energy_match = energy_pattern.search(line)
            if energy_match and step is not None:
                potential_energy = float(energy_match.group(1))
                steps.append(step)
                potential_energies.append(potential_energy)
                step = None  # Reset step to ensure correct pairing
    # the last value is fluctuations
    steps = steps[:-1]
    potential_energies = potential_energies[:-1]
    return steps, potential_energies

def write_cpptraj_input(md_input_file_path,md_output_file_path,frame_number):
    cpptraj_content = f"""parm complex_solvated.prmtop
        trajin {md_input_file_path} {frame_number} {frame_number}
        autoimage :1-1117
        trajout prod_min_energy_frame.pdb
        go
        quit
        """
    with open(md_output_file_path + "cpptraj.in", "w") as file:
        file.write(cpptraj_content)
    print("cpptraj.in written successfully!")
    return None

def find_lowest_energy_frame(md_directory, md_filenames, start_frame_to_search):
    
    lowest_min_energy = 0
    min_filename = None
    # iterate through any number of files specified looking for the lowest energy frame
    for md_filename in md_filenames:
        steps, all_energies = extract_potential_energy(md_directory+md_filename)
        energies_to_search = all_energies[start_frame_to_search:]
        min_energy = min(energies_to_search)
        if min_energy < lowest_min_energy:
            lowest_min_energy = min_energy
            min_filename = md_filename
    
    # extract lowest frame 
    steps, all_energies = extract_potential_energy(md_directory+min_filename)
    energies_to_search = all_energies[start_frame_to_search:]
    min_energy = min(energies_to_search)
    min_frame = start_frame_to_search + energies_to_search.index(min_energy)
    
    # cpptraj uses 1 indexing 
    file_start = min_filename.split(".")[0]
    
    write_cpptraj_input(f"mdcrd_{file_start}.nc", md_directory, min_frame + 1)
    
    # Run the bash script from the specified directory
    result = subprocess.run(
        ["bash", "/projects/p30041/gbf4422/Generate_QMMM_Geometries/scripts/format_MD.sh", MD_dir],
        capture_output=True,
        text=True
    )
    if result.returncode != 0:
        print("Error: Script failed.")
        print(result.stderr)  # Print the error output
    else:
        print('tleap for MD processing was successful')
        #print(result.stdout)  # Print the normal output
    
    
# load receptor universe and extract the different parts of the protein int1 receptor 
head_dir = '/projects/p30041/gbf4422/5EJ5/workflow_2/AMC/'

# dictionary of charged protein residues with key being the Amber resname and the value being the net charge of that residue
residue_charge_dict = {'ARG':1,'LYS':1,'HIP':1,'ASP':-1,'GLU':-1,'MG':2,'TPP':-3}

# specify active atoms
by_dist = True 
QM_sphere_r = 0.5 # Angstroms (a value of 2 will give only the ThDP intermediate (auto adds MG))

additional_QM_resids = [390, 391, 392, 395, 413, 415, 416, 417, 418, 443, 444, 447, 472, 474, 475, 478, 557, 587, 588, 589, 612, 635, 639, 664, 674, 675, 1116, 1117] # None if no additional residues
additional_active_resids = [390, 391, 392, 395, 413, 415, 416, 417, 418, 443, 444, 447, 472, 474, 475, 478, 557, 587, 588, 589, 612, 635, 639, 664, 674, 675, 1116, 1117]  # None if no additional residues
active_sphere_r = 0.5
    
substrate_base_charge = -1 # donor base charge (all have CO2 group)     
ino_base_charge = -3 # with O1 protonated
substrate = 'ACC'
intermediate = 'INO'

donor_substrates = [str(i) for i in [0,1,2,3,4,5,6,7,8,9,10,11,12,14,15,16,17,18]]
acceptor_substrates = [str(i) for i in [0,1,2,3,4,5,6,7,8,9,10,11,12,14,15,16,17,18]]
for donor_substrate in donor_substrates:
    for acceptor_substrate in acceptor_substrates:

        # for homo-coupled pairs only 
        if donor_substrate != acceptor_substrate:
            continue
    
        MD_dir = head_dir + f"{donor_substrate}/{donor_substrate}_{acceptor_substrate}/MD/run/"
        output_dir = head_dir + f"{donor_substrate}/{donor_substrate}_{acceptor_substrate}/CSA/holo/"

        find_lowest_energy_frame(MD_dir,[f"prod_{i}.out" for i in [1,2,3,4,5]],0)
    
        complex = mda.Universe(MD_dir + 'prod_min_energy_frame.pdb')

        # determine primary INO and Mg
        INO_residues = complex.select_atoms("resname " + intermediate).residues
        primary_INO_resnum = INO_residues[0].resnum
    
        # get all atoms near the protein excluding NaCl
        trimmed_complex_initial = complex.select_atoms(f"(protein or resname {substrate} or resname {intermediate} or resname MG or resname TPP) or ((around 5.0 protein) and name O and resname WAT)").residues

        # Renumber residues manually
        for i, residue in enumerate(trimmed_complex_initial):
            residue.resid = i + 1  # Assign new resid starting from 1
    
        write_universe(output_dir + 'prep/','initial.pdb',trimmed_complex_initial)
        edit_protein_files(output_dir + 'prep/','initial.pdb',extra_resnames=[f"{intermediate}","TPP","MG"])

        trimmed_complex = mda.Universe(output_dir + 'prep/initial.pdb')
    
        # add the charge of the intermediate complex
        if donor_substrate in ['4','6','11','16']:
            residue_charge_dict[substrate] = substrate_base_charge - 1     
        else:
            residue_charge_dict[substrate] = substrate_base_charge

        if acceptor_substrate in ['4','6','11','16']:
            residue_charge_dict[intermediate] = ino_base_charge - 1     
        else:
            residue_charge_dict[intermediate] = ino_base_charge   
    
        # calculate the total charge of the entire system 
        MM_charge = 0
        for residue in trimmed_complex.residues:
            curr_resname = residue.resname
            if curr_resname in residue_charge_dict:
                MM_charge += residue_charge_dict[curr_resname]

        if by_dist == True:
            # get primary TPP
            primary_INO = trimmed_complex.select_atoms(f"resnum {primary_INO_resnum}")
            # spheres for regions are centered around carbanion of TPP (C1)
            atom_dict = get_ino_indexes(primary_INO)
            C1_index = atom_dict['C1']
            C1_id = primary_INO.atoms[C1_index].index
            C1_atom = trimmed_complex.select_atoms("index " +  str(C1_id))
    
            QM_residues, QM_atoms_indexes = get_atoms_by_distance(trimmed_complex, QM_sphere_r, C1_id, additional_resids=additional_QM_resids, add_water=False)

            QM_resids = [i.resid for i in QM_residues]
            QM_resids.sort()
            active_resids = QM_resids.copy()
            active_atoms_indexes = QM_atoms_indexes.copy()
    
        # remove any other csv that may be there from previous preps
        for f in glob.glob(os.path.join(output_dir, "prep", "*.csv")):
            os.remove(f)       
        write_resids_to_csv(output_dir+'prep/',f'QM_{QM_sphere_r}_and_{active_sphere_r}A_Active_residues.csv',QM_resids,active_resids)

        # calculate the charge of our system
        total_QM_charge = 0
        # get charge of QM region 
        for residue in QM_residues:
            resname = residue.resname
            if resname in residue_charge_dict:
                total_QM_charge += residue_charge_dict[resname]

        # copy TPP, INO, and acceptor parameter files over to new prep directory
        shutil.copy(head_dir + f"{donor_substrate}/{donor_substrate}_{acceptor_substrate}/MD/prep/TPP.mol2", output_dir + f'prep/TPP.mol2')
        shutil.copy(head_dir + f"{donor_substrate}/{donor_substrate}_{acceptor_substrate}/MD/prep/TPP.frcmod", output_dir + f'/prep/TPP.frcmod')       
        shutil.copy(head_dir + f"{donor_substrate}/{donor_substrate}_{acceptor_substrate}/MD/prep/{intermediate}.mol2", output_dir + f'prep/{intermediate}.mol2')
        shutil.copy(head_dir + f"{donor_substrate}/{donor_substrate}_{acceptor_substrate}/MD/prep/{intermediate}.frcmod", output_dir + f'/prep/{intermediate}.frcmod')
        shutil.copy(head_dir + f"{donor_substrate}/{donor_substrate}_{acceptor_substrate}/MD/prep/{substrate}.mol2", output_dir + f'prep/{substrate}.mol2')
        shutil.copy(head_dir + f"{donor_substrate}/{donor_substrate}_{acceptor_substrate}/MD/prep/{substrate}.frcmod", output_dir + f'/prep/{substrate}.frcmod')

        # Run bash script which calls tleap to assemble the system for QM/MM
        result = subprocess.run(
            ["bash", "/projects/p30041/gbf4422/Generate_QMMM_Geometries/scripts/assemble_AMC.sh", output_dir+'prep/',output_dir+'sp/'],
            cwd=head_dir,
            capture_output=True,
            text=True
        )
        if result.returncode != 0:
            print("Error: Script failed.")
            print(result.stderr)  # Print the error output
            print(result.stdout)
        else:
            print('tleap for QM processing was successful')

        write_orca_qmmm_input(output_path=output_dir+'sp/',
                              file_name='sp.inp',
                              first_line='! QMMM wB97M-V def2-SVP',
                              qm_atoms=QM_atoms_indexes,
                              active_atoms=active_atoms_indexes,
                              charge=total_QM_charge,
                              nprocs=64,
                              maxcore=1500)

        write_sbatch_script(output_path=output_dir+'sp/',inp_files=["sp.inp"],job_name=f'holo-{donor_substrate}-{acceptor_substrate}',time='24:00:00',system='Expanse')
###################################################################################################################################################################
        # now for the apo complex 
        output_dir = head_dir + f"{donor_substrate}/{donor_substrate}_{acceptor_substrate}/CSA/apo/"
    
        # read in holo complex and remove donor substrate 
        holo_complex = mda.Universe(head_dir + f"{donor_substrate}/{donor_substrate}_{acceptor_substrate}/CSA/holo/sp/qm_complex.pdb")
        acceptor_universe = holo_complex.select_atoms(f"resname {substrate}")
        acceptor_resnum = acceptor_universe.residues[0].resnum
    
        apo_complex = holo_complex.select_atoms(f"not resname {substrate}")
    
        # Renumber residues manually
        for i, residue in enumerate(apo_complex.residues):
            residue.resid = i + 1  # Assign new resid starting from 1
    
        write_universe(output_dir + 'prep/','complex.pdb',apo_complex)
        edit_protein_files(output_dir + 'prep/','complex.pdb',extra_resnames=[f"{intermediate}","MG"])
    
        apo_complex = mda.Universe(output_dir + 'prep/complex.pdb')
    
        # select receptor and output it to a new file
        receptor_universe = apo_complex.select_atoms("not resname "+intermediate)
        write_universe(output_dir + 'prep/','receptor.pdb',receptor_universe)
        edit_protein_files(output_dir + 'prep/','receptor.pdb',extra_resnames=[f"{intermediate}","MG"])
        
        shutil.copy(head_dir + f"{donor_substrate}/{donor_substrate}_{acceptor_substrate}/MD/prep/TPP.mol2", output_dir + f'prep/TPP.mol2')
        shutil.copy(head_dir + f"{donor_substrate}/{donor_substrate}_{acceptor_substrate}/MD/prep/TPP.frcmod", output_dir + f'/prep/TPP.frcmod')       
        shutil.copy(head_dir + f"{donor_substrate}/{donor_substrate}_{acceptor_substrate}/CSA/holo/prep/{intermediate}.mol2", output_dir + f'prep/{intermediate}.mol2')
        shutil.copy(head_dir + f"{donor_substrate}/{donor_substrate}_{acceptor_substrate}/CSA/holo/prep/{intermediate}.frcmod", output_dir + f'/prep/{intermediate}.frcmod')

        # get the QM atoms from the holo prep directory 
        QM_resids, active_resids = read_resids_from_csv(head_dir + f"{donor_substrate}/{donor_substrate}_{acceptor_substrate}/CSA/holo/prep/QM_{QM_sphere_r}_and_{active_sphere_r}A_Active_residues.csv") 

        # we are reading in holo resids so need to update with apo numbering (removed donor residue)
        QM_resids_updated = []
        for resid in QM_resids:
            if resid == acceptor_resnum:
                continue
            elif resid > acceptor_resnum: 
                QM_resids_updated.append(resid-1)
            else:
                QM_resids_updated.append(resid)

        QM_resids = QM_resids_updated
        active_resids = QM_resids_updated
    
        QM_atoms = apo_complex.select_atoms('resid ' + ' or resid '.join([str(i) for i in QM_resids]))
        QM_residues = set([i.residue for i in QM_atoms])
        active_atoms = apo_complex.select_atoms('resid ' + ' or resid '.join([str(i) for i in active_resids]))
        active_residues = set([i.residue for i in active_atoms])
        QM_atoms_indexes = get_atoms_by_reslist(apo_complex,QM_resids)
        active_atoms_indexes = get_atoms_by_reslist(apo_complex,active_resids)
    
        # calculate the charge of our system
        total_QM_charge = 0
        # get charge of QM region 
        for residue in QM_residues:
            resname = residue.resname
            if resname in residue_charge_dict:
                total_QM_charge += residue_charge_dict[resname]

        # Run the bash script from the specified directory
        result = subprocess.run(
            ["bash", "/projects/p30041/gbf4422/Generate_QMMM_Geometries/scripts/assemble_apo_AMC.sh", output_dir+'prep/',output_dir+'sp/'],
            cwd=head_dir,
            capture_output=True,
            text=True
        )
        if result.returncode != 0:
            print("Error: Script failed.")
            print(result.stderr)  # Print the error output
        else:
            print('tleap was successful')

        write_orca_qmmm_input(output_path=output_dir+'sp/',
                              file_name='sp.inp',
                              first_line='! QMMM wB97M-V def2-SVP',
                              qm_atoms=QM_atoms_indexes,
                              active_atoms=active_atoms_indexes,
                              charge=total_QM_charge,
                              nprocs=64,
                              maxcore=1500)

        write_sbatch_script(output_path=output_dir+'sp/',inp_files=["sp.inp"],job_name=f'apo-{donor_substrate}-{acceptor_substrate}',time='24:00:00',system='Expanse')

print('All done!')



