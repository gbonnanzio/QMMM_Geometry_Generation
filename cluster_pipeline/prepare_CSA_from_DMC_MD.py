import MDAnalysis as mda
import numpy as np
import shutil
import csv
from utils import *
import warnings 
import subprocess
import glob
import os 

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
head_dir = '/projects/p30041/gbf4422/5EJ5/workflow_2/DMC/'

# dictionary of charged protein residues with key being the Amber resname and the value being the net charge of that residue
residue_charge_dict = {'ARG':1,'LYS':1,'HIP':1,'ASP':-1,'GLU':-1,'MG':2,'TPP':-3}

# specify active atoms
by_dist = True 
QM_sphere_r = 8 # Angstroms (a value of 2 will give only the ThDP intermediate (auto adds MG))

additional_QM_resids = [557,558] # None if no additional residues
additional_active_resids = [557,558] # None if no additional residues
active_sphere_r = 8
water_sphere_r = 8
MM_sphere_r = 8
    
base_charge = -1 # donor base charge (all have CO2 group)     

substrate = 'DON'
intermediate = 'TPP'

all_substrates = [str(i) for i in [0,1,2,3,4,5,6,7,8,9,10,11,12,14,15,16,17,18]]
for curr_substrate in all_substrates:
    
    donor_substrate = curr_substrate
    MD_dir = head_dir + curr_substrate +'/MD/run/'
    output_dir =head_dir + curr_substrate + '/CSA/holo/'

    find_lowest_energy_frame(MD_dir,[f"prod_{i}.out" for i in [1,2,3,4,5]],0)
    

    complex = mda.Universe(MD_dir + 'prod_min_energy_frame.pdb')

    # determine primary TPP and Mg
    TPP_residues = complex.select_atoms("resname " + intermediate).residues
    primary_TPP_resnum = TPP_residues[0].resnum
    
    # get all atoms near the protein excluding NaCl
    trimmed_complex_initial = complex.select_atoms(f"(protein or resname {substrate} or resname {intermediate} or resname MG) or ((around 5.0 protein) and name O and resname WAT)").residues

    # Renumber residues manually
    for i, residue in enumerate(trimmed_complex_initial):
        residue.resid = i + 1  # Assign new resid starting from 1
    
    write_universe(output_dir + 'prep/','initial.pdb',trimmed_complex_initial)
    edit_protein_files(output_dir + 'prep/','initial.pdb',extra_resnames=[f"{intermediate}","MG"])

    trimmed_complex = mda.Universe(output_dir + 'prep/initial.pdb')
    
    # add the charge of the intermediate complex
    if donor_substrate in ['4','6','11','16']:
        additional_charge = -1
    else:
        additional_charge = 0
    residue_charge_dict[substrate] = base_charge + additional_charge
    
    # calculate the total charge of the entire system 
    MM_charge = 0
    for residue in trimmed_complex.residues:
        curr_resname = residue.resname
        if curr_resname in residue_charge_dict:
            MM_charge += residue_charge_dict[curr_resname]

    if by_dist == True:
        # get primary TPP
        primary_TPP = trimmed_complex.select_atoms(f"resnum {primary_TPP_resnum}")
        # spheres for regions are centered around carbanion of TPP (C1)
        atom_dict = get_ThDP_indexes(primary_TPP)
        C1_index = atom_dict['C1']
        C1_id = primary_TPP.atoms[C1_index].index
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

    # copy TPP and substrate parameter files over to new prep directory
    shutil.copy(head_dir+curr_substrate + f'/MD/prep/{intermediate}.mol2', output_dir + f'prep/{intermediate}.mol2')
    shutil.copy(head_dir+curr_substrate + f'/MD/prep/{intermediate}.frcmod', output_dir + f'/prep/{intermediate}.frcmod')
    shutil.copy(head_dir+curr_substrate + f'/MD/prep/{substrate}.mol2', output_dir + f'prep/{substrate}.mol2')
    shutil.copy(head_dir+curr_substrate + f'/MD/prep/{substrate}.frcmod', output_dir + f'/prep/{substrate}.frcmod')

    # Run bash script which calls tleap to assemble the system for QM/MM
    result = subprocess.run(
        ["bash", "/projects/p30041/gbf4422/Generate_QMMM_Geometries/scripts/assemble_DMC.sh", output_dir+'prep/',output_dir+'sp/'],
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
          
    write_sbatch_script(output_path=output_dir+'sp/',inp_files=["sp.inp"],job_name=f'holo-{curr_substrate}',time='24:00:00')

    # now for the apo complex 
    output_dir = head_dir + curr_substrate + '/CSA/apo/'
    
    # read in holo complex and remove donor substrate 
    holo_complex = mda.Universe(head_dir + curr_substrate + '/CSA/holo/sp/qm_complex.pdb')
    donor_substrate = holo_complex.select_atoms(f"resname {substrate}")
    donor_resnum = donor_substrate.residues[0].resnum
    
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

    shutil.copy(head_dir+curr_substrate + f'/CSA/holo/prep/{intermediate}.mol2', output_dir + f'prep/{intermediate}.mol2')
    shutil.copy(head_dir+curr_substrate + f'/CSA/holo/prep/{intermediate}.frcmod', output_dir + f'/prep/{intermediate}.frcmod')

    # get the QM atoms from the holo prep directory 
    QM_resids, active_resids = read_resids_from_csv(head_dir + curr_substrate + f'/CSA/holo/prep/QM_{QM_sphere_r}_and_{MM_sphere_r}A_Active_residues.csv') 
    MM_resids = active_resids.copy()
    
    # we are reading in holo resids so need to update with apo numbering (removed donor residue)
    QM_resids_updated = []
    for resid in QM_resids:
        if resid == donor_resnum:
            continue
        elif resid > donor_resnum: 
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
        ["bash", "/projects/p30041/gbf4422/Generate_QMMM_Geometries/scripts/assemble_apo_DMC.sh", output_dir+'prep/',"sp"],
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
          
    write_sbatch_script(output_path=output_dir+'sp/',inp_files=["sp.inp"],job_name=f'apo-{curr_substrate}',time='12:00:00')

print('All done!')



