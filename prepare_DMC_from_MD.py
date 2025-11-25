import MDAnalysis as mda
import numpy as np
import shutil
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

def write_cpptraj_input(md_output_file_path,frame_number):
    cpptraj_content = f"""parm complex_solvated.prmtop
        trajin mdcrd_equil.nc {frame_number} {frame_number}
        autoimage :1-1114
        trajout equil_min_energy_frame.pdb
        go
        quit
        """
    with open(md_output_file_path + "cpptraj.in", "w") as file:
        file.write(cpptraj_content)
    print("cpptraj.in written successfully!")
    return None


def find_lowest_energy_frame(md_directory,md_filename,start_frame_to_search):
    steps, all_energies = extract_potential_energy(md_directory+md_filename)
    energies_to_search = all_energies[start_frame_to_search:]
    min_energy = min(energies_to_search)
    min_frame = start_frame_to_search + energies_to_search.index(min_energy)
    # cpptraj uses 1 indexing 
    write_cpptraj_input(md_directory,min_frame + 1)
    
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
head_dir = '/projects/p30041/gbf4422/5EJ5/md_workflow/DMC_ff14sb/'
#head_dir = '/projects/p30041/gbf4422/TEST_WORKFLOW/CSA_QM/First_Half/'

# dictionary of charged protein residues with key being the Amber resname and the value being the net charge of that residue
residue_charge_dict = {'ARG':1,'LYS':1,'HIP':1,'ASP':-1,'GLU':-1,'MG':2,'TPP':-3}

# specify active atoms
by_dist = True 
QM_sphere_r = 1 # Angstroms (a value of 2 will give only the ThDP intermediate (auto adds MG))

additional_QM_resids =  [32, 78, 107, 118, 951, 969, 1113, 1114, 1115] # None if no additional residues
additional_active_resids = [32, 78, 107, 118, 951, 969, 1113, 1114, 1115] # [32,34,55,79,80,82,117,118,175,946,947,948,950,951,969,971,973,1028,1030,1045,1113,1114]
active_sphere_r = 8
water_sphere_r = 8
MM_sphere_r = 12
    
# TODO calculate protein charge automatically (or read it in from leap.log file)
base_charge = -1 # donor base charge (all have CO2 group)     

substrate = 'DON'
intermediate = 'TPP'

all_substrates = [str(i) for i in [9]]
for curr_substrate in all_substrates:
    
    donor_substrate = curr_substrate
    MD_dir = head_dir+curr_substrate +'/MD/run_redone/'
    output_dir = '/projects/p30041/gbf4422/XTB_Workflow/First_Half/' + curr_substrate + '_redone/'

    find_lowest_energy_frame(MD_dir,'equil.out',400)
    
    complex = mda.Universe(MD_dir + 'equil_min_energy_frame.pdb')
    
    # get all atoms near the protein excluding NaCl
    trimmed_complex_initial = complex.select_atoms("(protein or resname " + substrate +" or resname TPP or resname MG) or ((around 5.0 protein) and name O and resname WAT)").residues

    # Renumber residues manually
    for i, residue in enumerate(trimmed_complex_initial):
        residue.resid = i + 1  # Assign new resid starting from 1
    
    write_universe(output_dir + 'DMC/prep/','initial.pdb',trimmed_complex_initial)
    edit_protein_files(output_dir + 'DMC/prep/','initial.pdb')

    trimmed_complex = mda.Universe(output_dir + 'DMC/prep/initial.pdb')
    
    # add the charge of the intermediate complex
    if donor_substrate in ['4','6','11','16']:
        additional_charge = -1
    else:
        additional_charge = 0
    residue_charge_dict[substrate] = base_charge + additional_charge
    
    MM_charge = 0
    for residue in trimmed_complex.residues:
        curr_resname = residue.resname
        if curr_resname in residue_charge_dict:
            MM_charge += residue_charge_dict[curr_resname]

    if by_dist == True:
        #sub = trimmed_complex.select_atoms("resname " + substrate)
        tpp = trimmed_complex.select_atoms("resname " + intermediate)
        # get the carbonyl carbon of the substrate
        #atom_dict = get_substrate_aka_indexes(sub)
        #atom_dict = get_inp_indexes(ino)
        atom_dict = get_ThDP_indexes(tpp)
        C2_index = atom_dict['C1']
        C2_id = tpp.atoms[C2_index].index
        C2_atom = trimmed_complex.select_atoms("index " +  str(C2_id))
    
        MM_residues, MM_atom_indexes = get_MM_atoms_by_distance(trimmed_complex,MM_sphere_r,C2_id,additional_active_resids)
        QM_residues, active_residues, QM_atoms_indexes,active_atoms_indexes,fixed_atoms_indexes = get_water_by_distance(trimmed_complex,QM_sphere_r,active_sphere_r,water_sphere_r,C2_id,substrate,additional_QM_resids,additional_active_resids)
        
        MM_resids = [i.resid for i in MM_residues]
        MM_resids.sort()
        QM_resids = [i.resid for i in QM_residues]
        QM_resids.sort()
        active_resids = [i.resid for i in active_residues]
        active_resids.sort()
    
    write_resids_to_csv(output_dir+'DMC/prep/',f'QM_{QM_sphere_r}_and_{active_sphere_r}A_Active_residues.csv',QM_resids,active_resids)

    # simplify lists to write to file
    MM_list = simplify_integer_list(MM_atom_indexes)
    QM_list = simplify_integer_list(QM_atoms_indexes)
    active_list = simplify_integer_list(active_atoms_indexes)
    # calculate the charge of our system
    total_QM_charge = 0
    # get charge of QM region 
    for residue in QM_residues:
        resname = residue.resname
        if resname in residue_charge_dict:
            print(residue,resname,residue_charge_dict[resname])

            total_QM_charge += residue_charge_dict[resname]

    # set up MM run
    #MM_output_dir = output_dir+'MM_Opt_Active_'+str(MM_sphere_r) +'/'
    #MM_output_dir = output_dir + 'mm_opt/'
    write_MM_orca_script(MM_list,MM_charge,output_dir+'DMC/opt/','mm_opt.inp')
    shutil.copy('scripts/template_orca_job_expanse.sh',output_dir+'DMC/opt/' + 'orca_job_expanse.sh')
    write_resids_to_csv(output_dir+'DMC/prep/',f'QM_{QM_sphere_r}_and_{MM_sphere_r}A_Active_residues.csv',QM_resids,MM_resids)

    shutil.copy(head_dir+curr_substrate +'/MD/prep/TPP.mol2', output_dir + 'DMC/prep/TPP.mol2')
    shutil.copy(head_dir+curr_substrate +'/MD/prep/TPP.frcmod', output_dir + 'DMC/prep/TPP.frcmod')

    shutil.copy(head_dir+curr_substrate +'/MD/prep/' + substrate + '.mol2', output_dir + 'DMC/prep/' + substrate + '.mol2')
    shutil.copy(head_dir+curr_substrate +'/MD/prep/' + substrate + '.frcmod', output_dir + 'DMC/prep/' + substrate + '.frcmod')

    write_QMMM_orca_script(QM_list,active_list,total_QM_charge,output_dir+'DMC/opt/','opt.inp',pdb_file_name='qm_complex.pdb')
    write_QMMM_orca_script(QM_list,active_list,total_QM_charge,output_dir+'DMC/opt/','sp.inp',pdb_file_name='qm_complex.pdb')

    #shutil.copy('scripts/template_orca_job_quest.sh', output_dir+'opt/orca_job_quest.sh')
    
    
    # Run the bash script from the specified directory
    result = subprocess.run(
        ["bash", "/projects/p30041/gbf4422/Generate_QMMM_Geometries/scripts/assemble_DMC.sh", output_dir+'DMC/prep/'],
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
        #print(result.stdout)  # Print the normal output

