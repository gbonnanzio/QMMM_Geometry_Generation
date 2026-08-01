import MDAnalysis as mda
import numpy as np
import shutil
import csv
from utils import *
import warnings 
import subprocess
import glob

# Suppress warnings specific to MDAnalysis
warnings.filterwarnings("ignore", category=UserWarning, module="MDAnalysis")

# dictionary of charged protein residues with key being the Amber resname and the value being the net charge of that residue
residue_charge_dict = {'ARG':1,'LYS':1,'HIP':1,'ASP':-1,'GLU':-1,'MG':2,'TPP':-3}

# load receptor universe and extract the different parts of the protein int1 receptor 
head_dir = '/expanse/lustre/projects/nwu118/gbonnanzio/5EJ5/final_workflow/DMC/'

# TODO calculate protein charge automatically (or read it in from leap.log file)
starting_intermediate = 'INI'
add_H = False

if add_H == True:
    base_charge = -3 # -4 for no proton, -3 with proton on decarboxylated intermediate 
    ending_intermediate = 'INH'
    delta_num_atoms = -2
else:
    base_charge = -4 
    ending_intermediate = 'INO'
    delta_num_atoms = -3

all_substrates = [str(i) for i in [11]]
for curr_substrate in all_substrates:
    #working_dir = f"{head_dir}functional_testing/B3LYP/"
    working_dir = f"{head_dir}{curr_substrate}/"
    
    input_dir = working_dir + 'int1/opt_PB/'
    # read in QM and active resids from int1 these will stay the same but the fixed atoms will not 
    QM_resids, active_resids = read_resids_from_csv(f"{working_dir}int1/prep/QM_and_Active_residues.csv") 

    prep_dir = working_dir + 'int2/prep/' 
    run_dir = working_dir + 'int2/opt_PB/'
    
    # read in files from ts1 scan
    int1_files = glob.glob(os.path.join(input_dir, "opt*pdb"))
    int1_files.sort()
    int1_file = int1_files[-1] # last entry is scanTS.pdb but could be a TS, safer to use scanTS.00n.pdb
    print(f"Using {int1_file} for Int1")
    
    # get ini and rest of the system (receptor)
    complex = mda.Universe(int1_file)
    ini = complex.select_atoms(f"resname {starting_intermediate}")
    ini_resid = ini.resids[0]
    receptor = complex.select_atoms(f"not resname {starting_intermediate}")
    final_ini_atom_index = ini.atoms[0].index 
    print(final_ini_atom_index)

    # output the receptor 
    write_universe(prep_dir,'receptor.pdb',receptor)
    edit_protein_files(prep_dir,'receptor.pdb',extra_resnames=["MG","TPP"])

    # get the index of these atoms in the context of the complex universe
    atom_dict = get_ini_indexes(ini)

    C1_index = ini.atoms[atom_dict['C1']].index
    C2_index = ini.atoms[atom_dict['C2']].index
    C3_index = ini.atoms[atom_dict['C3']].index
    O1_index = ini.atoms[atom_dict['O1']].index
    O2_index = ini.atoms[atom_dict['CO2_0']].index
    O3_index = ini.atoms[atom_dict['CO2_1']].index
        
    C1_coords = complex.atoms[C1_index].position
    C2_coords = complex.atoms[C2_index].position
    O1_coords = complex.atoms[O1_index].position
    indices_to_remove = [C3_index,O2_index,O3_index]
    # Select atoms to keep (all atoms excluding the ones in indices_to_remove)
    mask = ~np.isin(ini.atoms.indices, indices_to_remove)
    atoms_to_keep = ini.atoms[mask]
    
    if add_H == True:
        # guess the position of the hydrogen atom that we want to add
        vector_C1_to_C2 = C2_coords - C1_coords
        unit_vector = vector_C1_to_C2 / np.linalg.norm(vector_C1_to_C2)
        guess_H1_coords = O1_coords + unit_vector * bond_dists['O-H'] # C2 should be located 1.54 A away from C1
    
        # creat a new universe for H
        H_u = mda.Universe.empty(1,
                                 n_residues=1,
                                 trajectory=True) # necessary for adding coordinates
        H_count = np.count_nonzero(ini.atoms.types == 'H')
        H_u.add_TopologyAttr('name',['H'+str(H_count)])
        H_u.add_TopologyAttr('type', ['H'])
        H_u.add_TopologyAttr('resname', [ending_intermediate])
        H_u.add_TopologyAttr('resid', [ini.resids[0]])
        H_u.atoms.positions = [guess_H1_coords]

        modified_ini_universe = mda.Merge(atoms_to_keep,H_u.atoms)
    else:
        modified_ini_universe = mda.Merge(atoms_to_keep)
    
    ino_universe = modified_ini_universe
    for atom in ino_universe.atoms:
        atom.residue.resid = ini.resids[0]
        atom.residue.resname = ending_intermediate
    
    write_universe(prep_dir,f'{ending_intermediate}.pdb',ino_universe)

    # Get the charge of the QM and MM systems 
    if curr_substrate in ['4','6','11','16']:
        additional_charge = -1
    else:
        additional_charge = 0
    residue_charge_dict[ending_intermediate] = base_charge + additional_charge
    
    # copy TPP files from int1 to int2
    shutil.copy(working_dir + 'int1/prep/TPP.mol2', prep_dir + 'TPP.mol2')
    shutil.copy(working_dir + 'int1/prep/TPP.frcmod', prep_dir + 'TPP.frcmod')


    # Run the bash script from the specified directory
    result = subprocess.run(
        ["bash", "/expanse/lustre/projects/nwu118/gbonnanzio/Generate_QMMM_Geometries/scripts/assemble_int2.sh", str(residue_charge_dict[ending_intermediate]), prep_dir, ending_intermediate, run_dir],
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
    
    # read back in the amber generated structure that will fix resids 
    ino_complex = mda.Universe(prep_dir + 'qm_complex.pdb')
    
    # get charge of MM region 
    MM_charge = 0
    for residue in ino_complex.residues:
        curr_resname = residue.resname
        if curr_resname in residue_charge_dict:
            MM_charge += residue_charge_dict[curr_resname]
            
    print('Charge of entire system:',MM_charge)

    
    # output the MM script    
    write_orca_mm_input(output_path=run_dir,
                file_name='mm_opt.inp',
                first_line='! MM L-Opt',
                charge=MM_charge,
                pdb_filename='qm_complex.pdb',
                nprocs=64,
                maxcore=1500)
    
    # calculate the charge of our system
    total_QM_charge = 0
    # get charge of QM region 
    for residue in QM_resids:
        resname = ino_complex.residues[residue-1].resname
        if resname in residue_charge_dict:
            total_QM_charge += residue_charge_dict[resname]
        
    QM_atoms_indexes = get_atoms_by_reslist(ino_complex,QM_resids)
    active_atoms_indexes = get_atoms_by_reslist(ino_complex,active_resids)

    QM_list = simplify_integer_list(QM_atoms_indexes)
    active_list = simplify_integer_list(active_atoms_indexes)
    
    fixed_atoms = extract_fixed_atoms(input_dir+'opt.out')
    threshold_index = final_ini_atom_index + delta_num_atoms # minus 1 to find where INI begins 
    fixed_atoms_modified = []
    for fixed_atom in fixed_atoms:
        if fixed_atom > threshold_index:
            fixed_atoms_modified.append(fixed_atom+delta_num_atoms)
        else:
            fixed_atoms_modified.append(fixed_atom)
        
    fixed_atoms_list = simplify_integer_list(fixed_atoms_modified)


    write_orca_qmmm_input(output_path=run_dir,
                          file_name='opt.inp',
                          first_line='! QMMM PBEh-3C OPT',
                          pdb_filename="mm_opt.pdb",
                          qm_atoms=QM_atoms_indexes,
                          active_atoms=active_atoms_indexes,
                          fixed_atoms=None, #fixed_atoms_list,
                          charge=total_QM_charge,
                          nprocs=64,
                          maxcore=1500)    

    write_orca_qmmm_input(output_path=run_dir,
                          file_name='sp.inp',
                          first_line='! QMMM wB97M-V def2-SVP',
                          pdb_filename="opt.pdb",
                          qm_atoms=QM_atoms_indexes,
                          active_atoms=active_atoms_indexes,
                          fixed_atoms=None, #fixed_atoms_list,
                          charge=total_QM_charge,
                          nprocs=64,
                          maxcore=1500)
    write_sbatch_script(output_path=run_dir,inp_files=["mm_opt.inp","opt.inp","sp.inp"],job_name=f'i2-{curr_substrate}',time='48:00:00',system='Expanse')

