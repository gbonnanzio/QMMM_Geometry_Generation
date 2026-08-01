# %%
import MDAnalysis as mda
import numpy as np
import shutil
import subprocess
from utils import *
import warnings 

# Suppress warnings specific to MDAnalysis
warnings.filterwarnings("ignore", category=UserWarning, module="MDAnalysis")

# %%
# Defined in the array below are the distances away from ThDP atoms to substrate atoms 
# determine by the optimized structure of substrate 6 and are used to place the aka head atoms
# radii are in order of (columns) C1, N1, N2, S1 and then rows (C2, C3, O1) 
# so C1 is (0,0) Angstroms away from C2. All distances in Angstroms  
radii = [                         # DON
    [3.305, 3.836, 3.868, 4.339], # C2
    [4.089, 4.487, 5.100, 5.083], # C3
    [3.407, 3.650, 2.898, 4.685]] # O1
#TPP #C1    #N1    #N2    #S1

# target angles represents the optimized angles of C1-C2-R ,O1-C2-R ,C3-C2-R
# we will use these to help us reposition the R group first atom 
target_angles = [79.9,117.6,117.2]
# load receptor universe and extract the different parts of the protein int1 receptor 

receptor = mda.Universe('5EJ5/5EJ5_DMC_receptor_updated.pdb')

head_dir = '/projects/p30041/gbf4422/5EJ5/workflow_2/DMC/'
write_universe(head_dir  + 'receptor/','receptor.pdb',receptor)
edit_protein_files(head_dir + 'receptor/','receptor.pdb',extra_resnames=["TPP","MG"])


# output the thiamine diphosphate cofactors (TPP)
TPP_residues = receptor.select_atoms("resname TPP").residues
primary_TPP_resnum = TPP_residues[0].resnum
primary_TPP = receptor.select_atoms(f"resnum {primary_TPP_resnum}")


# %%
write_universe(head_dir +'receptor/','TPP_all.pdb',TPP_residues)
write_universe(head_dir +'receptor/','TPP_primary.pdb',primary_TPP)

# output just the protein and edit the file so it is Amber readable 
protein = receptor.select_atoms(f"protein or resname MG")
write_universe(head_dir  + 'receptor/','protein_and_MG.pdb',protein)
edit_protein_files(head_dir + 'receptor/','protein_and_MG.pdb')


# %%
# get the important indexes of the ThDP atoms 
ThDP_important_indexes = get_ThDP_indexes(primary_TPP)

# %%
# get the coordinates of important atoms in ThDP
C1_coords = get_atom_position(primary_TPP,ThDP_important_indexes['C1'])
N1_coords = get_atom_position(primary_TPP,ThDP_important_indexes['N1'])
N2_coords = get_atom_position(primary_TPP,ThDP_important_indexes['N2'])
S1_coords = get_atom_position(primary_TPP,ThDP_important_indexes['S1'])

# ThDP C1, N1, N2, S1 atom coords that will be treated as sphere centers 
centers = np.array([C1_coords,N1_coords,N2_coords,S1_coords])

# we will use the average vector of S1-C1 and N1-C1 to get a guess of where C2 should be located
vector_S1_to_C1 = C1_coords - S1_coords
vector_N1_to_C1 = C1_coords - N1_coords
avg_vector = (vector_S1_to_C1 + vector_N1_to_C1)/2
unit_vector = avg_vector / np.linalg.norm(avg_vector)
guess_C2 = C1_coords + unit_vector * radii[0][0] # C2-C1 distance based on DMC template

# %%
# iterate through all substrates to align to the int1 geometry
# read in each of the substrate files
directory = 'substrates_initial/'
#file_names = [f for f in os.listdir(directory)]
file_names = [str(i)+'.pdb' for i in [7,8,9,10,12,14,15,17]]
clash_threshold = 1.5

for curr_file_name in file_names:
    print(curr_file_name)
    
    curr_substrate = curr_file_name.split('.')[0]
    # load substrate universe
    file_start = curr_file_name.split('.')[0]
    prep_dir = head_dir + file_start + "/MD/prep/"


    substrate = mda.Universe(directory+curr_file_name)
    # identify the atoms that comprise the aka substrates 
    substrate_important_indexes = get_substrate_aka_indexes(substrate.atoms)

    # initial coords of C2, C3, and O1 
    initial_positions = [get_atom_position(substrate,substrate_important_indexes['C2']),
                        get_atom_position(substrate,substrate_important_indexes['C3']),
                        get_atom_position(substrate,substrate_important_indexes['O1'])]
    # we go through two rounds of optimization, first using the guess location of 
    # C2 as the starting position for each atom we are trying to place (C2,C3,O1) 
    initial_guess = np.hstack([guess_C2 for i in range(3)])
    C2_optimized, C3_optimized, O1_optimized = optimize_coordinates(initial_guess, centers, radii)
    all_optimized = [C2_optimized, C3_optimized, O1_optimized]
    # get the final error for each atom's position 
    C2_err = atom_objective(C2_optimized, centers, radii[0])
    C3_err = atom_objective(C3_optimized, centers, radii[1])
    O1_err = atom_objective(O1_optimized, centers, radii[2])
    # use the atom with the minimum error for the next round of optimization
    all_errors = [C2_err,C3_err,O1_err]
    min_error_index = all_errors.index(min(all_errors))
    redo_initial_guess = np.hstack([all_optimized[min_error_index] for i in range(3)])
    C2_reoptimized, C3_reoptimized, O1_reoptimized = optimize_coordinates(redo_initial_guess,centers, radii)
    final_positions = [C2_reoptimized, C3_reoptimized, O1_reoptimized]
    # Get the rotation and translation matrix from our initial substrate to our int1 geoemtry
    R_int1, t_int1 = kabsch_algorithm(np.array(initial_positions),np.array(final_positions))
    
    # make a copy of the substrate object and update atom positions by aligning aka head atoms
    substrate_aka_aligned = substrate.copy()
    for i in range(0,len(substrate_aka_aligned.atoms.positions)):
        atom_coords = substrate_aka_aligned.atoms[i].position
        new_coords = np.dot(R_int1, atom_coords) + t_int1
        substrate_aka_aligned.atoms[i].position = new_coords
        substrate_aka_aligned.atoms[i].residue.resid = 1
        substrate_aka_aligned.atoms[i].residue.resname ='DON'
        substrate_aka_aligned.atoms[i].record_type = 'HETATM'
        
    # get the updated coords for important atoms 
    C2_coords = substrate_aka_aligned.atoms.positions[substrate_important_indexes['C2']]
    O1_coords = substrate_aka_aligned.atoms.positions[substrate_important_indexes['O1']]
    C3_coords = substrate_aka_aligned.atoms.positions[substrate_important_indexes['C3']]
    R_coords =  substrate_aka_aligned.atoms.positions[substrate_important_indexes['R']]
    # we have placed an SP2 hydbridized substrate (around C2), move R to make it SP3
    R_coords_opt = optimize_angles(R_coords,C1_coords,C2_coords,O1_coords,C3_coords,target_angles)
    # get a rotation and translation matrix from the original to the optimized R location 
    R_tail, t_tail = kabsch_algorithm([R_coords,C2_coords],[R_coords_opt,C2_coords])
    
    # apply rotation and translation transformation to only the tail atoms 
    substrate_tail_atom_indexes = [i for i in range(0,len(substrate.atoms)) if i not in substrate_important_indexes.values()]
    substrate_tail_atom_indexes.append(substrate_important_indexes['R'])
    
    # make a copy of the substrate object and update tail atom positions
    substrate_aligned = substrate_aka_aligned.copy()
    for i in substrate_tail_atom_indexes:
        atom_coords = substrate_aligned.atoms[i].position
        new_coords = np.dot(R_tail, atom_coords) + t_tail
        substrate_aligned.atoms[i].position = new_coords
        
    # add the ubstrate to the receptor
    complex_universe = mda.Merge(receptor.atoms,substrate_aligned.atoms)
    #write_universe(output_dir, 'test_output.pdb', complex_universe)
    #edit_protein_files(output_dir, 'test_output.pdb')
    
    # get the atoms involved in the bond that we are going to rotate around (carbonyl carbon to first atom in the tail)
    don = complex_universe.select_atoms("resname DON")
    atom1_index = don.atoms[substrate_important_indexes['C2']].index 
    atom2_index = don.atoms[substrate_important_indexes['R']].index  
    
    complex_tail_atom_indexes = [don.atoms[i].index for i in substrate_tail_atom_indexes]
    complex_tail_atom_indexes.remove(atom2_index)
    atoms_to_rotate =  complex_tail_atom_indexes 
    
    # fix the R atom bonded to C2 and allow the tail atoms to rotate to minimize clashes 
    pdb_indexes = [i+1 for i in complex_tail_atom_indexes]
    degrees_rotated = 0
    all_degrees_rotated = [degrees_rotated]
    num_clash = get_atom_clashes(complex_universe,pdb_indexes,clash_threshold)
    all_clashes =[num_clash]
    min_num_clash = num_clash
    curr_angle_streak = [degrees_rotated]
    longest_angle_streak = [degrees_rotated]
    all_zero_angles = []
    while degrees_rotated <= 360:
        # rotate the complex a specified number of degrees    
        rotated_complex = rotate_atoms(complex_universe.copy(), atom1_index, atom2_index, atoms_to_rotate, degrees_rotated)
        num_clash = get_atom_clashes(rotated_complex,pdb_indexes,clash_threshold)
        if num_clash == 0:
            all_zero_angles.append(degrees_rotated)
            
        all_degrees_rotated.append(degrees_rotated)
        all_clashes.append(num_clash)
        # if the number of clashes is equal to minimum number of clashes found 
        if num_clash == min_num_clash: 
            curr_angle_streak.append(degrees_rotated) # add the current angle to the current streak
        elif num_clash < min_num_clash: # if we have found a more favorable position
            curr_angle_streak = [degrees_rotated] # start over 
            min_num_clash = num_clash
        else: # if we increase from the current minimum record the current streak
            # if we have found a new longest streak 
            if len(longest_angle_streak) < len(curr_angle_streak):
                longest_angle_streak = curr_angle_streak
            curr_angle_streak = []
        degrees_rotated += 1
    # take the median value of the longest minimum streak to get the minimum rotated complex
    len_longest_streak = len(longest_angle_streak)
    median_min_angle = longest_angle_streak[len_longest_streak//2]
    min_rotated_complex = rotate_atoms(complex_universe.copy(), atom1_index, atom2_index, atoms_to_rotate, median_min_angle)
    #write_universe(output_dir, 'test_output_rotated.pdb', min_rotated_complex)

    # output all necessary files
    
    don_final = min_rotated_complex.select_atoms("resname DON")
    write_universe(prep_dir, 'don.pdb', don_final)
    
    shutil.copy(head_dir + 'receptor/receptor.pdb', prep_dir + 'receptor.pdb')
    shutil.copy(head_dir + 'receptor/TPP.mol2', prep_dir + 'TPP.mol2')
    shutil.copy(head_dir + 'receptor/TPP.frcmod', prep_dir + 'TPP.frcmod')
    
    # Get the charge of INI
    don_charge = -1
    if curr_substrate in ['4','6','11','16']:
        don_charge += -1
        

    ## Run the bash script from the specified directory
    result = subprocess.run(
        ["bash", "/projects/p30041/gbf4422/Generate_QMMM_Geometries/scripts/assemble_DMC_for_MD.sh", str(don_charge), prep_dir],
        cwd=head_dir,
        capture_output=True,
        text=True
    )
    
    if result.returncode != 0:
        print('ERROR WITH tleap')
        print(result.stderr)  # Print the error output
                #print(result.stdout)  # Print the normal output
    else:
        print('tleap was successful')
        #print(result.stdout)  # Print the normal output

    # read back in the unsolvated complex and get atom ids for restraints
    unsolvated_complex = mda.Universe(prep_dir + 'unsolvated_complex.pdb')
    don = unsolvated_complex.select_atoms("resname DON")
    important_indexes = get_substrate_aka_indexes(don)
    print(f"Substrate {curr_substrate} important indexes:", [don.atoms[important_indexes[i]].name for i in ["C2","C3","O1"]])

# %%



