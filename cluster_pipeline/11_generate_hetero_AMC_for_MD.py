import MDAnalysis as mda
from MDAnalysis.core.universe import Merge
import numpy as np
import os
from utils import *
import warnings 
import matplotlib.pyplot as plt
import subprocess
import shutil
from pathlib import Path 

# Suppress warnings specific to MDAnalysis
warnings.filterwarnings("ignore", category=UserWarning, module="MDAnalysis")

# we want to take the enzyme with ThDP and turn ThDP into INO and add ACC 

# Defined in the array below are the distances away from ThDP atoms to 
# covalently bound INO atoms to be placed 
# All distances in Angstroms  
radii_ino = [                     # DON/INO
    [1.349,  2.483, 3.255, 2.703], # C2
    [2.406, 3.009, 2.685, 4.024], # O1
    [2.478, 3.813, 4.160, 3.014]  # R
]#TPP #C1    #N1    #N2    #S1

# target angles represents the optimized angles of C1-C2-O1, O1-C2-R, C1-C2-R
# we will use these to help us reposition the R group first atom 
target_angles_ino = [122.6,115.0,121.1]
# load receptor universe and extract the different parts of the protein int1 receptor 

receptor_and_TPP = mda.Universe('../5EJ5/AMC_receptor_template_updated.pdb')

head_dir = '/projects/p30041/gbf4422/5EJ5/MD_Equilibration/AMC/'

# output the thiamine diphosphate cofactors (TPP)
TPP_residues = receptor_and_TPP.select_atoms("resname TPP and resnum 1116").residues
primary_TPP_resnum = TPP_residues[0].resnum
primary_TPP = receptor_and_TPP.select_atoms(f"resnum {primary_TPP_resnum}")

receptor = receptor_and_TPP.select_atoms(f"not resnum {primary_TPP_resnum}")

# write receptor to output
write_universe(f"{head_dir}receptor/receptor.pdb", receptor)
edit_protein_files(f"{head_dir}receptor/receptor.pdb", extra_resnames=["TPP","MG"])

# get the important indexes of the ThDP atoms 
ThDP_important_indexes = get_ThDP_indexes(primary_TPP)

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
guess_C2 = C1_coords + unit_vector * radii_ino[0][0] # C2-C1 distance based on DMC template

# acceptor information
radii_acc = [                     # ACC
    [3.976, 4.693, 5.613, 5.046], # C2A
    [3.947, 4.195, 5.440, 5.249], # C3A
    [4.205, 5.049, 5.184, 5.366]  # O1A
]#TPP #C1    #N1    #N2    #S1

def diff_btwn_planes(normal_1,normal_2):
    # Normalize the normals
    n1 = normal_1 / np.linalg.norm(normal_1)
    n2 = normal_2 / np.linalg.norm(normal_2)
    
    # Calculate angle between normals
    dot_product = np.dot(n1, n2)
    angle = np.arccos(np.clip(dot_product, -1.0, 1.0))
    
    return angle

def rotation_objective(angle,md_universe,fixed_index_1,fixed_index_2,rotating_atom_indexes,reference_plane_normal,reference_plane_centroid):
    rotated_donor = rotate_atoms(md_universe, fixed_index_1,fixed_index_2,rotating_atom_indexes,angle)
    atom_positions = []
    for i in range(0,len(rotated_donor.atoms)):
        if rotated_donor.atoms[i].type != 'H':
            atom_positions.append(rotated_donor.atoms[i].position)
    plane_normal, plane_centroid = calculate_average_plane(np.array(atom_positions))
    angle_between_planes = diff_btwn_planes(plane_normal,reference_plane_normal)
    dist_between_centroid = get_dist(plane_centroid,reference_plane_centroid)
    return angle_between_planes+dist_between_centroid

def optimize_rotation(initial_angle,md_universe:mda.core.universe.Universe,fixed_index_1:int,fixed_index_2:int,rotating_atom_indexes:list,reference_plane_normal:np.ndarray,reference_plane_centroid:np.ndarray):
    # Set up optimization
    tolerance = 1e-12
    result = minimize(
        rotation_objective,
        initial_angle,
        args=(md_universe.copy(),fixed_index_1,fixed_index_2,rotating_atom_indexes,reference_plane_normal,reference_plane_centroid),
        tol=tolerance,
        method='Nelder-Mead'
    )
    # Check for successful optimization
    if result.success:
        print('ROTATION CONVERGED')
    else:
        print('ROTATION NOT CONVERGED')
    rotated_structure = rotate_atoms(md_universe.copy(), fixed_index_1,fixed_index_2,rotating_atom_indexes, result.x[0])
    #rotated_structure = rotate_atoms(md_universe.copy(), fixed_index_1,fixed_index_2,rotating_atom_indexes, 270)

    return rotated_structure

def find_atom_in_new_universe(md_universe,check_coords):
    min_dist = 10**6 
    for i in range(0,len(md_universe.atoms)):
        curr_pos = md_universe.atoms[i].position
        curr_dist = get_dist(curr_pos,check_coords)
        if curr_dist < min_dist:
            min_dist = curr_dist
            new_atom_index = i
    return new_atom_index

def double_rotation_objective(angles,md_universe,fixed_indexes_1,fixed_indexes_2,rotating_atom_indexes_1,rotating_atom_indexes_2):
    rotated_donor = rotate_atoms(md_universe.copy(), fixed_indexes_1[0],fixed_indexes_1[1],rotating_atom_indexes_1,angles[0])
    rotated_acc = rotate_atoms(rotated_donor.copy(), fixed_indexes_2[0],fixed_indexes_2[1],rotating_atom_indexes_2,angles[1])
    ino_rotated = rotated_acc.select_atoms("resname INO")
    
    check_atoms = [i.index for i in ino_rotated]
    num_clash = get_atom_clashes(rotated_acc,check_atoms,threshold=1.5)
    self_clash = get_atom_clashes(ino_rotated,check_atoms,threshold=1.5)

    return num_clash

def align_and_update_positions(initial_coords,final_coords,md_universe):
    R, t = kabsch_algorithm(initial_coords,final_coords)
    # make a copy of the substrate object and update atom positions by aligning aka head atoms
    universe_aligned = md_universe.copy()
    for i in range(0,len(universe_aligned.atoms.positions)):
        atom_coords = universe_aligned.atoms[i].position
        new_coords = np.dot(R, atom_coords) + t
        universe_aligned.atoms[i].position = new_coords

    return universe_aligned

def optimize_double_rotation(initial_angles,md_universe,fixed_indexes_1,fixed_indexes_2,rotating_atom_indexes_1,rotating_atom_indexes_2):
    # Set up optimization
    tolerance = 1e-6
    result = minimize(
        double_rotation_objective,
        initial_angles,
        args=(md_universe,fixed_indexes_1,fixed_indexes_2,rotating_atom_indexes_1,rotating_atom_indexes_2),
        tol=tolerance,
        method='Nelder-Mead'
    )
    # Check for successful optimization
    if result.success:
        print('ROTATION CONVERGED')
    else:
        print('ROTATION NOT CONVERGED')
    #rotated_structure = rotate_atoms(md_universe.copy(), fixed_index_1,fixed_index_2,rotating_atom_indexes, result.x[0])
    #rotated_structure = rotate_atoms(md_universe.copy(), fixed_index_1,fixed_index_2,rotating_atom_indexes, 270)

    return result.x

# read in each of the substrate files
directory = '../substrates_initial/'
#file_names = [f for f in os.listdir(directory)]
donor_file_names = [f'{i}.pdb' for i in [13,19]]
acceptor_file_names = [f'{i}.pdb' for i in [13,19]]
head_dir = '/projects/p30041/gbf4422/5EJ5/MD_Equilibration/AMC/'
clash_threshold = 2.0
ino_base_charge = -3 # with O1 protonated
acc_base_charge = -1

for donor_file_name in donor_file_names:
    for acceptor_file_name in acceptor_file_names:

        # skip any where donor does not equal acceptor (homo-coupled pairs only)
        if donor_file_name != acceptor_file_name:
            continue
        
        print('Donor, Acceptor',donor_file_name,acceptor_file_name)
        donor_index = donor_file_name.split('.')[0]
        acc_index = acceptor_file_name.split('.')[0]
        output_dir = head_dir + donor_index + '/' + donor_index + '_' + acc_index + '/MD/'
        check_existing = len(list((Path(output_dir) / 'run').glob("*.dat"))) > 0
        
        if check_existing == True:
            print("Already Generated, Skipping...")
            continue
        
        # load the donor substrate universe and put it in the universe 
        donor_substrate = mda.Universe(directory+donor_file_name)
        # identify the important atoms for alignment (alpha keto acid atoms) 
        donor_substrate_important_indexes = get_substrate_aka_indexes(donor_substrate.atoms)
        
        # First align the donor substrate and remove CO2 group
        C2_coords = get_atom_position(donor_substrate,donor_substrate_important_indexes['C2'])
        O1_coords = get_atom_position(donor_substrate,donor_substrate_important_indexes['O1'])
        C3_coords = get_atom_position(donor_substrate,donor_substrate_important_indexes['C3'])
        R_coords  = get_atom_position(donor_substrate,donor_substrate_important_indexes['R'])
        O2_coords = get_atom_position(donor_substrate,donor_substrate_important_indexes['O2'])
        O3_coords = get_atom_position(donor_substrate,donor_substrate_important_indexes['O3'])

        donor_indices_to_remove = [donor_substrate_important_indexes['C3'],
                            donor_substrate_important_indexes['O2'],
                            donor_substrate_important_indexes['O3']]

        initial_positions = [C2_coords,O1_coords,R_coords]
        initial_guess = np.hstack([guess_C2 for i in range(3)])

        C2_optimized, O1_optimized, R_optimized = optimize_coordinates(initial_guess, centers, radii_ino)
        all_optimized = [C2_optimized, O1_optimized, R_optimized]
        # get the final error for each atom's position 
        C2_err = atom_objective(C2_optimized, centers, radii_ino[0])
        O1_err = atom_objective(O1_optimized, centers, radii_ino[1])
        R_err = atom_objective(R_optimized, centers, radii_ino[2])
        # use the atom with the minimum error for the next round of optimization
        all_errors = [C2_err,O1_err,R_err]
        min_error_index = all_errors.index(min(all_errors))
        redo_initial_guess = np.hstack([all_optimized[min_error_index] for i in range(3)])
        C2_reoptimized, O1_reoptimized, R_reoptimized = optimize_coordinates(redo_initial_guess,centers, radii_ino)
        final_positions = [C2_reoptimized, O1_reoptimized, R_reoptimized]
        # Get the rotation and translation matrix from our initial substrate to our int1 geoemtry
        R_int1, t_int1 = kabsch_algorithm(np.array(initial_positions),np.array(final_positions))

        # make a copy of the substrate object and update atom positions by aligning aka head atoms
        donor_aligned = donor_substrate.copy()
        for i in range(0,len(donor_aligned.atoms.positions)):
            atom_coords = donor_aligned.atoms[i].position
            new_coords = np.dot(R_int1, atom_coords) + t_int1
            donor_aligned.atoms[i].position = new_coords
            donor_aligned.atoms[i].residue.resid = 1
            donor_aligned.atoms[i].residue.resname ='INO'
            donor_aligned.atoms[i].record_type = 'HETATM'

        # remove atoms C3, O2, and O3 from substrate_aka_aligned
        mask = ~np.isin(donor_aligned.atoms.indices, donor_indices_to_remove)
        atoms_to_keep = donor_aligned.atoms[mask]
        modified_donor = Merge(atoms_to_keep) 

        # add a hydrogen on O1
        vector_C1_to_C2 = C2_reoptimized - C1_coords # should be in same direction 
        unit_vector = vector_C1_to_C2 / np.linalg.norm(vector_C1_to_C2)
        guess_H1_coords = O1_reoptimized + unit_vector * bond_dists['O-H'] 
        H_u = mda.Universe.empty(1,
                                 n_residues=1,
                                 trajectory=True) # necessary for adding coordinates
        H_count = np.count_nonzero(donor_aligned.atoms.types == 'H')
        H_u.add_TopologyAttr('name',['H'+str(H_count)])
        H_u.add_TopologyAttr('type', ['H'])
        H_u.add_TopologyAttr('resname', ['INO'])
        H_u.add_TopologyAttr('resid', [1])
        H_u.atoms.positions = [guess_H1_coords]

        # rename TPP atoms to INO
        for i in range(0,len(primary_TPP.atoms)):
            primary_TPP.atoms[i].residue.resid = 1
            primary_TPP.atoms[i].residue.resname ='INO'

        # merge TPP, donor atoms, and the O1 hydrogen
        final_ino_universe = mda.Merge(primary_TPP.atoms,modified_donor.atoms,H_u.atoms)    
        write_universe(f"{output_dir}prep/ino.pdb", final_ino_universe)

######################################################################################################################
        # Now we are going to place the acceptor substrate
        # we first need a guess of where C2A is 
        # (it is not in the same direction as C1 to C2 but it will be reoptimized anyways)
        guess_C2A = C1_coords + unit_vector * radii_acc[0][0] 
        # identify the important atoms for alignment (alpha keto acid atoms)
        acceptor_substrate = mda.Universe(directory+acceptor_file_name) 
        acceptor_substrate_important_indexes = get_substrate_aka_indexes(acceptor_substrate.atoms)
        C2A_coords = get_atom_position(acceptor_substrate,acceptor_substrate_important_indexes['C2'])
        O1A_coords = get_atom_position(acceptor_substrate,acceptor_substrate_important_indexes['O1'])
        C3A_coords = get_atom_position(acceptor_substrate,acceptor_substrate_important_indexes['C3'])
        RA_coords  = get_atom_position(acceptor_substrate,acceptor_substrate_important_indexes['R'])
        O2A_coords = get_atom_position(acceptor_substrate,acceptor_substrate_important_indexes['O2'])
        O3A_coords = get_atom_position(acceptor_substrate,acceptor_substrate_important_indexes['O3'])

        acceptor_initial_positions = [C2A_coords,C3A_coords,O1A_coords]
        acceptor_initial_guess = np.hstack([guess_C2A for i in range(3)])

        C2A_optimized, C3A_optimized, O1A_optimized = optimize_coordinates(acceptor_initial_guess, centers, radii_acc)
        acceptor_all_optimized = [C2A_optimized, C3A_optimized, O1A_optimized]
        # get the final error for each atom's position 
        C2A_err = atom_objective(C2A_optimized, centers, radii_acc[0])
        C3A_err = atom_objective(C3A_optimized, centers, radii_acc[1])
        O1A_err = atom_objective(O1A_optimized, centers, radii_acc[2])
        # use the atom with the minimum error for the next round of optimization
        acceptor_all_errors = [C2A_err,C3A_err,O1A_err]
        min_error_index = acceptor_all_errors.index(min(acceptor_all_errors))
        redo_initial_guess = np.hstack([acceptor_all_optimized[min_error_index] for i in range(3)])
        C2A_reoptimized, C3A_reoptimized, O1A_reoptimized = optimize_coordinates(redo_initial_guess,centers, radii_acc)
        acceptor_final_positions = [C2A_reoptimized, C3A_reoptimized, O1A_reoptimized]
        # Get the rotation and translation matrix from our initial substrate to our int1 geoemtry
        R_acc, t_acc = kabsch_algorithm(np.array(acceptor_initial_positions),np.array(acceptor_final_positions))

        # make a copy of the substrate object and update atom positions by aligning aka head atoms
        acceptor_aligned = acceptor_substrate.copy()
        for i in range(0,len(acceptor_aligned.atoms.positions)):
            atom_coords = acceptor_aligned.atoms[i].position
            new_coords = np.dot(R_acc, atom_coords) + t_acc
            acceptor_aligned.atoms[i].position = new_coords
            acceptor_aligned.atoms[i].residue.resid = 1
            acceptor_aligned.atoms[i].residue.resname ='ACC'
            acceptor_aligned.atoms[i].record_type = 'HETATM'
        
        # merge receptor, ino, and acceptor
        complex_universe = mda.Merge(receptor.atoms,final_ino_universe.atoms,acceptor_aligned.atoms)
        
        # Rotate acceptor tail atoms 
        # get the atoms involved in the bond that we are going to rotate around (carbonyl carbon to first atom in the tail)
        acc = complex_universe.select_atoms("resname ACC")
        atom1_index = acc.atoms[acceptor_substrate_important_indexes['C2']].index 
        atom2_index = acc.atoms[acceptor_substrate_important_indexes['R']].index  
        
        acceptor_tail_atom_indexes = [i for i in range(0,len(acc.atoms)) if i not in acceptor_substrate_important_indexes.values()]
        acceptor_tail_atom_indexes.append(acceptor_substrate_important_indexes['R'])

        complex_tail_atom_indexes = [acc.atoms[i].index for i in acceptor_tail_atom_indexes]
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
        acc_final = min_rotated_complex.select_atoms("resname ACC")
        write_universe(f"{output_dir}prep/acc.pdb", acc_final)

        # Final assembly 
        shutil.copy(f"{head_dir}receptor/receptor.pdb", f"{output_dir}prep/receptor.pdb")
        shutil.copy(f"{head_dir}receptor/TPP.mol2", f"{output_dir}prep/TPP.mol2")
        shutil.copy(f"{head_dir}receptor/TPP.frcmod", f"{output_dir}prep/TPP.frcmod")

        # Get the charge of INO
        if donor_index in ['4','6','11','16']:
            ino_charge = ino_base_charge - 1
        else:
            ino_charge = ino_base_charge
        
        # get the charge of ACC
        if acc_index in ['4','6','11','16']:
            acc_charge = acc_base_charge - 1
        else:
            acc_charge = acc_base_charge

        ## Run the bash script from the specified directory
    
        result = subprocess.run(
            ["bash", "/projects/p30041/gbf4422/Generate_QMMM_Geometries/scripts/assemble_AMC_for_MD.sh", str(acc_charge), str(ino_charge), f"{output_dir}prep/"],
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

        # read back in the unsolvated complex and get atom ids for restraints
        unsolvated_complex = mda.Universe(f"{output_dir}prep/unsolvated_complex.pdb")
        acc = unsolvated_complex.select_atoms("resname ACC")
        important_indexes = get_substrate_aka_indexes(acc)
        print(f"Substrate {acc_index} important indexes:", [acc.atoms[important_indexes[i]].name for i in ["C2","C3","O1"]])



