import MDAnalysis as mda
from MDAnalysis.core.universe import Merge
import numpy as np
import os
from utils import *
import warnings 
import matplotlib.pyplot as plt
import subprocess
import shutil

# Suppress warnings specific to MDAnalysis
warnings.filterwarnings("ignore", category=UserWarning, module="MDAnalysis")

# calculate vectors for the direction of each R group
# P denotes prime, the atom of the acceptor molecule 
C2_coords = np.array([55.015, 61.043, 69.634])
C2P_coords = np.array([53.101, 58.425, 67.903])
R_coords = np.array([53.675, 61.664, 69.868])
RP_coords = np.array([52.281, 57.603, 68.872])

C2_R_vec = R_coords - C2_coords # direction of donor R group 
C2P_RP_vec = RP_coords - C2P_coords # direction of acceptor R group 
C2R_unit = C2_R_vec / np.linalg.norm(C2_R_vec) # unit vector
C2RP_unit = C2P_RP_vec / np.linalg.norm(C2P_RP_vec) # unit vector

def calculate_average_plane(points):
    """
    Calculate the average plane through a group of points.
    Parameters:
        points (numpy.ndarray): A (N, 3) array where each row represents a 3D point.
    Returns:
        plane_normal (numpy.ndarray): The normal vector of the plane.
        plane_point (numpy.ndarray): A point on the plane (centroid of the points).
    """
    if points.shape[1] != 3:
        raise ValueError("Input points array must have shape (N, 3).")
    # Calculate the centroid of the points
    centroid = np.mean(points, axis=0)
    # Subtract the centroid to center the points
    centered_points = points - centroid
    # Perform SVD on the centered points
    _, _, vh = np.linalg.svd(centered_points)
    # The normal vector of the plane is the last column of vh
    plane_normal = vh[-1]

    return plane_normal, centroid

# define the coordinates of the heavy atom R groups for the donor and acceptor from the optimized geometry
# We will find the average plane through these points and try to match the normal of that plane when we replace 
# the new R groups for donor and acceptor

donor_heavy_atom_R_coords = np.array([ [53.675, 61.664, 69.868],
                                       [53.746, 63.207, 69.862],
                                       [52.379, 63.816, 70.119],
                                       [52.121, 64.214, 71.293],
                                       [51.544, 63.858, 69.160]])


acc_heavy_atom_R_coords =   np.array([[52.281, 57.603, 68.872],
                                      [51.067, 56.985, 68.154],
                                      [49.885, 57.921, 67.922],
                                      [49.701, 58.910, 68.703],
                                      [49.092, 57.641, 66.978]])

# Calculate the average plane of our template R groups 
donor_normal, donor_centroid = calculate_average_plane(donor_heavy_atom_R_coords)
acc_normal, acc_centroid = calculate_average_plane(acc_heavy_atom_R_coords)


# load receptor universe and extract the different parts of the protein int1 receptor 
head_dir = '5EJ5/'
receptor = mda.Universe(head_dir+'AMC_template_v2.pdb')

output_dir = '/projects/p30041/gbf4422/5EJ5/md_workflow/AMC_ff14sb/'

# output the ThDP-donor complex
ino_base = receptor.select_atoms("resname INO")
acc_base = receptor.select_atoms("resname ACC")

#write_universe(output_dir +'receptor/','INP.pdb',ThDP)

# output just the protein and edit the file so it is Amber readable 
protein = receptor.select_atoms(f"protein or resname MG")
write_universe(output_dir  + 'receptor/','protein.pdb',protein)
edit_protein_files(output_dir + 'receptor/','protein.pdb')

# output the water
try:
    water = receptor.select_atoms(f"resname WAT")
    write_universe(output_dir + 'receptor/','water.pdb',water)
except:
    print('No water to write')

# output the receptor (everything besides ThDP)
protein_MG_water = receptor.select_atoms("not (resname INO or resname ACC)")
# Renumber residues manually
#for i, residue in enumerate(protein_MG_water):
#    residue.resid = i + 1  # Assign new resid starting from 1
    
write_universe(output_dir  + 'receptor/','receptor.pdb',protein_MG_water)
edit_protein_files(output_dir  + 'receptor/','receptor.pdb')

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
directory = 'substrates_initial/'
#file_names = [f for f in os.listdir(directory)]
donor_file_names = [f'{i}.pdb' for i in [12,14]]
acceptor_file_names = [f'{i}.pdb' for i in [17,18]]
head_dir = '/projects/p30041/gbf4422/5EJ5/md_workflow/AMC_ff14sb/'

for donor_file_name in donor_file_names:
    for acceptor_file_name in acceptor_file_names:
        if donor_file_name == acceptor_file_name:
            print("All homo-coupled pairs done, skipping")
            continue 
        print('Donor, Acceptor',donor_file_name,acceptor_file_name)
        donor_index = donor_file_name.split('.')[0]
        acc_index = acceptor_file_name.split('.')[0]
        output_dir = head_dir + donor_index + '/' + donor_index + '_' + acc_index + '/MD/'

        # load the donor substrate universe and put it in the universe 
        donor_substrate = mda.Universe(directory+donor_file_name)
        # identify the important atoms for alignment (alpha keto acid atoms) 
        donor_substrate_important_indexes = get_substrate_aka_indexes(donor_substrate.atoms)
        # keep track of the atoms to be deleted (alkoxide (already included in template) and carboxylic acid atoms (CO2 has left at this point in the reaction))
        donor_indices_to_remove = [donor_substrate_important_indexes['O1'],
                                    donor_substrate_important_indexes['C3'],
                                    donor_substrate_important_indexes['O2'],
                                    donor_substrate_important_indexes['O3']]
        
        # S denotes unbound substrate we are trying to align 
        C2S_coords = get_atom_position(donor_substrate,donor_substrate_important_indexes['C2'])
        RS_coords = get_atom_position(donor_substrate,donor_substrate_important_indexes['R'])
        # initial coordinates are just in space where the substrate was initially drawn (like in Avogadro) and need to be moved
        initial_S_positions = np.array([C2S_coords,RS_coords]) 
        # the first atom of the R groups I work with is always either a carbon or nitrogen, get the expected distance based on this
        if donor_index == '7':
            R_dist = bond_dists['C-N']
        else:
            R_dist = bond_dists['C-C']
        if acc_index == '7':
            RP_dist = bond_dists['C-N']
        else:
            RP_dist = bond_dists['C-C']

        guess_R_coords = C2_coords + C2R_unit * R_dist # guess where first R group atom goes (the one bonded to C2)
        final_donor_positions = np.array([C2_coords,guess_R_coords])
        
        # P denotes prime, an atom of the acceptor molecule 
        guess_RP_coords = C2P_coords + C2RP_unit * RP_dist 
        final_acc_positions = np.array([C2P_coords,guess_RP_coords])

        # align the donor substrate aka atoms to those of the template 
        donor_aligned = align_and_update_positions(initial_S_positions,final_donor_positions,donor_substrate)
        # Select atoms to keep (all atoms excluding the ones in indices_to_remove)
        mask = ~np.isin(donor_aligned.atoms.indices, donor_indices_to_remove)
        atoms_to_keep = donor_aligned.atoms[mask]
        modified_donor = Merge(atoms_to_keep) # does not have the alkoxide, just C2 + R group
        #write_universe(output_dir+'prep/', 'initial_don.pdb', modified_donor)

        # we now need to rotate the R group of the donor to fit into the active site 
        C2_new_index = find_atom_in_new_universe(modified_donor,C2_coords)
        R_new_index = find_atom_in_new_universe(modified_donor,R_coords)
        donor_atoms_to_rotate = [i for i in range(0,len(modified_donor.atoms)) if i not in [C2_new_index,R_new_index]]
        rotated_donor = optimize_rotation(np.array(0),modified_donor.copy(),C2_new_index, R_new_index, donor_atoms_to_rotate,donor_normal,donor_centroid)

        ino = mda.Merge(ino_base.atoms,rotated_donor.atoms) #,rotated_acc.atoms)
        for atom in ino.atoms:
            atom.residue.resid = max(protein_MG_water.ids) + 1
            atom.residue.resname = "INO"
            atom.record_type = "HETATM"
        
        # Acceptor placement 
        acc_substrate = mda.Universe(directory+acceptor_file_name)
        
        # identify the important atoms for alignment (alpha keto acid atoms) 
        acc_substrate_important_indexes = get_substrate_aka_indexes(acc_substrate.atoms)
        # keep track of the atoms to be deleted (alkoxide and carboxylic acid atoms, all already included in template)
        acc_indices_to_remove = [acc_substrate_important_indexes['O1'],
                                    acc_substrate_important_indexes['C3'],
                                    acc_substrate_important_indexes['O2'],
                                    acc_substrate_important_indexes['O3']]
        
        # S denotes unbound susbtrate we are trying to align 
        C2S_coords = get_atom_position(acc_substrate,acc_substrate_important_indexes['C2'])
        RS_coords = get_atom_position(acc_substrate,acc_substrate_important_indexes['R'])
        # initial coordinates are just in space where the substrate was initially drawn (like in Avogadro) and need to be moved
        initial_S_positions = np.array([C2S_coords,RS_coords]) 
        
        
        acc_aligned = align_and_update_positions(initial_S_positions,final_acc_positions,acc_substrate)
        # Select atoms to keep (all atoms excluding the ones in indices_to_remove)
        mask = ~np.isin(acc_aligned.atoms.indices, acc_indices_to_remove)
        atoms_to_keep = acc_aligned.atoms[mask]
        modified_acc = Merge(atoms_to_keep)
        write_universe(output_dir+'prep/', 'acc.pdb', modified_acc)
        C2P_new_index = find_atom_in_new_universe(modified_acc,C2P_coords)
        RP_new_index = find_atom_in_new_universe(modified_acc,RP_coords)
        acc_atoms_to_rotate = [i for i in range(0,len(modified_acc.atoms)) if i not in [C2P_new_index,RP_new_index]]
        rotated_acc = optimize_rotation(np.array(0),modified_acc.copy(),C2P_new_index, RP_new_index, acc_atoms_to_rotate,acc_normal,acc_centroid)
        write_universe(output_dir+'prep/', 'rotated_acc.pdb', rotated_acc)
        
        acc = mda.Merge(acc_base.atoms,rotated_acc.atoms) #,rotated_acc.atoms)
        for atom in acc.atoms:
            atom.residue.resid = max(protein_MG_water.ids) + 2
            atom.residue.resname = "ACC"
            atom.record_type = "HETATM"

        complex = mda.Merge(protein_MG_water.atoms,ino.atoms,acc.atoms)

        ino_donor_atoms_to_rotate = []
        for i in donor_atoms_to_rotate:
            new_index = find_atom_in_new_universe(complex,rotated_donor.atoms[i].position)
            ino_donor_atoms_to_rotate.append(new_index)
        C2_complex_index = find_atom_in_new_universe(complex,rotated_donor.atoms[C2_new_index].position) 
        R_complex_index = find_atom_in_new_universe(complex,rotated_donor.atoms[R_new_index].position) 

        ino_acc_atoms_to_rotate = []
        for i in acc_atoms_to_rotate:
            new_index = find_atom_in_new_universe(complex,rotated_acc.atoms[i].position)
            ino_acc_atoms_to_rotate.append(new_index)
        C2P_complex_index = find_atom_in_new_universe(complex,rotated_acc.atoms[C2P_new_index].position) 
        RP_complex_index = find_atom_in_new_universe(complex,rotated_acc.atoms[RP_new_index].position) 

        #final_angles = optimize_double_rotation([90,0],complex,[C2_complex_index,R_complex_index],[C2P_complex_index,RP_complex_index],inp_donor_atoms_to_rotate,inp_acc_atoms_to_rotate)

        angles1 = np.linspace(0, 360, 30)
        angles2 = np.linspace(0, 360, 30)
        obj_vals = np.array([[double_rotation_objective([a1, a2],complex,[C2_complex_index,R_complex_index],[C2P_complex_index,RP_complex_index],ino_donor_atoms_to_rotate,ino_acc_atoms_to_rotate) for a2 in angles2] for a1 in angles1])
        min_indexes = np.unravel_index(np.argmin(obj_vals), obj_vals.shape)

        rotated_donor_complex = rotate_atoms(complex.copy(), C2_complex_index,R_complex_index,ino_donor_atoms_to_rotate,angles1[min_indexes[0]])
        rotated_complex = rotate_atoms(rotated_donor_complex.copy(), C2P_complex_index,RP_complex_index,ino_acc_atoms_to_rotate,angles2[min_indexes[1]])
        write_universe(output_dir+'prep/', 'initial_complex.pdb', rotated_complex)
        edit_protein_files(output_dir+'prep/','initial_complex.pdb')
        write_universe(output_dir+'prep/', 'receptor.pdb', protein_MG_water)
        edit_protein_files(output_dir+'prep/','receptor.pdb')
        
        ino_final = rotated_complex.select_atoms("resname INO")
        acc_final = rotated_complex.select_atoms("resname ACC")
        write_universe(output_dir+'prep/', 'INO.pdb', ino_final)
        write_universe(output_dir+'prep/', 'ACC.pdb', acc_final)
        

        shutil.copytree(head_dir +  'template_run', output_dir + 'run')

        # head dir
        #shutil.copy(head_dir +  donor_index + '_' + donor_index + '/MD/prep/INO.mol2', output_dir + 'prep/INO.mol2')
        #shutil.copy(head_dir +  donor_index + '_' + donor_index + '/MD/prep/INO.frcmod', output_dir + 'prep/INO.frcmod')
        
        #shutil.copy(head_dir +  acc_index + '_' + acc_index + '/MD/prep/ACC.mol2', output_dir + 'prep/ACC.mol2')
        #shutil.copy(head_dir +  acc_index + '_' + acc_index + '/MD/prep/ACC.frcmod', output_dir + 'prep/ACC.frcmod')
    
        ino_base_charge = -3 # -3 for protonated 
        acc_base_charge = -1
        # add the charge of the intermediate complex
        if donor_index in ['4','6','11','16']:
            ino_base_charge += -1
        
        if acc_index in ['4','6','11','16']:
            acc_base_charge += -1
        
    
        # Run the bash script from the specified directory
        result = subprocess.run(
            ["bash", "/projects/p30041/gbf4422/Generate_QMMM_Geometries/scripts/assemble_AMC_for_MD.sh",str(acc_base_charge),str(ino_base_charge), output_dir+'prep/'],
            cwd=head_dir,
            capture_output=True,
            text=True
        )
        
        if result.returncode != 0:
            print("Error: Script failed.")
            print(result.stderr)  # Print the error output
        else:
            print('tleap was successful')
            #print(result.stdout)  # Print the normal output
        print('DONE')