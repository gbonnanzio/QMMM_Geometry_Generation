import MDAnalysis as mda
import numpy as np
from collections import Counter
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation as R
from scipy.interpolate import UnivariateSpline
import os
import csv
import re
import ast
import subprocess
import shutil
import glob
import shlex
import time
import uuid
from typing import Union, List


# Orca + UMA cluster-specific paths — defaults for this cluster (Quest).
# DMC_Full_Run.py sets its own ORCA_PATH/UMA_WRAPPER_DIR/UMA_PYTHON/
# ORCA_MODULE_LOAD in its CONFIG section and threads them through explicitly;
# these module-level values are only the fallback for callers that don't
# (e.g. standalone scripts still calling write_orca_input/write_sbatch_script
# directly). ORCA 6.1.1 (not the 6.1.0 module) — see packages/orca_6_1_1/,
# needed for the ExtOpt "Cannot open hostnames" fix.
UMA_WRAPPER_DIR = "/projects/p30041/gbf4422/packages/ORCA_wrapper_UMA"
UMA_PYTHON = "/projects/p30041/gbf4422/envs/uma-env/bin/python3"
ORCA_PATH = "/gpfs/projects/p30041/gbf4422/packages/orca_6_1_1/orca"
ORCA_MODULE_LOAD = "module load mpi/openmpi-4.1.7-gcc-12.4.0"


bond_dists ={'C-C':1.53,'C=C':1.35,'long C-C':1.64,'CO2 C=O':1.15,'CO2 C-O':1.27,'C=O':1.23,'C-O':1.35,'C=N':1.35,'C-S':1.71,'S--N':2.45,'N-H':1.05,'C-N':1.382,'O-H':1.05}
threshold = 0.25

def get_atom_clashes(universe,atom_indices,threshold):
    # Create an AtomGroup for the specified atom indices
    nearby_atoms = universe.select_atoms(f"(around " + str(threshold) + f" index {' '.join(map(str, atom_indices))})")
    return len(nearby_atoms)

def get_atom_position(mol_universe:mda.core.universe.Universe,index:int):
    position = mol_universe.atoms[index].position
    return position

def get_dist(coord1,coord2):
    d=np.sqrt((coord1[0]-coord2[0])**2+(coord1[1]-coord2[1])**2+(coord1[2]-coord2[2])**2)
    return d

def get_angle(coord1,coord2,coord3):
        # Calculate vectors BA and BC
        BA = coord1 - coord2
        BC = coord3 - coord2

        # Compute the dot product and magnitudes of BA and BC
        dot_product = np.dot(BA, BC)
        magnitude_BA = np.linalg.norm(BA)
        magnitude_BC = np.linalg.norm(BC)

        # Calculate the cosine of the angle
        cos_theta = dot_product / (magnitude_BA * magnitude_BC)

        # Handle potential floating-point errors
        cos_theta = np.clip(cos_theta, -1.0, 1.0)

        # Calculate the angle in radians and then convert to degrees
        angle_radians = np.arccos(cos_theta)
        angle_degrees = np.degrees(angle_radians)

        return angle_degrees
    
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

def atom_objective(point, centers, radii):
    return sum((np.linalg.norm(point - center) - radius)**2 for center, radius in zip(centers, radii))

def combined_objective(all_points, centers, radii):
    # Split all_points into the three key points
    C2_coords, C3_coords, O1_coords = np.split(all_points, len(all_points)/len(radii))
    
    # Calculate atom-level errors for each point to fit them to sphere constraints
    atom_err_C2 = atom_objective(C2_coords, centers, radii[0])
    atom_err_C3 = atom_objective(C3_coords, centers, radii[1])
    atom_err_O1 = atom_objective(O1_coords, centers, radii[2])
    
    total_atom_err = atom_err_C2 + atom_err_C3 + atom_err_O1
    
    return  total_atom_err 

def optimize_coordinates(initial_guess:np.ndarray, centers:np.ndarray, radii:list):
    '''
    OBJECTIVE:
        Find the coordinates of three points in space given the centers of four spheres
        centered around reference atoms: C1, N1, N2, S1. 
        The radii were picked such that the intersection of these spheres will be the 
        coordinates of each atom C2, C3, O1
        initial_guess = [C2_x, C2_y, C2_z, C3_x, C3_y...] (needs to be 1D for optimizer)
        centers = [[C1_x,C1_y,C1_z], 
                   [N1_x,N1_y,N1_z],
                   [N2_x,N2_y,N2_z],
                   [S1_x,S1_y,S1_z]]
        radii = [[r_C2_C1, r_C2_N1, r_C2_N2, r_C2_S1],
                 [r_C3_C1, r_C3_N1, r_C3_N2, r_C3_S1]]
                 [r_O1_C1, r_O1_N1, r_O1_N2, r_O1_S1]]
    '''
    # Set up optimization
    tolerance = 1e-6
    result = minimize(
        combined_objective,
        initial_guess,
        args=(centers, radii),
        tol=tolerance
    )
    C2_coords, C3_coords, O1_coords = np.split(result.x, 3)
    # Check for successful optimization
    if result.success or result.fun < tolerance:
        print('CONVERGED')
    else:
        print('NOT CONVERGED')
    return C2_coords, C3_coords, O1_coords

def angle_objective(atom1,atom2,atom3,angle):
    angle_err = abs(get_angle(atom1,atom2,atom3) - angle)
    return angle_err

def combined_angle_objective(tail_coord, C1_coord, C2_coord, O1_coord, C3_coord, angles):
    # Calculate atom-level errors for each point to fit them to sphere constraints
    angle_err_C1_C2_R = angle_objective(C1_coord, C2_coord, tail_coord, angles[0])
    angle_err_O1_C2_R = angle_objective(O1_coord, C2_coord, tail_coord, angles[1])
    angle_err_C3_C2_R = angle_objective(C3_coord, C2_coord, tail_coord, angles[2])
    
    total_angle_err = angle_err_C1_C2_R + angle_err_O1_C2_R + angle_err_C3_C2_R
    return  total_angle_err 

def optimize_angles(initial_guess,C1_coords,C2_coords,O1_coords,C3_coords,angles):
    '''
    OBJECTIVE: 
    Identify the coordinate of atom R (initial_guess) that lead to the angles
    C1-C2-R, O1-C2-R, C3-C2-R given in angles
    '''
    # Flatten initial guess as midpoint of each set of centers
    # Set up optimization
    tolerance = 1e-6
    max_dist = 1.382
    bounds = [(C2_coords[0]-max_dist,C2_coords[0]+max_dist),(C2_coords[1]-max_dist,C2_coords[1]+max_dist),(C2_coords[2]-max_dist,C2_coords[2]+max_dist)]
    result = minimize(
        combined_angle_objective,
        initial_guess,
        args=(C1_coords,C2_coords,O1_coords,C3_coords,angles),
        tol=tolerance,
        bounds=bounds
    )
    
    # Check for successful optimization
    if result.success or result.fun < tolerance:
        print('CONVERGED')
    else:
        print('NOT CONVERGED')
    
    return result.x

def optimize_angles_updated(initial_guess,angle_groups,angles):
    '''
    OBJECTIVE: 
    Identify the coordinate of atom R (initial_guess) that lead to the angles
    C1-C2-R, O1-C2-R, C3-C2-R given in angles
    '''
    # Flatten initial guess as midpoint of each set of centers
    # Set up optimization
    tolerance = 1e-6
    max_dist = 1.382
    bounds = [(C2_coords[0]-max_dist,C2_coords[0]+max_dist),(C2_coords[1]-max_dist,C2_coords[1]+max_dist),(C2_coords[2]-max_dist,C2_coords[2]+max_dist)]
    result = minimize(
        combined_angle_objective,
        initial_guess,
        args=(C1_coords,C2_coords,O1_coords,C3_coords,angles),
        tol=tolerance,
        bounds=bounds
    )
    
    # Check for successful optimization
    if result.success or result.fun < tolerance:
        print('CONVERGED')
    else:
        print('NOT CONVERGED')
    
    return result.x

def write_universe(filepath:str, universe:mda.core.universe.Universe):
    '''
    OBJECTIVE: 
    Write an MDanalysis atom universe to directory+filename. If none exist,
    create that directory  
    '''
    # Check if the directory exists
    directory = os.path.dirname(filepath)
    if not os.path.exists(directory):
        print(f"Directory '{directory}' does not exist. Creating it...")
        os.makedirs(directory)

    # Write the file
    universe.atoms.write(filepath)
    print(f"File '{filepath}' has been written.")

def edit_protein_files(file_path, extra_resnames=None):
    """
    Add 'TER' after the last atom of selected residue names (default: OXT-containing residues).
    extra_resnames: list of residue names (e.g. ['ACE', 'NME']) for which
                    a TER should be added after their last atom.
    """
    if extra_resnames is None:
        extra_resnames = []

    with open(file_path, 'r') as infile:
        lines = infile.readlines()

    with open(file_path, 'w') as outfile:
        prev_key = None  # (resname, chainID, resnum)

        for i, line in enumerate(lines):
            outfile.write(line)

            if not line.startswith(("ATOM", "HETATM")):
                prev_key = None
                continue

            # Parse residue info
            resname = line[17:20].strip()
            chain   = line[21].strip()
            resnum  = line[22:26].strip()

            current_key = (resname, chain, resnum)

            # Look ahead: does the next ATOM/HETATM belong to a different residue?
            next_is_new_residue = False
            if i + 1 < len(lines):
                nxt = lines[i+1]
                if nxt.startswith(("ATOM", "HETATM")):
                    next_key = (nxt[17:20].strip(), nxt[21].strip(), nxt[22:26].strip())
                    next_is_new_residue = (next_key != current_key)
                else:
                    # Next line is not atom → current residue definitely ends here
                    next_is_new_residue = True
            else:
                # End of file → residue ends
                next_is_new_residue = True

            # Condition 1: original OXT behavior
            if " OXT " in line:
                outfile.write("TER\n")

            # Condition 2: user-specified resnames
            if resname in extra_resnames and next_is_new_residue:
                outfile.write("TER\n")

    print("Edited", file_path, "for Amber")

def determine_index_shift(original_u,merged_u,original_indexes):
    num_atom_diff = len(merged_u.atoms)-len(original_u.atoms)
    # if original atoms were added first
    if np.all(merged_u.atoms[0].position == original_u.atoms[0].position):
        return 0
    elif np.all(merged_u.atoms[num_atom_diff].position == original_u.atoms[0].position):
        return num_atom_diff
    else:
        return None

def kabsch_algorithm(P:np.ndarray, Q:np.ndarray):
    '''
    OBJECTIVE:
        Given two sets of multiple coordinates (at least three), find the 
        rotational and translational matrix you would apply to P to get to Q
    '''
    # Step 1: Compute the centroids of P and Q
    centroid_P = np.mean(P, axis=0)
    centroid_Q = np.mean(Q, axis=0)

    # Step 2: Center the points
    P_centered = P - centroid_P
    Q_centered = Q - centroid_Q

    # Step 3: Compute the covariance matrix
    H = np.dot(P_centered.T, Q_centered)

    # Step 4: Compute the optimal rotation matrix using SVD
    U, S, Vt = np.linalg.svd(H)
    R = np.dot(Vt.T, U.T)

    # Special reflection case handling
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = np.dot(Vt.T, U.T)

    # Step 5: Compute the translation vector
    t = centroid_Q - np.dot(R, centroid_P)

    return R, t

def get_ThDP_indexes(tpp_residue:mda.core.universe.Universe):
    '''
    OBJECTIVE:
    Get the important atom indexes of ThDP
        C1 = Carbanion
        S1 = Sulfur
        N1 = Ring Nitrogen
        N2 = Amino group 
    '''
    # Get coordinates of S1 (only sulfur in ThDP)
    S1_index = list(tpp_residue.types).index('S')
    S1_coords = tpp_residue.positions[S1_index]

    # Identify the carbanion of ThDP by distance away from S and N


    # find N1 by distance away from S
    ThDP_N_indexes = [i for i, x in enumerate(list(tpp_residue.types)) if x == 'N']
    min_error = 1000
    found_N1 = False
    for i in ThDP_N_indexes:
        curr_dist = get_dist(S1_coords,tpp_residue.positions[i])
        curr_error = abs(curr_dist - bond_dists['S--N'])
        if curr_error < min_error:
            min_error = curr_error
            min_index = i
        if curr_error < threshold:
            found_N1 = True
            N1_index = i
    
    if found_N1 == False:
        print('Taking best guess at ring N')
        N1_index = min_index
    
    N1_coords = tpp_residue.positions[N1_index]

    # find N2, should be only N with two hydrogens on it  
    ThDP_H_indexes = [i for i, x in enumerate(list(tpp_residue.types)) if x == 'H']
    potential_N2_indexes = []
    for i in ThDP_N_indexes:
        for j in ThDP_H_indexes:
            curr_dist = get_dist(tpp_residue.positions[i],tpp_residue.positions[j])
            if (abs(curr_dist - bond_dists['N-H']) < threshold):
                potential_N2_indexes.append(i)
    # Count occurrences
    counter = Counter(potential_N2_indexes)
    # Filter the list to keep only elements that occur exactly twice
    N2_trimmed = list(set([item for item in potential_N2_indexes if counter[item] == 2]))
    #N2_trimmed = list(set(potential_N2_indexes))
    if len(N2_trimmed) > 1:
        print("UH OH! Multiple amino groups found")
    else:
        N2_index = N2_trimmed[0]

    # We have now found, S1, N1, and N2... use S1 and N1 to find C1
    min_error = 1000
    found_C1 = False
    # iterate through carbon atoms
    ThDP_C_indexes = [i for i, x in enumerate(list(tpp_residue.types)) if x == 'C']
    for i in ThDP_C_indexes:
        S_dist = get_dist(S1_coords,tpp_residue.positions[i])
        S_err = abs(S_dist - bond_dists['C-S'])
        N_dist = get_dist(N1_coords,tpp_residue.positions[i])
        N_err = abs(N_dist - bond_dists['C=N'])
        
        curr_error = S_err + N_err
        if curr_error < min_error:
            min_error = curr_error
            min_index = i

        if ((S_err < threshold) and (N_err < threshold)):
            found_C1 = True
            C1_index = i

    if found_C1 == False:
        print('Taking best guess at carbanion')
        C1_index = min_index
    
    ThDP_important_indexes = {'C1':C1_index,'N1':N1_index,'S1':S1_index,'N2':N2_index}
    return ThDP_important_indexes

def get_substrate_aka_indexes(substrate_atoms:mda.core.universe.Universe):
    '''
    OBJECTIVE: 
        Get the important indexes (alpha-keto acid atoms) of the substrate molecule 
        C2 = Carbonyl carbon
        C3 = Carboxylic acid carbon
        O1 = Carbonyl oxygen
        O2/O3 = Oxygens of carboxylic acid 
    '''
    # get all C's and O's in the substrate 
    substrate_atom_types = list(substrate_atoms.types)
    substrate_C_indexes = [i for i, x in enumerate(substrate_atom_types) if x == 'C']
    substrate_O_indexes = [i for i, x in enumerate(substrate_atom_types) if x == 'O']

    # identify carbon oxygen pairs 
    potential_C2_O1_pairs = {} # {carbon index:[oxygen indexes]}
    potential_C3_O2_O3_pairs = {} # {carbon index:[oxygen indexes]}
   
    for i in substrate_C_indexes:
        curr_C_coords = substrate_atoms.positions[i]
        for j in substrate_O_indexes:
            curr_O_coords = substrate_atoms.positions[j]
            curr_dist = get_dist(curr_C_coords,curr_O_coords)
            C_d_O_err = abs(curr_dist - bond_dists['C=O']) # double bond

            if C_d_O_err < threshold: # we have found a C=O bond
                true_carbonyl = True
                for k in substrate_O_indexes: # check if this is a carboxylic acid
                    if k != j:
                        curr_O_coords = substrate_atoms.positions[k]
                        curr_dist = get_dist(curr_C_coords,curr_O_coords)
                        C_s_O_err = abs(curr_dist - bond_dists['CO2 C-O']) # single bond

                        if C_s_O_err < threshold: # this is a carboxylic acid not a carbonyl
                            potential_C3_O2_O3_pairs[i] = [j,k]
                            true_carbonyl = False
                # if we found a carbonyl carbon
                if true_carbonyl:
                    potential_C2_O1_pairs[i] = [j]

    # identify the carbonyl carbon
    potential_C2_carbons = []
    for curr_C_index in potential_C2_O1_pairs:
        if curr_C_index in potential_C3_O2_O3_pairs:
            continue
        else:
            potential_oxygens = potential_C2_O1_pairs[curr_C_index]
            if len(potential_oxygens) == 1:
                potential_C2_carbons.append(curr_C_index)
    
    # if there is only one option for C2 
    if len(potential_C2_carbons) == 1:
        C2_index = potential_C2_carbons[0]
        O1_index = potential_C2_O1_pairs[C2_index][0]    
        
    # if there are multiple C2 guesses, C2 will be whichever carbon sits next to a CO2 (C3) group
    elif len(potential_C2_carbons) > 1 and len(potential_C3_O2_O3_pairs.keys()) >= 1:
        min_index = -1
        min_err = 100
        for curr_C2_index in potential_C2_carbons:
            curr_C2_coords = substrate_atoms.positions[curr_C2_index]
            for curr_C3_index in potential_C3_O2_O3_pairs.keys():
                curr_C3_coords = substrate_atoms.positions[curr_C3_index]
                curr_dist = get_dist(curr_C2_coords,curr_C3_coords) # C2 and C3 should be 1.53 A apart
                C_C_err = abs(curr_dist - bond_dists['C-C'])
                if C_C_err < min_err:
                    min_err = C_C_err
                    min_index = curr_C2_index
        # found our carbonyl carbon (closest to a CO2 group)
        C2_index = min_index
        O1_index = potential_C2_O1_pairs[C2_index][0]
   
    else:
        print('UH OH! More than one carbonyl carbon was found! Indexes: ',potential_C2_carbons)
        print('Coords: ',[substrate_atoms.positions[i] for i in potential_C2_carbons])
        print('Checking if carbonyl oxygen is an alcohol')
       
        # check if there are any hydrogens on the oxygen (this is an alcohol not a ketone)
        is_not_alcohol = []
        substrate_H_indexes = [i for i, x in enumerate(substrate_atom_types) if x == 'H']
        for curr_C2_index in potential_C2_carbons:
            curr_O1_index = potential_C2_O1_pairs[curr_C2_index][0]
            curr_O1_coords = substrate_atoms.positions[curr_O1_index]
            potential_alcohol = False
            for curr_H_index in substrate_H_indexes:
                curr_H_coords = substrate_atoms.positions[curr_H_index]
                curr_dist = get_dist(curr_O1_coords,curr_H_coords)
                O_H_err = abs(curr_dist - bond_dists['O-H']) 
                if  O_H_err < threshold: # this is a carboxylic acid not a carbonyl
                    potential_alcohol = True
            if potential_alcohol == True:
                is_not_alcohol.append(False)
            else:
                is_not_alcohol.append(True)
                    
        if sum(is_not_alcohol) > 1:
            print('Could not find carbonly carbon: exiting')
            return None
            
        else:
            print('Found potential carbonyl carbon, check results carefully!')
            carbonyl_index = is_not_alcohol.index(True)
            C2_index = potential_C2_carbons[carbonyl_index]
            O1_index = potential_C2_O1_pairs[C2_index][0]

    C2_coords = substrate_atoms.positions[C2_index]
    
    # Find the carboxylic acid carbon (C3)
    if len(potential_C3_O2_O3_pairs) == 1: # this is our only guess
        C3_index = list(potential_C3_O2_O3_pairs.keys())[0]
        O2_index = potential_C3_O2_O3_pairs[C3_index][0]  
        O3_index = potential_C3_O2_O3_pairs[C3_index][1] 
    else:
        print('C3 Not yet found checking C2-C3 distance')
        found_C3 = False
        for i in list(potential_C3_O2_O3_pairs.keys()):
            curr_dist = get_dist(C2_coords,substrate_atoms.positions[i]) # C2 and C3 should be 1.53 A apart
            C_C_err = abs(curr_dist - bond_dists['C-C'])
            if C_C_err < threshold: 
                if found_C3 == True:
                    print('UH OH! More than one carboxylic acid carbon was found')
                    return None
                else:
                    C3_index = i    
                    O2_index = potential_C3_O2_O3_pairs[C3_index][0]  
                    O3_index = potential_C3_O2_O3_pairs[C3_index][1]  
                    found_C3 = True
            else: # try an elongated C-C bond 
                C_C_err = abs(curr_dist - bond_dists['long C-C'])
                if C_C_err < threshold: 
                    if found_C3 == True:
                        print('UH OH! More than one carboxylic acid carbon was found')
                        return None
                    else:
                        C3_index = i    
                        O2_index = potential_C3_O2_O3_pairs[C3_index][0]  
                        O3_index = potential_C3_O2_O3_pairs[C3_index][1]  
                        found_C3 = True
    
    substrate_important_indexes = {'C2':C2_index,
                                   'O1':O1_index,
                                   'C3':C3_index,
                                   'O2':O2_index,
                                   'O3':O3_index}

    # now find the first atom of the R group of the alpha keto acid 
    for i in range(0,len(substrate_atoms)):
        if i not in substrate_important_indexes.values():
            curr_atom_type = substrate_atoms.types[i]
            curr_atom_coords = substrate_atoms.positions[i]
            # given the original 20 substrates this connecting atom could either be a carbon or a nitrogen 
            if curr_atom_type == 'N':
                set_dist = bond_dists['C-N']
            elif curr_atom_type == 'C':
                set_dist = bond_dists['C-C']
            else: # if it is neither N or C it is not the connecting atom, skip it 
                continue

            curr_dist = get_dist(curr_atom_coords,substrate_atoms.positions[C2_index])
            dist_err = abs(curr_dist - set_dist) 
            if dist_err < threshold: 
                R_index = i 
    
    substrate_important_indexes['R'] = R_index
    
    return substrate_important_indexes

def rotate_atoms(universe, atom1_idx, atom2_idx, atom_list, angle_deg):
    """
    Rotates atoms in `atom_list` around the axis defined by `atom1_idx` and `atom2_idx` by `angle_deg`.
    
    Parameters:
    - universe: MDAnalysis Universe object
    - atom1_idx: Index of the first fixed atom
    - atom2_idx: Index of the second fixed atom
    - atom_list: List of atom indices to be rotated
    - angle_deg: Angle of rotation in degrees
    """
    # Get coordinates of fixed atoms
    atom1 = universe.atoms[atom1_idx]
    atom2 = universe.atoms[atom2_idx]
    coord1 = atom1.position
    coord2 = atom2.position
    
    # Define the rotation axis (normalized vector between atom1 and atom2)
    axis = coord2 - coord1
    axis = axis / np.linalg.norm(axis)

    # Define rotation angle in radians
    angle_rad = np.deg2rad(angle_deg)
    
    # Create the rotation object
    rotation = R.from_rotvec(angle_rad * axis)

    rotated_universe = universe.copy()

    # Rotate each atom in the atom_list
    for atom_idx in atom_list:
        atom = rotated_universe.atoms[atom_idx]
        # Translate the atom to the origin (relative to atom1)
        atom_position = atom.position - coord1
        # Apply rotation
        rotated_position = rotation.apply(atom_position)
        # Translate back to original frame
        atom.position = rotated_position + coord1

    return rotated_universe

def optimize_tail_position(initial_guess,C1_coords,C2_coords,O1_coords,C3_coords,angles):

    # Flatten initial guess as midpoint of each set of centers
    # Set up optimization
    tolerance = 1e-6
    max_dist = 1.382
    bounds = [(C2_coords[0]-max_dist,C2_coords[0]+max_dist),(C2_coords[1]-max_dist,C2_coords[1]+max_dist),(C2_coords[2]-max_dist,C2_coords[2]+max_dist)]
    result = minimize(
        combined_angle_objective,
        initial_guess,
        args=(C1_coords,C2_coords,O1_coords,C3_coords,angles),
        tol=tolerance,
        bounds=bounds
    )
    
    # Check for successful optimization
    if result.success or result.fun < tolerance:
        print('CONVERGED')
    else:
        print('NOT CONVERGED')
    
    return result.x

def simplify_integer_list(int_list):
    if not int_list:
        return ""

    # Sort the list to make sure the integers are in ascending order
    sorted_list = sorted(int_list)
    ranges = []
    start = sorted_list[0]
    end = start

    for number in sorted_list[1:]:
        if number == end + 1:
            end = number
        else:
            if start == end:
                ranges.append(f"{start}")
            else:
                ranges.append(f"{start}:{end}")
            start = number
            end = start

    # Add the last range or number
    if start == end:
        ranges.append(f"{start}")
    else:
        ranges.append(f"{start}:{end}")

    return ' '.join(ranges)

def _count_atoms(structure_path):
    """Number of atoms in a .pdb (ATOM/HETATM records) or .xyz (header count)."""
    if structure_path.endswith(".xyz"):
        with open(structure_path) as f:
            return int(f.readline().split()[0])
    n = 0
    with open(structure_path) as f:
        for line in f:
            if line.startswith(("ATOM", "HETATM")):
                n += 1
    return n

def _fragment_freeze_blocks(frozen_atoms, structure_path):
    """ORCA fragment-freeze input for a frozen shell, as (frag_block, fixfrags_line).

    Instead of a per-atom `%Geom Constraints { {C i C} ... }` list, define two fragments
    — fragment 1 = active (free) region, fragment 2 = the frozen shell — in a `%frag`
    block, and freeze fragment 2 via `FixFrags {2} end` in `%Geom`. The active set is the
    complement of frozen_atoms over all atoms in structure_path, so both fragments are
    listed explicitly (they partition every atom) rather than relying on default-fragment
    behavior. Atom indices are 0-based, matching the `{C i C}` convention this replaces.

    Returns ("", "") when frozen_atoms is empty (nothing to freeze).
    """
    frozen = sorted(set(int(i) for i in frozen_atoms))
    if not frozen:
        return "", ""
    n_atoms = _count_atoms(structure_path)
    active = sorted(set(range(n_atoms)) - set(frozen))
    frag_block = ("%frag\n\tDefinition\n"
                  f"\t\t1 {{{simplify_integer_list(active)}}} end\n"
                  f"\t\t2 {{{simplify_integer_list(frozen)}}} end\n"
                  "\tend\nend\n")
    return frag_block, "\tFixFrags {2} end"

def get_atoms_by_distance(mol_universe:mda.Universe, distance:float, atom_id:int, additional_resids=None, solvate_residue:bool=False, water_distance:float=3.0, solvated_residue:float=None, exclude_water=False):
    # if we want additional residues included in the selection 
    if additional_resids is not None:
        added_resid_str = f"or resid {' or resid '.join(map(str, additional_resids))}"
    else:
        added_resid_str = ''
    # if we are going to add water
    if solvate_residue == True and solvated_residue is not None:
        water_str = f"or ((around {water_distance} resname {solvated_residue}) and resname WAT)"
    else:
        water_str = ''
    # if we are going to exclude water from the selection
    if exclude_water == True:
        water_str = f"{water_str} and not resname WAT"
    else:
        water_str = f"{water_str}"
    added_selection_str = added_resid_str + ' ' + water_str

    # get atoms a certain distance away from the atom with atom_id 
    selection_shell = mol_universe.select_atoms(f"(around {distance} index {str(atom_id)}) {added_selection_str}")
    
    # get the residues those atoms belong to
    selected_residues = set([atom.residue for atom in selection_shell])
    
    # get all the atoms that belong to the residues for each of these groups 
    selected_atoms = mol_universe.select_atoms(" or ".join([f"resid {residue.resid}" for residue in selected_residues]))
    selected_atoms_indexes = [curr_atom.index for curr_atom in selected_atoms]
    
    return selected_residues, selected_atoms_indexes

def get_atoms_by_reslist(mol_universe:mda.Universe,residue_list:list):

    # get all the atoms that belong to the residues for each of these groups 
    selected_atoms = mol_universe.select_atoms(" or ".join([f"resid {residue}" for residue in residue_list]))
    selected_atoms_indexes = [curr_atom.index for curr_atom in selected_atoms]

    return selected_atoms_indexes

def find_adjacent_oxygens(atom_universe, carbon_index):
    
    carbon_coords = atom_universe.atoms[carbon_index].position

    atom_types = list(atom_universe.types)
    O_indexes = [i for i, x in enumerate(atom_types) if x == 'O']

    adjacent_oxygens = []
    for curr_O_index in O_indexes:
        curr_O_coords = atom_universe.atoms[curr_O_index].position
        curr_dist = get_dist(carbon_coords,curr_O_coords)
        dist_err = abs(curr_dist-bond_dists['CO2 C-O'])
        if dist_err < threshold:
            adjacent_oxygens.append(curr_O_index)

    return adjacent_oxygens

def get_ini_indexes(ini_atoms):
    # ini_atoms is the universe of just the INI residue  

    # Identify the important atom indexes of the ThDP cofactor
    # {'Carbonyl_Carbon (C1)':index...}
    ThDP_indexes =  get_ThDP_indexes(ini_atoms)
    C1_index = ThDP_indexes['C1']
    C1_coords = ini_atoms.atoms[ThDP_indexes['C1']].position

    # get all C's in list 
    ini_atom_types = list(ini_atoms.types)
    ini_C_indexes = [i for i, x in enumerate(ini_atom_types) if x == 'C']

    # search for C2, should be C-C distance away from C1 
    potential_C2_indexes = []
    for i in ini_C_indexes:
        if i == C1_index:
            continue
        else:
            curr_C_coords = ini_atoms.positions[i]
            curr_dist = get_dist(C1_coords,curr_C_coords)
            curr_err = abs(curr_dist-bond_dists['C-C'])
            if curr_err < threshold:
                potential_C2_indexes.append(i)

    if len(potential_C2_indexes) != 1:
        print('ERROR FINDING C2 ATOM')
        return None
    else:
        C2_index = potential_C2_indexes[0]
        C2_coords = ini_atoms.atoms[C2_index].position
    
    print('C2',C2_coords)
    # search for O1
    ini_O_indexes = [i for i, x in enumerate(ini_atom_types) if x == 'O']
    potential_O1_indexes = []
    for i in ini_O_indexes:
        curr_O_coords = ini_atoms.positions[i]
        curr_dist = get_dist(C2_coords,curr_O_coords)
        curr_err = abs(curr_dist-bond_dists['C-O'])
        if curr_err < threshold:
            potential_O1_indexes.append(i)
    
    if len(potential_O1_indexes) != 1:
        print(potential_O1_indexes)
        print('ERROR FINDING O1 ATOM')
        return None
    else:
        O1_index = potential_O1_indexes[0]
    
    print('O1', ini_atoms.atoms[O1_index].position)  
    # search for C3
    potential_C3_indexes = []
    for i in ini_C_indexes:
        if i == C1_index or i == C2_index:
            continue
        else:
            curr_C_coords = ini_atoms.positions[i]
            curr_dist = get_dist(C2_coords,curr_C_coords)
            curr_err = abs(curr_dist-bond_dists['long C-C'])
            if curr_err < threshold:
                potential_C3_indexes.append(i)

    if len(potential_C3_indexes) == 0:
        print('ERROR FINDING C3 ATOM, REDUCING THRESHOLD')
        for i in ini_C_indexes:
            if i == C1_index or i == C2_index:
                continue
            else:
                curr_C_coords = ini_atoms.positions[i]
                curr_dist = get_dist(C2_coords,curr_C_coords)
                curr_err = abs(curr_dist-bond_dists['C-C'])
                if curr_err < threshold:
                    potential_C3_indexes.append(i)
        if len(potential_C3_indexes) == 0:
            print('COULD NOT FIND C3, EXITING')
            return None
        
    if len(potential_C3_indexes) == 1:
        C3_index = potential_C3_indexes[0] 
        CO2_oxygens = find_adjacent_oxygens(ini_atoms,C3_index)   
    else:
        refined_C3_indexes = []
        refined_CO2_oxygens = []
        for curr_C3_index in potential_C3_indexes:
            curr_CO2_oxygens = find_adjacent_oxygens(ini_atoms,curr_C3_index) 
            if len(curr_CO2_oxygens) != 2:
                continue
            else:
                refined_C3_indexes.append(curr_C3_index)
                refined_CO2_oxygens.append(curr_CO2_oxygens)

        if len(refined_C3_indexes) != 1:
            print('COULD NOT FIND C3, EXITING')
            return None
        else:
            C3_index = refined_C3_indexes[0]
            #print(ini_atoms.atoms[C3_index].position)
            CO2_oxygens = refined_CO2_oxygens[0]
    INI_important_indexes = {'C1':C1_index,'C2':C2_index,'C3':C3_index,'O1':O1_index,'CO2_0':CO2_oxygens[0],'CO2_1':CO2_oxygens[1]}
    return INI_important_indexes

def get_linear_CO2_indexes(molecule_universe):
    # molecule_universe is the universe of the ini_atoms which includes CO2 but CO2 is now free (but still in the system)

    # get all C's in list 
    ini_atom_types = list(molecule_universe.types)
    ini_C_indexes = [i for i, x in enumerate(ini_atom_types) if x == 'C']
    ini_O_indexes = [i for i, x in enumerate(ini_atom_types) if x == 'O']

    # iterate over C's looking for one that has two oxygens the correct distance away 
    potential_CO2_atoms = [] # (C, O1, O2)
    for curr_C_index in ini_C_indexes:
        curr_C_coords = molecule_universe.positions[curr_C_index]
        adjacent_oxygens = []
        for curr_O_index in ini_O_indexes:
            curr_O_coords = molecule_universe.positions[curr_O_index]
            curr_dist = get_dist(curr_C_coords,curr_O_coords)
            dist_err = abs(curr_dist-bond_dists['CO2 C=O'])
            if dist_err < 0.1:
                adjacent_oxygens.append(curr_O_index)
        if len(adjacent_oxygens) == 2:
            potential_CO2_atoms.append((curr_C_index,adjacent_oxygens[0],adjacent_oxygens[1]))
    if len(potential_CO2_atoms) > 1:
        print(f"Found multiple CO2 molecules: {potential_CO2_atoms} \nQuitting")
        return None
    elif len(potential_CO2_atoms) == 0:
        print("Could not find CO2 molecule, quitting")
        return None 
    else:
        C3_index, CO2_0_index, CO2_1_index = potential_CO2_atoms[0]
    
    CO2_indexes = {'C3':C3_index,'CO2_0':CO2_0_index,'CO2_1':CO2_1_index}
    return CO2_indexes

def get_ino_indexes(ini_atoms,with_hydrogen=False):
    # ini_atoms is the universe of just the INI residue  

    # Identify the important atom indexes of the ThDP cofactor
    # {'Carbonyl_Carbon (C1)':index...}
    ThDP_indexes =  get_ThDP_indexes(ini_atoms)
    C1_index = ThDP_indexes['C1']
    C1_coords = ini_atoms.atoms[ThDP_indexes['C1']].position

    # get all C's in list 
    ini_atom_types = list(ini_atoms.types)
    ini_C_indexes = [i for i, x in enumerate(ini_atom_types) if x == 'C']

    # search for C2, should be C=C distance away from C1 
    potential_C2_indexes = []
    for i in ini_C_indexes:
        if i == C1_index:
            continue
        else:
            curr_C_coords = ini_atoms.positions[i]
            curr_dist = get_dist(C1_coords,curr_C_coords)
            curr_err = abs(curr_dist-bond_dists['C=C'])
            if curr_err < threshold:
                potential_C2_indexes.append(i)

    if len(potential_C2_indexes) != 1:
        print('ERROR FINDING C2 ATOM')
        return None
    else:
        C2_index = potential_C2_indexes[0]
        C2_coords = ini_atoms.atoms[C2_index].position

    # search for O1
    ini_O_indexes = [i for i, x in enumerate(ini_atom_types) if x == 'O']
    potential_O1_indexes = []
    for i in ini_O_indexes:
        curr_O_coords = ini_atoms.positions[i]
        curr_dist = get_dist(C2_coords,curr_O_coords)
        curr_err = abs(curr_dist-bond_dists['C-O'])
        if curr_err < threshold:
            potential_O1_indexes.append(i)
    
    if len(potential_O1_indexes) != 1:
        print('ERROR FINDING O1 ATOM')
        return None
    else:
        O1_index = potential_O1_indexes[0]

    # if H on O1 is requested
    if with_hydrogen == True:
        ini_H_indexes = [i for i, x in enumerate(ini_atom_types) if x == 'H']
        potential_H1_indexes = []
        O1_coords = ini_atoms.atoms[O1_index].position
        for i in ini_H_indexes:
            curr_H_coords = ini_atoms.positions[i]
            curr_dist = get_dist(O1_coords,curr_H_coords)
            curr_err = abs(curr_dist-bond_dists['O-H'])
            if curr_err < threshold:
                potential_H1_indexes.append(i)
        
        if len(potential_H1_indexes) != 1:
            print('ERROR FINDING H ON O1 ATOM')
            return None
        else:
            H1_index = potential_H1_indexes[0]
        
        INO_important_indexes = {'C1':C1_index,'C2':C2_index,'O1':O1_index,'H1':H1_index}
    else: 
        INO_important_indexes = {'C1':C1_index,'C2':C2_index,'O1':O1_index}
    return INO_important_indexes   

def get_inp_indexes(inp_atoms):
    # Identify the important atom indexes of the ThDP cofactor
    # {'Carbonyl_Carbon (C1)':index...}
    ThDP_indexes =  get_ThDP_indexes(inp_atoms)
    C1_index = ThDP_indexes['C1']
    C1_coords = inp_atoms.atoms[ThDP_indexes['C1']].position

    # get all C's in list 
    inp_atom_types = list(inp_atoms.types)
    inp_C_indexes = [i for i, x in enumerate(inp_atom_types) if x == 'C']

    # search for C2, should be C=C distance away from C1 
    potential_C2_indexes = []
    for i in inp_C_indexes:
        if i == C1_index:
            continue
        else:
            curr_C_coords = inp_atoms.positions[i]
            curr_dist = get_dist(C1_coords,curr_C_coords)
            curr_err = abs(curr_dist-bond_dists['C-C'])
            if curr_err < threshold:
                potential_C2_indexes.append(i)

    if len(potential_C2_indexes) != 1:
        print('ERROR FINDING C2 ATOM')
        return None
    else:
        C2_index = potential_C2_indexes[0]
        C2_coords = inp_atoms.atoms[C2_index].position

    INP_important_indexes = {'C1':C1_index,'C2':C2_index}

    return INP_important_indexes

def write_orca_mm_input(
    output_path: str,
    file_name: str,
    first_line: str,
    charge: int,
    nprocs: int=64,
    maxcore: int=1000,
    multiplicity: int=1,
    pdb_filename: str = "qm_complex.pdb",
    orcaff_filename: str = "qm_complex.ORCAFF.prms",
):
    """
    Generate an ORCA QMMM input file.

    Parameters:
    - output_path (str): Path to write the ORCA input file.
    - qm_atoms (list): List of integers for QM atom indices (1-based).
    - charge (int): Total system charge.
    - multiplicity (int): Spin multiplicity.
    - nprocs (int): Number of processor cores to use.
    - maxcore (int): Memory per core in MB.
    - pdb_filename (str): Name of the PDB file.
    - orcaff_filename (str): Name of the ORCAFF parameter file.
    """
    os.makedirs(output_path, exist_ok=True)

    content = f"""{first_line}
% PAL NPROCS {nprocs} end
% Maxcore {maxcore}
% MM
    Rigid_MM_water true
    ORCAFFFilename "{orcaff_filename}"
end
* pdbfile {charge} {multiplicity} {pdb_filename}
"""

    full_path = os.path.join(output_path, file_name)
    with open(full_path, "w") as f:
        f.write(content)

    print(f"ORCA input written to {full_path}")
    return None

def write_orca_qmmm_input(
    output_path: str,
    file_name: str,
    first_line: str,
    qm_atoms: Union[List[int], str],
    active_atoms: Union[List[int], str],
    charge: int,
    nprocs: int = 64,
    maxcore: int = 1000,
    multiplicity: int=1,
    pdb_filename: str = "qm_complex.pdb",
    orcaff_filename: str = "qm_complex.ORCAFF.prms",
    fixed_atoms = None,
    solvent_epsilon = None,
    custom_geom_inputs = None
):
    """
    Generate an ORCA QMMM input file.

    Parameters:
    - output_path (str): Path to write the ORCA input file.
    - qm_atoms (list): List of integers for QM atom indices (1-based).
    - active_atoms (list): List of integers for Active atom indices (1-based).
    - charge (int): Total system charge.
    - multiplicity (int): Spin multiplicity.
    - nprocs (int): Number of processor cores to use.
    - maxcore (int): Memory per core in MB.
    - pdb_filename (str): Name of the PDB file.
    - orcaff_filename (str): Name of the ORCAFF parameter file.
    """
    os.makedirs(output_path, exist_ok=True)
    if isinstance(qm_atoms, list):
        qm_atoms = simplify_integer_list(qm_atoms)
    if isinstance(active_atoms, list):
        active_atoms = simplify_integer_list(active_atoms)

    content = f"""{first_line}
% PAL NPROCS {nprocs} end
% Maxcore {maxcore}
% QMMM
    QMAtoms {{{qm_atoms}}} end
    ActiveAtoms {{{active_atoms}}} end
"""
    if fixed_atoms is not None:
        if isinstance(fixed_atoms,list):
            fixed_atoms = simplify_integer_list(fixed_atoms)
        content += f"    OptRegion_FixedAtoms {{{fixed_atoms}}} end\n"
    content += f"""\tRigid_MM_water true
    ORCAFFFilename "{orcaff_filename}"
    PrintFullTrj False
end
"""
    if custom_geom_inputs is not None:
        content += f"%Geom\n{custom_geom_inputs}\nend\n"
    if solvent_epsilon is not None:
        content += f"% CPCM \n\tepsilon = {solvent_epsilon} \nend\n"
    content += f"""* pdbfile {charge} {multiplicity} {pdb_filename}
"""
    full_path = os.path.join(output_path, file_name)
    with open(full_path, "w") as f:
        f.write(content)

    print(f"ORCA input written to {full_path}")
    return None

def write_orca_input(
    output_path: str,
    file_name: str,
    first_line: str,
    charge: int,
    nprocs: int,
    maxcore: int,
    multiplicity: int=1,
    input_filename: str = "initial.xyz",
    using_uma: bool = False,
    constrained_atoms = None,
    add_geom_commands = None,
    solvent_epsilon = None,
    uma_wrapper_dir: str = UMA_WRAPPER_DIR,
):
    """
    Generate an ORCA QMMM input file.

    Parameters:
    - output_path (str): Path to write the ORCA input file.
    - qm_atoms (list): List of integers for QM atom indices (1-based).
    - active_atoms (list): List of integers for Active atom indices (1-based).
    - charge (int): Total system charge.
    - multiplicity (int): Spin multiplicity.
    - nprocs (int): Number of processor cores to use.
    - maxcore (int): Memory per core in MB.
    - input_filename (str): Name of the input file, must be xyz or pdb\
    - orcaff_filename (str): Name of the ORCAFF parameter file.
    - uma_wrapper_dir (str): dir containing UMA_client.py, only used when using_uma=True.
    """
    os.makedirs(output_path, exist_ok=True)

    content = f"{first_line}"
    if using_uma:
        content += f"""\n%method
    ProgExt "{uma_wrapper_dir}/UMA_client.py"
    Ext_Params "--solvent none"
end
"""
    content += f"""\n% PAL NPROCS {nprocs} end
% Maxcore {maxcore}"""
    # input file needs to be written before fragement definition
    if input_filename.endswith(".xyz"):
        content += f"""\n* xyzfile {charge} {multiplicity} {input_filename}\n"""
    elif input_filename.endswith(".pdb"):
        content += f"""\n* pdbfile {charge} {multiplicity} {input_filename}\n"""
    else:
        raise ValueError("input_filename must end with .xyz or .pdb")
    # freeze the fixed shell as an ORCA fragment (fragment 2) rather than a per-atom
    # Cartesian constraint list — see _fragment_freeze_blocks
    frag_block, fixfrags_line = ("", "")
    if constrained_atoms:
        frag_block, fixfrags_line = _fragment_freeze_blocks(
            constrained_atoms, os.path.join(output_path, input_filename))
        content += "\n" + frag_block.rstrip("\n")
    if fixfrags_line or add_geom_commands is not None:
        content += "\n%Geom"
        if fixfrags_line:
            content += f"\n{fixfrags_line}"
        if add_geom_commands is not None:
            content += f"\n\t{add_geom_commands}"
        content += "\nEND"
    if solvent_epsilon is not None:
        content += f"\n% CPCM \n\tepsilon = {solvent_epsilon} \nend"
    
    content += "\n" # always end with a new line
    full_path = os.path.join(output_path, file_name)
    with open(full_path, "w") as f:
        f.write(content)

    print(f"ORCA input written to {full_path}")
    return None

def write_sbatch_script(
    output_path: str,
    inp_files: list, # ["opt.inp","sp.inp"]
    filename="submit_job.sh",
    system="Quest",
    partition="normal",
    account="p30041",
    nodes=1,
    ntasks=64,
    mem_per_cpu="0",
    time="48:00:00",
    job_name="orca_job",
    output="orca_job.txt",
    orca_path=ORCA_PATH,
    scratch_path="SCRATCH=/scratch/gbf4422/$SLURM_JOB_ID",
    modules_to_load=f"source ~/.bashrc \nulimit -s unlimited \n{ORCA_MODULE_LOAD}",
    additional_commands = None,
    uma_job=False,
    uma_wrapper_dir=UMA_WRAPPER_DIR,
    uma_python=UMA_PYTHON,
    uma_model="uma-s-1p1",
    uma_device="cpu",
    uma_startup_sleep=12,
    hostfile_watch_basenames=None,
):
    if system == 'Expanse':
        partition = "shared"
        account = "TG-CTS120055"
        orca_path = "/expanse/lustre/projects/nwu118/gbonnanzio/packages/orca_6_1_0/orca_6_1_0/orca"
        scratch_path = "SCRATCH=/expanse/lustre/scratch/gbonnanzio/temp_project/$SLURM_JOB_ID"
        modules_to_load = "module load cpu/0.17.3b \nmodule load gcc/10.2.0 \nmodule load openmpi/4.1.1 \nconda activate ambertools-env\n"
    
    sbatch_lines = [
        "#!/bin/bash",
        f"#SBATCH --partition={partition}",
        f"#SBATCH --account={account}",
        f"#SBATCH --nodes={nodes}",
        f"#SBATCH --ntasks={ntasks}",
        f"#SBATCH --mem-per-cpu={mem_per_cpu}",
        f"#SBATCH --time={time}",
        f"#SBATCH --job-name={job_name}",
        f"#SBATCH --output={output}",
        "",
        "# load modules",
        f"{modules_to_load}",
        "",
    ]

    # for UMA jobs run ORCA through the UMA wrapper binary
    orca_run_cmd = orca_path
    if uma_job:
        orca_run_cmd = "$ORCA_BIN"
        sbatch_lines += [
            f"WRAPPER_DIR={uma_wrapper_dir}",
            f"ORCA_BIN={orca_path}",
            "",
        ]

    sbatch_lines += [
        "# create scratch directory for tmp files and copy necessary files to it",
        f"{scratch_path}",
        "echo $SCRATCH",
        "mkdir -p $SCRATCH",
        "",
        "cp $SLURM_SUBMIT_DIR/*.inp $SCRATCH/",
        "cp $SLURM_SUBMIT_DIR/*.pdb $SCRATCH/",
        "cp $SLURM_SUBMIT_DIR/*.prms $SCRATCH/",
        "cp $SLURM_SUBMIT_DIR/*.xyz $SCRATCH/",
        "cp $SLURM_SUBMIT_DIR/*.gbw $SCRATCH/",
        "cp $SLURM_SUBMIT_DIR/*.hess $SCRATCH/",
        "",
        "cd $SCRATCH",
        "",
    ]

    # for UMA jobs start the inference server in the background before ORCA runs
    if uma_job:
        sbatch_lines += [
            "# --- start the UMA inference server in the background ---",
            "export UMA_PORT=$(( 20000 + (SLURM_JOB_ID % 20000) ))",
            f"{uma_python} $WRAPPER_DIR/UMA_server.py \\",
            f"    --device {uma_device} --model {uma_model} \\",
            "    --workers ${SLURM_NTASKS} --ncores ${SLURM_NTASKS} \\",
            "    --port \"$UMA_PORT\" > fairchem_server.log 2>&1 &",
            "SERVER_PID=$!",
            "trap \"kill $SERVER_PID 2>/dev/null\" EXIT",
            "",
            f"sleep {uma_startup_sleep}  # let the model load before ORCA starts hitting the server",
            "",
        ]

    # ORCA's ExtOpt NumFreq deletes <basename>.hostnames between the last
    # external gradient call of a Recalc_Hess cycle and its own internal
    # check for that file (confirmed: the cycle's own "--ensure-hostfile"
    # call completes fine, then the very next thing ORCA does is fail to
    # open the file, with no external call in between to self-heal it).
    # UMA_client.py's --ensure-hostfile can only refresh the file when it's
    # actually invoked, so it can't win that race. Run a background poller
    # instead that keeps the file present the whole job, independent of
    # ORCA's call cadence.
    if hostfile_watch_basenames:
        watch_cmd = " ".join(f'"{b}"' for b in hostfile_watch_basenames)
        sbatch_lines += [
            "# --- keep ExtOpt NumFreq's hostfile from going missing mid-run ---",
            f"( while true; do for base in {watch_cmd}; do "
            f'[ -f "$base.hostnames" ] || yes "$(hostname)" | head -n {ntasks} > "$base.hostnames"; '
            "done; sleep 0.1; done ) &",
            "WATCHER_PID=$!",
            "trap \"kill $SERVER_PID $WATCHER_PID 2>/dev/null\" EXIT",
            "",
        ]

    sbatch_lines.append("# run the ORCA job")
    for inp in inp_files:
        out_file = inp.replace(".inp", ".out")
        sbatch_lines.append(f"{orca_run_cmd} {inp} > $SLURM_SUBMIT_DIR/{out_file}")

    sbatch_lines += [
        "",
        "# copy what you want back to the submit directory",
        "cp $SCRATCH/*.inp $SLURM_SUBMIT_DIR/",
        "cp $SCRATCH/*.pdb $SLURM_SUBMIT_DIR/",
        "cp $SCRATCH/*.xyz $SLURM_SUBMIT_DIR/",
        "cp $SCRATCH/*.gbw $SLURM_SUBMIT_DIR/",
        "cp $SCRATCH/*.hess $SLURM_SUBMIT_DIR/\n",
    ]

    # for UMA jobs also grab the gradients and the server log
    if uma_job:
        sbatch_lines[-1] = "cp $SCRATCH/*.hess $SLURM_SUBMIT_DIR/"
        sbatch_lines += [
            "cp $SCRATCH/*.engrad $SLURM_SUBMIT_DIR/",
            "cp $SCRATCH/fairchem_server.log $SLURM_SUBMIT_DIR/\n",
        ]

    if additional_commands != None:
        sbatch_lines += additional_commands

    with open(os.path.join(output_path, filename), "w") as f:
        f.write("\n".join(sbatch_lines))
    print(f"SBATCH script written to '{os.path.join(output_path, filename)}'")
    return None


# directory holding the ASE + UMA job templates (ase_uma_*.py + submit scripts),
# resolved relative to this utils.py so it works regardless of the caller's cwd
ASE_TEMPLATE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "ase_templates")


def _resolve_device(device):
    """Validate a 'cpu'/'gpu'/'auto' choice; return (device, ase_device_string).

    'auto' picks 'gpu' if a CUDA device is visible to this process (checked via
    torch.cuda.is_available()), else falls back to 'cpu'.
    """
    device = device.lower()
    if device == "auto":
        import torch
        device = "gpu" if torch.cuda.is_available() else "cpu"
    if device not in ("cpu", "gpu"):
        raise ValueError(f"device must be 'cpu', 'gpu', or 'auto', got {device!r}")
    return device, ("cuda" if device == "gpu" else "cpu")


def _render_uma_submit(output_dir, submit_name, device, job_name,
                       input_structure, python_script, extra_inputs=None):
    """Render the CPU/GPU submit template for an ASE+UMA job into output_dir.

    extra_inputs : optional list of additional input filenames to stage into the
        scratch directory alongside input_structure (e.g. the NEB product
        endpoint, which needs a second structure copied in).
    """
    submit_template = ("submit_uma_ase_gpu_job.sh" if device == "gpu"
                       else "submit_uma_ase_cpu_job.sh")
    with open(os.path.join(ASE_TEMPLATE_DIR, submit_template)) as f:
        submit = f.read()
    submit = (submit
              .replace("__JOB_NAME__", job_name)
              .replace("__INPUT_STRUCTURE__", input_structure)
              .replace("__PYTHON_SCRIPT__", python_script))
    if extra_inputs:
        # inject a copy line for each extra input right after the one the
        # template already stages, so they all land in scratch before the run
        anchor = f"cp $SLURM_SUBMIT_DIR/{input_structure} $SCRATCH/"
        extra = "".join(f"\ncp $SLURM_SUBMIT_DIR/{f} $SCRATCH/"
                        for f in extra_inputs)
        submit = submit.replace(anchor, anchor + extra)
    with open(os.path.join(output_dir, submit_name), "w") as f:
        f.write(submit)


def read_uma_opt_params(job_dir, script_name=None):
    """Pull the FROZEN_ATOMS / CHARGE / MULT settings back out of a rendered
    opt stage so a downstream stage (e.g. the ts1 scan) can reuse them,
    regardless of whether that opt stage used the Ase or Orca backend.

    The values are read as literal assignments via ast (no code execution),
    supporting both `CHARGE, MULT = -3, 1` and separate `CHARGE = ...` lines.
    script_name : if not given, looks for the Ase-rendered UMA_Opt.py first,
        then the Orca sidecar ORCA_Opt_params.py (see write_orca_uma_opt /
        _write_opt_params_sidecar) — whichever backend wrote job_dir.
    """
    candidates = [script_name] if script_name else ["UMA_Opt.py", "ORCA_Opt_params.py"]
    for name in candidates:
        if os.path.exists(os.path.join(job_dir, name)):
            script_name = name
            break
    else:
        raise FileNotFoundError(
            f"none of {candidates} found in {job_dir}")

    with open(os.path.join(job_dir, script_name)) as f:
        tree = ast.parse(f.read())

    wanted = ("FROZEN_ATOMS", "CHARGE", "MULT")
    vals = {}
    for node in tree.body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if isinstance(target, ast.Name) and target.id in wanted:
            vals[target.id] = ast.literal_eval(node.value)
        elif isinstance(target, ast.Tuple):  # e.g. CHARGE, MULT = -3, 1
            names = [e.id for e in target.elts if isinstance(e, ast.Name)]
            if any(n in wanted for n in names):
                for name, value in zip(names, ast.literal_eval(node.value)):
                    if name in wanted:
                        vals[name] = value

    missing = [k for k in wanted if k not in vals]
    if missing:
        raise ValueError(f"{script_name} in {job_dir} is missing {missing}")
    return {"frozen_atoms": vals["FROZEN_ATOMS"],
            "charge": vals["CHARGE"], "mult": vals["MULT"]}


def write_ase_uma_opt(output_dir, frozen_atoms, charge, mult, input_structure,
                      output_structure, device, job_name,
                      fmax=0.02, maxstep=0.04, alpha=100.0):
    """Render ase_uma_opt.py + its SLURM submit script into output_dir.

    device : "cpu" or "gpu" — selects the ASE DEVICE string ("cpu"/"cuda") and
             the matching submit template (CPU short partition vs. GPU gengpu).

    A downstream stage (e.g. the ts1 scan) recovers the frozen atoms / charge /
    mult by parsing the rendered UMA_Opt.py with read_uma_opt_params.
    """
    device, ase_device = _resolve_device(device)
    # cast to plain int: numpy int64 indices repr as "np.int64(..)", which
    # read_uma_opt_params' ast.literal_eval of the rendered file can't evaluate
    frozen_atoms = sorted(int(i) for i in frozen_atoms) if frozen_atoms else []

    # render the optimization script from the template
    with open(os.path.join(ASE_TEMPLATE_DIR, "ase_uma_opt.py")) as f:
        script = f.read()
    script = (script
              .replace("__FROZEN_ATOMS__", repr(frozen_atoms))
              .replace("__CHARGE__", str(charge))
              .replace("__MULT__", str(mult))
              .replace("__INPUT_STRUCTURE__", input_structure)
              .replace("__OUTPUT_STRUCTURE__", output_structure)
              .replace("__FMAX__", str(fmax))
              .replace("__MAXSTEP__", str(maxstep))
              .replace("__ALPHA__", str(alpha))
              .replace("__DEVICE__", ase_device))
    with open(os.path.join(output_dir, "UMA_Opt.py"), "w") as f:
        f.write(script)

    _render_uma_submit(output_dir, "submit_uma_opt.sh", device, job_name,
                       input_structure, "UMA_Opt.py")

    print(f"Wrote ASE UMA {device.upper()} opt to {output_dir}")


def write_ase_uma_scan(output_dir, atom1, atom2, r_start, r_end, n_points,
                       frozen_atoms, charge, mult, input_structure,
                       output_structure, device, job_name,
                       atom3=None, atom4=None, r_start2=None, r_end2=None,
                       angle_atoms=None, angle_end=None, angle_target_dist=None,
                       angle_max=170.0, fmax=0.02, maxstep=0.04, alpha=100.0):
    """Render ase_uma_scan.py + its SLURM submit script into output_dir.

    Relaxed bond-distance scan of atom1->atom2 from r_start to r_end. The final
    scan frame is written to output_structure (a PDB, using input_structure as
    the topology template).
    device : "cpu" or "gpu" — see write_ase_uma_opt.

    atom3, atom4, r_start2, r_end2 : optional second bond to scan in lockstep
        with the primary one (e.g. a concerted C-C / O-H reaction coordinate).
        All four must be given together. atom4 is driven from r_start2 to
        r_end2 over the same n_points steps as the primary bond, and both
        bonds are held fixed together during each step's relaxation.

    angle_atoms : optional (i, j, k) 0-based indices (j = vertex) of a secondary
        angle to drive in step with the scanned bond(s). When given, the angle is
        interpolated linearly with the scanned distance from its starting value
        toward angle_end (deg), reaching its goal once the primary bond hits
        angle_target_dist (Ang, defaults to r_end), and bond(s) + angle are held
        jointly with a single FixInternals constraint.
    angle_max : hard ceiling (deg) on the driven angle. ASE's FixInternals angle
        constraint cannot converge at/near a planar 180 deg (Cartesian-derivative
        singularity), so the driven target is capped here. Default 175 deg is
        essentially linear; must stay below ~176.
    """
    device, ase_device = _resolve_device(device)
    # cast to plain int: numpy int64 indices repr as "np.int64(..)", which
    # read_uma_opt_params' ast.literal_eval of the rendered file can't evaluate
    frozen_atoms = sorted(int(i) for i in frozen_atoms) if frozen_atoms else []

    # resolve the optional second-bond parameters (all-or-nothing)
    has_bond2 = atom3 is not None
    if has_bond2:
        if atom4 is None or r_start2 is None or r_end2 is None:
            raise ValueError("atom3, atom4, r_start2, and r_end2 must all be "
                             "given together for a second scanned bond")

    # resolve the optional angle-driving parameters (all-or-nothing)
    if angle_atoms is not None:
        if angle_end is None:
            raise ValueError("angle_end is required when angle_atoms is given")
        if len(angle_atoms) != 3:
            raise ValueError(f"angle_atoms must be 3 indices, got {angle_atoms}")
        if not 0.0 < angle_max < 176.0:
            raise ValueError("angle_max must be in (0, 176) deg; ASE's angle "
                             f"constraint diverges near planar, got {angle_max}")
        angle_atoms = [int(i) for i in angle_atoms]
        if angle_target_dist is None:
            angle_target_dist = r_end

    # render the scan script from the template
    with open(os.path.join(ASE_TEMPLATE_DIR, "ase_uma_scan.py")) as f:
        script = f.read()
    script = (script
              .replace("__ATOM1__", str(atom1))
              .replace("__ATOM2__", str(atom2))
              .replace("__R_START__", f"{r_start:.3f}")
              .replace("__R_END__", str(r_end))
              .replace("__N_POINTS__", str(n_points))
              .replace("__FROZEN_ATOMS__", repr(frozen_atoms))
              .replace("__CHARGE__", str(charge))
              .replace("__MULT__", str(mult))
              .replace("__ATOM3__", str(atom3) if has_bond2 else "None")
              .replace("__ATOM4__", str(atom4) if has_bond2 else "None")
              .replace("__R_START2__", f"{r_start2:.3f}" if has_bond2 else "None")
              .replace("__R_END2__", str(r_end2) if has_bond2 else "None")
              .replace("__ANGLE_ATOMS__", repr(angle_atoms))
              .replace("__ANGLE_END__", repr(angle_end))
              .replace("__ANGLE_TARGET_DIST__", repr(angle_target_dist))
              .replace("__ANGLE_MAX__", repr(angle_max))
              .replace("__INPUT_STRUCTURE__", input_structure)
              .replace("__OUTPUT_STRUCTURE__", output_structure)
              .replace("__FMAX__", str(fmax))
              .replace("__MAXSTEP__", str(maxstep))
              .replace("__ALPHA__", str(alpha))
              .replace("__DEVICE__", ase_device))
    with open(os.path.join(output_dir, "UMA_Scan.py"), "w") as f:
        f.write(script)

    _render_uma_submit(output_dir, "submit_uma_scan.sh", device, job_name,
                       input_structure, "UMA_Scan.py")

    print(f"Wrote ASE UMA {device.upper()} scan to {output_dir}")


def write_ase_uma_neb(output_dir, initial_structure, final_structure,
                      frozen_atoms, charge, mult, output_structure, device,
                      job_name, n_images=8, fmax=0.02, max_steps=1000):
    """Render ase_uma_neb.py + its SLURM submit script into output_dir.

    Sets up a climbing-image NEB (NEB-TS) between two stationary points:
    initial_structure (reactant) and final_structure (product). Both PDBs must
    already live in output_dir and share an identical atom ordering (same
    topology, atom-for-atom) — otherwise the interpolation is meaningless.

    frozen_atoms : 0-based indices held fixed in every image (the backbone atoms
        frozen in the endpoint optimizations, in the endpoints' shared ordering).
    output_structure : the highest-energy image is written here as a TS-guess PDB
        (using initial_structure as the topology template).
    device : "cpu" or "gpu" — see write_ase_uma_opt.
    """
    device, ase_device = _resolve_device(device)
    # cast to plain int: numpy int64 indices repr as "np.int64(..)", which the
    # rendered template (no numpy import) can't evaluate
    frozen_atoms = sorted(int(i) for i in frozen_atoms) if frozen_atoms else []

    # render the NEB script from the template
    with open(os.path.join(ASE_TEMPLATE_DIR, "ase_uma_neb.py")) as f:
        script = f.read()
    script = (script
              .replace("__INITIAL_STRUCTURE__", initial_structure)
              .replace("__FINAL_STRUCTURE__", final_structure)
              .replace("__FROZEN_ATOMS__", repr(frozen_atoms))
              .replace("__N_IMAGES__", str(n_images))
              .replace("__CHARGE__", str(charge))
              .replace("__MULT__", str(mult))
              .replace("__OUTPUT_STRUCTURE__", output_structure)
              .replace("__FMAX__", str(fmax))
              .replace("__MAX_STEPS__", str(max_steps))
              .replace("__DEVICE__", ase_device))
    with open(os.path.join(output_dir, "UMA_NEB.py"), "w") as f:
        f.write(script)

    # the submit template stages one input structure; the product endpoint is
    # copied in as an extra input so both endpoints reach the scratch directory
    _render_uma_submit(output_dir, "submit_uma_neb.sh", device, job_name,
                       initial_structure, "UMA_NEB.py",
                       extra_inputs=[final_structure])

    print(f"Wrote ASE UMA {device.upper()} NEB to {output_dir}")


# ---------------------------------------------------------------------------
# In-process ASE + UMA runners (single loaded model, reused across stages)
#
# These mirror the standalone ase_templates/ase_uma_{opt,scan,neb}.py scripts,
# but take an already-loaded `predictor` so a driver (DMC_Full_Run.py) can load
# the UMA model ONCE and run every stage in one process. ase/fairchem are
# imported lazily so utils.py still imports fine in envs without torch.
# ---------------------------------------------------------------------------

# per-atom arrays MDAnalysis/ASE derive from a PDB that pollute .xyz output
_PDB_ARRAY_KEYS = ("occupancy", "bfactor", "residuenames",
                   "atomtypes", "residuenumbers")
_UMA_MODEL = "uma-s-1p2"


def load_uma_predictor(model=_UMA_MODEL, device="cuda", inference_settings="default"):
    """Load the UMA predict unit once so it can be reused across many calcs.

    device : "cuda" (GPU node) or "cpu". On "cuda" this asserts a GPU is
    actually visible to the process before loading.
    inference_settings : fairchem preset name, e.g. "batch" (FP32, no compile,
        the Stage 1 benchmark setting) or "default".
    """
    from fairchem.core import pretrained_mlip

    if device == "cuda":
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError(
                "device='cuda' but torch.cuda.is_available() is False — "
                "no GPU visible to this process (check the SLURM gres request).")
        print(f"Running UMA on GPU: {torch.cuda.get_device_name(0)}", flush=True)

    return pretrained_mlip.get_predict_unit(model, device=device,
                                            inference_settings=inference_settings)


def _prime_atoms(atoms, charge, mult):
    """Shared setup: molecular (no PBC) system, charge/spin, clean PDB arrays."""
    # UMA omol is molecular (no PBC); a bogus PDB CRYST1 cell makes the
    # constraint solvers fail, so force a non-periodic, cell-free system
    atoms.set_pbc(False)
    atoms.set_cell([0.0, 0.0, 0.0])
    atoms.info["charge"] = charge
    atoms.info["spin"] = mult
    for key in _PDB_ARRAY_KEYS:
        if key in atoms.arrays:
            del atoms.arrays[key]


def _write_plain_xyz(path, atoms_or_images, append=False):
    """Write a minimal XYZ: count, an 'energy=<E>' comment, then 'element x y z'.

    Bypasses ASE's extended-XYZ writer so the per-atom rows carry only the
    element symbol + coordinates (no forces or other columns). The comment line
    carries the potential energy when it is already cached on the attached
    calculator (read-only — never triggers a fresh evaluation); otherwise the
    comment is left blank. Accepts a single Atoms or a list of images (each
    written as its own frame); append=True adds frame(s) to a trajectory file.
    """
    images = (atoms_or_images if isinstance(atoms_or_images, (list, tuple))
              else [atoms_or_images])
    with open(path, "a" if append else "w") as f:
        for atoms in images:
            comment = ""
            calc = atoms.calc
            if calc is not None:
                try:
                    # only report an already-computed energy; don't recompute
                    if not calc.calculation_required(atoms, ["energy"]):
                        comment = f"energy={atoms.get_potential_energy():.8f}"
                except Exception:
                    comment = ""
            symbols = atoms.get_chemical_symbols()
            positions = atoms.get_positions()
            f.write(f"{len(atoms)}\n{comment}\n")
            for s, (x, y, z) in zip(symbols, positions):
                f.write(f"{s:<2s} {x:18.8f} {y:18.8f} {z:18.8f}\n")


def _tether_constraints(tethers):
    """ASE Hookean point tethers, the same form the metadynamics driver uses for its Calpha
    restraints: each (index, k in kcal/mol/A^2, (x, y, z)) pulls its atom toward a fixed
    point with energy 0.5*k*d^2 (rt=0, always on). The spring energy is part of
    atoms.get_potential_energy(), so reported energies are on the restrained surface."""
    from ase import units
    from ase.constraints import Hookean
    kcal_to_ev = units.kcal / units.mol
    return [Hookean(a1=int(i), a2=np.array(pos, dtype=float), k=float(k) * kcal_to_ev, rt=0.0)
            for i, k, pos in (tethers or [])]


def run_ase_uma_opt(predictor, output_dir, frozen_atoms, charge, mult,
                    input_structure, output_structure,
                    fmax=0.02, max_steps=2000, maxstep=0.04, alpha=100.0,
                    tethers=None):
    """Constrained geometry optimization with a preloaded UMA predictor.

    Runs with cwd=output_dir so relative aux files (opt.log, the trajectory
    xyz) land in the stage dir; input/output PDBs are read/written there too.

    maxstep : cap (Ang) on the LBFGS per-iteration displacement (ASE default
        0.2); a smaller value is more conservative on the noisy MLIP surface.
    alpha : LBFGS initial inverse-Hessian curvature (ASE default 70; higher =
        smaller initial steps).
    tethers : optional (index, k kcal/mol/A^2, position) harmonic point tethers
        (see _tether_constraints), applied on top of the frozen atoms.
    """
    from ase.io import read, write
    from ase.constraints import FixAtoms
    from ase.optimize import LBFGS
    from fairchem.core import FAIRChemCalculator

    prev_cwd = os.getcwd()
    os.chdir(output_dir)
    try:
        atoms = read(input_structure)
        _prime_atoms(atoms, charge, mult)
        atoms.calc = FAIRChemCalculator(predictor, task_name="omol")
        atoms.set_constraint([FixAtoms(indices=list(frozen_atoms))] + _tether_constraints(tethers))

        opt = LBFGS(atoms, logfile="opt.log", maxstep=maxstep, alpha=alpha)
        opt.attach(lambda: _write_plain_xyz("opt_trajectory.xyz", atoms, append=True),
                   interval=1)
        converged = opt.run(fmax=fmax, steps=max_steps)

        energy = atoms.get_potential_energy()
        # write optimized coords back into the input PDB (preserves resnames etc.)
        template = read(input_structure)
        template.set_positions(atoms.get_positions())
        write(output_structure, template)
        print(f"[opt] Converged={converged}  steps={opt.get_number_of_steps()}  "
              f"E={energy:.6f} eV", flush=True)
    finally:
        os.chdir(prev_cwd)


def _set_bond_length(atoms, i, j, target):
    """Move atom j along the i->j vector so |r_j - r_i| == target."""
    vec = atoms.positions[j] - atoms.positions[i]
    unit = vec / np.linalg.norm(vec)
    atoms.positions[j] = atoms.positions[i] + unit * target


def run_ase_uma_scan(predictor, output_dir, atom1, atom2, r_start, r_end,
                     n_points, frozen_atoms, charge, mult, input_structure,
                     output_structure, atom3=None, atom4=None, r_start2=None,
                     r_end2=None, angle_atoms=None, angle_end=None,
                     angle_target_dist=None, angle_max=170.0,
                     fmax=0.02, max_steps=500, bond_tolerance=1e-6,
                     maxstep=0.04, alpha=100.0, tethers=None):
    """Relaxed bond-distance scan of atom1->atom2 with a preloaded UMA predictor.

    atom3, atom4, r_start2, r_end2 : optional second bond scanned in lockstep
        with the primary one (e.g. a concerted C-C / O-H reaction coordinate).
        All four must be given together; see write_ase_uma_scan.

    Optionally drives a secondary angle (angle_atoms, vertex = middle index)
    linearly toward angle_end (capped at angle_max, since ASE can't hold a
    planar 180 deg angle), reaching its goal at angle_target_dist.
    Runs with cwd=output_dir.

    maxstep / alpha : conservative LBFGS controls (see run_ase_uma_opt) applied
        to every per-step constrained relaxation.
    tethers : optional harmonic point tethers held at every scan point (see
        _tether_constraints).
    """
    from ase.io import read, write
    from ase.constraints import FixAtoms, FixInternals
    from ase.constraints.fix_bond_lengths import FixBondLengths
    from ase.optimize import LBFGS
    from fairchem.core import FAIRChemCalculator

    has_bond2 = atom3 is not None
    if has_bond2 and (atom4 is None or r_start2 is None or r_end2 is None):
        raise ValueError("atom3, atom4, r_start2, and r_end2 must all be "
                         "given together for a second scanned bond")

    prev_cwd = os.getcwd()
    os.chdir(output_dir)
    try:
        atoms = read(input_structure)
        _prime_atoms(atoms, charge, mult)
        atoms.calc = FAIRChemCalculator(predictor, task_name="omol")

        # fresh trajectory each run — the per-step frames below are appended
        # to it as they're computed, so a stale file from a prior run can't
        # leave orphaned frames mixed in
        if os.path.exists("scan_trj.xyz"):
            os.remove("scan_trj.xyz")

        distances = np.linspace(r_start, r_end, n_points)
        distances2 = np.linspace(r_start2, r_end2, n_points) if has_bond2 else None

        # build the per-step angle schedule (if a secondary angle is driven)
        angle_targets = None
        if angle_atoms is not None:
            if angle_target_dist is None:
                angle_target_dist = r_end
            angle_start = atoms.get_angle(*angle_atoms)
            angle_goal = min(angle_end, angle_max)
            angle_targets = np.interp(distances,
                                      [r_start, angle_target_dist],
                                      [angle_start, angle_goal])
            angle_targets = np.clip(angle_targets, None, angle_max)
            print(f"[scan] driving angle {tuple(angle_atoms)} from "
                  f"{angle_start:.1f} to {angle_goal:.1f} deg (cap {angle_max:.1f}), "
                  f"goal at r={angle_target_dist:.2f} Ang", flush=True)

        results = []
        convergence = []   # (converged, LBFGS steps) per scan point
        for step, target in enumerate(distances):
            _set_bond_length(atoms, atom1, atom2, target)

            bond_pairs = [(atom1, atom2)]
            bond_targets = [target]
            target2 = None
            if has_bond2:
                target2 = distances2[step]
                _set_bond_length(atoms, atom3, atom4, target2)
                bond_pairs.append((atom3, atom4))
                bond_targets.append(target2)

            if angle_atoms is None:
                atoms.set_constraint([
                    FixAtoms(indices=list(frozen_atoms)),
                    FixBondLengths(bond_pairs, tolerance=bond_tolerance),
                ] + _tether_constraints(tethers))
            else:
                atoms.set_angle(*angle_atoms, angle_targets[step])
                atoms.set_constraint([
                    FixAtoms(indices=list(frozen_atoms)),
                    FixInternals(
                        bonds=[[t, list(p)] for t, p in zip(bond_targets, bond_pairs)],
                        angles_deg=[[angle_targets[step], list(angle_atoms)]],
                        epsilon=bond_tolerance,
                    ),
                ] + _tether_constraints(tethers))

            opt = LBFGS(atoms, logfile=f"step{step:02d}.log",
                        maxstep=maxstep, alpha=alpha)
            opt.attach(lambda: _write_plain_xyz("live_trajectory.xyz", atoms, append=True),
                       interval=1)
            converged = opt.run(fmax=fmax, steps=max_steps)
            convergence.append((bool(converged), opt.get_number_of_steps()))

            energy = atoms.get_potential_energy()
            r = atoms.get_distance(atom1, atom2)
            r2 = atoms.get_distance(atom3, atom4) if has_bond2 else None
            results.append((r, r2, energy))
            _write_plain_xyz(f"step{step:02d}_r{target:.3f}.xyz", atoms)
            _write_plain_xyz("scan_trj.xyz", atoms, append=True)
            bond2_msg = ""
            if has_bond2:
                bond2_msg = f"  r2_target={target2:.4f}  r2_actual={r2:.4f}"
            angle_msg = ""
            if angle_atoms is not None:
                angle_msg = (f"  angle_target={angle_targets[step]:.1f}"
                             f"  angle_actual={atoms.get_angle(*angle_atoms):.1f}")
            print(f"[scan {step+1:2d}/{n_points}] target={target:.4f}  "
                  f"actual={r:.4f}  E={energy:.6f} eV{bond2_msg}{angle_msg}  "
                  f"converged={convergence[-1][0]} steps={convergence[-1][1]}", flush=True)

        with open("scan_summary.dat", "w") as f:
            if has_bond2:
                f.write("# distance1(Ang)   distance2(Ang)   energy(eV)\n")
                for r, r2, e in results:
                    f.write(f"{r:12.6f}  {r2:12.6f}  {e:16.8f}\n")
            else:
                f.write("# distance(Ang)   energy(eV)\n")
                for r, r2, e in results:
                    f.write(f"{r:12.6f}  {e:16.8f}\n")

        # kept out of scan_summary.dat so read_scan_summary's columns are unchanged
        with open("scan_convergence.dat", "w") as f:
            f.write("# point   distance(Ang)   converged   lbfgs_steps\n")
            for k, ((r, _r2, _e), (conv, nsteps)) in enumerate(zip(results, convergence)):
                f.write(f"{k:5d}  {r:12.6f}  {int(conv):9d}  {nsteps:11d}\n")

        # plot energy against the primary bond distance
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        rs = np.array([r for r, r2, e in results])
        es = np.array([e for r, r2, e in results])
        # normalize energy to first coordinate and convert to kcal/mol
        es_norm = [(e-es[0])*23.06 for e in es]
        plt.figure(dpi=300)
        plt.plot(rs, es_norm, marker="o")
        plt.xlabel(f"Atomic Distance r({atom1+1}-{atom2+1}) [Ang]")
        plt.ylabel("Energy [kcal/mol]")
        plt.tight_layout()
        plt.savefig("scan_energy.png")
        plt.close()

        # write the final scan frame back into the input PDB as a template
        template = read(input_structure)
        template.set_positions(atoms.get_positions())
        write(output_structure, template)
    finally:
        os.chdir(prev_cwd)


def read_scan_summary(scan_dir, filename="scan_summary.dat"):
    """Parse the (primary distance, energy) rows written by run_ase_uma_scan's
    scan_summary.dat back into numpy arrays, in scan order.

    The energy is always the LAST column: run_ase_uma_scan writes
    "distance1  distance2  energy" when a second bond was scanned in lockstep
    (e.g. the ts3 C-C + O-H coordinate) and "distance  energy" otherwise, so
    reading column 2 unconditionally would silently return distance2 as the
    energy on a two-bond scan. On a two-column file the last column IS column 2,
    so this is bit-identical to the old behavior there.
    """
    path = os.path.join(scan_dir, filename)
    distances, energies = [], []
    with open(path) as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            cols = line.split()
            if len(cols) < 2:
                continue
            distances.append(float(cols[0]))
            energies.append(float(cols[-1]))
    return np.array(distances), np.array(energies)


def find_barrier_max_index(distances, energies):
    """Locate the scan step nearest a relaxed scan's smoothed energy maximum
    (the barrier / TS).

    A smoothing spline is fit to the full (distance, energy) scan and its
    derivative is walked for a sign change from positive to negative
    (concave-down turn, i.e. a true peak) rather than trusting the raw
    sampled points' argmax outright, which can land on whichever noisy point
    happens to be highest rather than the smooth peak. When several peaks are
    found (noise), the one with the highest spline-evaluated energy wins.

    Falls back to the raw argmax (too few points to fit, or no concave-down
    turn found — e.g. a monotonic scan).
    """
    if len(distances) < 4:
        return int(np.argmax(energies))

    spline = UnivariateSpline(distances, energies, k=3)
    deriv = spline.derivative()
    grid = np.linspace(distances[0], distances[-1], 500)
    slopes = deriv(grid)

    sign_flip = np.where((slopes[:-1] > 0) & (slopes[1:] <= 0))[0]
    if len(sign_flip) == 0:
        print("[find_barrier_max_index] no concave-down turn found — "
              "falling back to the raw sampled maximum")
        return int(np.argmax(energies))

    r_maxes = grid[sign_flip]
    e_maxes = spline(r_maxes)
    r_max = r_maxes[np.argmax(e_maxes)]
    return int(np.argmin(np.abs(distances - r_max)))


def find_post_barrier_minimum_index(distances, energies):
    """Locate the first local minimum past a relaxed scan's energy barrier.

    The barrier (e.g. a TS) is located with find_barrier_max_index. Past
    that point, a smoothing spline is fit to the remaining (distance, energy)
    points and its derivative is walked to find where the curve stops falling
    and turns upward (downward curvature off the barrier turning concave up
    into the minimum) rather than just taking the scan's raw endpoint, which
    may have been forced past the true minimum.

    Falls back to argmin (too few post-barrier points to fit) or the last
    index (energy never turns back upward) when a clean minimum can't be
    resolved.
    """
    idx_ts = find_barrier_max_index(distances, energies)
    post_d, post_e = distances[idx_ts:], energies[idx_ts:]

    if len(post_d) < 4:
        return idx_ts + int(np.argmin(post_e))

    spline = UnivariateSpline(post_d, post_e, k=3)
    deriv = spline.derivative()
    grid = np.linspace(post_d[0], post_d[-1], 500)
    slopes = deriv(grid)

    sign_flip = np.where((slopes[:-1] < 0) & (slopes[1:] >= 0))[0]
    if len(sign_flip) == 0:
        print("[find_post_barrier_minimum_index] no upward turn found after "
              "the barrier — falling back to the scan endpoint")
        return len(distances) - 1

    r_min = grid[sign_flip[0]]
    nearest = idx_ts + int(np.argmin(np.abs(post_d - r_min)))
    return nearest


def extract_scan_frame_pdb(scan_dir, idx, template_pdb, output_pdb):
    """Extract relaxed-scan step `idx`'s geometry onto template_pdb's topology.

    Reads from scan_trj.xyz (the Ase scan's full trajectory) when present;
    older runs without it fall back to the per-step step{idx:02d}_r*.xyz file
    run_ase_uma_scan always writes.
    """
    from ase.io import read as ase_read, write as ase_write
    trj_path = os.path.join(scan_dir, "scan_trj.xyz")
    if os.path.exists(trj_path):
        frame = ase_read(trj_path, index=idx)
    else:
        step_matches = glob.glob(os.path.join(scan_dir, f"step{idx:02d}_r*.xyz"))
        if len(step_matches) != 1:
            raise FileNotFoundError(
                f"expected exactly 1 step{idx:02d}_r*.xyz in {scan_dir}, "
                f"found {len(step_matches)}")
        frame = ase_read(step_matches[0])
    template = ase_read(template_pdb)
    template.set_positions(frame.get_positions())
    ase_write(output_pdb, template)
    return output_pdb


def run_ase_uma_neb(predictor, output_dir, initial_structure, final_structure,
                    frozen_atoms, charge, mult, output_structure,
                    n_images=8, fmax=0.02, max_steps=1000, climb=True, tethers=None):
    """Climbing-image NEB between two endpoints with a preloaded UMA predictor.

    initial_structure (reactant) and final_structure (product) must share an
    identical atom ordering. The highest-energy image is written to
    output_structure as a TS guess. Runs with cwd=output_dir.

    tethers : optional harmonic point tethers on every image (see
        _tether_constraints), so the band sits on the same restrained surface
        as the tethered endpoint opts
    """
    from ase.io import read, write
    from ase.constraints import FixAtoms
    from ase.mep import NEB, NEBTools
    from ase.optimize import FIRE
    from fairchem.core import FAIRChemCalculator

    prev_cwd = os.getcwd()
    os.chdir(output_dir)
    try:
        initial = read(initial_structure)
        final = read(final_structure)
        if len(initial) != len(final):
            raise ValueError(
                f"endpoint atom counts differ ({len(initial)} vs {len(final)}); "
                "NEB endpoints must share an identical atom ordering")

        # one image per endpoint plus n_images movers seeded as reactant copies
        images = [initial] + [initial.copy() for _ in range(n_images)] + [final]
        for atoms in images:
            _prime_atoms(atoms, charge, mult)
            atoms.set_constraint([FixAtoms(indices=list(frozen_atoms))]
                                 + _tether_constraints(tethers))
            atoms.calc = FAIRChemCalculator(predictor, task_name="omol")

        neb = NEB(images, climb=False, allow_shared_calculator=True)
        neb.interpolate(method="idpp")
        _write_plain_xyz("neb_idpp_path.xyz", images)

        opt = FIRE(neb, trajectory="neb.traj", logfile="neb.log")
        opt.attach(lambda: _write_plain_xyz("neb_live_path.xyz", images), interval=1)
        converged = opt.run(fmax=fmax, steps=max_steps)
        status = f"no-climb converged={converged} steps={opt.nsteps}"

        if climb:
            neb.climb = True
            opt = FIRE(neb, trajectory="neb.traj", logfile="neb_ci.log",
                       append_trajectory=True)
            opt.attach(lambda: _write_plain_xyz("neb_live_path.xyz", images), interval=1)
            converged = opt.run(fmax=fmax, steps=max_steps)
            status += f"; climb converged={converged} steps={opt.nsteps}"
        print(f"[neb] {status} (fmax {fmax})", flush=True)

        energies = [image.get_potential_energy() for image in images]
        e0 = energies[0]
        for i, e in enumerate(energies):
            print(f"[neb] image {i:2d}  E = {e:.6f} eV  (rel {e - e0:+.6f} eV)",
                  flush=True)

        _write_plain_xyz("neb_final_path.xyz", images)
        with open("neb_summary.dat", "w") as f:
            f.write(f"# {status} (fmax {fmax})\n")
            f.write("# image   energy(eV)   energy_rel(eV)\n")
            for i, e in enumerate(energies):
                f.write(f"{i:6d}  {e:16.8f}  {e - e0:16.8f}\n")

        nt = NEBTools(images)
        ef, de = nt.get_barrier()
        print(f"[neb] Forward barrier: {ef:.4f} eV, dE (final-initial): "
              f"{de:.4f} eV", flush=True)
        nt.plot_band().savefig("neb_band.png")

        # write the highest-energy image (TS guess) back into the reactant PDB
        ts_index = max(range(len(energies)), key=lambda i: energies[i])
        template = read(initial_structure)
        template.set_positions(images[ts_index].get_positions())
        write(output_structure, template)
        print(f"[neb] TS guess = image {ts_index} written to {output_structure}",
              flush=True)
    finally:
        os.chdir(prev_cwd)


# ---------------------------------------------------------------------------
# Reproducible records of the in-process Ase runs
#
# The write_ase_uma_* templates above are hand-maintained copies of the runners,
# and had drifted (UMA model/inference preset, step caps, Calpha tethers, extra
# outputs). write_ase_uma_record instead renders a standalone script that embeds
# the runner source itself (inspect.getsource) and calls it with the exact
# kwargs the driver passed, so re-running UMA_*.py in a stage dir repeats the
# stage as it ran. Later edits to utils.py don't change an already-written record.
# ---------------------------------------------------------------------------
_RECORD_KINDS = {
    # kind: (script, submit script, runner, helper functions it needs)
    "opt": ("UMA_Opt.py", "submit_uma_opt.sh", "run_ase_uma_opt", ()),
    "scan": ("UMA_Scan.py", "submit_uma_scan.sh", "run_ase_uma_scan",
             ("_set_bond_length",)),
    "neb": ("UMA_NEB.py", "submit_uma_neb.sh", "run_ase_uma_neb", ()),
}


def _plain(value):
    """Recursively cast numpy scalars/arrays to builtin types so repr() is a
    valid, exactly round-tripping Python literal."""
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_plain(v) for v in value)
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    return value


def write_ase_uma_record(kind, output_dir, device, job_name, model, inference_settings,
                         **run_kwargs):
    """Render UMA_{Opt,Scan,NEB}.py + its submit script into output_dir such that
    running the script reproduces the in-process run_ase_uma_<kind>(predictor,
    output_dir, **run_kwargs) call exactly.

    run_kwargs must be the same dict the driver hands the runner (including
    max_steps and tethers). FROZEN_ATOMS / CHARGE / MULT are top-level literals
    so read_uma_opt_params can recover them from UMA_Opt.py.
    """
    import inspect
    script_name, submit_name, runner, helpers = _RECORD_KINDS[kind]
    device, ase_device = _resolve_device(device)
    kw = _plain(dict(run_kwargs))
    kw["frozen_atoms"] = sorted(kw["frozen_atoms"]) if kw.get("frozen_atoms") else []
    frozen, charge, mult = kw.pop("frozen_atoms"), kw.pop("charge"), kw.pop("mult")
    if kw.get("tethers"):
        kw["tethers"] = [(i, k, list(p)) for i, k, p in kw["tethers"]]

    funcs = (load_uma_predictor, _prime_atoms, _write_plain_xyz, _tether_constraints,
             *(globals()[h] for h in helpers), globals()[runner])
    helper_src = "\n\n".join(inspect.getsource(f).rstrip() for f in funcs)
    kw_lines = "".join(f"    {k}={v!r},\n" for k, v in kw.items())

    script = f'''#!{UMA_PYTHON}
"""Record of the UMA {kind} run in this directory, written by DMC_Full_Run.py.

Re-running this script repeats the stage exactly as the driver ran it: the
runner below is a verbatim snapshot of utils.{runner} at write time, and every
argument (model, inference preset, step caps, tethers, atom indices, ...) is
spelled out in the settings block. Inputs are read from the working directory.
"""
import os

import numpy as np

_PDB_ARRAY_KEYS = {_PDB_ARRAY_KEYS!r}


{helper_src}


# ── run settings (0-based atom indices) ─────────────────────────────────
FROZEN_ATOMS = {frozen!r}
CHARGE = {charge!r}
MULT = {mult!r}
MODEL = {model!r}
INFERENCE_SETTINGS = {inference_settings!r}
DEVICE = {ase_device!r}                    # "cuda" (GPU node) or "cpu"
RUN_KWARGS = dict(
{kw_lines})


def main():
    predictor = load_uma_predictor(model=MODEL, device=DEVICE,
                                   inference_settings=INFERENCE_SETTINGS)
    {runner}(predictor, ".", frozen_atoms=FROZEN_ATOMS, charge=CHARGE, mult=MULT,
{" " * (len(runner) + 5)}**RUN_KWARGS)


if __name__ == "__main__":
    main()
'''
    with open(os.path.join(output_dir, script_name), "w") as f:
        f.write(script)

    if kind == "neb":
        first, extra = run_kwargs["initial_structure"], [run_kwargs["final_structure"]]
    else:
        first, extra = run_kwargs["input_structure"], None
    _render_uma_submit(output_dir, submit_name, device, job_name, first,
                       script_name, extra_inputs=extra)
    print(f"Wrote ASE UMA {device.upper()} {kind} record to {output_dir}")


# ---------------------------------------------------------------------------
# Orca + UMA — the same UMA potential as the Ase path above, but driven by
# ORCA's own 'ExtOpt Opt' / relaxed-Scan / NEB-TS machinery instead of ASE's.
# ORCA calls out to UMA_client.py (its 'ExtOpt' external-optimizer hook),
# which talks to a UMA_server.py background process over a socket. The driver
# starts that server once (start_uma_server) and every Orca-backed stage
# reuses it, mirroring how the Ase path loads its predictor once and reuses
# it across stages. Grounded in real precedent .inp files from this same
# pipeline's pre-migration runs:
#   .../5EJ5/final_workflow/DMC/6/ts1/scan_UMA/scan.inp   (plain ExtOpt scan)
#   .../5EJ5/cluster_distance_plus_tests/12/6/02_ts1/neb_orca/neb.inp (NEB-TS)
#
# UMA_WRAPPER_DIR/UMA_PYTHON/ORCA_PATH/ORCA_MODULE_LOAD are defined near the
# top of this file (right after the imports).
# ---------------------------------------------------------------------------

# scratch root convention carried over from the old submit_job.sh: one
# subdirectory per Orca call, named uniquely, nested under the SLURM job's own
# scratch dir so multiple stages in one driver run don't collide
_ORCA_SCRATCH_USER = "gbf4422"
_ORCA_STAGE_GLOBS = ("*.inp", "*.pdb", "*.xyz", "*.prms", "*.gbw", "*.hess")


def _available_cpus():
    """Cores actually available to this process, SLURM-aware.

    Prefers SLURM_CPUS_ON_NODE (set by SLURM to the allocation's core count on
    this node), then os.sched_getaffinity (respects cgroup CPU pinning), then
    falls back to os.cpu_count(). Used to size CPU-bound UMA/Orca work to the
    real allocation instead of a guessed constant — mismatched MPI rank counts
    (ORCA's %PAL NPROCS) can oversubscribe or fail outright.
    """
    slurm_cpus = os.environ.get("SLURM_CPUS_ON_NODE")
    if slurm_cpus:
        return int(slurm_cpus)
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


def start_uma_server(device, model=_UMA_MODEL, workers=None, startup_sleep=12,
                     log_dir=".", uma_python=UMA_PYTHON,
                     uma_wrapper_dir=UMA_WRAPPER_DIR):
    """Launch UMA_server.py as a background subprocess; returns (Popen, port).

    device : "cpu" or "gpu" (matches write_ase_uma_opt's convention). Meant to
    be started ONCE per driver run and reused by every Orca-backed stage —
    see stop_uma_server for the matching teardown.
    """
    device, ase_device = _resolve_device(device)
    port = 20000 + (os.getpid() % 20000)
    ncores = workers or _available_cpus()
    cmd = [uma_python, os.path.join(uma_wrapper_dir, "UMA_server.py"),
          "--device", ase_device, "--model", model,
          "--workers", str(ncores), "--ncores", str(ncores), "--port", str(port)]
    log_path = os.path.join(log_dir, "uma_server.log")
    log = open(log_path, "w")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    print(f"Starting UMA server (device={ase_device}, port={port}, "
         f"log={log_path}) ...", flush=True)
    time.sleep(startup_sleep)
    os.environ["UMA_PORT"] = str(port)
    return proc, port


def stop_uma_server(proc):
    """Terminate a UMA_server.py subprocess started by start_uma_server."""
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def _xyz_to_pdb(xyz_path, template_path, output_path, frame=-1):
    """Format an XYZ geometry as a PDB using template_path's topology.

    Same trick as the standalone convert_xyz_to_pdb.py already used for Orca
    NEB/opt outputs in earlier (pre-driver) runs of this pipeline, and the
    same trick run_ase_uma_opt uses to write its own *.final.pdb.
    """
    from ase.io import read, write
    geom = read(xyz_path, index=frame)
    template = read(template_path)
    if len(geom) != len(template):
        raise ValueError(f"atom count mismatch: {xyz_path} has {len(geom)} atoms "
                         f"but {template_path} has {len(template)}")
    template.set_positions(geom.get_positions())
    write(output_path, template)


def _write_opt_params_sidecar(output_dir, frozen_atoms, charge, mult,
                              script_name="ORCA_Opt_params.py"):
    """Record FROZEN_ATOMS/CHARGE/MULT the same way the Ase path's rendered
    UMA_Opt.py does, so read_uma_opt_params works regardless of which backend
    produced this opt stage.
    """
    with open(os.path.join(output_dir, script_name), "w") as f:
        f.write(f"FROZEN_ATOMS = {frozen_atoms!r}\n")
        f.write(f"CHARGE = {charge}\n")
        f.write(f"MULT = {mult}\n")


def _run_orca_job(output_dir, inp_file, orca_path=ORCA_PATH,
                  module_load_cmd=ORCA_MODULE_LOAD):
    """Block on `orca_path inp_file`, staged in a scratch dir under the
    current SLURM job's allocation (not a separate sbatch submission).

    Mirrors write_sbatch_script's own scratch-staging convention exactly
    (copy *.inp/*.pdb/*.xyz/*.prms/*.gbw/*.hess in, run, copy results back) —
    just executed inline instead of inside a queued job. Requires
    SLURM_JOB_ID to be set (i.e. this process is itself running inside a
    SLURM allocation, which DMC_Full_Run.py always is).

    Returns (out_path, scratch_dir) — scratch_dir is handed back so callers
    can record where the run actually happened (e.g. run_orca_uma_opt logs it
    into the ORCA_Opt_params.py sidecar) since /scratch isn't permanent and
    the path is otherwise lost once this function returns.
    """
    job_id = os.environ.get("SLURM_JOB_ID")
    if not job_id:
        raise RuntimeError("SLURM_JOB_ID not set — run_orca_uma_job must run "
                           "inside a SLURM allocation")
    scratch_dir = os.path.join("/scratch", _ORCA_SCRATCH_USER, job_id,
                               uuid.uuid4().hex[:8])
    os.makedirs(scratch_dir, exist_ok=True)

    for pattern in _ORCA_STAGE_GLOBS:
        for src in glob.glob(os.path.join(output_dir, pattern)):
            shutil.copy(src, scratch_dir)

    out_file = os.path.splitext(inp_file)[0] + ".out"
    # ORCA's own ExtOpt driver shells out to bare `mpirun` for its parallel
    # workers; that's only on PATH once a compatible MPI module is loaded. A
    # plain subprocess.run inherits this driver process's env with no module
    # load, so mpirun goes missing even though orca_path itself (an absolute
    # path) still runs fine — load the module in a real shell here, same as
    # write_sbatch_script's sbatch template.
    cmd = (f"{module_load_cmd} && {shlex.quote(orca_path)} "
          f"{shlex.quote(inp_file)}")
    # write straight to output_dir (not scratch_dir) — same as the standalone
    # sbatch template's `$ORCA_BIN dmc_opt.inp > $SLURM_SUBMIT_DIR/dmc_opt.out`.
    # This also means the log survives (and can be tailed live) even if Orca
    # exits non-zero and check=True raises below, instead of being stranded
    # in scratch with no copy-back ever running.
    out_path = os.path.join(output_dir, out_file)
    with open(out_path, "w") as f:
        subprocess.run(["bash", "-lc", cmd], cwd=scratch_dir, stdout=f,
                       stderr=subprocess.STDOUT, check=True)

    for pattern in _ORCA_STAGE_GLOBS + ("*.txt", "*.engrad", "*_trj.xyz"):
        for src in glob.glob(os.path.join(scratch_dir, pattern)):
            shutil.copy(src, output_dir)
    return out_path, scratch_dir


def write_orca_uma_opt(output_dir, frozen_atoms, charge, mult, input_structure,
                       output_structure, device, job_name, label,
                       nprocs=32, maxcore=3000, orca_path=ORCA_PATH,
                       uma_wrapper_dir=UMA_WRAPPER_DIR, uma_python=UMA_PYTHON,
                       orca_module_load=ORCA_MODULE_LOAD):
    """Render an Orca+UMA constrained opt (ORCA's native 'ExtOpt Opt' driving
    the same UMA potential the Ase path uses) + its SLURM submit script.

    label : short stage identifier used to name the .inp (e.g. "dmc" ->
        dmc_opt.inp, "int1" -> int1_opt.inp) so every stage's Orca job files
        are distinguishable at a glance instead of all sharing a generic name.

    Backend-agnostic contract matches write_ase_uma_opt: frozen_atoms/charge/
    mult/input_structure/output_structure mean the same thing regardless of
    backend, and downstream stages recover them via read_uma_opt_params no
    matter which backend produced this stage.
    """
    os.makedirs(output_dir, exist_ok=True)
    frozen_atoms = sorted(int(i) for i in frozen_atoms) if frozen_atoms else []
    device, ase_device = _resolve_device(device)

    inp_file = f"{label}_opt.inp"
    write_orca_input(output_path=output_dir, file_name=inp_file,
                     first_line="! ExtOpt L-Opt", using_uma=True,
                     constrained_atoms=frozen_atoms, charge=charge,
                     multiplicity=mult, input_filename=input_structure,
                     nprocs=nprocs, maxcore=maxcore,
                     uma_wrapper_dir=uma_wrapper_dir)
    _write_opt_params_sidecar(output_dir, frozen_atoms, charge, mult)
    write_sbatch_script(output_path=output_dir, inp_files=[inp_file],
                        filename=f"submit_{label}_opt.sh", job_name=job_name,
                        output=f"{job_name}.txt", ntasks=nprocs,
                        orca_path=orca_path,
                        modules_to_load=f"source ~/.bashrc \nulimit -s unlimited \n{orca_module_load}",
                        uma_job=True, uma_wrapper_dir=uma_wrapper_dir,
                        uma_python=uma_python, uma_device=ase_device,
                        uma_model=_UMA_MODEL)
    print(f"Wrote Orca+UMA {device.upper()} opt ({inp_file}) to {output_dir}")


def write_orca_uma_scan(output_dir, atom1, atom2, r_start, r_end, n_points,
                        frozen_atoms, charge, mult, input_structure,
                        output_structure, device, job_name, label,
                        atom3=None, atom4=None, r_start2=None, r_end2=None,
                        angle_atoms=None, angle_start=None, angle_end=None,
                        nprocs=32, maxcore=3000, orca_path=ORCA_PATH,
                        uma_wrapper_dir=UMA_WRAPPER_DIR, uma_python=UMA_PYTHON,
                        orca_module_load=ORCA_MODULE_LOAD):
    """Render an Orca+UMA relaxed bond-distance scan using ORCA's native Scan
    block, instead of Ase's custom FixInternals-based scan loop.

    label : short stage identifier used to name the .inp (e.g. "ts1" ->
        ts1_scan.inp), same convention as write_orca_uma_opt.

    atom3, atom4, r_start2, r_end2 : optional second bond scanned in lockstep
        with the primary one (the Orca equivalent of write_ase_uma_scan's
        atom3/atom4/r_start2/r_end2). All four must be given together.

    angle_atoms/angle_start/angle_end : optional secondary angle scanned in
    lockstep with the bond (e.g. driving the ts2 CO2 O-C-O angle toward
    linear, the angle_atoms/angle_end case in write_ase_uma_scan). Two
    simultaneous scan coordinates require ORCA's `simul_scan true` — without
    it ORCA treats multiple Scan lines as an independent 2D grid (n_points^2
    single-point evaluations) instead of one lockstep 1D scan.
    """
    os.makedirs(output_dir, exist_ok=True)
    frozen_atoms = sorted(int(i) for i in frozen_atoms) if frozen_atoms else []
    device, ase_device = _resolve_device(device)

    has_bond2 = atom3 is not None
    if has_bond2 and (atom4 is None or r_start2 is None or r_end2 is None):
        raise ValueError("atom3, atom4, r_start2, and r_end2 must all be "
                         "given together for a second scanned bond")

    geom_lines = [f"Scan B {atom1} {atom2} = {r_start}, {r_end}, {n_points} end"]
    if has_bond2:
        geom_lines.append(
            f"Scan B {atom3} {atom4} = {r_start2}, {r_end2}, {n_points} end")
    if angle_atoms is not None:
        if angle_start is None or angle_end is None:
            raise ValueError("angle_start and angle_end are required with angle_atoms")
        i, j, k = angle_atoms
        geom_lines.append(
            f"Scan A {i} {j} {k} = {angle_start}, {angle_end}, {n_points} end")
    if has_bond2 or angle_atoms is not None:
        geom_lines.append("simul_scan true")

    inp_file = f"{label}_scan.inp"
    write_orca_input(output_path=output_dir, file_name=inp_file,
                     first_line="! ExtOpt Opt", using_uma=True,
                     constrained_atoms=frozen_atoms,
                     add_geom_commands="\n\t".join(geom_lines),
                     charge=charge, multiplicity=mult,
                     input_filename=input_structure, nprocs=nprocs,
                     maxcore=maxcore, uma_wrapper_dir=uma_wrapper_dir)
    write_sbatch_script(output_path=output_dir, inp_files=[inp_file],
                        filename=f"submit_{label}_scan.sh", job_name=job_name,
                        output=f"{job_name}.txt", ntasks=nprocs,
                        orca_path=orca_path,
                        modules_to_load=f"source ~/.bashrc \nulimit -s unlimited \n{orca_module_load}",
                        uma_job=True, uma_wrapper_dir=uma_wrapper_dir,
                        uma_python=uma_python, uma_device=ase_device,
                        uma_model=_UMA_MODEL)
    print(f"Wrote Orca+UMA {device.upper()} scan ({inp_file}) to {output_dir}")


def write_orca_uma_neb(output_dir, initial_structure, final_structure,
                       frozen_atoms, charge, mult, output_structure, device,
                       job_name, label, nprocs=32, maxcore=3000,
                       orca_path=ORCA_PATH, uma_wrapper_dir=UMA_WRAPPER_DIR,
                       uma_python=UMA_PYTHON, orca_module_load=ORCA_MODULE_LOAD,
                       hybrid_hess_atoms=None, ts_mode_bond=None, recalc_hess=10,
                       ts_structure=None, neb_method="NEB-TS", n_images=None,
                       neb_maxiter=None):
    """Render an Orca+UMA climbing-image NEB (ORCA's native NEB-CI/NEB-TS)
    between two stationary points, using the same UMA potential the Ase NEB
    uses.

    label : short stage identifier used to name the .inp (e.g. "neb1" ->
        neb1_neb.inp), same convention as write_orca_uma_opt.

    initial_structure (reactant) and final_structure (product) must already
    live in output_dir with identical atom ordering, exactly like
    write_ase_uma_neb requires. Matches the real precedent at
    .../cluster_distance_plus_tests/12/6/02_ts1/neb_orca/neb.inp.

    n_images : number of intermediate/moving images (excludes the two
        endpoints), written as NImages in the %NEB block — same semantics as
        the Ase NEB's n_images. None leaves ORCA's own default in place.
    neb_maxiter : iteration cap for the NEB band, written as Maxiter in the
        %NEB block. None leaves ORCA's own default in place.

    neb_method : "NEB-TS" (default) or "NEB-CI". NEB-TS runs the
        climbing-image band to convergence and then, if a barrier is found,
        follows up with a real TS optimization from the CI image (writes
        <label>_neb_NEB-TS_converged.xyz on top of the usual
        <label>_neb_NEB-CI_converged.xyz). NEB-CI stops after the
        climbing-image band — cheaper, but the highest-energy image is only
        a TS guess, never Hessian-refined.
    hybrid_hess_atoms : atoms to include in the NEB's partial Hessian, each
        given as a single int or an (start, end) tuple for a contiguous
        range — e.g. [387, (605, 659)] for Mg plus the INI intermediate /
        substrate span. Matches the manually-built precedent at
        .../5EJ5/distance_sensitivity/04/6/02_ts1/neb/neb1_neb.inp.
    ts_mode_bond : (atom_i, atom_j) bond fed to TS_Mode — the same bond
        scanned to build this NEB's two endpoints.
    recalc_hess : Recalc_Hess step interval; only emitted when
        hybrid_hess_atoms is given.
    ts_structure : optional PDB (already living in output_dir, same atom
        ordering as initial_structure/final_structure) fed to NEB-TS as an
        explicit initial guess for the TS image (TS_PDBFile), instead of
        letting NEB-TS interpolate one from the two endpoints alone — e.g.
        the highest-energy frame from a reverse scan across the same barrier.
    """
    if neb_method not in ("NEB-CI", "NEB-TS"):
        raise ValueError(f"neb_method must be 'NEB-CI' or 'NEB-TS', got {neb_method!r}")
    os.makedirs(output_dir, exist_ok=True)
    frozen_atoms = sorted(int(i) for i in frozen_atoms) if frozen_atoms else []
    device, ase_device = _resolve_device(device)

    content = f"""! ExtOpt {neb_method}
%method
    ProgExt "{uma_wrapper_dir}/UMA_client.py"
    Ext_Params "--solvent none --ensure-hostfile"
end
% PAL NPROCS {nprocs} end
% Maxcore {maxcore}
"""
    content += f"* pdbfile {charge} {mult} {initial_structure}\n"
    content +=f"""
% NEB
    Product_PDBFile "{final_structure}"
"""
    if ts_structure:
        content += f'    TS_PDBFile "{ts_structure}"\n'
    if n_images is not None:
        content += f"    NImages {n_images}\n"
    if neb_maxiter is not None:
        content += f"    Maxiter {neb_maxiter}\n"
    content += "END\n"
    # freeze the fixed shell as an ORCA fragment (fragment 2) rather than a per-atom
    # Cartesian constraint list — see _fragment_freeze_blocks
    frag_block, fixfrags_line = _fragment_freeze_blocks(
        frozen_atoms, os.path.join(output_dir, initial_structure))
    geom_lines = []
    if fixfrags_line:
        geom_lines.append(fixfrags_line)
    if hybrid_hess_atoms:
        tokens = [f"{a[0]}:{a[1]}" if isinstance(a, tuple) else str(a)
                 for a in hybrid_hess_atoms]
        geom_lines.append(f"\tHybrid_Hess {{{' '.join(tokens)}}} end")
    if ts_mode_bond:
        i, j = ts_mode_bond
        geom_lines.append(f"\tTS_Mode {{B {i} {j}}} end")
    if hybrid_hess_atoms:
        geom_lines.append(f"\tRecalc_Hess {recalc_hess}")
    content += frag_block
    if geom_lines:
        content += "% Geom\n" + "\n".join(geom_lines) + "\nEND\n"

    inp_file = f"{label}_neb.inp"
    with open(os.path.join(output_dir, inp_file), "w") as f:
        f.write(content)

    write_sbatch_script(output_path=output_dir, inp_files=[inp_file],
                        filename=f"submit_{label}_neb.sh", job_name=job_name,
                        output=f"{job_name}.txt", ntasks=nprocs,
                        orca_path=orca_path,
                        modules_to_load=f"source ~/.bashrc \nulimit -s unlimited \n{orca_module_load}",
                        uma_job=True, uma_wrapper_dir=uma_wrapper_dir,
                        uma_python=uma_python, uma_device=ase_device,
                        uma_model=_UMA_MODEL,
                        hostfile_watch_basenames=[f"{label}_neb"] if hybrid_hess_atoms else None)
    print(f"Wrote Orca+UMA {device.upper()} {neb_method} ({inp_file}) to {output_dir}")


def run_orca_uma_opt(_predictor, output_dir, frozen_atoms, charge, mult,
                     input_structure, output_structure, label,
                     nprocs=None, maxcore=None, orca_path=ORCA_PATH,
                     orca_module_load=ORCA_MODULE_LOAD):
    """Block on the rendered Orca+UMA opt job, then format its final geometry
    as output_structure. Runs with cwd left untouched (the actual Orca run
    happens in a scratch dir; input/output PDBs are read/written in
    output_dir). frozen_atoms/charge/mult/nprocs/maxcore are already baked
    into the rendered .inp (see write_orca_uma_opt) — accepted here only so
    the same run_kwargs dict can drive both the write_* and run_* calls, like
    the Ase runners. label must match the one passed to write_orca_uma_opt.
    orca_path/orca_module_load are actually used here (unlike nprocs/maxcore)
    since this is what actually launches the Orca subprocess.

    <label>_opt.xyz as the final-geometry output is confirmed by a real
    completed run: .../5EJ5/UMA/test_ORCA_w_UMA/opt_freq.inp (plain
    'ExtOpt Opt', no QMMM) produced opt_freq.xyz alongside
    '****ORCA TERMINATED NORMALLY****' in opt_freq.out.
    """
    inp_file = f"{label}_opt.inp"
    out_log, scratch_dir = _run_orca_job(output_dir, inp_file,
                                         orca_path=orca_path,
                                         module_load_cmd=orca_module_load)
    params_sidecar = os.path.join(output_dir, "ORCA_Opt_params.py")
    if os.path.exists(params_sidecar):
        with open(params_sidecar, "a") as f:
            f.write(f"SCRATCH_DIR = {scratch_dir!r}\n")
    xyz_path = os.path.join(output_dir, f"{label}_opt.xyz")
    if not os.path.exists(xyz_path):
        raise FileNotFoundError(
            f"{xyz_path} not found after Orca run — check {out_log} for errors")
    _xyz_to_pdb(xyz_path, os.path.join(output_dir, input_structure),
               os.path.join(output_dir, output_structure))
    print(f"[orca opt] wrote {output_structure}", flush=True)


def run_orca_uma_scan(_predictor, output_dir, atom1, atom2, r_start, r_end,
                      n_points, frozen_atoms, charge, mult, input_structure,
                      output_structure, label, atom3=None, atom4=None,
                      r_start2=None, r_end2=None, angle_atoms=None,
                      angle_start=None, angle_end=None,
                      nprocs=None, maxcore=None, orca_path=ORCA_PATH,
                      orca_module_load=ORCA_MODULE_LOAD):
    """Block on the rendered Orca+UMA scan job, then format its final
    geometry as output_structure. See run_orca_uma_opt for the shared
    run_kwargs contract; label must match write_orca_uma_scan's.
    """
    inp_file = f"{label}_scan.inp"
    out_log, _scratch_dir = _run_orca_job(output_dir, inp_file,
                                          orca_path=orca_path,
                                          module_load_cmd=orca_module_load)
    xyz_path = os.path.join(output_dir, f"{label}_scan.xyz")
    if not os.path.exists(xyz_path):
        raise FileNotFoundError(
            f"{xyz_path} not found after Orca run — check {out_log} for errors")
    _xyz_to_pdb(xyz_path, os.path.join(output_dir, input_structure),
               os.path.join(output_dir, output_structure))
    print(f"[orca scan] wrote {output_structure}", flush=True)


def run_orca_uma_neb(_predictor, output_dir, initial_structure, final_structure,
                     frozen_atoms, charge, mult, output_structure, label,
                     nprocs=None, maxcore=None, orca_path=ORCA_PATH,
                     orca_module_load=ORCA_MODULE_LOAD, neb_method="NEB-TS"):
    """Block on the rendered Orca+UMA NEB-CI/NEB-TS job, then format the
    converged geometry as output_structure. See run_orca_uma_opt for the
    shared run_kwargs contract; label and neb_method must match
    write_orca_uma_neb's.

    neb_method="NEB-TS" prefers <label>_neb_NEB-TS_converged.xyz (the
    Hessian-refined TS) when Orca found a barrier and ran that follow-up
    step; otherwise (or when neb_method="NEB-CI") it falls back to the
    climbing-image band's own <label>_neb_NEB-CI_converged.xyz.
    """
    inp_file = f"{label}_neb.inp"
    out_log, _scratch_dir = _run_orca_job(output_dir, inp_file,
                                          orca_path=orca_path,
                                          module_load_cmd=orca_module_load)
    ts_xyz = os.path.join(output_dir, f"{label}_neb_NEB-TS_converged.xyz")
    ci_xyz = os.path.join(output_dir, f"{label}_neb_NEB-CI_converged.xyz")
    if neb_method == "NEB-TS" and os.path.exists(ts_xyz):
        converged_xyz = ts_xyz
    elif os.path.exists(ci_xyz):
        converged_xyz = ci_xyz
    else:
        raise FileNotFoundError(
            f"neither {ts_xyz} nor {ci_xyz} found after Orca NEB run — "
            f"check {out_log} for errors")
    _xyz_to_pdb(converged_xyz, os.path.join(output_dir, initial_structure),
               os.path.join(output_dir, output_structure))
    print(f"[orca neb] TS guess written to {output_structure} "
          f"(from {os.path.basename(converged_xyz)})", flush=True)


def write_resids_to_csv(output_path,file_name,QM_residue_list,active_residue_list):
    
    output_file = output_path + file_name
    # Write to the CSV
    if not os.path.exists(output_path):
        print(f"Directory '{output_path}' does not exist. Creating it...")
        os.makedirs(output_path)
    with open(output_file, mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['QM RESIDUES'] + QM_residue_list)  # Write first list with label
        writer.writerow(['ACTIVE RESIDUES'] + active_residue_list)  # Write second list with label

    print(f"Data written to {output_file}")

def read_resids_from_csv(file_path):
    unique_lists = []
    
    # Read the CSV file
    with open(file_path, 'r') as csv_file:
        reader = csv.reader(csv_file)
        
        # Process each row, omitting the first column and ensuring uniqueness
        for row in reader:
            unique_lists.append(list(set(row[1:])))  # Skip the first column and ensure uniqueness

    QM_resids = unique_lists[0]
    QM_resids = [int(i) for i in QM_resids]
    
    active_resids = unique_lists[1]
    active_resids = [int(i) for i in active_resids]
    return QM_resids, active_resids

def extract_QM_input_info(filename,return_fixed=False):
    with open(filename, 'r') as file:
        lines = file.readlines()
    fixed_atoms = None  
    for line in lines:
        if 'QMAtoms' in line:
            QM_atoms = re.search(r'\{(.*?)\}', line).group(1)
        if 'ActiveAtoms' in line:
            Active_atoms = re.search(r'\{(.*?)\}', line).group(1)
        if 'OptRegion_FixedAtoms' in line:
            fixed_atoms = re.search(r'\{(.*?)\}', line).group(1)    
        if 'pdbfile' in line:
            charge = re.search(r'(-?\d+)', line).group(1)    
    
    if fixed_atoms is not None and return_fixed == True:
        return QM_atoms, Active_atoms, fixed_atoms, charge
    else:
        return QM_atoms, Active_atoms, charge
            

def extract_fixed_atoms(filename):
    with open(filename, 'r') as file:
        lines = file.readlines()

    capturing = False
    numbers = []

    for line in lines:
        if "Fixed atoms used in optimizer" in line:
            capturing = True
            numbers.extend(re.findall(r'\d+', line))  # Extract all numbers in the line
        elif "Constrain bonds and angle of MM waters" in line:
            capturing = False
            break
        elif capturing:
            numbers.extend(re.findall(r'\d+', line))  # Extract all numbers in the line

    return list(map(int, numbers)) if numbers else None

def write_scan_script(QM_atoms_str,active_atoms_str,fixed_atoms_str,total_QM_charge,scan_string,output_path):
    # Define the input and output file paths
    input_file = "scripts/template_scan_script.inp"    
    # Open the input file and read its contents
    with open(input_file, 'r') as file:
        content = file.read()
    
    # Replace the {} placeholders with the variable values
    content = content.replace("{}", "{" + QM_atoms_str + "}" , 1)  # First occurrence
    content = content.replace("{}", "{" + active_atoms_str + "}", 1)  # Second occurrence
    content = content.replace("{}", "{" + fixed_atoms_str + "}", 1)  # Third occurrence
    
    # add the scan line
    content = content.replace("Scan B", scan_string, 1)  # Third occurrence


    # Add the custom line to the end
    custom_line = "*pdbfile " + str(total_QM_charge) +" 1 opt.pdb\n"
    content += custom_line
    
    # Write the modified content to the output file
    file_name = "scan.inp"
    output_file = output_path + file_name
    # Check if the directory exists
    if not os.path.exists(output_path):
        print(f"Directory '{output_path}' does not exist. Creating it...")
        os.makedirs(output_path)
    with open(output_file, 'w') as file:
        file.write(content)
    print(f"Complex QM/MM File processed and saved as {output_file}")

    
def find_bonded_atoms(universe, atom_index):
    """
    Find all atoms recursively bonded to the given atom index.
    
    Parameters:
    universe (MDAnalysis.Universe): The molecular system.
    atom_index (int): The index of the starting atom.
    
    Returns:
    set: A set of atom indices that are bonded to the given atom.
    """
    bonded_atoms = set()
    to_explore = {atom_index}
    
    while to_explore:
        current_atom = to_explore.pop()
        if current_atom in bonded_atoms:
            continue
        bonded_atoms.add(current_atom)
        neighbors = set(
            atom.index for bond in universe.bonds if current_atom in (bond[0].index, bond[1].index) 
            for atom in bond if atom.index != current_atom
        )
        to_explore.update(neighbors - bonded_atoms)
    
    return bonded_atoms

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
        ["bash", "/projects/p30041/gbf4422/Generate_QMMM_Geometries/scripts/format_MD.sh", md_directory],
        capture_output=True,
        text=True
    )
    if result.returncode != 0:
        print("Error: Cpptraj Script failed.")
        print(result.stderr)  # Print the error output
        print(result.stdout)
    else:
        print('tleap for MD processing was successful')
        #print(result.stdout)  # Print the normal output


def _unit(v):
    n = np.linalg.norm(v)
    if n < 1e-8:
        return v
    return v / n

def _sp2_cap_position(center, neigh1, neigh2, bond_length):
    '''
    Place the third substituent of an sp2 (trigonal planar) center.
    For a planar center the three unit bond vectors sum to zero, so the
    missing direction is the negated sum of the two existing neighbor
    directions. Returns the coordinate at bond_length along that direction.
    '''
    v1 = _unit(neigh1 - center)
    v2 = _unit(neigh2 - center)
    direction = -(v1 + v2)
    norm = np.linalg.norm(direction)
    if norm < 1e-6:
        # neighbors are ~antiparallel; pick any in-plane perpendicular to v1
        ref = np.array([1.0, 0.0, 0.0]) if abs(v1[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        direction = _unit(np.cross(v1, ref))
    else:
        direction = direction / norm
    return center + direction * bond_length

def expand_for_terminal_prolines(full_universe, selected_resids, verbose=True):
    '''
    Given the resids chosen for a cluster, pull in the residue preceding any
    proline that would sit at the N-terminus of a contiguous run. Proline's
    N-Ca bond is part of the pyrrolidine ring, so it cannot be the sp3 cut point
    (see add_backbone_terminal_caps); including resid-1 makes the proline interior
    so the cut lands on a normal residue instead.

    Returns a de-duplicated, sorted list of resids (the input plus any pulled-in
    predecessors). Predecessors that are themselves proline are handled by
    repeating the expansion until it stabilizes.
    '''
    resids = set(int(r) for r in selected_resids)

    # protein resids in the full frame — run detection considers only these so a
    # neighbouring water/cofactor resid can't merge into a protein run (matches the
    # driver's resid-based terminal-CA logic)
    protein_resids = set(int(r) for r in
                         full_universe.select_atoms("protein").residues.resids)

    def _first_of_each_protein_run(resid_set):
        # split selected PROTEIN resids into contiguous runs, return each run's first
        ordered = sorted(r for r in resid_set if r in protein_resids)
        firsts = []
        for prev, cur in zip([None] + ordered, ordered):
            if prev is None or cur != prev + 1:
                firsts.append(cur)
        return firsts

    # look up a resid's resname in the full frame (protein residue)
    def _resname(resid):
        sel = full_universe.select_atoms(f"protein and resid {resid}")
        return sel.residues[0].resname if len(sel.residues) else None

    changed = True
    while changed:
        changed = False
        for first in _first_of_each_protein_run(resids):
            if _resname(first) != 'PRO':
                continue
            prev = first - 1
            if prev in resids:
                continue
            if _resname(prev) is None:
                if verbose:
                    print(f"WARN: N-terminal PRO {first} has no preceding protein "
                          f"residue in the frame; ring cut cannot be avoided")
                continue
            resids.add(prev)
            changed = True
            if verbose:
                print(f"Included residue {prev} to keep N-terminal PRO {first} "
                      f"interior (avoid cutting the proline ring)")

    return sorted(resids)

def add_backbone_terminal_caps(universe, cap_h_dist=1.09,
                               cap_name='HL', verbose=True):
    '''
    OBJECTIVE:
        Truncate the backbone at the terminal residues of each contiguous run of
        protein residues (consecutive resids within a chain) using the traditional
        HIMO cluster-model convention: cut only the sp3 single bond at the terminal
        residue's Ca and cap that Ca with a hydrogen placed along the original bond
        vector. Interior peptide bonds are left intact. Non-protein residues are
        ignored.

        For each run:
            N-terminal residue -> cut N-Ca. Remove the backbone N and its amide H,
                                  cap Ca with an H along the Ca->N vector. The
                                  residue keeps its own C=O (bonds to the next
                                  residue in the run).
            C-terminal residue -> cut Ca-C. Remove the carbonyl C and O, cap Ca
                                  with an H along the Ca->C vector. The residue
                                  keeps its N/H (bonds to the previous residue).
            isolated residue (run length 1) -> both cuts (Ca + sidechain only).

        Backbone removal is charge-neutral (a neutral N-H or C=O is swapped for a
        C-H). The cap is placed at cap_h_dist along the original bond direction and
        is intended to be relaxed by the subsequent optimization.

        Proline guard: proline's N-Ca bond is part of the pyrrolidine ring, so an
        N-terminal proline is NOT cut here (its N cap is skipped with a warning).
        The selection stage (expand_for_terminal_prolines) is expected to have
        pulled in the preceding residue so proline is no longer N-terminal.

    Returns a NEW MDAnalysis Universe with the dangling backbone atoms removed and
    the cap hydrogens inserted immediately after their parent residue's atoms. The
    input universe is left unmodified.
    '''
    protein = universe.select_atoms("protein")
    if len(protein) == 0:
        print("No protein residues found; returning a copy of the input.")
        return universe.copy()

    # order protein residues by chain then resid, then split into contiguous runs
    prot_residues = sorted(protein.residues, key=lambda r: (str(r.segid), int(r.resid)))
    runs = [[prot_residues[0]]]
    for prev, res in zip(prot_residues, prot_residues[1:]):
        same_chain = str(res.segid) == str(prev.segid)
        consecutive = int(res.resid) == int(prev.resid) + 1
        if same_chain and consecutive:
            runs[-1].append(res)
        else:
            runs.append([res])

    n_cap_resindexes = set(run[0].resindex for run in runs)   # N-terminal of each run
    c_cap_resindexes = set(run[-1].resindex for run in runs)  # C-terminal of each run

    def _named_atom(res, name):
        sel = res.atoms.select_atoms(f"name {name}")
        return sel[0] if len(sel) else None

    # {resindex: [(position, name), ...]} of cap hydrogens to insert and
    # {resindex: set(atom.index)} of dangling backbone atoms to drop
    new_hs = {}
    drop_indices = {}
    for res in universe.residues:
        caps = []
        drops = set()
        CA = _named_atom(res, 'CA')
        # N-terminal cut: remove backbone N (+amide H), cap Ca along Ca->N
        if res.resindex in n_cap_resindexes:
            N = _named_atom(res, 'N')
            if res.resname == 'PRO':
                if verbose:
                    print(f"WARN: resid {res.resid} is an N-terminal PRO; N-Ca is a "
                          f"ring bond, skipping N cut (include the previous residue "
                          f"at selection to avoid this)")
            elif N is None or CA is None:
                if verbose:
                    print(f"WARN: resid {res.resid} missing N/CA, skipping N cut")
            else:
                pos = CA.position + _unit(N.position - CA.position) * cap_h_dist
                caps.append((pos, cap_name))
                drops.add(N.index)
                amide_h = _named_atom(res, 'H') or _named_atom(res, 'HN')
                if amide_h is not None:
                    drops.add(amide_h.index)
        # C-terminal cut: remove carbonyl C and O, cap Ca along Ca->C
        if res.resindex in c_cap_resindexes:
            C = _named_atom(res, 'C')
            O = _named_atom(res, 'O')
            if C is None or CA is None:
                if verbose:
                    print(f"WARN: resid {res.resid} missing C/CA, skipping C cut")
            else:
                pos = CA.position + _unit(C.position - CA.position) * cap_h_dist
                caps.append((pos, cap_name))
                drops.add(C.index)
                if O is not None:
                    drops.add(O.index)
        if caps:
            new_hs[res.resindex] = caps
        if drops:
            drop_indices[res.resindex] = drops

    # ---- rebuild a universe with dangling atoms removed + caps inserted ----
    seg_list = list(universe.segments)
    seg_index_map = {s.segindex: i for i, s in enumerate(seg_list)}
    res_list = list(universe.residues)

    old_names = universe.atoms.names
    old_types = universe.atoms.types
    old_pos = universe.atoms.positions

    names, types, positions, atom_resindex = [], [], [], []
    for i, res in enumerate(res_list):
        drops = drop_indices.get(res.resindex, set())
        for atom in res.atoms:
            if atom.index in drops:
                continue
            names.append(old_names[atom.index])
            types.append(old_types[atom.index])
            positions.append(old_pos[atom.index])
            atom_resindex.append(i)
        for pos, name in new_hs.get(res.resindex, []):
            names.append(name)
            types.append('H')
            positions.append(pos)
            atom_resindex.append(i)

    residue_segindex = [seg_index_map[r.segment.segindex] for r in res_list]

    new_u = mda.Universe.empty(
        n_atoms=len(names),
        n_residues=len(res_list),
        n_segments=len(seg_list),
        atom_resindex=np.array(atom_resindex),
        residue_segindex=np.array(residue_segindex),
        trajectory=True,
    )
    new_u.add_TopologyAttr('name', names)
    new_u.add_TopologyAttr('type', types)
    new_u.add_TopologyAttr('element', list(types))
    new_u.add_TopologyAttr('resid', [r.resid for r in res_list])
    new_u.add_TopologyAttr('resname', [r.resname for r in res_list])
    new_u.add_TopologyAttr('segid', [s.segid for s in seg_list])
    new_u.atoms.positions = np.array(positions, dtype=np.float32)

    n_added = sum(len(v) for v in new_hs.values())
    if verbose:
        print(f"Added {n_added} capping hydrogens across {len(runs)} protein run(s).")
    return new_u
    
    
    
