import os
import MDAnalysis as mda
from utils import *
import warnings

# Suppress warnings specific to MDAnalysis
warnings.filterwarnings("ignore", category=UserWarning, module="MDAnalysis")

# Build Int1 (the C-C bond-formed intermediate) from the final frame of the ts1
# relaxed scan, then set up a stationary ASE + UMA optimization -- the same
# stationary-optimization pattern as script 03.

# INPUTS

UMA_DEVICE = "gpu"      # run the UMA optimization on "cpu" or "gpu"
head_dir = '/projects/p30041/gbf4422/5EJ5/cluster_distance_plus_tests/07/'

# substrate residue names
starting_intermediate = 'INO'
ending_intermediate = 'INH'

# iterate over susbtrates 
donor_substrates = [str(i) for i in [6]]
for donor_substrate in donor_substrates:
    working_dir = f"{head_dir}{donor_substrate}/"
    int2_dir = f"{working_dir}int2/"
    output_dir = f"{working_dir}int2H/"
    os.makedirs(output_dir, exist_ok=True)

    # the ts2 ASE+UMA scan writes a well-formed scan.final.pdb 
    scan_final_pdb = f"{int2_dir}int2.final.pdb"
    if not os.path.exists(scan_final_pdb):
        raise FileNotFoundError(f"{scan_final_pdb} not found — you need to run the int2 optimization first")
    
    # read in int1 pdb
    complex_u = mda.Universe(scan_final_pdb)
    ino_u = complex_u.select_atoms(f"resname {starting_intermediate}")
    receptor_u = complex_u.select_atoms(f"not (resname {starting_intermediate})")
    
    # get indexes of CO2
    ino_atom_indices = get_ino_indexes(ino_u)
    C1_index = ino_u.atoms[ino_atom_indices['C1']].index # carbanion
    C2_index = ino_u.atoms[ino_atom_indices['C2']].index # carbonyl
    O1_index = ino_u.atoms[ino_atom_indices['O1']].index # alkoxide
    C1_coords = complex_u.atoms[C1_index].position
    C2_coords = complex_u.atoms[C2_index].position
    O1_coords = complex_u.atoms[O1_index].position
    
    # guess the position of the hydrogen atom that we want to add
    vector_C1_to_C2 = C2_coords - C1_coords
    unit_vector = vector_C1_to_C2 / np.linalg.norm(vector_C1_to_C2)
    guess_H1_coords = O1_coords + unit_vector * bond_dists['O-H'] # C2 should be located 1.54 A away from C1

    # creat a new universe for H
    H_u = mda.Universe.empty(1,
                             n_residues=1,
                             trajectory=True) # necessary for adding coordinates
    H_count = np.count_nonzero(ino_u.atoms.types == 'H')
    H_u.add_TopologyAttr('name',['H'+str(H_count)])
    H_u.add_TopologyAttr('type', ['H'])
    # carry an explicit element too: mda.Merge keeps only the topology attributes
    # common to every merged universe, so without this the receptor/INO 'elements'
    # attribute is dropped and the written PDB has a blank element column. ASE then
    # guesses elements from atom names (OG->Oganesson, NH->Nihonium, ...), producing
    # atomic numbers that overflow UMA's element table and crash the run.
    H_u.add_TopologyAttr('element', ['H'])
    H_u.add_TopologyAttr('resname', [ending_intermediate])
    H_u.add_TopologyAttr('resid', [ino_u.resids[0]])
    H_u.atoms.positions = [guess_H1_coords]
    
    int2H_u = mda.Merge(ino_u.atoms,H_u.atoms)

    # rename the atoms in the residue
    for atom in int2H_u.atoms:
        atom.residue.resid = ino_u.resids[0]
        atom.residue.resname = ending_intermediate

    final_u = mda.Merge(receptor_u, int2H_u.atoms)
    write_universe(f"{output_dir}int2.initial.pdb", final_u)

    # identify terminal residues: those missing a covalently adjacent residue (resid-1 or resid+1) in the cluster
    resids_in_cluster = set(final_u.select_atoms("protein").residues.resids)
    terminal_resids = [resid for resid in resids_in_cluster if (resid - 1) not in resids_in_cluster or (resid + 1) not in resids_in_cluster]

    # select alpha carbons (CA) of terminal residues only
    protein_CA_atoms = final_u.select_atoms("protein and name CA and resid " + " ".join(str(r) for r in terminal_resids))
    # get atom indices of terminal CA atoms
    protein_CA_indices = [atom.index for atom in protein_CA_atoms]


    # charge/mult are order-independent, so reuse them straight from the DMC
    # stage's rendered UMA_Opt.py. The terminal-CA constraints, however, must be
    # recomputed above (protein_CA_indices) because mda.Merge reordered the atoms
    # relative to the DMC ordering that DMC's FROZEN_ATOMS were indexed against.
    opt_params = read_uma_opt_params(int2_dir)
    total_charge, multiplicity = opt_params["charge"]+1, opt_params["mult"]
    print(f"Charge {total_charge}, multiplicity {multiplicity}")

    # stationary ASE + UMA optimization of Int1 (CPU or GPU per UMA_DEVICE)
    write_ase_uma_opt(output_dir=output_dir,
        frozen_atoms=protein_CA_indices,
        charge=total_charge,
        mult=multiplicity,
        input_structure="int2.initial.pdb",
        output_structure="int2H.final.pdb",
        device=UMA_DEVICE,
        job_name=f'i2H-{donor_substrate}')

print("All done!")
