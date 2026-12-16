import MDAnalysis as mda
import warnings
import csv
from utils import *

# Suppress warnings specific to MDAnalysis
warnings.filterwarnings("ignore", category=UserWarning, module="MDAnalysis")

# load receptor universe and extract the different parts of the protein int1 receptor
head_input_dir = '/projects/p30041/gbf4422/5EJ5/workflow_2/AMC/'
head_output_dir = '/projects/p30041/gbf4422/5EJ5/cluster_distance_plus_tests/07/'
active_residues_filepath = '/projects/p30041/gbf4422/Generate_QMMM_Geometries/5EJ5/AMC_r_7_active_residues.csv'
# read in active residues from csv
csv_data = {}
with open(active_residues_filepath, newline="") as f:
    for row in csv.reader(f):
        if row:
            csv_data[row[0]] = [int(x) for x in row[1:]]
active_resids = csv_data['ACTIVE RESIDUES']

# dictionary of charged protein residues with key being the Amber resname and the value being the net charge of that residue
residue_charge_dict = {'ARG':1,'LYS':1,'HIP':1,'ASP':-1,'GLU':-1,'MG':2,'TPP':-3}
acc_base_charge = -1 # acceptor base charge (all have CO2 group)     
ino_base_charge = -3 # with alkoxide protonated
substrate = 'ACC'
intermediate = 'INO'

# INPUTS TO SET
selection_distance = 7 # Angstroms, waters within this distance of substrate
UMA_DEVICE = "gpu"      # run the UMA optimization on "cpu" or "gpu"

# iterate over substrate to generate cluster models for UMA
donor_substrates = [str(i) for i in [6]]
acceptor_substrates = [str(i) for i in [6]]
substrates_to_skip = ['13','19']

for donor_substrate in donor_substrates:
    for acceptor_substrate in acceptor_substrates:
        # for homo-coupled pairs only 
        if donor_substrate != acceptor_substrate:
            continue
        if donor_substrate in substrates_to_skip or acceptor_substrate in substrates_to_skip:
            continue
        # set up inputs and outputs
        MD_dir = f"{head_input_dir}{donor_substrate}/{donor_substrate}_{acceptor_substrate}/MD/run/"
        output_dir = f"{head_output_dir}{donor_substrate}/AMC/"

        # read in trimmed complex from previous stage
        trimmed_complex = mda.Universe(f"{MD_dir}prod_min_energy_frame_trimmed.pdb")
        # add the charge of the intermediate complex
        if donor_substrate in ['4','6','11','16']:
            additional_charge = -1
        else:
            additional_charge = 0
        residue_charge_dict[intermediate] = ino_base_charge + additional_charge
        
        if acceptor_substrate in ['4','6','11','16']:
            additional_charge = -1
        else:
            additional_charge = 0
        residue_charge_dict[substrate] = acc_base_charge + additional_charge

        # get atom index of C2 from the susbtrate
        acc_u = trimmed_complex.select_atoms(f"resname {substrate}")
        acc_indices = get_substrate_aka_indexes(acc_u)
        C2_substrate_index = acc_indices['C2']
        C2_atom_index = acc_u.atoms[C2_substrate_index].index

        # we're only going to use the rpedefined "active_residues" but we will get waters by distance 
        cluster_residues, cluster_atoms_indexes = get_atoms_by_distance(trimmed_complex, distance=selection_distance, atom_id=C2_atom_index, additional_resids=active_resids)

        # calculate the charge of our system
        total_QM_charge = 0
        # get charge of QM region 
        for residue in cluster_residues:
            resname = residue.resname
            if resname in residue_charge_dict:
                total_QM_charge += residue_charge_dict[resname]

        # trim a universe to only include residues in cluster_residues
        cluster_universe = trimmed_complex.select_atoms("resid " + " ".join(str(res.resid) for res in cluster_residues))
        write_universe(f"{output_dir}initial_cluster.pdb", cluster_universe)
        edit_protein_files(f"{output_dir}initial_cluster.pdb",extra_resnames=[f"{intermediate}","MG"])
        cluster_universe = mda.Universe(f"{output_dir}initial_cluster.pdb")

        # protonate terminal nitrogens and carbonyls from our cluster
        protonated_universe = add_backbone_terminal_caps(universe=cluster_universe)
        write_universe(f"{output_dir}protonated_cluster.pdb", protonated_universe)
        edit_protein_files(f"{output_dir}protonated_cluster.pdb",extra_resnames=[f"{intermediate}","MG"])

        # read in protonated universe
        final_cluster_universe = mda.Universe(f"{output_dir}protonated_cluster.pdb")
        # identify terminal residues: those missing a covalently adjacent residue (resid-1 or resid+1) in the cluster
        resids_in_cluster = set(final_cluster_universe.select_atoms("protein").residues.resids)
        terminal_resids = [resid for resid in resids_in_cluster if (resid - 1) not in resids_in_cluster or (resid + 1) not in resids_in_cluster]

        # select alpha carbons (CA) of terminal residues only
        protein_CA_atoms = final_cluster_universe.select_atoms("protein and name CA and resid " + " ".join(str(r) for r in terminal_resids))
        # get atom indices of terminal CA atoms
        protein_CA_indices = [atom.index for atom in protein_CA_atoms]

        # constrained ASE + UMA optimization (replaces the ORCA ExtOpt/UMA opt);
        # runs as a standalone job on CPU or GPU per UMA_DEVICE, producing opt.final.pdb
        write_ase_uma_opt(output_dir=output_dir,
            frozen_atoms=protein_CA_indices,
            charge=total_QM_charge,
            mult=1,
            input_structure="protonated_cluster.pdb",
            output_structure="AMC.final.pdb",
            device=UMA_DEVICE,
            job_name=f'AMC-{acceptor_substrate}')

    
print("All done!")

