import MDAnalysis as mda
import numpy as np
import os
import shutil
import csv
from utils import *
import warnings 

# Suppress warnings specific to MDAnalysis
warnings.filterwarnings("ignore", category=UserWarning, module="MDAnalysis")

# dictionary of charged protein residues with key being the Amber resname and the value being the net charge of that residue
residue_charge_dict = {'ARG':1,'LYS':1,'HIP':1,'ASP':-1,'GLU':-1,'MG':2}

donor_substrate = '6'

# input paths
head_dir = '/projects/p30041/gbf4422/5EJ5/TEST_WORKFLOW/'

# current substrates
all_dirs = ["5"]

# TODO calculate protein charge automatically (or read it in from leap.log file)
base_charge = -3 # INO base charge not counting R group     
intermediate = 'INO'

for curr_dir in all_dirs:
    # add the charge of the intermediate complex
    if donor_substrate in ['4','6','11','16']:
        additional_charge = -1
    else:
        additional_charge = 0

    residue_charge_dict[intermediate] = base_charge + additional_charge
    MM_charge =  base_charge + additional_charge

    # read in the system that you are about to model
    output_dir = head_dir + str(curr_dir) + '_' + str(curr_dir) + '/05_acc_sep/opt/'
    complex = mda.Universe(output_dir + 'qm_complex.pdb')

    QM_resids, active_resids = read_resids_from_csv(head_dir + str(curr_dir) + '_' + str(curr_dir) + '/08_int3/QM_2_Active_8/QM_2_and_8A_Active_residues.csv')

    QM_atoms = complex.select_atoms('resid ' + ' or resid '.join([str(i) for i in QM_resids]))
    QM_residues = set([i.residue for i in QM_atoms])
    active_atoms = complex.select_atoms('resid ' + ' or resid '.join([str(i) for i in active_resids]))
    active_residues = set([i.residue for i in active_atoms])
    QM_atoms_indexes = get_atoms_by_reslist(complex,QM_resids)
    active_atoms_indexes = get_atoms_by_reslist(complex,active_resids)
    QM_residues_resids = QM_resids
    active_residues_resids = active_resids

    # simplify lists to write to file
    QM_list = simplify_integer_list(QM_atoms_indexes)
    active_list = simplify_integer_list(active_atoms_indexes)

    # calculate the charge of our system
    total_QM_charge = 0
    # get charge of QM region 
    for residue in QM_residues:
        resname = residue.resname
        if resname in residue_charge_dict:
            total_QM_charge += residue_charge_dict[resname]

    write_QMMM_orca_script(QM_list,active_list,total_QM_charge,output_dir)
    shutil.copy('scripts/template_orca_job_expanse.sh', output_dir + 'orca_job_expanse.sh')


