import MDAnalysis as mda
import numpy as np
import shutil
import os
from utils import *
import warnings

# Suppress warnings specific to MDAnalysis
warnings.filterwarnings("ignore", category=UserWarning, module="MDAnalysis")


# load the Int1 receptor and set up the ts2 (C-C bond-breaking / CO2 release)
# relaxed scan as an ASE + UMA job -- the same scan pattern as script 04.
head_dir = '/projects/p30041/gbf4422/5EJ5/cluster_distance_plus_tests/07/'
c_c_end_distance = 3.5 # angstroms
step_size = 0.1 # angstroms
protonated = False
input_file = "int1.final.pdb"

# INPUTS TO SET
UMA_DEVICE = "gpu"      # run the UMA scan on "cpu" or "gpu"

if protonated:
    input_end_dir = "int1H/"
    output_end_dir = "ts2H/scan/"
    intermediate = "ING"
else:
    input_end_dir = "int1/"
    output_end_dir = "ts2/scan/"
    intermediate = "INI"

donor_substrates = [str(i) for i in [6]]
for donor_substrate in donor_substrates:

    rxn_dir =  f"{head_dir}{donor_substrate}/"
    input_dir = f"{rxn_dir}{input_end_dir}"
    output_dir = f"{rxn_dir}{output_end_dir}"

    # Check if the directory exists
    if not os.path.exists(output_dir):
        print(f"Directory '{output_dir}' does not exist. Creating it...")
        os.makedirs(output_dir)

    # the Int1 ASE+UMA opt writes a well-formed opt.final.pdb (correct topology +
    # optimized coordinates), so use it directly -- no ORCA opt.pdb rebuild needed
    int1_file = f"{input_dir}{input_file}"
    print(f"Using {int1_file} for Int1")
    int1_u = mda.Universe(int1_file)

    # determine primary INI intermediate
    INI_residues = int1_u.select_atoms("resname " + intermediate).residues
    INI_resnum = INI_residues[0].resnum
    ini_u = int1_u.select_atoms(f"resnum {INI_resnum}")
    ini_indexes = get_ini_indexes(ini_u)

    # C2 is the carbon of the ketone group of the donor atom
    c2_donor_index = ini_indexes['C2']
    c2_index = ini_u[c2_donor_index].index
    c2_position = ini_u[c2_donor_index].position

    # C3 is the carbon of the leaving CO2
    c3_donor_index = ini_indexes['C3']
    c3_index = ini_u[c3_donor_index].index
    c3_position = ini_u[c3_donor_index].position

    # the two CO2 oxygens -- as C3 leaves, the carboxylate O-C3-O angle should
    # open up to a linear 180 deg (free CO2). Drive it in step with the C2-C3
    # scan so it is linear by the time the bond reaches c_c_end_distance.
    o1_co2_index = ini_u[ini_indexes['CO2_0']].index
    o2_co2_index = ini_u[ini_indexes['CO2_1']].index
    co2_angle_atoms = (o1_co2_index, c3_index, o2_co2_index)  # C3 is the vertex

    # set up scan parameters
    c_c_distance = round(np.linalg.norm(c2_position - c3_position),3)
    num_steps = int(abs(c_c_distance - c_c_end_distance) / step_size) + 1

    # reuse the exact frozen atoms + charge/mult from the Int1 opt's UMA_Opt.py
    opt_params = read_uma_opt_params(input_dir)
    fixed_atoms = opt_params["frozen_atoms"]
    charge, mult = opt_params["charge"], opt_params["mult"]

    # bring the optimized geometry into the scan directory; ASE reads it directly
    shutil.copy(int1_file, os.path.join(output_dir, input_file))

    if protonated:
        job_name = f"ts2H-{donor_substrate}"
    else:
        job_name = f"ts2-{donor_substrate}"

    # write the ASE + UMA relaxed scan (CPU or GPU per UMA_DEVICE), driving the
    # CO2 O-C3-O angle toward linear (180 deg) by the time the C2-C3 bond reaches
    # c_c_end_distance (3.5 Ang). ASE can't hold a planar angle, so write_ase_uma_scan
    # caps the driven target at angle_max (~170 deg; nearer 180 the FixInternals
    # angle constraint fails to converge as the atoms approach collinear).
    write_ase_uma_scan(output_dir=output_dir,
                       atom1=c2_index,
                       atom2=c3_index,
                       r_start=c_c_distance,
                       r_end=c_c_end_distance,
                       n_points=num_steps,
                       frozen_atoms=fixed_atoms,
                       charge=charge,
                       mult=mult,
                       input_structure=input_file,
                       output_structure="scan.final.pdb",
                       device=UMA_DEVICE,
                       job_name=job_name,
                       angle_atoms=co2_angle_atoms,
                       angle_end=180.0,
                       angle_target_dist=c_c_end_distance)

print("All done!")
