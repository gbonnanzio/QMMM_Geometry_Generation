#!/bin/bash
#SBATCH -A b1039  
#SBATCH -p buyin
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --mem-per-cpu=4G
#SBATCH -t 00:30:00
#SBATCH --job-name="AMC-R3"
#SBATCH --output=slurm_outputs/%j_%x.out

source ~/.bashrc
conda activate /home/gbf4422/Downloads/miniconda3/envs/jupyter-md-env

#python 01_generate_DMC_for_MD.py
python 02_get_active_DMC_residues.py

#python 03_prepare_DMC_from_MD.py
#python 04_prepare_ts1_from_DMC.py
#python 05_prepare_int1_from_ts1.py
#python 06_prepare_ts2_from_int1.py
#python 07_prepare_int2_from_ts2.py
#python 08_protonate_int2.py
#python 09_prepare_neb_for_ts1.py
#python 10_prepare_neb_for_ts2.py 

#python 11_generate_hetero_AMC_for_MD.py
#python 12_get_active_AMC_residues.py

#python 13_prepare_AMC_from_MD.py
#python 14_prepare_ts3_from_AMC.py
#python 15_prepare_int3_from_ts3.py
#python 16_prepare_ts4_from_int3.py

