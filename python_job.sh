#!/bin/bash
#SBATCH -A p30041  
#SBATCH -p short
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --mem-per-cpu=4G
#SBATCH -t 00:10:00
#SBATCH --job-name="py"
#SBATCH --output=prep.txt

source ~/.bashrc
conda activate /home/gbf4422/Downloads/miniconda3/envs/jupyter-md-env

#python prepare_ts1_from_DMC.py
#python prepare_int1_from_ts1.py
python protonate_int1.py
#python prepare_ts2_from_int1.py
#python prepare_int2_from_int1.py

#python prepare_ts3_from_AMC.py
#python prepare_int3_from_ts3.py
#python prepare_ts4_from_int3.py
#python prepare_int4_from_ts4.py
