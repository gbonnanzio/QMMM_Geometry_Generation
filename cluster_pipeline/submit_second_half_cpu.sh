#!/bin/bash
#SBATCH -A b1039  
#SBATCH -p buyin
#SBATCH -N 1
#SBATCH -n 16
#SBATCH --mem-per-cpu=3G
#SBATCH -t 1:00:00
#SBATCH --job-name="AMC-6"
#SBATCH --output=slurm_outputs/%x_%j.out

# Single-job driver for the full DMC pipeline (stages 03-10). Loads the UMA
# model once and runs every stage (prep + ASE/UMA calc) in-process; nothing is
# submitted or polled. Launch with:  sbatch run_pipeline.sh
#
# To run a subset or specific substrates, pass args through, e.g.:
#   sbatch run_pipeline.sh --stages 03,04
#   sbatch run_pipeline.sh --substrates 6

source ~/.bashrc
ulimit -s unlimited

export OMP_NUM_THREADS=${SLURM_NTASKS}
export MKL_NUM_THREADS=${SLURM_NTASKS}

PIPELINE_DIR=/projects/p30041/gbf4422/Generate_QMMM_Geometries/cluster_pipeline
UMA_PYTHON=/projects/p30041/gbf4422/envs/uma-env/bin/python3

cd "$PIPELINE_DIR"
"$UMA_PYTHON" Second_Half_Full_Run.py --device cpu "$@"
