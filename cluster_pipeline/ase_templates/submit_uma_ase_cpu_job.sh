#!/bin/bash
#SBATCH --partition=short
#SBATCH --account=p30041
#SBATCH --nodes=1
#SBATCH --ntasks=32
#SBATCH --mem-per-cpu=2G
#SBATCH --time=4:00:00
#SBATCH --job-name=__JOB_NAME__
#SBATCH --output=opt.txt

source ~/.bashrc
ulimit -s unlimited

UMA_PYTHON=/projects/p30041/gbf4422/envs/uma-env/bin/python3

# create scratch directory for tmp files and copy necessary files to it
SCRATCH=/scratch/gbf4422/$SLURM_JOB_ID
echo $SCRATCH
mkdir -p $SCRATCH

PYSCRIPT=__PYTHON_SCRIPT__
cp $SLURM_SUBMIT_DIR/$PYSCRIPT $SCRATCH/
cp $SLURM_SUBMIT_DIR/__INPUT_STRUCTURE__ $SCRATCH/
cd $SCRATCH

# --- run the ASE + UMA job on CPU (single in-process model) ---
# pin torch/MKL to the cores SLURM allocated so it doesn't oversubscribe the node
export OMP_NUM_THREADS=${SLURM_NTASKS}
export MKL_NUM_THREADS=${SLURM_NTASKS}
$UMA_PYTHON $PYSCRIPT > $SLURM_SUBMIT_DIR/${PYSCRIPT%.py}.out

# copy results back to the submit directory
cp $SCRATCH/*.xyz $SLURM_SUBMIT_DIR/ 2>/dev/null
cp $SCRATCH/*.pdb $SLURM_SUBMIT_DIR/ 2>/dev/null
cp $SCRATCH/*.log $SLURM_SUBMIT_DIR/ 2>/dev/null
cp $SCRATCH/*.dat $SLURM_SUBMIT_DIR/ 2>/dev/null
cp $SCRATCH/*.traj $SLURM_SUBMIT_DIR/ 2>/dev/null
cp $SCRATCH/*.png $SLURM_SUBMIT_DIR/ 2>/dev/null
