#!/bin/bash

source ~/.bashrc
conda activate /home/gbf4422/Downloads/miniconda3/envs/jupyter-md-env
# Get the current directory
current_dir=$(pwd)
exec_dir=$1
new_dir=$2

cd $exec_dir
pwd
 

pdb4amber -i complex.pdb -o complex_amber.pdb 

tleap -f /projects/p30041/gbf4422/Generate_QMMM_Geometries/scripts/tleap_apo_AMC_script.in

/projects/p30041/gbf4422/packages/orca_6_0_1/orca_6_0_1/orca_mm -convff -AMBER qm_complex.prmtop

mkdir $new_dir
cp *ORCAFF* $new_dir
cp qm_complex.pdb $new_dir


