#!/bin/bash

source ~/.bashrc
conda activate /home/gbf4422/Downloads/miniconda3/envs/jupyter-md-env
# Get the current directory
current_dir=$(pwd)
charge=$1
exec_dir=$2
new_dir=$3

cd $exec_dir
pwd


pdb4amber -i ING.pdb -o ING_amber.pdb 
antechamber -i ING_amber.pdb -o ING.mol2 -fi pdb -fo mol2 -c bcc -pf yes -nc $charge -at gaff2 -j 5
parmchk2 -i ING.mol2 -f mol2 -o ING.frcmod -s 2 

tleap -f /projects/p30041/gbf4422/Generate_QMMM_Geometries/scripts/tleap_ING_script.in

/projects/p30041/gbf4422/packages/orca_6_0_1/orca_6_0_1/orca_mm -convff -AMBER qm_complex.prmtop

mkdir $new_dir
cp *ORCAFF* $new_dir
cp qm_complex.pdb $new_dir


