#!/bin/bash

source ~/.bashrc
conda activate /home/gbf4422/Downloads/miniconda3/envs/jupyter-md-env
# Get the current directory
current_dir=$(pwd)
exec_dir=$1

cd $exec_dir
pwd

#pdb4amber -i TPP.pdb -o TPP_amber.pdb 
#antechamber -i TPP_amber.pdb -o TPP.mol2 -fi pdb -fo mol2 -c bcc -pf yes -nc -3 -at gaff2 -j 5
#parmchk2 -i TPP.mol2 -f mol2 -o TPP.frcmod -s 2 
#
pdb4amber -i complex.pdb -o complex_amber.pdb 

tleap -f /projects/p30041/gbf4422/Generate_QMMM_Geometries/scripts/tleap_apo_script.in

/projects/p30041/gbf4422/packages/orca_6_0_1/orca_6_0_1/orca_mm -convff -AMBER qm_complex.prmtop

mkdir ../sp/
cp *ORCAFF* ../sp/
cp qm_complex.pdb ../sp/


