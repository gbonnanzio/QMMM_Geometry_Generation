#!/bin/bash

source ~/.bashrc
conda activate /home/gbf4422/Downloads/miniconda3/envs/jupyter-md-env
# Get the current directory
current_dir=$(pwd)
charge=$1
exec_dir=$2

cd $exec_dir
pwd

#pdb4amber -i ino.pdb -o INO_amber.pdb 
#antechamber -i INO_amber.pdb -o INO.mol2 -fi pdb -fo mol2 -c bcc -pf yes -nc $charge -at gaff2 -j 5
#parmchk2 -i INO.mol2 -f mol2 -o INO.frcmod -s 2 

pdb4amber -i receptor.pdb -o receptor_amber.pdb 


tleap -f ../../../tleap_connector.in

/projects/p30041/gbf4422/packages/orca_6_0_1/orca_6_0_1/orca_mm -convff -AMBER qm_complex.prmtop

mkdir ../opt/
cp *ORCAFF* ../opt/
cp qm_complex.pdb ../opt/


