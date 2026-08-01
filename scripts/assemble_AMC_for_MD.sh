#!/bin/bash

source ~/.bashrc
conda activate /home/gbf4422/Downloads/miniconda3/envs/jupyter-md-env
# Get the current directory
current_dir=$(pwd)
acc_charge=$1
ino_charge=$2
exec_dir=$3

cd $exec_dir
pwd

pdb4amber -i acc.pdb -o ACC_amber.pdb 
antechamber -i ACC_amber.pdb -o ACC.mol2 -fi pdb -fo mol2 -c bcc -pf yes -nc $acc_charge -at gaff2 -j 5
parmchk2 -i ACC.mol2 -f mol2 -o ACC.frcmod -s 2 
#
pdb4amber -i ino.pdb -o INO_amber.pdb 
antechamber -i INO_amber.pdb -o INO.mol2 -fi pdb -fo mol2 -c bcc -pf yes -nc $ino_charge -at gaff2 -j 5
parmchk2 -i INO.mol2 -f mol2 -o INO.frcmod -s 2 

tleap -f /projects/p30041/gbf4422/Generate_QMMM_Geometries/scripts/tleap_AMC_md_script_updated.in

mkdir ../run/
cp complex_solvated* ../run/
cp /projects/p30041/gbf4422/Generate_QMMM_Geometries/scripts/AMC_run_template/* ../run/


