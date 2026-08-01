#!/bin/bash

source ~/.bashrc
conda activate /home/gbf4422/Downloads/miniconda3/envs/jupyter-md-env
# Get the current directory
current_dir=$(pwd)
charge=$1
exec_dir=$2

cd $exec_dir
pwd


pdb4amber -i don.pdb -o DON_amber.pdb 
antechamber -i DON_amber.pdb -o DON.mol2 -fi pdb -fo mol2 -c bcc -pf yes -nc $charge -at gaff2 -j 5
parmchk2 -i DON.mol2 -f mol2 -o DON.frcmod -s 2 

tleap -f /projects/p30041/gbf4422/Generate_QMMM_Geometries/scripts/tleap_DMC_md_script_updated.in

mkdir ../run/
cp complex_solvated* ../run/
cp ../../../run_template/* ../run/

