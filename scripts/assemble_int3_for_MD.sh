#!/bin/bash

source ~/.bashrc
conda activate /home/gbf4422/Downloads/miniconda3/envs/jupyter-md-env
# Get the current directory
current_dir=$(pwd)
charge=$1
exec_dir=$2

cd $exec_dir
pwd


pdb4amber -i initial_inp.pdb -o INP_amber.pdb 
antechamber -i INP_amber.pdb -o INP.mol2 -fi pdb -fo mol2 -c bcc -pf yes -nc $charge -at gaff2 -j 5
parmchk2 -i INP.mol2 -f mol2 -o INP.frcmod -s 2 

pdb4amber -i receptor.pdb -o receptor_amber.pdb

tleap -f /projects/p30041/gbf4422/Generate_QMMM_Geometries/scripts/tleap_int3_md_script.in

     

