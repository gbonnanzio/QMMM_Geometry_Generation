#!/bin/bash

source ~/.bashrc
conda activate /home/gbf4422/Downloads/miniconda3/envs/jupyter-md-env
# Get the current directory
current_dir=$(pwd)
charge=$1
exec_dir=$2

cd $exec_dir
pwd


pdb4amber -i ini.pdb -o INI_amber.pdb 
antechamber -i INI_amber.pdb -o INI.mol2 -fi pdb -fo mol2 -c bcc -pf yes -nc $charge -at gaff2 -j 5
parmchk2 -i INI.mol2 -f mol2 -o INI.frcmod -s 2 

pdb4amber -i receptor.pdb -o receptor_amber.pdb

tleap -f /projects/p30041/gbf4422/Generate_QMMM_Geometries/scripts/tleap_int1_md_script.in

     

