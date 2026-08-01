#!/bin/bash

module purge
module use /software/spack_v20d1/spack/share/spack/modules/linux-rhel7-x86_64/
module load amber/24

pmemd.cuda -O -i heat.in -o heat.out -p complex_solvated.prmtop -c min.rst -r heat.rst -inf heat.info -x mdcrd_heat.nc -ref min.rst
pmemd.cuda -O -i npt_rw_5.in -o npt_rw_5.out -p complex_solvated.prmtop -c heat.rst -r npt_rw_5.rst -inf npt_rw_5.info -x mdcrd_npt_rw_5.nc -ref heat.rst
pmemd.cuda -O -i npt_rw_1.in -o npt_rw_1.out -p complex_solvated.prmtop -c npt_rw_5.rst -r npt_rw_1.rst -inf npt_rw_1.info -x mdcrd_npt_rw_1.nc -ref npt_rw_5.rst
pmemd.cuda -O -i equil.in -o equil.out -p complex_solvated.prmtop -c npt_rw_1.rst -r equil.rst -inf equil.info -x mdcrd_equil.nc -ref npt_rw_1.rst

pmemd.cuda -O -i prod.in -o prod_1.out -p complex_solvated.prmtop -c equil.rst -r prod_1.rst -inf prod_1.info -x mdcrd_prod_1.nc -ref equil.rst
pmemd.cuda -O -i prod.in -o prod_2.out -p complex_solvated.prmtop -c equil.rst -r prod_2.rst -inf prod_2.info -x mdcrd_prod_2.nc -ref equil.rst
pmemd.cuda -O -i prod.in -o prod_3.out -p complex_solvated.prmtop -c equil.rst -r prod_3.rst -inf prod_3.info -x mdcrd_prod_3.nc -ref equil.rst
pmemd.cuda -O -i prod.in -o prod_4.out -p complex_solvated.prmtop -c equil.rst -r prod_4.rst -inf prod_4.info -x mdcrd_prod_4.nc -ref equil.rst
pmemd.cuda -O -i prod.in -o prod_5.out -p complex_solvated.prmtop -c equil.rst -r prod_5.rst -inf prod_5.info -x mdcrd_prod_5.nc -ref equil.rst
