#!/bin/bash

module purge
module use /software/spack_v20d1/spack/share/spack/modules/linux-rhel7-x86_64/
module load amber/22

mpirun -np 10 MMPBSA.py.MPI -O -i mmgbsa.in -o prod_1_mmgbsa_results.dat -sp complex_solvated.prmtop -cp ../prep/dry_complex.prmtop -rp ../prep/receptor.prmtop -lp ../prep/ACC.prmtop -y mdcrd_prod_1.nc
mpirun -np 10 MMPBSA.py.MPI -O -i mmgbsa.in -o prod_2_mmgbsa_results.dat -sp complex_solvated.prmtop -cp ../prep/dry_complex.prmtop -rp ../prep/receptor.prmtop -lp ../prep/ACC.prmtop -y mdcrd_prod_2.nc
mpirun -np 10 MMPBSA.py.MPI -O -i mmgbsa.in -o prod_3_mmgbsa_results.dat -sp complex_solvated.prmtop -cp ../prep/dry_complex.prmtop -rp ../prep/receptor.prmtop -lp ../prep/ACC.prmtop -y mdcrd_prod_3.nc
mpirun -np 10 MMPBSA.py.MPI -O -i mmgbsa.in -o prod_4_mmgbsa_results.dat -sp complex_solvated.prmtop -cp ../prep/dry_complex.prmtop -rp ../prep/receptor.prmtop -lp ../prep/ACC.prmtop -y mdcrd_prod_4.nc
mpirun -np 10 MMPBSA.py.MPI -O -i mmgbsa.in -o prod_5_mmgbsa_results.dat -sp complex_solvated.prmtop -cp ../prep/dry_complex.prmtop -rp ../prep/receptor.prmtop -lp ../prep/ACC.prmtop -y mdcrd_prod_5.nc

rm _MMPBSA*

