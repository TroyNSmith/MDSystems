#!/bin/bash
# Diameter is in nm

python pore.py run --inp "/home/tns97255/coding/hoffmann/5_nvt_prod_system_40000ps_run/" \
                   --traj "out/traj_unwrapped.xtc" \
                   --top "run.tpr" \
                   --resname "OCT" \
                   --atoms O01 C0O \
                   --diameter 3.00 \
                   --q 12.56 \
                   --segments 1

python pore.py run --inp "/home/tns97255/coding/hoffmann/5_nvt_prod_system_40000ps_run/" \
                   --traj "out/traj_unwrapped.xtc" \
                   --top "run.tpr" \
                   --resname "OCT" \
                   --atoms O01 C0O \
                   --z_bounds 0.0 2.0 \
                   --diameter 3.00 \
                   --q 12.56 \
                   --segments 1

:<< EOC
gmx trjconv -f out/traj.xtc -s run.tpr -pbc whole -o out/traj_whole.xtc && gmx trjconv -f out/traj_whole.xtc -s run.tpr -pbc nojump -o out/traj_unwrapped.xtc
EOC