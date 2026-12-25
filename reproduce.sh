#!/bin/bash
# Full reproduction in a clean folder. Steps 3 and 3b run in parallel.
set -e
cd "$(dirname "$0")"
python3 run0_convergence.py > log0.txt 2>&1
python3 run1_validation.py > log1.txt 2>&1
python3 run2_design.py > log2.txt 2>&1
python3 run4_cycles.py > log4_nand.txt 2>&1 & p1=$!
CASE=DRAM python3 run4_cycles.py > log4_dram.txt 2>&1 & p2=$!
python3 run5_benchmark.py > log5.txt 2>&1 & p3=$!
wait "$p1"; wait "$p2"; wait "$p3"
python3 run3_figures.py > log3.txt 2>&1
echo "simulations, JSON and figures done"
