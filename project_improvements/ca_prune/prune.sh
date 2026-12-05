#!/bin/bash
#SBATCH --job-name=ca_prune
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --output=run_%j.out
#SBATCH --error=run_%j.err

set -e
cd /home/clee/workspace/imgproj
source ~/venv/bin/activate
~/venv/bin/python -u prune.py --data-dir ./imagenette2-320 --weights ./mbv2_ca.pth
