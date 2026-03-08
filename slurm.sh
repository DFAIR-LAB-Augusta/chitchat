#!/usr/bin/env bash
#SBATCH -p batch
#SBATCH --job-name=chitchat-run
#SBATCH --gres=gpu:3
#SBATCH --cpus-per-task=90
#SBATCH --mem=150G
#SBATCH --time=7-00:00:00
#SBATCH --output=slurm_%j.out
#SBATCH --chdir=/home/seth/chitchat

set -euo pipefail

# Call your existing entrypoint
exec bash src/core/run_sim.sh