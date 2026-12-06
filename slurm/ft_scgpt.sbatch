#!/bin/bash
#SBATCH -J ft_scgpt
#SBATCH -p normal
#SBATCH --gres=gpu:nvidia_h100_pcie:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 06:00:00
#SBATCH -o logs/ft_scgpt_%j.log
# Fine-tune scGPT (all five folds in one job). Pass e.g. --train-layers 12.
cd ~/cap6545/project
export CAP6545_DATA=~/cap6545/data PYTHONUNBUFFERED=1
~/cap6545_venv/bin/python -W ignore scripts/37_finetune_scgpt.py "$@"
