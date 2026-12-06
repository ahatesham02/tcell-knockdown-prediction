#!/bin/bash
#SBATCH -J ft_esmc
#SBATCH -p normal,preemptable
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 08:00:00
#SBATCH --array=0-4
#SBATCH -o logs/ft_esmc_%A_%a.log
# Fine-tune ESM C 600M, one gene fold per array task. Extra args (e.g. --train-blocks 36) are passed on.
cd ~/cap6545/project
export CAP6545_DATA=~/cap6545/data PYTHONUNBUFFERED=1
~/cap6545_venv/bin/python -W ignore scripts/38_finetune_esmc.py --fold $SLURM_ARRAY_TASK_ID "$@"
