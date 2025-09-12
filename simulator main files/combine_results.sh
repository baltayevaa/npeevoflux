#!/bin/bash
#SBATCH --job-name=combine_chunks
#SBATCH --output=logs/combine_%j.out
#SBATCH --error=logs/combine_%j.err
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:30:00

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PYTHONUNBUFFERED=1

echo "🔗 Объединение чанков..."
python -u main_correct.py \
  --mode combine \
  --checkpoint_dir checkpoints \
  --output_file final_dataset.pt

echo "✅ Готово."
