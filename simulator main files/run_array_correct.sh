#!/bin/bash

# 🚀 ИСПРАВЛЕННЫЙ run_array.sh для батчевой генерации данных

#SBATCH --job-name=cancer_sim_array
#SBATCH --output=logs/cancer_sim_%A_%a.out
#SBATCH --error=logs/cancer_sim_%A_%a.err

# 🖥️ РЕСУРСЫ (можете настроить под ваш кластер)
#SBATCH --cpus-per-task=4         # ✅ 4 ядра как вы хотели
#SBATCH --ntasks=1                # Одна задача на job
#SBATCH --mem=8G                  # ✅ Увеличил память (симуляции могут быть тяжелыми)
#SBATCH --time=02:00:00           # ✅ Увеличил время (было 1 час)

# 📊 МАССИВ ЗАДАЧ
# Для 2М образцов с батчами по 50К нужно 40 задач: 2,000,000 / 50,000 = 40
#SBATCH --array=0-39              # 40 задач (индексы 0-39)

# 🔄 Если хотите меньше одновременных задач (чтобы не перегрузить кластер):
# #SBATCH --array=0-39%10          # Максимум 10 одновременных задач

# 📁 НАСТРОЙКИ ДИРЕКТОРИЙ
CHECKPOINT_DIR="checkpoints"
LOG_DIR="logs"

# 🏗️ СОЗДАЕМ ДИРЕКТОРИИ
mkdir -p $CHECKPOINT_DIR
mkdir -p $LOG_DIR

# 🐍 АКТИВАЦИЯ СРЕДЫ (раскомментируйте если нужно)
# conda activate sbi-env
# source ~/miniconda3/etc/profile.d/conda.sh && conda activate sbi-env

# 📝 ЛОГИРОВАНИЕ НАЧАЛА
echo "🚀 Запуск задачи SLURM"
echo "   Job ID: $SLURM_JOB_ID"
echo "   Array Task ID: $SLURM_ARRAY_TASK_ID"
echo "   Node: $SLURMD_NODENAME"
echo "   CPUs: $SLURM_CPUS_PER_TASK"
echo "   Memory: $SLURM_MEM_PER_NODE MB"
echo "   Start time: $(date)"
echo ""

# 🎯 ОСНОВНАЯ КОМАНДА
echo "🔬 Генерируем чанк $SLURM_ARRAY_TASK_ID..."

python main_correct.py \
    --mode generate_chunk \
    --model_type neutral \
    --batch_size 50000 \
    --checkpoint_dir $CHECKPOINT_DIR \
    --chunk_index $SLURM_ARRAY_TASK_ID

# 📊 ПРОВЕРКА РЕЗУЛЬТАТА
exit_code=$?

if [ $exit_code -eq 0 ]; then
    echo "✅ Чанк $SLURM_ARRAY_TASK_ID завершен успешно!"
    
    # 🔍 ПРОВЕРЯЕМ СОЗДАННЫЙ ФАЙЛ
    chunk_file="$CHECKPOINT_DIR/chunk_$(printf "%04d" $SLURM_ARRAY_TASK_ID).pt"
    if [ -f "$chunk_file" ]; then
        file_size=$(stat -f%z "$chunk_file" 2>/dev/null || stat -c%s "$chunk_file" 2>/dev/null)
        echo "📁 Файл создан: $chunk_file (размер: $file_size байт)"
    else
        echo "⚠️  Файл не найден: $chunk_file"
    fi
else
    echo "❌ Чанк $SLURM_ARRAY_TASK_ID завершился с ошибкой (код: $exit_code)"
fi

echo ""
echo "🏁 Задача завершена: $(date)"
echo "⏱️  Время выполнения: $SECONDS секунд"

exit $exit_code