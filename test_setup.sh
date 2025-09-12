#!/bin/bash

# 🧪 test_setup.sh - проверяет что все работает перед запуском больших заданий

echo "🧪 Тестирование настройки перед запуском массового задания..."

# Создаем директории
mkdir -p checkpoints logs

# Активация среды
echo "🐍 Активация conda окружения..."
# conda activate sbi-env

# Тест 1: Проверяем импорты
echo "📦 Проверяем импорты..."
python -c "
import torch
from prior_correct import create_hpc_optimized_prior
from hpc_correct import generate_data_fixed
from simulator_correct import generate_data_evorflux_fixed
print('✅ Все импорты работают!')
"

if [ $? -ne 0 ]; then
    echo "❌ Ошибка импортов! Проверьте файлы."
    exit 1
fi

# Тест 2: Маленький тест симуляции
echo "🔬 Тестируем симуляцию на 10 образцах..."
python main.py --mode test --batch_size 10

if [ $? -ne 0 ]; then
    echo "❌ Ошибка в тестовой симуляции!"
    exit 1
fi

# Тест 3: Генерируем один маленький чанк
echo "📦 Тестируем генерацию чанка..."
python main.py \
    --mode generate_chunk \
    --batch_size 100 \
    --chunk_index 999 \
    --checkpoint_dir checkpoints

if [ $? -ne 0 ]; then
    echo "❌ Ошибка генерации чанка!"
    exit 1
fi

# Проверяем что файл создался
if [ -f "checkpoints/chunk_0999.pt" ]; then
    echo "✅ Тестовый чанк создан успешно!"
    file_size=$(stat -f%z "checkpoints/chunk_0999.pt" 2>/dev/null || stat -c%s "checkpoints/chunk_0999.pt" 2>/dev/null)
    echo "📁 Размер: $file_size байт"
    
    # Удаляем тестовый файл
    rm "checkpoints/chunk_0999.pt"
    echo "🗑️  Тестовый файл удален"
else
    echo "❌ Тестовый чанк не создался!"
    exit 1
fi

echo ""
echo "🎉 ВСЕ ТЕСТЫ ПРОЙДЕНЫ!"
echo "✅ Система готова к запуску массового задания"
echo ""
echo "📋 Следующие шаги:"
echo "   1. sbatch run_array.sh     # Запустить массовое задание"
echo "   2. squeue -u \$USER        # Проверить статус заданий"
echo "   3. sbatch combine_results.sh # Объединить результаты (после завершения)"