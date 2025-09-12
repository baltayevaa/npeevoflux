#!/usr/bin/env python
# coding: utf-8

# 🚀 ИСПРАВЛЕННЫЙ main.py для батчевой генерации данных с правильными импортами

import argparse
import torch
import numpy as np
import os
from collections import Counter
import sys

# ✅ ИСПРАВЛЕННЫЕ ИМПОРТЫ (используем наши исправленные файлы)
from prior_correct import create_hpc_optimized_prior
from hpc_correct import generate_data_fixed, number_params_fixed
from simulator_correct import generate_data_evorflux_fixed  # ✅ ВАША ФУНКЦИЯ!

def simulation_wrapper_batch(theta_batch, mode='neutral'):
    """
    🎯 Батчевая обертка для симуляции
    
    📥 ПОЛУЧАЕТ:
        theta_batch: тензор параметров размера (batch_size, n_params)
        mode: тип модели ('neutral', 'subclonal', 'independent')
    
    📤 ВОЗВРАЩАЕТ:
        x: симулированные данные
        T_vals: значения T из параметров
        flags: статусы симуляций
    """
    
    print(f"🔬 Симулируем батч из {len(theta_batch)} образцов...")
    
    # Константы для симуляции
    constants = [10**2, 10**9, 500]  # [Smin, Smax, NSIM]
    
    batch_size = len(theta_batch)
    n_features = constants[2]  # NSIM
    
    # Подготовка результатов
    x_results = torch.full((batch_size, n_features), float('nan'))
    T_vals = torch.zeros(batch_size)
    flags = []
    
    # Ожидаемое количество параметров для каждого режима
    expected_params = number_params_fixed(mode)
    
    for i, params in enumerate(theta_batch):
        if len(params) != expected_params:
            print(f"[WARNING] Образец {i}: ожидали {expected_params} параметров, получили {len(params)}")
            flags.append(f"wrong_param_count_{len(params)}")
            continue
            
        # Извлекаем T из параметров (последний параметр)
        T_vals[i] = params[-1].item()
        
        try:
            # ✅ ИСПОЛЬЗУЕМ НАШУ ИСПРАВЛЕННУЮ ФУНКЦИЮ
            if mode == 'neutral':
                result, flag = generate_data_evorflux_fixed(
                    params.numpy(), constants, return_flag=True
                )
            else:
                # Для других режимов используем hpc функции
                result = generate_data_fixed(params.numpy(), constants, mode)
                flag = "success" if not np.isnan(result).all() else "failed"
                
            # Сохраняем результат
            if not np.isnan(result).all():
                x_results[i] = torch.from_numpy(result).float()
            
            flags.append(flag)
            
        except Exception as e:
            print(f"[ERROR] Образец {i}: {str(e)}")
            flags.append(f"exception_{type(e).__name__}")
    
    # Статистика
    valid_count = (~torch.isnan(x_results).any(dim=1)).sum().item()
    print(f"✅ Завершено: {valid_count}/{batch_size} успешных симуляций")
    
    # Подсчет флагов
    flag_counts = Counter(flags)
    print("📊 Статистика флагов:")
    for flag, count in flag_counts.most_common():
        print(f"   {flag}: {count} ({count/batch_size*100:.1f}%)")
    
    return x_results, T_vals, flags

def generate_single_chunk(prior, batch_size, chunk_index, checkpoint_dir, mode='neutral'):
    """
    🎯 Генерирует один чанк данных
    
    📥 ПОЛУЧАЕТ:
        prior: объект prior для генерации параметров
        batch_size: размер батча
        chunk_index: индекс чанка
        checkpoint_dir: директория для сохранения
        mode: режим модели
    """
    
    print(f"🎲 Генерируем чанк {chunk_index} (режим: {mode})...")
    
    # Создаем директорию если не существует
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    # Генерируем параметры
    print(f"📝 Сэмплируем {batch_size} параметров из prior...")
    θ = prior.sample((batch_size,))
    print(f"✅ Получили параметры размера: {θ.shape}")
    
    # Запускаем симуляцию
    x, T_vals, flags = simulation_wrapper_batch(θ, mode=mode)
    
    # Фильтруем валидные результаты
    valid = ~torch.isnan(x).any(dim=1)
    θv, xv, Tv = θ[valid], x[valid], T_vals[valid]
    
    # Сохраняем результат
    filename = os.path.join(checkpoint_dir, f"chunk_{chunk_index:04d}.pt")
    torch.save({
        'theta': θv, 
        'x': xv, 
        'T': Tv, 
        'flags': flags,
        'mode': mode,
        'chunk_index': chunk_index,
        'original_batch_size': batch_size,
        'valid_count': len(θv)
    }, filename)
    
    print(f"💾 Сохранен чанк {chunk_index} → {filename}")
    print(f"📊 Валидных симуляций: {len(θv)}/{batch_size} ({len(θv)/batch_size*100:.1f}%)")
    
    return len(θv), flags

def combine_chunks(checkpoint_dir, output_file="combined_dataset.pt"):
    """
    🔗 Объединяет все чанки в один датасет
    """
    
    print(f"🔗 Объединяем чанки из {checkpoint_dir}...")
    
    chunk_files = [f for f in os.listdir(checkpoint_dir) if f.startswith("chunk_") and f.endswith(".pt")]
    chunk_files.sort()
    
    if not chunk_files:
        print("❌ Не найдено чанков для объединения!")
        return
    
    print(f"📁 Найдено {len(chunk_files)} чанков")
    
    all_theta = []
    all_x = []
    all_T = []
    all_flags = []
    
    for chunk_file in chunk_files:
        chunk_path = os.path.join(checkpoint_dir, chunk_file)
        data = torch.load(chunk_path)
        
        all_theta.append(data['theta'])
        all_x.append(data['x'])
        all_T.append(data['T'])
        all_flags.extend(data['flags'])
        
        print(f"   📦 {chunk_file}: {len(data['theta'])} образцов")
    
    # Объединяем все
    combined_theta = torch.cat(all_theta, dim=0)
    combined_x = torch.cat(all_x, dim=0)
    combined_T = torch.cat(all_T, dim=0)
    
    # Сохраняем объединенный датасет
    output_path = os.path.join(checkpoint_dir, output_file)
    torch.save({
        'theta': combined_theta,
        'x': combined_x,
        'T': combined_T,
        'flags': all_flags,
        'total_samples': len(combined_theta),
        'num_chunks': len(chunk_files)
    }, output_path)
    
    print(f"✅ Объединенный датасет сохранен: {output_path}")
    print(f"📊 Итого образцов: {len(combined_theta)}")
    print(f"🔢 Размер каждого образца: {combined_x.shape[1]} признаков")
    
    return output_path

def main():
    """🚀 Главная функция"""
    
    parser = argparse.ArgumentParser(description='🧬 Симуляция эволюции рака для обучения нейронной сети')
    
    parser.add_argument('--mode', default='generate_chunk', 
                       choices=['generate_chunk', 'combine', 'test'],
                       help="Режим работы")
    
    parser.add_argument('--model_type', default='neutral',
                       choices=['neutral', 'subclonal', 'independent'],
                       help="Тип модели")
    
    parser.add_argument('--batch_size', type=int, default=50_000,
                       help="Размер батча для одного чанка")
    
    parser.add_argument('--checkpoint_dir', default='checkpoints',
                       help="Директория для чанков")
    
    parser.add_argument('--chunk_index', type=int, default=0,
                       help="Индекс чанка (для SLURM array)")
    
    parser.add_argument('--output_file', default='combined_dataset.pt',
                       help="Имя файла для объединенного датасета")
    
    args = parser.parse_args()
    
    print("🧬 Запуск симуляции эволюции рака")
    print(f"   Режим: {args.mode}")
    print(f"   Тип модели: {args.model_type}")
    print(f"   Размер батча: {args.batch_size:,}")
    print(f"   Директория: {args.checkpoint_dir}")
    
    if args.mode == 'generate_chunk':
        # 🎲 Генерация одного чанка (для SLURM)
        print(f"🎯 Генерируем чанк {args.chunk_index}...")
        
        try:
            # Создаем prior
            print("🏗️ Создаем prior...")
            prior = create_hpc_optimized_prior()
            
            # Генерируем чанк
            valid_count, flags = generate_single_chunk(
                prior=prior,
                batch_size=args.batch_size,
                chunk_index=args.chunk_index,
                checkpoint_dir=args.checkpoint_dir,
                mode=args.model_type
            )
            
            print(f"🎉 Чанк {args.chunk_index} завершен успешно!")
            print(f"📊 Валидных симуляций: {valid_count}")
            
        except Exception as e:
            print(f"❌ Ошибка в чанке {args.chunk_index}: {str(e)}")
            import traceback
            traceback.print_exc()
            sys.exit(1)
    
    elif args.mode == 'combine':
        # 🔗 Объединение чанков
        output_path = combine_chunks(args.checkpoint_dir, args.output_file)
        print(f"✅ Датасет объединен: {output_path}")
    
    elif args.mode == 'test':
        # 🧪 Тестовый режим
        print("🧪 Тестовый режим: генерируем маленький батч...")
        
        prior = create_hpc_optimized_prior()
        test_batch_size = 100
        
        print(f"🎲 Тестируем с {test_batch_size} образцами...")
        θ = prior.sample((test_batch_size,))
        x, T_vals, flags = simulation_wrapper_batch(θ, mode=args.model_type)
        
        valid = (~torch.isnan(x).any(dim=1)).sum().item()
        print(f"✅ Тест завершен: {valid}/{test_batch_size} успешных симуляций")
        
        # Показываем статистику
        flag_counts = Counter(flags)
        print("📊 Результаты теста:")
        for flag, count in flag_counts.items():
            print(f"   {flag}: {count}")

if __name__ == '__main__':  # ✅ ИСПРАВЛЕНО: было **name**
    main()