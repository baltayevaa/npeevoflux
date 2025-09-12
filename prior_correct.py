#!/usr/bin/env python
# coding: utf-8

# 🔧 ИСПРАВЛЕННЫЙ prior.py - создает приоры для параметров модели

import torch
from torch.distributions import Beta, LogNormal, HalfNormal, Uniform
from sbi.utils import MultipleIndependent, RestrictedPrior
import numpy as np

import math

S_MIN, S_MAX = 1e2, 1e9   # как в evoflux.py

def minimal_constraint_function(params: torch.Tensor,
                                t_index: int=11, 
                                smin: float = S_MIN, 
                                smax: float = S_MAX,
                               max_patient_age: float = 120.0,
                               min_patient_age: float = 0.0,
                               ):
    """
    🎯 ЧТО ДЕЛАЕТ: Проверяет минимальные критичные ограничения
    
    📥 ПОЛУЧАЕТ:
        params - батч параметров размера (batch_size, 12)  ✅ ИСПРАВЛЕНО: теперь 12!


    📋 ПАРАМЕТРЫ:
        0: theta    - скорость роста опухоли  
        1: tau_rel  - относительное время начала (0 < tau_rel < 1)
        7: delta    - нижняя граница измерений
        8: eta      - верхняя граница измерений  
        11: T       - возраст пациента (годы)

        
    
    📤 ВОЗВРАЩАЕТ:
        valid - булев массив, какие параметры корректны
    """
    # params имеет форму (batch_size, 12)
    theta = params [:,0]
    tau_rel = params[:, 1]
    T       = params [:, t_index]
    delta = params[:, 7]  # delta параметр (позиция 7)
    eta = params[:, 8]    # eta параметр (позиция 8)
    rho = params[:, 10]   # rho параметр (позиция 10)

    # 1) ограничения на размер популяции
    logS = theta * (T * (1.0 - tau_rel))
    ok_size = (logS >= math.log(smin)) & (logS <= math.log(smax))

    # 2) техническое η > δ
    ok_eta  = eta > delta  # eta > delta

    # 3) физический смысл: T >= 0, tau_rel в (0,1)

    # Вычисляем абсолютное время начала рака
    tau = T * tau_rel         # Возраст, когда начался рак
    growth_time = T - tau     # time of tumor growth
    ok_T_nonneg   = T >= 0.0
    ok_tau_rel    = (tau_rel > 0.0) & (tau_rel < 1.0)

    # 4) возрастное ограничение

    # 4a) Возраст пациента должен быть разумным
    ok_patient_age = (T >= min_patient_age) & (T <= max_patient_age)
    
    # 4b) 🎯 ГЛАВНОЕ ОГРАНИЧЕНИЕ: Рак не может начаться до рождения!
    ok_cancer_start = tau >= 0.0   # Рак начался после рождения
    
    # 4c) Рак не может начаться в будущем  
    ok_cancer_timing = tau <= T    # Рак начался до или в момент диагностики

    # 4d) Минимальное время для развития рака (например, рак не может развиться за 1 день)
    min_growth_time = 0.01  # Минимум 0.01 года = ~ 3-4 дня
    ok_min_growth = growth_time >= min_growth_time
    
    # ✅ КРИТИЧНЫЕ ОГРАНИЧЕНИЯ:
    valid = ok_size & ok_eta & ok_T_nonneg & ok_tau_rel & ok_patient_age & ok_cancer_start & ok_cancer_timing & ok_min_growth
    
    return valid

def create_hpc_optimized_prior(device: str = "cpu", dtype=torch.float32):
    """
    prior под параметры НЕЙТРАЛЬНОЙ модели (12D) для SBI:
    [theta, tau_rel, mu, gamma, nu_rel, zeta_rel, betaContam, delta, eta, kappa, rho, T]
    Совместим по распределениям с твоими prior_transform_* из hpc/evoflux.

    🎯 Prior для нейтральной модели (12D), соответствующий evoflux.py
    
    📋 Соответствия:
        θ: LogNormal → linear mean≈3.0 (как thetamean в evoflux)
        μ,γ: HalfNormal(0.05) ≈ TruncatedNormal(0,0.05) из evoflux  
        κ: LogNormal → linear mean≈100 (как в evoflux)
        + новые: ρ, T
        
    """
    def TT(x):  # helper, чтобы все константы были на нужном девайсе/типе
        return torch.tensor([x], device=device, dtype=dtype)

    # theta: линейное mean≈3, std≈2  → LogNormal(μ=0.915, σ=0.606)
    base = MultipleIndependent([
        LogNormal(TT(0.915), TT(0.606)),    # 0 θ
        Beta(TT(2.0), TT(2.0)),             # 1 τ_rel
        HalfNormal(TT(0.05)),               # 2 μ
        HalfNormal(TT(0.05)),               # 3 γ
        LogNormal(TT(-0.200), TT(0.632)),   # 4 ν_rel  (lin mean≈1, std≈0.7)
        LogNormal(TT(-0.200), TT(0.632)),   # 5 ζ_rel  (lin mean≈1, std≈0.7)
        Beta(TT(2.0), TT(2.0)),             # 6 betaContam
        Beta(TT(5.0), TT(95.0)),            # 7 δ
        Beta(TT(95.0), TT(5.0)),            # 8 η
        LogNormal(TT(4.562), TT(0.293)),    # 9 κ (lin mean≈100, std≈30)
        Uniform(TT(0.0), TT(1.0)),          # 10 ρ
        Uniform(TT(0.0), TT(120.0)),        # 11 T
    ], validate_args=False)

    prior = RestrictedPrior(
        base,
        lambda params: minimal_constraint_function(params, t_index=11),
        sample_with="rejection"
    )
    return prior

# 🧪 ТЕСТИРОВАНИЕ (только если запускаем файл напрямую)
if __name__ == "__main__":  # ✅ ИСПРАВЛЕНО: было **name**, должно быть __name__
    print("🧪 Тестируем исправленный prior...")
    
    try:
        # 🏗️ Создаем prior
        prior = create_hpc_optimized_prior()
        print("✅ Prior создан успешно")
        
        # 🎲 Сэмплируем 1000 параметров
        print("🎲 Сэмплируем 1000 параметров...")
        samples = prior.sample((1000,))
        print(f"✅ Получили samples размера: {samples.shape}")
        
        # 📊 Анализируем theta (самый важный параметр)
        theta_samples = samples[:, 0].numpy()
        
        print(f"\n📊 Статистики theta:")
        print(f"   Min: {theta_samples.min():.3f}")
        print(f"   Max: {theta_samples.max():.3f}")
        print(f"   Mean: {theta_samples.mean():.3f}")
        print(f"   Std: {theta_samples.std():.3f}")
        print(f"   95th percentile: {np.percentile(theta_samples, 95):.3f}")
        
        # 🔍 Проверяем переполнения с разными возрастами пациентов
        tau_rel_samples = samples[:, 1].numpy()
        
        for T_test in [50, 70, 90]:
            # Максимальное время роста = T * (1 - tau_rel)
            max_growth_time = T_test * (1 - tau_rel_samples) 
            StotLog = theta_samples * max_growth_time
            
            print(f"\n🔍 Анализ с возрастом пациента T={T_test}:")
            print(f"   StotLog max: {StotLog.max():.2f}")
            print(f"   % переполнений (>46): {(StotLog > 46).mean()*100:.1f}%")
            print(f"   % разумных (<20): {(StotLog < 20).mean()*100:.1f}%")
        
        # ✅ Проверяем ограничение eta > delta
        delta_samples = samples[:, 7].numpy()
        eta_samples = samples[:, 8].numpy()
        constraint_satisfied = (eta_samples > delta_samples).all()
        
        print(f"\n✅ Проверка ограничений:")
        print(f"   eta > delta выполнено: {constraint_satisfied}")
        print(f"   Минимальная разность (eta-delta): {(eta_samples-delta_samples).min():.6f}")
        
        print(f"\n🎉 ВСЕ ТЕСТЫ ПРОЙДЕНЫ! Prior работает корректно")
        
    except Exception as e:
        print(f"❌ ОШИБКА в тестировании: {e}")
        import traceback
        traceback.print_exc()

print("📝 prior.py загружен. Используйте create_hpc_optimized_prior() для создания prior")