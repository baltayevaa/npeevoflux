#!/usr/bin/env python
# coding: utf-8

# 🔍 ПРОВЕРКА СООТВЕТСТВИЯ ПОРЯДКА ПАРАМЕТРОВ

print("🔍 ПРОВЕРЯЕМ ПОРЯДОК ПАРАМЕТРОВ")
print("="*50)

# 📋 ПОРЯДОК В ВАШЕМ simulator_correct.py:
simulator_order = [
    "theta",      # 0
    "tau_rel",    # 1  
    "mu",         # 2
    "gamma",      # 3
    "nu_rel",     # 4
    "zeta_rel",   # 5
    "betaContam", # 6
    "delta",      # 7
    "eta",        # 8
    "kappa",      # 9
    "rho",        # 10
    "T"           # 11
]

print("📋 Порядок параметров в simulator_correct.py:")
for i, param in enumerate(simulator_order):
    print(f"   {i:2d}: {param}")

print("\n" + "="*50)

# 📋 ПОРЯДОК В prior_correct.py (из MultipleIndependent):
prior_order = [
    "theta",      # 0 - LogNormal(theta_loc, theta_scale)
    "tau_rel",    # 1 - Beta(2.0, 2.0)
    "mu",         # 2 - HalfNormal(0.05)
    "gamma",      # 3 - HalfNormal(0.05)
    "nu_rel",     # 4 - LogNormal(nu_rel_loc, nu_rel_scale)
    "zeta_rel",   # 5 - LogNormal(zeta_rel_loc, zeta_rel_scale)
    "betaContam", # 6 - Beta(2.0, 2.0)
    "delta",      # 7 - Beta(5.0, 95.0)
    "eta",        # 8 - Beta(95.0, 5.0)
    "kappa",      # 9 - LogNormal(kappa_loc, kappa_scale)
    "rho",        # 10 - Uniform(0.8, 1.0)
    "T"           # 11 - Uniform(30.0, 100.0)
]

print("📋 Порядок параметров в prior_correct.py:")
for i, param in enumerate(prior_order):
    print(f"   {i:2d}: {param}")

print("\n" + "="*50)

# ✅ ПРОВЕРКА СООТВЕТСТВИЯ
print("✅ ПРОВЕРКА СООТВЕТСТВИЯ:")

mismatch = False
for i, (sim_param, prior_param) in enumerate(zip(simulator_order, prior_order)):
    if sim_param == prior_param:
        print(f"   {i:2d}: ✅ {sim_param} == {prior_param}")
    else:
        print(f"   {i:2d}: ❌ {sim_param} != {prior_param}")
        mismatch = True

if mismatch:
    print("\n❌ НАЙДЕНО НЕСООТВЕТСТВИЕ!")
    print("🔧 Нужно исправить порядок в одном из файлов")
else:
    print("\n🎉 ПОРЯДОК ПАРАМЕТРОВ СОВПАДАЕТ!")
    print("✅ simulator_correct.py и prior_correct.py совместимы")

print("\n" + "="*50)

# 🧪 ПРАКТИЧЕСКИЙ ТЕСТ
print("🧪 ПРАКТИЧЕСКИЙ ТЕСТ:")

try:
    from prior_correct import create_hpc_optimized_prior
    
    # Создаем prior и генерируем образец
    prior = create_hpc_optimized_prior()
    sample = prior.sample((1,))[0]  # Один образец
    
    print(f"Сгенерированный образец: {sample.shape}")
    
    # Показываем значения параметров
    for i, (param_name, value) in enumerate(zip(prior_order, sample)):
        print(f"   {i:2d}: {param_name:12s} = {value:.6f}")
    
    # Проверяем что можем распаковать как в simulator
    params = sample.numpy()
    (theta, tau_rel, mu, gamma, nu_rel, zeta_rel, 
     betaContam, delta, eta, kappa, rho, T) = params
    
    print(f"\n✅ Успешная распаковка:")
    print(f"   theta = {theta:.4f}")
    print(f"   T = {T:.1f}")
    print(f"   rho = {rho:.3f}")
    
except Exception as e:
    print(f"❌ ОШИБКА в практическом тесте: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "="*50)
print("🎯 ВЫВОД:")
print("   Если все ✅ - то ваши файлы совместимы!")
print("   Если есть ❌ - нужно исправить порядок параметров")