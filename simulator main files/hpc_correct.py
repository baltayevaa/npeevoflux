#!/usr/bin/env python
# coding: utf-8

# 🔧 ИСПРАВЛЕННЫЙ hpc.py - адаптирован под новую структуру параметров (12 параметров с T и rho)

from scipy import stats, linalg
import numpy as np
import pandas as pd
import os
from scipy.special import logsumexp, gammaln, logit, softmax
from time import time
import dynesty
from dynesty import NestedSampler
from dynesty.results import print_fn
from multiprocess import Pool, cpu_count
import joblib

# 📚 ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ (ДОЛЖНЫ БЫТЬ ПЕРВЫМИ!)

def simulate_contamination(betaCancer, rho, betaContam):
    """Simulate the effect of impurity on the distribution of fCpG methylation"""
    return rho * betaCancer + (1 - rho) * betaContam

def lognormal_convert_params(mu, sigma):
    """Convert mean/std parameterization of a lognormal distribution"""
    if np.any(mu <= 0):
        raise Exception("mu must be greater than 0")
    elif np.any(sigma <= 0) :
        raise Exception("sigma must be greater than 0")
    
    log_mean = np.log(mu) - 0.5 * np.log1p(sigma**2 / mu**2)
    log_std = np.sqrt(np.log1p(sigma**2 / mu ** 2))
    return log_mean, log_std

def beta_convert_params(mu, kappa):
    """Convert mean/dispersion parameterization of a beta distribution"""
    if np.any(kappa <= 0):
        raise Exception("kappa must be greater than 0")
    elif np.any(mu <= 0) or np.any(mu >= 1):
        raise Exception("mu must be between 0 and 1")
    
    alpha = kappa * mu 
    beta = kappa * (1- mu)
    return alpha, beta

def beta_rvs(mean, kappa, **kwargs):
    """Generate random samples from a beta distribution"""
    alpha, beta = beta_convert_params(mean, kappa)
    return stats.beta.rvs(alpha, beta, **kwargs)

def rescale_beta(beta, delta, eta):
    """Linear transform of beta values from [0,1] to [delta, eta]"""
    return (eta - delta) * beta + delta

def add_noise(beta, delta, eta, kappa):
    """Rescale and add beta distributed noise"""
    beta_rescale = rescale_beta(beta, delta, eta)
    return beta_rvs(beta_rescale, kappa)

# 🧬 ФУНКЦИИ СИМУЛЯЦИИ (ОСТАЮТСЯ БЕЗ ИЗМЕНЕНИЙ)

def generate_next_timepoint(m, k, w, mu, gamma, nu, zeta, S, dt, rng=None):
    """
    Simulates the transitions between the homozygous demtheylated, heterozygous
    and homozygous methylated states in a time step dt in a pool of S cells.
    """
    if rng is None:
        rng = np.random.default_rng()
    NSIM = len(m)
    # Use sequential rounds of binomial sampling to calculate how many cells
    # transition between each state
    m_to_k, k_out, w_to_k = rng.binomial(
                                    n = (m, k, w), 
                                    p = np.tile([2*gamma*dt, 
                                        (nu + zeta)*dt, 2*mu*dt], [NSIM, 1]).T)
    k_to_m = rng.binomial(n=k_out, p = np.repeat(nu / (nu + zeta), NSIM))
    m = m - m_to_k + k_to_m
    k = k - k_out + m_to_k + w_to_k
    w = S - m - k
    return (m, k, w)

def multinomial_rvs(counts, p, rng=None):
    """
    Simulate multinomial sampling of D dimensional probability distribution
    """
    if rng is None:
        rng = np.random.default_rng()
    if not isinstance(counts, (np.ndarray)):
        counts = np.full(p[0, ...].shape, counts)
    out = np.zeros(np.shape(p), dtype=int)
    ps = np.cumsum(p[::-1, ...], axis=0)[::-1, ...]
    # Conditional probabilities
    with np.errstate(divide='ignore', invalid='ignore'):
        condp = p / ps
    condp[np.isnan(condp)] = 0.0
    for i in range(p.shape[0]-1):
        binsample = rng.binomial(counts, condp[i, ...])
        out[i, ...] = binsample
        counts -= binsample
    out[-1, ...] = counts
    return out

def initialise_cancer(tau, mu, gamma, nu, zeta, NSIM, rng=None):
    """
    Initialise a cancer, assigning fCpG states assuming fCpGs are homozygous 
    at t=0
    """
    if rng is None:
        rng = np.random.default_rng()
    # assume fCpG's are homozygous methylated at t=0
    mkw = np.zeros((3, NSIM), dtype = int)
    idx = np.arange(NSIM)
    np.random.shuffle(idx)
    mkw[0, idx[:NSIM//2]] = 1
    mkw[2, idx[NSIM//2:]] = 1
    # generate distribution of fCpG loci when population begins growing 
    # at t=tau
    RateMatrix = np.array([[-2*gamma, nu, 0], 
                            [2*gamma, -(nu+zeta), 2*mu], 
                            [0, zeta, -2*mu]])
    ProbStates = linalg.expm(RateMatrix * tau) @ mkw
    m_cancer, k_cancer, w_cancer = multinomial_rvs(1, ProbStates, rng)
    return m_cancer, k_cancer, w_cancer

def grow_cancer(m_cancer, k_cancer, w_cancer, S_cancer_i, S_cancer_iPlus1, rng):
    """
    Grow a cancer, assigning fCpG states according to a multinomial ditribution
    """
    if rng is None:
        rng = np.random.default_rng()
    if S_cancer_iPlus1 - S_cancer_i > 0:
        prob_matrix = np.stack((m_cancer, k_cancer, w_cancer)) / S_cancer_i
        growth = multinomial_rvs(S_cancer_iPlus1 - S_cancer_i, prob_matrix, rng)
        m_cancer += growth[0, :]
        k_cancer += growth[1, :]
        w_cancer += growth[2, :]
    return m_cancer, k_cancer, w_cancer

def stochastic_growth(theta, tau, mu, gamma, nu, zeta, T, NSIM):
    """
    Simulate the methylation distribution of fCpG loci for an exponentially 
    growing well-mixed population evolving neutrally
    """
    # calculate the time step so all transition probabilities are <= 10%
    dt_max = 0.1 / np.max((
        2*gamma, 
        2*mu,
        2*nu,
        2*zeta,
        theta)
    )
    
    # calculate deterministic exponential growth population size
    n = int((T-tau) / dt_max) + 2  # Number of time steps.
    t = np.linspace(tau, T, n) 
    dt = t[1] - t[0]
    S_cancer = np.exp(theta * (t-tau)).astype(int)
    # Overflow guard (important!)
    if np.any(S_cancer >= np.iinfo(np.int32).max):
        raise OverflowError("Tumor size overflowed: exceeds 32-bit int capacity")
    if np.any(S_cancer < 0):
        raise(OverflowError('overflow encountered for S_cancer'))
    rng = np.random.default_rng()
    # generate distribution of fCpG loci when population begins growing 
    # at t=tau, assuming fCpG's are homozygous methylated at t=0
    m_cancer, k_cancer, w_cancer = initialise_cancer(tau, mu, gamma, nu, zeta, 
                                                     NSIM, rng)
    # simulate changes to methylation distribution by splitting the process 
    # into 2 phases, an exponential growth phase and a methylation transition 
    # phase
    for i in range(len(t)-1):
        m_cancer, k_cancer, w_cancer = grow_cancer(m_cancer, k_cancer,
                                                    w_cancer, S_cancer[i], 
                                                    S_cancer[i+1], rng)
        m_cancer, k_cancer, w_cancer = generate_next_timepoint(m_cancer, 
                                                    k_cancer, w_cancer, 
                                                    mu, gamma, nu, zeta,
                                                    S_cancer[i+1], dt, rng)
    with np.errstate(divide='raise', over='raise'):
        betaCancer = (k_cancer + 2*m_cancer) / (2*S_cancer[-1])
    return betaCancer

# 🔧 ИСПРАВЛЕННЫЕ ФУНКЦИИ ГЕНЕРАЦИИ ДАННЫХ
# Теперь T и rho в параметрах, а не в константах!

def generate_data_neutral_fixed(params, constants):
    """
    ✅ ИСПРАВЛЕНО: Simulates a set of fCpG methylation values for NEUTRAL model
    
    📥 ПОЛУЧАЕТ:
        params: [theta, tau_rel, mu, gamma, nu_rel, zeta_rel, 
                betaContam, delta, eta, kappa, rho, T] - 12 параметров
        constants: [Smin, Smax, NSIM] - 3 константы
    
    📤 ВОЗВРАЩАЕТ:
        y: Array of NSIM methylation values or NaN array if failed
    """
    
    # ✅ НОВАЯ СТРУКТУРА: 12 параметров
    if len(params) != 12:
        print(f"[ERROR] Expected 12 params, got {len(params)}")
        return np.full(constants[2], np.nan)
        
    try:
        (theta, tau_rel, mu, gamma, nu_rel, zeta_rel, 
         betaContam, delta, eta, kappa, rho, T) = params
        
        Smin, Smax, NSIM = constants
        
        tau = T * tau_rel
        nu = nu_rel * mu
        zeta = zeta_rel * gamma
        
        # ✅ ИСПРАВЛЕНО: проверка размера опухоли как в примере руководителя
        StotLog = theta * (T - tau)
        
        if StotLog < np.log(Smin):
            raise ValueError("Stot is too small")
        elif StotLog > np.log(Smax):
            raise ValueError("Stot is too large")
        
        betaCancer = stochastic_growth(theta, tau, mu, gamma,
                                    nu, zeta, T, NSIM)
        betaProb = simulate_contamination(betaCancer, rho, betaContam)
        
        y = add_noise(betaProb, delta, eta, kappa)
        
    except (ValueError, OverflowError, FloatingPointError) as e:
        print(f"[DEBUG] Simulation failed: {e}")
        y = np.full(NSIM, np.nan)
        
    return y

def generate_data_subclonal_fixed(params, constants):
    """
    ✅ ИСПРАВЛЕНО: Simulates data for SUBCLONAL model
    
    📥 ПОЛУЧАЕТ:
        params: [theta1, theta2_rel, frac, tau1_rel, mu, gamma, nu_rel, zeta_rel, 
                betaContam, delta, eta, kappa, rho, T] - 14 параметров
        constants: [Smin, Smax, NSIM] - 3 константы
    """
    
    if len(params) != 14:
        print(f"[ERROR] Expected 14 params for subclonal, got {len(params)}")
        return np.full(constants[2], np.nan)
        
    try:
        (theta1, theta2_rel, frac, tau1_rel, mu, gamma, nu_rel, zeta_rel, 
         betaContam, delta, eta, kappa, rho, T) = params
        
        Smin, Smax, NSIM = constants
        
        tau1 = T * tau1_rel
        theta2 = theta2_rel * theta1
        tau2 = T - (T - tau1) * theta1 / theta2 - logit(frac) / theta2
        
        StotLog = logsumexp([theta1 * (T-tau1), theta2 * (T-tau2)])
        if StotLog < np.log(Smin):
            raise ValueError("Stot is too small")
        elif StotLog > np.log(Smax):
            raise ValueError("Stot is too large")
            
        nu = nu_rel * mu
        zeta = zeta_rel * gamma
        
        betaCancer = stochastic_growth_subclonal(theta1, theta2, tau1, tau2, mu,
                                gamma, nu, zeta, T, NSIM)
        betaProb = simulate_contamination(betaCancer, rho, betaContam)
        y = add_noise(betaProb, delta, eta, kappa)
        
    except (ValueError, OverflowError, FloatingPointError) as e:
        print(f"[DEBUG] Subclonal simulation failed: {e}")
        y = np.full(NSIM, np.nan)
        
    return y

def generate_data_independent_fixed(params, constants):
    """
    ✅ ИСПРАВЛЕНО: Simulates data for INDEPENDENT model
    
    📥 ПОЛУЧАЕТ:
        params: [theta1, theta2_rel, frac, tau1_rel, mu1, gamma1, nu1_rel, zeta1_rel, 
                clock_rel, betaContam, delta, eta, kappa, rho, T] - 15 параметров
        constants: [Smin, Smax, NSIM] - 3 константы
    """
    
    if len(params) != 15:
        print(f"[ERROR] Expected 15 params for independent, got {len(params)}")
        return np.full(constants[2], np.nan)
        
    try:
        (theta1, theta2_rel, frac, tau1_rel, mu1, gamma1, nu1_rel, zeta1_rel, 
         clock_rel, betaContam, delta, eta, kappa, rho, T) = params
        
        Smin, Smax, NSIM = constants
        
        tau1 = T * tau1_rel
        theta2 = theta2_rel * theta1
        tau2 = T - (T - tau1) * theta1 / theta2 - logit(frac) / theta2
        
        StotLog = logsumexp([theta1 * (T-tau1), theta2 * (T-tau2)])
        if StotLog < np.log(Smin):
            raise ValueError("Stot is too small")
        elif StotLog > np.log(Smax):
            raise ValueError("Stot is too large")
            
        nu1 = nu1_rel * mu1
        zeta1 = zeta1_rel * gamma1
        
        mu2 = clock_rel * mu1
        gamma2 = clock_rel * gamma1
        nu2 = clock_rel * nu1
        zeta2 = clock_rel * zeta1
        
        betaCancer = stochastic_growth_independent(theta1, theta2, tau1, tau2, mu1, gamma1, 
                        nu1, zeta1, mu2, gamma2, nu2, zeta2, T, NSIM)
        betaProb = simulate_contamination(betaCancer, rho, betaContam)
        y = add_noise(betaProb, delta, eta, kappa)
        
    except (ValueError, OverflowError, FloatingPointError) as e:
        print(f"[DEBUG] Independent simulation failed: {e}")
        y = np.full(NSIM, np.nan)
        
    return y

def generate_data_fixed(params, constants, mode):
    """
    ✅ ИСПРАВЛЕННАЯ ОБЁРТКА для всех типов симуляций
    
    📥 ПОЛУЧАЕТ:
        params: Параметры (количество зависит от mode)
        constants: [Smin, Smax, NSIM]
        mode: 'neutral', 'subclonal', или 'independent'
    """
    
    params = np.asarray(params)
    
    if mode.lower() == 'neutral':
        y_hat = generate_data_neutral_fixed(params, constants)
    elif mode.lower() == 'subclonal':
        y_hat = generate_data_subclonal_fixed(params, constants)
    elif mode.lower() == 'independent':
        y_hat = generate_data_independent_fixed(params, constants)
    else:
        raise ValueError("mode must be one of 'neutral', 'subclonal' or 'independent")
        
    return y_hat

# 🔧 ИСПРАВЛЕННЫЕ ФУНКЦИИ КОЛИЧЕСТВА ПАРАМЕТРОВ

def number_params_fixed(mode):
    """
    ✅ ИСПРАВЛЕНО: Обновленное количество параметров с T и rho
    """
    number_params = {
        'neutral': 12,      # ✅ было 10, стало 12 (+rho, +T)
        'subclonal': 14,    # ✅ было 12, стало 14 (+rho, +T)  
        'independent': 15   # ✅ было 13, стало 15 (+rho, +T)
    }
    
    if mode in number_params.keys():
        ndims = number_params[mode]
        print(f"[INFO] Mode '{mode}' использует {ndims} параметров")
    else:
        raise ValueError("mode must be one of 'neutral', 'subclonal' or 'independent")
    
    return ndims

# 🚨 СТАРЫЕ ФУНКЦИИ НУЖНО ОБНОВИТЬ ИЛИ УДАЛИТЬ
# Эти функции все еще используют старую структуру - их нужно исправить или не использовать

# ❌ СТАРЫЕ ФУНКЦИИ (НЕ ИСПОЛЬЗУЙТЕ!)
# generate_data_neutral, generate_data_subclonal, generate_data_independent
# loglikelihood_perpoint_neutral, loglikelihood_perpoint_subclonal, etc.
# Эти функции ожидают T и rho в constants, а не в params!

print("⚠️  ВНИМАНИЕ: Используйте только функции с суффиксом '_fixed'!")
print("   ✅ generate_data_fixed()")
print("   ✅ number_params_fixed()")
print("   ❌ НЕ используйте: generate_data(), number_params(), loglikelihood() и др.")

# 🧪 ПРОСТАЯ ФУНКЦИЯ ДЛЯ ТЕСТИРОВАНИЯ

def test_hpc_functions():
    """
    🧪 Тестирует исправленные функции с новой структурой параметров
    """
    print("🧪 Тестируем исправленные функции hpc.py...")
    
    # Тестовые параметры для neutral модели (12 параметров)
    test_params_neutral = [
        1.8,    # theta
        0.9,    # tau_rel  
        0.008,  # mu
        0.018,  # gamma
        1.4,    # nu_rel
        0.4,    # zeta_rel
        0.8,    # betaContam
        0.04,   # delta
        0.97,   # eta
        50,     # kappa
        0.99,   # rho  ✅ в параметрах!
        70      # T    ✅ в параметрах!
    ]
    
    # Константы (только 3!)
    test_constants = [10**2, 10**9, 500]  # [Smin, Smax, NSIM]
    
    # Тестируем neutral модель
    print(f"📊 Тестируем neutral модель ({len(test_params_neutral)} параметров)...")
    result = generate_data_fixed(test_params_neutral, test_constants, 'neutral')
    
    if not np.isnan(result).all():
        print(f"   ✅ Успех! Получили {len(result)} значений")
        print(f"   📈 Статистики: min={result.min():.3f}, max={result.max():.3f}, mean={result.mean():.3f}")
    else:
        print(f"   ❌ Ошибка: все значения NaN")
        
    # Проверяем количество параметров
    for mode in ['neutral', 'subclonal', 'independent']:
        n_params = number_params_fixed(mode)
        print(f"   {mode}: {n_params} параметров")

if __name__ == "__main__":
    test_hpc_functions()

# ⚠️ ВСЕ ОСТАЛЬНЫЕ ФУНКЦИИ В ФАЙЛЕ ИСПОЛЬЗУЮТ СТАРУЮ СТРУКТУРУ
# Если вам нужны loglikelihood функции, их тоже нужно будет исправить!

print("✅ hpc.py загружен с исправлениями для новой структуры параметров")
print("🎯 Используйте: generate_data_fixed() и number_params_fixed()")