#!/usr/bin/env python
# coding: utf-8

# In[ ]:

#!/usr/bin/env python
# coding: utf-8

import os
import numpy as np
import torch
from scipy import stats
from scipy.special import logsumexp, logit
import matplotlib.pyplot as plt
import seaborn as sns

# ===== DEBUG FLAG =====
# Включить подробные логи: SIM_DEBUG=1 python simulator_correct.py
DEBUG = os.getenv("SIM_DEBUG", "0") == "1"
def dprint(*a, **k):
    if DEBUG:
        print(*a, **k)

if DEBUG:
    print("CUDA available:", torch.cuda.is_available())
    print("Device:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")

# Импорт функции stochastic_growth из вашего модуля
import sys
sys.path.append('evopkg')
from evoflux import stochastic_growth


def beta_convert_params(mean, kappa):
    """
    Convert mean/dispersion parameterization of a beta distribution to the ones
    scipy supports
    """
    if torch.is_tensor(kappa):
        if torch.any(kappa <= 0):
            raise Exception("kappa must be greater than 0")
    else:
        if np.any(kappa <= 0):
            raise Exception("kappa must be greater than 0")

    if torch.is_tensor(mean):
        if torch.any(mean <= 0) or torch.any(mean >= 1):
            raise Exception("mean must be between 0 and 1")
    else:
        if np.any(mean <= 0) or np.any(mean >= 1):
            raise Exception("mean must be between 0 and 1")

    alpha = kappa * mean
    beta_param = kappa * (1 - mean)
    return alpha, beta_param

def beta_rvs(mean, kappa, **kwargs):
    """Generate random samples from a beta distribution with mean/dispersion specified"""
    alpha, beta_param = beta_convert_params(mean, kappa)
    return stats.beta.rvs(alpha, beta_param, **kwargs)

def simulate_contamination(betaCancer, rho, betaContam):
    """Simulate the effect of impurity on the distribution of fCpG methylation"""
    return rho * betaCancer + (1 - rho) * betaContam

def rescale_beta(beta, delta, eta):
    """Linear transform of beta values from between 0 and 1 to between delta and eta"""
    return (eta - delta) * beta + delta

def add_noise(beta, delta, eta, kappa):
    """Rescale distribution to lie between delta and eta and add beta distributed noise"""
    beta_rescale = rescale_beta(beta, delta, eta)
    return beta_rvs(beta_rescale, kappa)


def generate_data_evorflux_fixed(params, constants, return_flag=False):
    """
    ИСПРАВЛЕННАЯ версия: T и rho теперь в параметрах, не в константах!

    Args:
        params: List/array of 12 parameters
            [theta, tau_rel, mu, gamma, nu_rel, zeta_rel,
             betaContam, delta, eta, kappa, rho, T]
        constants: List of constants [Smin, Smax, NSIM]
        return_flag: If True, returns (result, flag)

    Returns:
        numpy.ndarray or (array, flag)
    """
    try:
        Smin, Smax, NSIM = constants
    except Exception as e:
        print(f"[ERROR] Invalid constants input: {e}")
        result = np.full(500, np.nan)
        return (result, "invalid_constants") if return_flag else result

    EXPECTED_PARAM_COUNT = 12
    if len(params) != EXPECTED_PARAM_COUNT:
        print(f"[ERROR] Expected {EXPECTED_PARAM_COUNT} parameters, got {len(params)}")
        result = np.full(NSIM, np.nan)
        return (result, "bad_param_count") if return_flag else result

    try:
        # допускаем torch.Tensor/np.ndarray/числа
        params = [float(p) if isinstance(p, (torch.Tensor, np.ndarray)) else float(p) for p in params]
        (theta, tau_rel, mu, gamma, nu_rel, zeta_rel,
         betaContam, delta, eta, kappa, rho, T) = params
    except (ValueError, TypeError) as e:
        print(f"[ERROR] Parameter conversion failed: {e}")
        result = np.full(NSIM, np.nan)
        return (result, "bad_param_format") if return_flag else result

    # Валидация и нормализация
    try:
        if not (0 <= tau_rel <= 1):
            tau_rel = max(0, min(1, tau_rel))
        if not (0 <= nu_rel <= 1):
            nu_rel = max(0, min(1, nu_rel))
        if not (0 <= zeta_rel <= 1):
            zeta_rel = max(0, min(1, zeta_rel))

        tau = min(max(T * tau_rel, 0), T)
        nu = max(nu_rel * mu, 0)
        zeta = max(zeta_rel * gamma, 0)

        mu = max(mu, 1e-10)
        gamma = max(gamma, 1e-10)
        kappa = max(kappa, 1e-10)

        if theta <= 0:
            print(f"[ERROR] theta must be positive: {theta}")
            result = np.full(NSIM, np.nan)
            return (result, "theta_negative") if return_flag else result

        if tau >= T:
            print(f"[ERROR] tau must be less than T: tau={tau}, T={T}")
            result = np.full(NSIM, np.nan)
            return (result, "tau_too_large") if return_flag else result

    except Exception as e:
        print(f"[ERROR] Parameter validation failed: {e}")
        result = np.full(NSIM, np.nan)
        return (result, "param_validation_error") if return_flag else result

    # Проверка размера опухоли (лог-пространство)
    try:
        StotLog = theta * (T - tau)
        if StotLog < np.log(Smin):
            result = np.full(NSIM, np.nan)
            return (result, "too_small") if return_flag else result
        if StotLog > np.log(Smax):
            result = np.full(NSIM, np.nan)
            return (result, "too_large") if return_flag else result
    except Exception as e:
        print(f"[ERROR] Failed tumor size check: {e}")
        result = np.full(NSIM, np.nan)
        return (result, "stotlog_error") if return_flag else result

    # Симуляция
    try:
        dprint("[DEBUG] Calling stochastic_growth with:")
        dprint(f"  theta={theta:.4f}, tau={tau:.4f}, mu={mu:.6f}, gamma={gamma:.6f}")
        dprint(f"  nu={nu:.6f}, zeta={zeta:.6f}, T={T:.2f}, NSIM={NSIM}")

        betaCancer = stochastic_growth(
            theta=theta, tau=tau, mu=mu, gamma=gamma,
            nu=nu, zeta=zeta, T=T, NSIM=NSIM
        )

        if betaCancer is None or len(betaCancer) != NSIM:
            result = np.full(NSIM, np.nan)
            return (result, "stochastic_growth_failed") if return_flag else result
        if np.isnan(betaCancer).any() or np.isinf(betaCancer).any():
            result = np.full(NSIM, np.nan)
            return (result, "betaCancer_nan_or_inf") if return_flag else result
        if (betaCancer < 0).any() or (betaCancer > 1).any():
            result = np.full(NSIM, np.nan)
            return (result, "betaCancer_out_of_bounds") if return_flag else result

        dprint(f"[DEBUG] betaCancer stats: min={betaCancer.min():.4f}, max={betaCancer.max():.4f}, mean={betaCancer.mean():.4f}")

        betaProb = simulate_contamination(betaCancer, rho, betaContam)
        if eta <= delta:
            result = np.full(NSIM, np.nan)
            return (result, "invalid_eta_delta") if return_flag else result

        betaScaled = rescale_beta(betaProb, delta, eta)
        if np.any(betaScaled <= 0) or np.any(betaScaled >= 1):
            result = np.full(NSIM, np.nan)
            return (result, "betaScaled_out_of_range") if return_flag else result

        try:
            alpha, beta_param = beta_convert_params(betaScaled, kappa)
            if np.any(alpha <= 0) or np.any(beta_param <= 0):
                result = np.full(NSIM, np.nan)
                return (result, "invalid_beta_params") if return_flag else result
        except Exception:
            result = np.full(NSIM, np.nan)
            return (result, "beta_conversion_error") if return_flag else result

        result = beta_rvs(betaScaled, kappa)
        if result is None or np.isnan(result).any() or np.isinf(result).any():
            result = np.full(NSIM, np.nan)
            return (result, "final_sample_invalid") if return_flag else result

        dprint(f"[DEBUG] Final result stats: min={np.nanmin(result):.4f}, max={np.nanmax(result):.4f}, mean={np.nanmean(result):.4f}")

        flag = "success"
        return (result, flag) if return_flag else result

    except OverflowError:
        result = np.full(NSIM, np.nan)
        return (result, "overflow_error") if return_flag else result
    except Exception as e:
        print(f"[ERROR] Simulation failed: {str(e)}")
        result = np.full(NSIM, np.nan)
        return (result, "unknown_exception") if return_flag else result


if __name__ == "__main__":
    # Тестовые параметры (как в примере)
    test_params = [
        1.8, 0.9, 0.008, 0.018, 1.4, 0.4,
        0.8, 0.04, 0.97, 50, 0.99, 70
    ]
    test_constants = [10**2, 10**9, 500]

    print("Тестирование исправленной функции...")
    print(f"Параметры: {len(test_params)} элементов")
    print(f"Константы: {len(test_constants)} элементов")

    result, flag = generate_data_evorflux_fixed(test_params, test_constants, return_flag=True)
    print(f"\nРезультат: {flag}")
    print(f"Размер результата: {len(result)}")
    print(f"NaN значений: {np.isnan(result).sum()}")

    if flag == "success":
        print("Успех! Статистики результата:")
        print(f"  min: {np.nanmin(result):.4f}")
        print(f"  max: {np.nanmax(result):.4f}")
        print(f"  mean: {np.nanmean(result):.4f}")
        print(f"  std: {np.nanstd(result):.4f}")

        # Визуализация (покажется только в интерактивной среде)
        plt.figure(figsize=(10, 6))
        plt.subplot(1, 2, 1)
        plt.hist(result, bins=50, alpha=0.7, density=True, edgecolor='black')
        plt.xlabel('Methylation Fraction'); plt.ylabel('Density')
        plt.title('Distribution of Simulated Methylation Values'); plt.grid(True, alpha=0.3)

        plt.subplot(1, 2, 2)
        hist, bin_edges = np.histogram(result, np.linspace(0, 1, 101))
        summary_stats = hist / np.sum(hist)
        bins = np.linspace(0, 1, 101)
        plt.bar(bins[:-1] + (bins[1:] - bins[:-1]) / 2, summary_stats,
                width=0.01, alpha=0.7, edgecolor='black')
        plt.xlabel('Fraction Methylated'); plt.ylabel('Probability Density')
        plt.title('Summary Statistics (как в SBI)'); plt.grid(True, alpha=0.3)
        plt.tight_layout()
        try:
            plt.show()
        except Exception:
            pass
    else:
        print(f"\n❌ Симуляция не удалась: {flag}")
