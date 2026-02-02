"""
Visualisation des Trajectoires Monte Carlo
==========================================
Graphiques des chemins de taux et du pricing autocall
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from autocall_hw1_pricer import YieldCurve, HullWhite1F, AutocallProduct, AutocallPricer

# Style des graphiques
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 11
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['axes.labelsize'] = 12


def plot_rate_paths(model, r0, T, n_paths=100, n_steps=500, seed=42, 
                    show_mean=True, show_ci=True, ax=None):
    """
    Trace les trajectoires du taux court.
    
    Args:
        model: Modèle HullWhite1F
        r0: Taux initial
        T: Horizon
        n_paths: Nombre de chemins à afficher
        n_steps: Nombre de pas de temps
        seed: Graine aléatoire
        show_mean: Afficher la moyenne
        show_ci: Afficher l'intervalle de confiance
        ax: Axes matplotlib (optionnel)
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(12, 7))
    
    times = np.linspace(0, T, n_steps)
    rates = model.simulate_rate(r0, times, n_paths, seed=seed, antithetic=False)
    
    # Tracer les chemins individuels
    for i in range(min(n_paths, 50)):  # Limiter pour la lisibilité
        ax.plot(times, rates[i, :] * 100, alpha=0.3, linewidth=0.8, color='steelblue')
    
    # Moyenne empirique
    if show_mean:
        mean_rate = np.mean(rates, axis=0)
        ax.plot(times, mean_rate * 100, 'r-', linewidth=2.5, label='Moyenne empirique')
        
        # Moyenne théorique
        theoretical_mean = np.array([r0 * np.exp(-model.a * t) + model.alpha(t) - model.alpha(0) * np.exp(-model.a * t) 
                                     for t in times])
        ax.plot(times, theoretical_mean * 100, 'g--', linewidth=2, label='Moyenne théorique')
    
    # Intervalle de confiance à 95%
    if show_ci:
        std_rate = np.std(rates, axis=0)
        mean_rate = np.mean(rates, axis=0)
        ax.fill_between(times, (mean_rate - 1.96*std_rate) * 100, 
                        (mean_rate + 1.96*std_rate) * 100, 
                        alpha=0.2, color='red', label='IC 95%')
    
    ax.set_xlabel('Temps (années)')
    ax.set_ylabel('Taux court r(t) (%)')
    ax.set_title(f'Simulation du Taux Court - Hull-White 1F\n(a={model.a}, σ={model.sigma}, {n_paths} chemins)')
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3)
    
    return ax


def plot_swap_rate_paths(model, r0, T, tenor=10, n_paths=100, n_steps=500, 
                         seed=42, barriers=None, ax=None):
    """
    Trace les trajectoires du taux swap (sous-jacent de l'autocall).
    
    Args:
        model: Modèle HullWhite1F
        r0: Taux initial
        T: Horizon
        tenor: Maturité du swap
        n_paths: Nombre de chemins
        n_steps: Nombre de pas de temps
        seed: Graine aléatoire
        barriers: Dict avec 'call' et/ou 'coupon' pour les barrières
        ax: Axes matplotlib
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(12, 7))
    
    times = np.linspace(0, T, n_steps)
    rates = model.simulate_rate(r0, times, n_paths, seed=seed, antithetic=False)
    
    # Calculer les taux swap pour chaque chemin et chaque instant
    swap_rates = np.zeros_like(rates)
    for i in range(n_paths):
        for j, t in enumerate(times):
            swap_rates[i, j] = model.swap_rate(t, rates[i, j], tenor)
    
    # Tracer les chemins
    for i in range(min(n_paths, 50)):
        ax.plot(times, swap_rates[i, :] * 100, alpha=0.3, linewidth=0.8, color='steelblue')
    
    # Moyenne
    mean_swap = np.mean(swap_rates, axis=0)
    ax.plot(times, mean_swap * 100, 'r-', linewidth=2.5, label='Moyenne')
    
    # IC 95%
    std_swap = np.std(swap_rates, axis=0)
    ax.fill_between(times, (mean_swap - 1.96*std_swap) * 100, 
                    (mean_swap + 1.96*std_swap) * 100, 
                    alpha=0.2, color='red', label='IC 95%')
    
    # Barrières
    if barriers:
        if 'call' in barriers:
            ax.axhline(y=barriers['call'] * 100, color='green', linestyle='--', 
                       linewidth=2, label=f"Barrière rappel ({barriers['call']*100:.1f}%)")
        if 'coupon' in barriers and barriers['coupon'] != barriers.get('call'):
            ax.axhline(y=barriers['coupon'] * 100, color='orange', linestyle=':', 
                       linewidth=2, label=f"Barrière coupon ({barriers['coupon']*100:.1f}%)")
    
    ax.set_xlabel('Temps (années)')
    ax.set_ylabel(f'Taux Swap {tenor}Y (%)')
    ax.set_title(f'Simulation du Taux Swap CMS{tenor}Y\n(a={model.a}, σ={model.sigma}, {n_paths} chemins)')
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3)
    
    return ax


def plot_autocall_paths_detailed(model, product, n_paths=20, n_steps=200, seed=42):
    """
    Trace les chemins avec indication des rappels et paiements de coupons.
    """
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    times = np.linspace(0, product.observation_dates[-1], n_steps)
    r0 = model.curve.forward_rate(0.001)
    rates = model.simulate_rate(r0, times, n_paths, seed=seed, antithetic=False)
    
    # Calculer les taux swap
    swap_rates = np.zeros_like(rates)
    for i in range(n_paths):
        for j, t in enumerate(times):
            swap_rates[i, j] = model.swap_rate(t, rates[i, j], product.underlying_tenor)
    
    # === Graphique 1: Chemins du taux court ===
    ax1 = axes[0, 0]
    for i in range(n_paths):
        ax1.plot(times, rates[i, :] * 100, alpha=0.6, linewidth=1)
    ax1.set_xlabel('Temps (années)')
    ax1.set_ylabel('Taux court r(t) (%)')
    ax1.set_title('Trajectoires du Taux Court')
    ax1.grid(True, alpha=0.3)
    
    # Marquer les dates d'observation
    for t_obs in product.observation_dates:
        ax1.axvline(x=t_obs, color='gray', linestyle='--', alpha=0.5)
    
    # === Graphique 2: Chemins du taux swap avec barrières ===
    ax2 = axes[0, 1]
    
    # Classifier les chemins
    called_early = []
    called_at_maturity = []
    
    for i in range(n_paths):
        call_time = None
        for t_obs in product.observation_dates:
            idx = np.argmin(np.abs(times - t_obs))
            if swap_rates[i, idx] >= product.call_barrier:
                call_time = t_obs
                break
        
        if call_time is not None and call_time < product.observation_dates[-1]:
            called_early.append((i, call_time))
        else:
            called_at_maturity.append(i)
    
    # Tracer les chemins rappelés tôt (vert)
    for i, call_time in called_early:
        idx = np.argmin(np.abs(times - call_time))
        ax2.plot(times[:idx+1], swap_rates[i, :idx+1] * 100, 
                 color='green', alpha=0.7, linewidth=1.2)
        ax2.scatter([call_time], [swap_rates[i, idx] * 100], 
                    color='green', s=100, zorder=5, marker='^')
    
    # Tracer les chemins allant à maturité (bleu/rouge selon condition)
    for i in called_at_maturity:
        final_idx = len(times) - 1
        final_swap = swap_rates[i, final_idx]
        color = 'blue' if final_swap >= product.coupon_barrier else 'red'
        ax2.plot(times, swap_rates[i, :] * 100, color=color, alpha=0.5, linewidth=1)
        ax2.scatter([times[-1]], [final_swap * 100], color=color, s=80, zorder=5)
    
    # Barrières
    ax2.axhline(y=product.call_barrier * 100, color='green', linestyle='--', 
                linewidth=2, label=f"Barrière rappel ({product.call_barrier*100:.1f}%)")
    ax2.axhline(y=product.coupon_barrier * 100, color='orange', linestyle=':', 
                linewidth=2, label=f"Barrière coupon ({product.coupon_barrier*100:.1f}%)")
    
    # Dates d'observation
    for t_obs in product.observation_dates:
        ax2.axvline(x=t_obs, color='gray', linestyle='--', alpha=0.5)
    
    ax2.set_xlabel('Temps (années)')
    ax2.set_ylabel(f'Taux Swap CMS{int(product.underlying_tenor)}Y (%)')
    ax2.set_title('Trajectoires du Sous-Jacent avec Rappels\n(▲ = rappel anticipé, ● maturité)')
    ax2.legend(loc='upper right')
    ax2.grid(True, alpha=0.3)
    
    # === Graphique 3: Distribution des temps de rappel ===
    ax3 = axes[1, 0]
    
    # Simuler plus de chemins pour l'histogramme
    n_sim = 5000
    rates_sim = model.simulate_rate(r0, times, n_sim, seed=seed+1, antithetic=True)
    call_times = []
    
    for i in range(n_sim):
        call_time = product.observation_dates[-1]  # Par défaut: maturité
        for t_obs in product.observation_dates:
            idx = np.argmin(np.abs(times - t_obs))
            swap = model.swap_rate(t_obs, rates_sim[i, idx], product.underlying_tenor)
            if swap >= product.call_barrier:
                call_time = t_obs
                break
        call_times.append(call_time)
    
    # Histogramme
    bins = product.observation_dates + [product.observation_dates[-1] + 0.5]
    bins = [t - 0.25 for t in product.observation_dates] + [product.observation_dates[-1] + 0.25]
    
    counts, _, patches = ax3.hist(call_times, bins=len(product.observation_dates), 
                                   edgecolor='black', alpha=0.7, color='steelblue',
                                   align='mid')
    
    # Ajouter les pourcentages
    total = len(call_times)
    for t_obs in product.observation_dates:
        count = sum(1 for t in call_times if abs(t - t_obs) < 0.1)
        pct = count / total * 100
        ax3.annotate(f'{pct:.1f}%', xy=(t_obs, count), ha='center', va='bottom', fontsize=10)
    
    ax3.set_xlabel('Date de rappel (années)')
    ax3.set_ylabel('Nombre de chemins')
    ax3.set_title(f'Distribution des Temps de Rappel\n({n_sim} simulations)')
    ax3.set_xticks(product.observation_dates)
    ax3.grid(True, alpha=0.3, axis='y')
    
    # === Graphique 4: Distribution des payoffs actualisés ===
    ax4 = axes[1, 1]
    
    # Calculer les payoffs
    pricer = AutocallPricer(model, product, n_paths=5000, seed=seed+2)
    result = pricer.price()
    payoffs = result['payoffs']
    
    ax4.hist(payoffs, bins=50, edgecolor='black', alpha=0.7, color='steelblue', density=True)
    ax4.axvline(x=result['price'], color='red', linestyle='-', linewidth=2, 
                label=f"Prix = {result['price']:.2f}")
    ax4.axvline(x=product.nominal, color='green', linestyle='--', linewidth=1.5, 
                label=f"Nominal = {product.nominal:.0f}")
    
    ax4.set_xlabel('Payoff actualisé')
    ax4.set_ylabel('Densité')
    ax4.set_title(f"Distribution des Payoffs Actualisés\n(Prix = {result['price']:.2f} ± {1.96*result['std_error']:.2f})")
    ax4.legend(loc='upper right')
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig


def plot_yield_curve_evolution(model, r0, T, n_paths=10, n_snapshots=5, seed=42):
    """
    Trace l'évolution de la courbe des taux le long des chemins.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    times = np.linspace(0, T, 100)
    rates = model.simulate_rate(r0, times, n_paths, seed=seed, antithetic=False)
    
    snapshot_times = np.linspace(0, T, n_snapshots + 1)[1:]  # Exclure t=0
    maturities = np.linspace(0.5, 30, 60)
    
    # === Graphique 1: Courbes des taux à différents instants ===
    ax1 = axes[0]
    
    colors = plt.cm.viridis(np.linspace(0, 1, n_snapshots))
    
    # Courbe initiale
    initial_yields = [model.curve.zero_rate(m) * 100 for m in maturities]
    ax1.plot(maturities, initial_yields, 'k-', linewidth=2.5, label='t=0 (initiale)')
    
    # Courbes à différents instants pour un chemin donné
    path_idx = 0
    for i, t_snap in enumerate(snapshot_times):
        idx = np.argmin(np.abs(times - t_snap))
        r_t = rates[path_idx, idx]
        
        yields = []
        for m in maturities:
            if m > 0:
                P_tT = model.zero_coupon_price(t_snap, t_snap + m, r_t)
                y = -np.log(P_tT) / m * 100
                yields.append(y)
            else:
                yields.append(r_t * 100)
        
        ax1.plot(maturities, yields, color=colors[i], linewidth=1.5, 
                 label=f't={t_snap:.1f}Y (r={r_t*100:.2f}%)')
    
    ax1.set_xlabel('Maturité (années)')
    ax1.set_ylabel('Taux zéro-coupon (%)')
    ax1.set_title('Évolution de la Courbe des Taux\n(un chemin)')
    ax1.legend(loc='lower right', fontsize=9)
    ax1.grid(True, alpha=0.3)
    
    # === Graphique 2: Fan chart de la courbe à t=T ===
    ax2 = axes[1]
    
    # Simuler plus de chemins
    n_sim = 1000
    rates_sim = model.simulate_rate(r0, times, n_sim, seed=seed+10, antithetic=True)
    final_idx = len(times) - 1
    
    # Calculer les courbes finales pour tous les chemins
    all_yields = np.zeros((n_sim, len(maturities)))
    for i in range(n_sim):
        r_T = rates_sim[i, final_idx]
        for j, m in enumerate(maturities):
            P_tT = model.zero_coupon_price(T, T + m, r_T)
            all_yields[i, j] = -np.log(P_tT) / m * 100
    
    # Percentiles
    percentiles = [5, 25, 50, 75, 95]
    pct_values = np.percentile(all_yields, percentiles, axis=0)
    
    ax2.fill_between(maturities, pct_values[0], pct_values[4], alpha=0.2, color='blue', label='5-95%')
    ax2.fill_between(maturities, pct_values[1], pct_values[3], alpha=0.4, color='blue', label='25-75%')
    ax2.plot(maturities, pct_values[2], 'b-', linewidth=2, label='Médiane')
    ax2.plot(maturities, initial_yields, 'k--', linewidth=1.5, label='Courbe initiale')
    
    ax2.set_xlabel('Maturité (années)')
    ax2.set_ylabel('Taux zéro-coupon (%)')
    ax2.set_title(f'Distribution de la Courbe des Taux à t={T}Y\n({n_sim} simulations)')
    ax2.legend(loc='lower right')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig


def plot_greeks_sensitivity(model, product, param_name, param_range, base_value, n_paths=10000):
    """
    Trace la sensibilité du prix à un paramètre.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    prices = []
    std_errors = []
    
    for param in param_range:
        if param_name == 'sigma':
            test_model = HullWhite1F(model.a, param, model.curve)
        elif param_name == 'a':
            test_model = HullWhite1F(param, model.sigma, model.curve)
        elif param_name == 'call_barrier':
            test_product = AutocallProduct(
                product.nominal, product.observation_dates, param,
                product.coupons, product.underlying_tenor,
                product.coupon_barrier, product.memory_coupon
            )
            test_model = model
            pricer = AutocallPricer(test_model, test_product, n_paths=n_paths, seed=42)
            result = pricer.price()
            prices.append(result['price'])
            std_errors.append(result['std_error'])
            continue
        else:
            raise ValueError(f"Paramètre inconnu: {param_name}")
        
        pricer = AutocallPricer(test_model, product, n_paths=n_paths, seed=42)
        result = pricer.price()
        prices.append(result['price'])
        std_errors.append(result['std_error'])
    
    prices = np.array(prices)
    std_errors = np.array(std_errors)
    
    # Graphique 1: Prix vs paramètre
    ax1 = axes[0]
    if param_name in ['sigma', 'call_barrier']:
        x_plot = np.array(param_range) * 100
        xlabel = f'{param_name} (%)'
        base_plot = base_value * 100
    else:
        x_plot = param_range
        xlabel = param_name
        base_plot = base_value
    
    ax1.plot(x_plot, prices, 'b-', linewidth=2, marker='o')
    ax1.fill_between(x_plot, prices - 1.96*std_errors, prices + 1.96*std_errors, alpha=0.3)
    ax1.axvline(x=base_plot, color='red', linestyle='--', label=f'Valeur de base')
    ax1.set_xlabel(xlabel)
    ax1.set_ylabel('Prix')
    ax1.set_title(f'Sensibilité du Prix à {param_name}')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Graphique 2: Dérivée numérique (Greek)
    ax2 = axes[1]
    
    # Calcul de la dérivée par différences finies centrées
    dparam = param_range[1] - param_range[0]
    derivatives = np.gradient(prices, dparam)
    
    ax2.plot(x_plot, derivatives, 'g-', linewidth=2, marker='s')
    ax2.axvline(x=base_plot, color='red', linestyle='--', label='Valeur de base')
    ax2.axhline(y=0, color='gray', linestyle='-', alpha=0.5)
    ax2.set_xlabel(xlabel)
    ax2.set_ylabel(f'∂Prix/∂{param_name}')
    ax2.set_title(f'Sensibilité (Greek) par rapport à {param_name}')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig


def main():
    """Génère tous les graphiques."""
    
    print("=" * 70)
    print("GÉNÉRATION DES GRAPHIQUES - AUTOCALL HULL-WHITE 1F")
    print("=" * 70)
    
    # Configuration
    maturities = np.array([0.25, 0.5, 1, 2, 3, 5, 7, 10, 15, 20, 30])
    zero_rates = np.array([0.025, 0.026, 0.027, 0.028, 0.029, 0.030, 0.031, 0.032, 0.033, 0.034, 0.035])
    
    curve = YieldCurve(maturities, zero_rates)
    model = HullWhite1F(a=0.03, sigma=0.01, curve=curve)
    r0 = curve.forward_rate(0.001)
    
    product = AutocallProduct(
        nominal=100.0,
        observation_dates=[1.0, 2.0, 3.0, 4.0, 5.0],
        call_barrier=0.030,
        coupons=[0.05, 0.05, 0.05, 0.05, 0.05],
        underlying_tenor=10.0,
        coupon_barrier=0.025,
        memory_coupon=True,
        protection_barrier=0.015
    )
    
    # === Figure 1: Trajectoires du taux court ===
    print("\n[1] Trajectoires du taux court...")
    fig1, ax1 = plt.subplots(figsize=(12, 7))
    plot_rate_paths(model, r0, T=5, n_paths=200, seed=42, ax=ax1)
    fig1.savefig('/home/claude/fig1_rate_paths.png', dpi=150, bbox_inches='tight')
    plt.close(fig1)
    
    # === Figure 2: Trajectoires du taux swap ===
    print("[2] Trajectoires du taux swap...")
    fig2, ax2 = plt.subplots(figsize=(12, 7))
    plot_swap_rate_paths(model, r0, T=5, tenor=10, n_paths=200, seed=42,
                         barriers={'call': 0.030, 'coupon': 0.025}, ax=ax2)
    fig2.savefig('/home/claude/fig2_swap_paths.png', dpi=150, bbox_inches='tight')
    plt.close(fig2)
    
    # === Figure 3: Analyse détaillée de l'autocall ===
    print("[3] Analyse détaillée (4 panels)...")
    fig3 = plot_autocall_paths_detailed(model, product, n_paths=30, seed=42)
    fig3.savefig('/home/claude/fig3_autocall_detailed.png', dpi=150, bbox_inches='tight')
    plt.close(fig3)
    
    # === Figure 4: Évolution de la courbe des taux ===
    print("[4] Évolution de la courbe des taux...")
    fig4 = plot_yield_curve_evolution(model, r0, T=5, n_paths=10, seed=42)
    fig4.savefig('/home/claude/fig4_yield_curve_evolution.png', dpi=150, bbox_inches='tight')
    plt.close(fig4)
    
    # === Figure 5: Sensibilité à sigma ===
    print("[5] Sensibilité à la volatilité...")
    sigma_range = np.linspace(0.005, 0.020, 10)
    fig5 = plot_greeks_sensitivity(model, product, 'sigma', sigma_range, 0.01, n_paths=5000)
    fig5.savefig('/home/claude/fig5_sensitivity_sigma.png', dpi=150, bbox_inches='tight')
    plt.close(fig5)
    
    # === Figure 6: Sensibilité à la barrière ===
    print("[6] Sensibilité à la barrière de rappel...")
    barrier_range = np.linspace(0.020, 0.040, 10)
    fig6 = plot_greeks_sensitivity(model, product, 'call_barrier', barrier_range, 0.030, n_paths=5000)
    fig6.savefig('/home/claude/fig6_sensitivity_barrier.png', dpi=150, bbox_inches='tight')
    plt.close(fig6)
    
    # === Figure 7: Comparaison de plusieurs chemins individuels ===
    print("[7] Chemins individuels détaillés...")
    fig7, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    times = np.linspace(0, 5, 200)
    rates = model.simulate_rate(r0, times, 6, seed=123, antithetic=False)
    
    for idx, ax in enumerate(axes.flatten()):
        # Taux swap le long du chemin
        swap_path = [model.swap_rate(t, rates[idx, i], 10) for i, t in enumerate(times)]
        
        ax.plot(times, np.array(swap_path) * 100, 'b-', linewidth=1.5)
        ax.axhline(y=3.0, color='green', linestyle='--', linewidth=1.5, label='Barrière rappel')
        ax.axhline(y=2.5, color='orange', linestyle=':', linewidth=1.5, label='Barrière coupon')
        
        # Marquer le rappel si applicable
        for t_obs in product.observation_dates:
            i_obs = np.argmin(np.abs(times - t_obs))
            if swap_path[i_obs] >= 0.030:
                ax.scatter([t_obs], [swap_path[i_obs] * 100], color='green', s=150, 
                          marker='^', zorder=5, label='Rappel')
                ax.axvline(x=t_obs, color='green', alpha=0.3)
                break
            ax.axvline(x=t_obs, color='gray', linestyle='--', alpha=0.3)
        
        ax.set_title(f'Chemin #{idx+1}')
        ax.set_xlabel('Temps (années)')
        ax.set_ylabel('CMS 10Y (%)')
        ax.grid(True, alpha=0.3)
        ax.set_ylim([2.0, 4.5])
        if idx == 0:
            ax.legend(loc='upper right', fontsize=8)
    
    fig7.suptitle('Exemples de Chemins Individuels du Sous-Jacent', fontsize=14, y=1.02)
    plt.tight_layout()
    fig7.savefig('/home/claude/fig7_individual_paths.png', dpi=150, bbox_inches='tight')
    plt.close(fig7)
    
    print("\n" + "=" * 70)
    print("GRAPHIQUES GÉNÉRÉS AVEC SUCCÈS")
    print("=" * 70)
    
    return True


if __name__ == "__main__":
    main()
