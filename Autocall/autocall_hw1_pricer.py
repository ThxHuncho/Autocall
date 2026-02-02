"""
Pricer Autocall sur Taux d'Intérêt
==================================
Modèle Hull-White 1 Facteur avec simulation Monte Carlo

Auteur: Documentation Quantitative
Date: 2025
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Callable
from scipy.interpolate import CubicSpline
from scipy.stats import norm
import warnings

# Compatibilité NumPy < 2.0 et >= 2.0
def trapz_compat(y, x):
    """Wrapper pour np.trapz/np.trapezoid selon la version de NumPy."""
    if hasattr(np, 'trapezoid'):
        return np.trapezoid(y, x)
    else:
        return np.trapz(y, x)


# =============================================================================
# Courbe des Taux
# =============================================================================

@dataclass
class YieldCurve:
    """
    Représente une courbe des taux zéro-coupon.
    
    Attributes:
        maturities: Maturités en années
        zero_rates: Taux zéro-coupon (en décimal, ex: 0.03 pour 3%)
    """
    maturities: np.ndarray
    zero_rates: np.ndarray
    _spline: CubicSpline = field(init=False, repr=False)
    
    def __post_init__(self):
        """Initialise l'interpolation spline."""
        self.maturities = np.asarray(self.maturities)
        self.zero_rates = np.asarray(self.zero_rates)
        
        # Ajouter le point t=0 si absent
        if self.maturities[0] > 0:
            self.maturities = np.concatenate([[0], self.maturities])
            self.zero_rates = np.concatenate([[self.zero_rates[0]], self.zero_rates])
        
        self._spline = CubicSpline(self.maturities, self.zero_rates)
    
    def zero_rate(self, t: float) -> float:
        """Retourne le taux zéro-coupon pour la maturité t."""
        t = np.maximum(t, 1e-10)
        return float(self._spline(t))
    
    def discount_factor(self, t: float) -> float:
        """Retourne le facteur d'actualisation P(0,t)."""
        if t <= 0:
            return 1.0
        return np.exp(-self.zero_rate(t) * t)
    
    def forward_rate(self, t: float, dt: float = 1e-4) -> float:
        """
        Retourne le taux forward instantané f(0,t).
        
        f(0,t) = -d/dt [ln P(0,t)]
        """
        t = np.maximum(t, dt)
        P_t = self.discount_factor(t)
        P_t_dt = self.discount_factor(t + dt)
        return -np.log(P_t_dt / P_t) / dt
    
    def forward_rate_derivative(self, t: float, dt: float = 1e-4) -> float:
        """Retourne df(0,t)/dt."""
        f_plus = self.forward_rate(t + dt)
        f_minus = self.forward_rate(t - dt) if t > dt else self.forward_rate(t)
        return (f_plus - f_minus) / (2 * dt if t > dt else dt)


# =============================================================================
# Modèle Hull-White 1 Facteur
# =============================================================================

@dataclass
class HullWhite1F:
    """
    Modèle Hull-White 1 Facteur.
    
    dr(t) = [θ(t) - a·r(t)]dt + σ·dW(t)
    
    Attributes:
        a: Vitesse de retour à la moyenne (mean reversion)
        sigma: Volatilité du taux court
        curve: Courbe des taux pour la calibration
    """
    a: float
    sigma: float
    curve: YieldCurve
    
    def __post_init__(self):
        """Validation des paramètres."""
        if self.a <= 0:
            raise ValueError("Le paramètre a doit être strictement positif")
        if self.sigma <= 0:
            raise ValueError("Le paramètre sigma doit être strictement positif")
    
    def theta(self, t: float) -> float:
        """
        Fonction θ(t) calibrée sur la courbe des taux.
        
        θ(t) = ∂f(0,t)/∂t + a·f(0,t) + (σ²/2a)·(1 - exp(-2at))
        """
        f_t = self.curve.forward_rate(t)
        df_dt = self.curve.forward_rate_derivative(t)
        return df_dt + self.a * f_t + (self.sigma**2 / (2 * self.a)) * (1 - np.exp(-2 * self.a * t))
    
    def alpha(self, t: float) -> float:
        """
        Fonction α(t) pour la simulation exacte.
        
        α(t) = f(0,t) + (σ²/2a²)·(1 - exp(-at))²
        """
        f_t = self.curve.forward_rate(t)
        factor = (1 - np.exp(-self.a * t))**2
        return f_t + (self.sigma**2 / (2 * self.a**2)) * factor
    
    def B(self, t: float, T: float) -> float:
        """Fonction B(t,T) pour le pricing des zéro-coupons."""
        return (1 - np.exp(-self.a * (T - t))) / self.a
    
    def A(self, t: float, T: float) -> float:
        """Fonction A(t,T) pour le pricing des zéro-coupons."""
        P_0_T = self.curve.discount_factor(T)
        P_0_t = self.curve.discount_factor(t)
        f_0_t = self.curve.forward_rate(t)
        B_tT = self.B(t, T)
        
        exponent = B_tT * f_0_t - (self.sigma**2 / (4 * self.a)) * B_tT**2 * (1 - np.exp(-2 * self.a * t))
        return (P_0_T / P_0_t) * np.exp(exponent)
    
    def zero_coupon_price(self, t: float, T: float, r_t: float) -> float:
        """
        Prix d'un zéro-coupon à l'instant t pour maturité T.
        
        P(t,T) = A(t,T) · exp(-B(t,T) · r(t))
        """
        if t >= T:
            return 1.0
        return self.A(t, T) * np.exp(-self.B(t, T) * r_t)
    
    def swap_rate(self, t: float, r_t: float, tenor: float, freq: int = 2) -> float:
        """
        Calcule le taux swap à l'instant t.
        
        Args:
            t: Instant actuel
            r_t: Taux court actuel
            tenor: Maturité du swap (en années)
            freq: Fréquence des paiements par an
        
        Returns:
            Taux swap
        """
        n_payments = int(tenor * freq)
        payment_times = np.array([(i + 1) / freq for i in range(n_payments)])
        
        # Prix des zéro-coupons
        zc_prices = np.array([self.zero_coupon_price(t, t + tau, r_t) for tau in payment_times])
        
        # Taux swap = (1 - P(t,T)) / Σ δ_i P(t,T_i)
        delta = 1.0 / freq
        annuity = delta * np.sum(zc_prices)
        
        return (1 - zc_prices[-1]) / annuity
    
    def simulate_rate(
        self,
        r0: float,
        times: np.ndarray,
        n_paths: int,
        seed: Optional[int] = None,
        antithetic: bool = True
    ) -> np.ndarray:
        """
        Simule les trajectoires du taux court.
        
        Args:
            r0: Taux court initial
            times: Grille de temps
            n_paths: Nombre de trajectoires
            seed: Graine pour la reproductibilité
            antithetic: Utiliser les variables antithétiques
        
        Returns:
            Matrice (n_paths, len(times)) des taux simulés
        """
        if seed is not None:
            np.random.seed(seed)
        
        n_times = len(times)
        
        # Avec variables antithétiques, on simule la moitié des chemins
        if antithetic:
            n_sim = n_paths // 2
        else:
            n_sim = n_paths
        
        rates = np.zeros((n_sim, n_times))
        rates[:, 0] = r0
        
        for i in range(1, n_times):
            dt = times[i] - times[i-1]
            t_prev = times[i-1]
            t_curr = times[i]
            
            # Paramètres de la distribution conditionnelle
            exp_adt = np.exp(-self.a * dt)
            mean_factor = rates[:, i-1] * exp_adt + self.alpha(t_curr) - self.alpha(t_prev) * exp_adt
            std = self.sigma * np.sqrt((1 - np.exp(-2 * self.a * dt)) / (2 * self.a))
            
            # Simulation
            Z = np.random.standard_normal(n_sim)
            rates[:, i] = mean_factor + std * Z
        
        if antithetic:
            # Chemins antithétiques
            rates_anti = np.zeros((n_sim, n_times))
            rates_anti[:, 0] = r0
            
            for i in range(1, n_times):
                dt = times[i] - times[i-1]
                t_prev = times[i-1]
                t_curr = times[i]
                
                exp_adt = np.exp(-self.a * dt)
                mean_factor = rates_anti[:, i-1] * exp_adt + self.alpha(t_curr) - self.alpha(t_prev) * exp_adt
                std = self.sigma * np.sqrt((1 - np.exp(-2 * self.a * dt)) / (2 * self.a))
                
                # Utiliser -Z au lieu de Z
                Z = np.random.standard_normal(n_sim)
                rates_anti[:, i] = mean_factor - std * Z
            
            # Combiner
            rates = np.vstack([rates, rates_anti])
        
        return rates
    
    def compute_discount_factors(
        self,
        rates: np.ndarray,
        times: np.ndarray
    ) -> np.ndarray:
        """
        Calcule les facteurs d'actualisation le long des trajectoires.
        
        Args:
            rates: Matrice (n_paths, n_times) des taux
            times: Grille de temps
        
        Returns:
            Vecteur des facteurs d'actualisation finaux pour chaque chemin
        """
        n_paths, n_times = rates.shape
        
        # Intégrale par trapèzes
        integral = np.zeros(n_paths)
        for i in range(1, n_times):
            dt = times[i] - times[i-1]
            integral += 0.5 * (rates[:, i-1] + rates[:, i]) * dt
        
        return np.exp(-integral)


# =============================================================================
# Produit Autocall
# =============================================================================

@dataclass
class AutocallProduct:
    """
    Définition d'un produit autocallable sur taux.
    
    Attributes:
        nominal: Nominal du produit
        observation_dates: Dates d'observation (en années)
        call_barrier: Barrière de rappel (niveau du taux)
        coupons: Coupons payés à chaque date si rappel (ou accumulés)
        underlying_tenor: Maturité du taux swap sous-jacent (ex: 10Y)
        coupon_barrier: Barrière pour le paiement du coupon (si différent du call)
        memory_coupon: True si les coupons non payés sont mémorisés
        protection_barrier: Barrière de protection du capital à maturité
    """
    nominal: float
    observation_dates: List[float]
    call_barrier: float
    coupons: List[float]
    underlying_tenor: float = 10.0
    coupon_barrier: Optional[float] = None
    memory_coupon: bool = False
    protection_barrier: Optional[float] = None
    
    def __post_init__(self):
        """Validation et initialisation."""
        if len(self.coupons) != len(self.observation_dates):
            raise ValueError("Le nombre de coupons doit égaler le nombre de dates d'observation")
        
        if self.coupon_barrier is None:
            self.coupon_barrier = self.call_barrier
        
        self.observation_dates = sorted(self.observation_dates)


# =============================================================================
# Pricer Monte Carlo
# =============================================================================

@dataclass
class AutocallPricer:
    """
    Pricer Monte Carlo pour autocall sur taux.
    
    Attributes:
        model: Modèle Hull-White 1 facteur
        product: Produit autocall
        n_paths: Nombre de simulations Monte Carlo
        steps_per_year: Nombre de pas de temps par an
        seed: Graine aléatoire
    """
    model: HullWhite1F
    product: AutocallProduct
    n_paths: int = 100000
    steps_per_year: int = 12
    seed: Optional[int] = 42
    
    def _build_time_grid(self) -> Tuple[np.ndarray, List[int]]:
        """
        Construit la grille de temps et identifie les indices des dates d'observation.
        
        Returns:
            times: Grille de temps complète
            obs_indices: Indices des dates d'observation dans la grille
        """
        T_max = self.product.observation_dates[-1]
        n_steps = int(T_max * self.steps_per_year) + 1
        times = np.linspace(0, T_max, n_steps)
        
        # Ajouter les dates d'observation exactes
        all_times = np.unique(np.concatenate([times, self.product.observation_dates]))
        all_times.sort()
        
        # Trouver les indices des dates d'observation
        obs_indices = []
        for t_obs in self.product.observation_dates:
            idx = np.argmin(np.abs(all_times - t_obs))
            obs_indices.append(idx)
        
        return all_times, obs_indices
    
    def price(self) -> dict:
        """
        Calcule le prix de l'autocall par Monte Carlo.
        
        Returns:
            Dictionnaire avec le prix, l'erreur standard, et les statistiques
        """
        # Construction de la grille
        times, obs_indices = self._build_time_grid()
        
        # Taux initial (spot)
        r0 = self.model.curve.forward_rate(0.001)
        
        # Simulation des taux
        rates = self.model.simulate_rate(
            r0=r0,
            times=times,
            n_paths=self.n_paths,
            seed=self.seed,
            antithetic=True
        )
        
        n_paths = rates.shape[0]
        
        # Initialisation des payoffs
        payoffs = np.zeros(n_paths)
        call_times = np.full(n_paths, np.inf)
        coupons_paid = np.zeros(n_paths)
        
        # Variables pour l'effet mémoire
        if self.product.memory_coupon:
            accumulated_coupons = np.zeros(n_paths)
        
        # Parcours des dates d'observation
        not_called = np.ones(n_paths, dtype=bool)
        
        for i, (t_obs, idx) in enumerate(zip(self.product.observation_dates, obs_indices)):
            if not np.any(not_called):
                break
            
            # Calcul du taux swap pour chaque chemin actif
            active_paths = np.where(not_called)[0]
            swap_rates = np.array([
                self.model.swap_rate(t_obs, rates[p, idx], self.product.underlying_tenor)
                for p in active_paths
            ])
            
            # Vérification de la condition de coupon (Phoenix)
            if self.product.memory_coupon:
                coupon_condition = swap_rates >= self.product.coupon_barrier
                accumulated_coupons[active_paths[coupon_condition]] += self.product.coupons[i]
            
            # Vérification de la condition de rappel
            call_condition = swap_rates >= self.product.call_barrier
            called_paths = active_paths[call_condition]
            
            if len(called_paths) > 0:
                call_times[called_paths] = t_obs
                
                # Calcul du facteur d'actualisation jusqu'à t_obs
                for p in called_paths:
                    # Intégrale du taux pour l'actualisation
                    integral = trapz_compat(rates[p, :idx+1], times[:idx+1])
                    df = np.exp(-integral)
                    
                    # Payoff = Nominal + Coupon(s)
                    if self.product.memory_coupon:
                        coupon_total = accumulated_coupons[p]
                    else:
                        coupon_total = sum(self.product.coupons[:i+1])
                    
                    payoffs[p] = df * (self.product.nominal + coupon_total * self.product.nominal)
                    coupons_paid[p] = coupon_total
                
                not_called[called_paths] = False
        
        # Traitement des chemins non rappelés (maturité)
        non_called_paths = np.where(not_called)[0]
        T_final = self.product.observation_dates[-1]
        idx_final = obs_indices[-1]
        
        for p in non_called_paths:
            # Facteur d'actualisation
            integral = trapz_compat(rates[p, :idx_final+1], times[:idx_final+1])
            df = np.exp(-integral)
            
            # Taux swap final
            swap_final = self.model.swap_rate(T_final, rates[p, idx_final], self.product.underlying_tenor)
            
            # Payoff à maturité
            if self.product.protection_barrier is not None and swap_final < self.product.protection_barrier:
                # Perte en capital proportionnelle
                loss_ratio = swap_final / self.product.protection_barrier
                principal = self.product.nominal * loss_ratio
            else:
                principal = self.product.nominal
            
            # Coupon final si condition remplie
            if swap_final >= self.product.coupon_barrier:
                if self.product.memory_coupon:
                    final_coupon = accumulated_coupons[p] + self.product.coupons[-1]
                else:
                    final_coupon = self.product.coupons[-1]
            else:
                final_coupon = 0.0
            
            payoffs[p] = df * (principal + final_coupon * self.product.nominal)
            call_times[p] = T_final
            coupons_paid[p] = final_coupon
        
        # Statistiques
        price = np.mean(payoffs)
        std_error = np.std(payoffs) / np.sqrt(n_paths)
        
        # Probabilités de rappel par date
        call_probs = {}
        for i, t_obs in enumerate(self.product.observation_dates):
            call_probs[f"T={t_obs}"] = np.mean(call_times == t_obs)
        call_probs["Maturité"] = np.mean(call_times == T_final)
        
        return {
            "price": price,
            "std_error": std_error,
            "confidence_95": (price - 1.96 * std_error, price + 1.96 * std_error),
            "mean_coupon": np.mean(coupons_paid),
            "mean_call_time": np.mean(call_times[call_times < np.inf]),
            "call_probabilities": call_probs,
            "n_paths": n_paths,
            "payoffs": payoffs  # Pour analyse approfondie
        }
    
    def compute_greeks(self, bump_size: float = 0.0001) -> dict:
        """
        Calcule les sensibilités par bump and revalue.
        
        Args:
            bump_size: Taille du bump pour les différences finies
        
        Returns:
            Dictionnaire des Greeks
        """
        # Prix de base
        base_result = self.price()
        base_price = base_result["price"]
        
        # Delta (sensibilité au taux initial)
        # Bump de la courbe des taux
        curve_bumped_up = YieldCurve(
            self.model.curve.maturities.copy(),
            self.model.curve.zero_rates + bump_size
        )
        curve_bumped_down = YieldCurve(
            self.model.curve.maturities.copy(),
            self.model.curve.zero_rates - bump_size
        )
        
        model_up = HullWhite1F(self.model.a, self.model.sigma, curve_bumped_up)
        model_down = HullWhite1F(self.model.a, self.model.sigma, curve_bumped_down)
        
        pricer_up = AutocallPricer(model_up, self.product, self.n_paths, self.steps_per_year, self.seed)
        pricer_down = AutocallPricer(model_down, self.product, self.n_paths, self.steps_per_year, self.seed)
        
        price_up = pricer_up.price()["price"]
        price_down = pricer_down.price()["price"]
        
        delta = (price_up - price_down) / (2 * bump_size)
        gamma = (price_up - 2 * base_price + price_down) / (bump_size ** 2)
        
        # Vega (sensibilité à sigma)
        sigma_bump = 0.001
        model_vega_up = HullWhite1F(self.model.a, self.model.sigma + sigma_bump, self.model.curve)
        model_vega_down = HullWhite1F(self.model.a, self.model.sigma - sigma_bump, self.model.curve)
        
        pricer_vega_up = AutocallPricer(model_vega_up, self.product, self.n_paths, self.steps_per_year, self.seed)
        pricer_vega_down = AutocallPricer(model_vega_down, self.product, self.n_paths, self.steps_per_year, self.seed)
        
        vega = (pricer_vega_up.price()["price"] - pricer_vega_down.price()["price"]) / (2 * sigma_bump)
        
        # Kappa (sensibilité à a)
        a_bump = 0.01
        model_kappa_up = HullWhite1F(self.model.a + a_bump, self.model.sigma, self.model.curve)
        model_kappa_down = HullWhite1F(self.model.a - a_bump, self.model.sigma, self.model.curve)
        
        pricer_kappa_up = AutocallPricer(model_kappa_up, self.product, self.n_paths, self.steps_per_year, self.seed)
        pricer_kappa_down = AutocallPricer(model_kappa_down, self.product, self.n_paths, self.steps_per_year, self.seed)
        
        kappa = (pricer_kappa_up.price()["price"] - pricer_kappa_down.price()["price"]) / (2 * a_bump)
        
        return {
            "delta": delta,
            "gamma": gamma,
            "vega": vega,
            "kappa": kappa
        }


# =============================================================================
# Exemple d'utilisation
# =============================================================================

def main():
    """Exemple de pricing d'un autocall sur CMS 10Y."""
    
    print("=" * 70)
    print("PRICER AUTOCALL SUR TAUX - MODÈLE HULL-WHITE 1 FACTEUR")
    print("=" * 70)
    
    # 1. Définition de la courbe des taux (exemple: courbe EUR)
    print("\n[1] Construction de la courbe des taux")
    maturities = np.array([0.25, 0.5, 1, 2, 3, 5, 7, 10, 15, 20, 30])
    zero_rates = np.array([0.025, 0.026, 0.027, 0.028, 0.029, 0.030, 0.031, 0.032, 0.033, 0.034, 0.035])
    
    curve = YieldCurve(maturities, zero_rates)
    print(f"   Taux 1Y: {curve.zero_rate(1):.2%}")
    print(f"   Taux 5Y: {curve.zero_rate(5):.2%}")
    print(f"   Taux 10Y: {curve.zero_rate(10):.2%}")
    print(f"   Forward 5Y: {curve.forward_rate(5):.2%}")
    
    # 2. Paramètres du modèle Hull-White
    print("\n[2] Paramètres du modèle Hull-White 1F")
    a = 0.03      # Mean reversion speed
    sigma = 0.01  # Volatilité
    
    model = HullWhite1F(a=a, sigma=sigma, curve=curve)
    print(f"   Mean reversion (a): {a}")
    print(f"   Volatilité (σ): {sigma}")
    print(f"   θ(1Y): {model.theta(1):.4f}")
    print(f"   θ(5Y): {model.theta(5):.4f}")
    
    # 3. Définition du produit autocall
    print("\n[3] Définition du produit Autocall")
    product = AutocallProduct(
        nominal=100.0,
        observation_dates=[1.0, 2.0, 3.0, 4.0, 5.0],  # Observations annuelles
        call_barrier=0.030,  # Rappel si CMS10Y >= 3.0%
        coupons=[0.05, 0.05, 0.05, 0.05, 0.05],  # Coupon 5% par an
        underlying_tenor=10.0,  # Sous-jacent = CMS 10Y
        coupon_barrier=0.025,  # Coupon payé si CMS10Y >= 2.5%
        memory_coupon=True,  # Effet mémoire sur les coupons
        protection_barrier=0.015  # Protection si CMS10Y >= 1.5%
    )
    
    print(f"   Nominal: {product.nominal}")
    print(f"   Dates d'observation: {product.observation_dates}")
    print(f"   Barrière de rappel: {product.call_barrier:.2%}")
    print(f"   Coupon annuel: {product.coupons[0]:.2%}")
    print(f"   Sous-jacent: CMS {int(product.underlying_tenor)}Y")
    print(f"   Effet mémoire: {product.memory_coupon}")
    
    # 4. Pricing Monte Carlo
    print("\n[4] Pricing Monte Carlo")
    pricer = AutocallPricer(
        model=model,
        product=product,
        n_paths=50000,
        steps_per_year=12,
        seed=42
    )
    
    print("   Simulation en cours...")
    result = pricer.price()
    
    print(f"\n   Prix: {result['price']:.4f}")
    print(f"   Erreur standard: {result['std_error']:.4f}")
    print(f"   IC 95%: [{result['confidence_95'][0]:.4f}, {result['confidence_95'][1]:.4f}]")
    print(f"   Coupon moyen: {result['mean_coupon']:.2%}")
    print(f"   Temps de rappel moyen: {result['mean_call_time']:.2f} ans")
    
    print("\n   Probabilités de rappel:")
    for date, prob in result['call_probabilities'].items():
        print(f"      {date}: {prob:.2%}")
    
    # 5. Calcul des Greeks
    print("\n[5] Calcul des sensibilités (Greeks)")
    print("   Calcul en cours (bump & revalue)...")
    
    # Réduire le nombre de paths pour les Greeks
    pricer_greeks = AutocallPricer(
        model=model,
        product=product,
        n_paths=20000,
        steps_per_year=12,
        seed=42
    )
    greeks = pricer_greeks.compute_greeks()
    
    print(f"\n   Delta (DV01): {greeks['delta']:.4f}")
    print(f"   Gamma: {greeks['gamma']:.4f}")
    print(f"   Vega: {greeks['vega']:.4f}")
    print(f"   Kappa (sensibilité à a): {greeks['kappa']:.4f}")
    
    # 6. Analyse de sensibilité à la barrière
    print("\n[6] Sensibilité au niveau de la barrière de rappel")
    barriers = [0.025, 0.028, 0.030, 0.032, 0.035]
    
    print("   Barrière | Prix    | Prob. rappel T1")
    print("   " + "-" * 40)
    
    for barrier in barriers:
        product_test = AutocallProduct(
            nominal=100.0,
            observation_dates=[1.0, 2.0, 3.0, 4.0, 5.0],
            call_barrier=barrier,
            coupons=[0.05] * 5,
            underlying_tenor=10.0,
            coupon_barrier=0.025,
            memory_coupon=True
        )
        
        pricer_test = AutocallPricer(
            model=model,
            product=product_test,
            n_paths=20000,
            steps_per_year=12,
            seed=42
        )
        
        res = pricer_test.price()
        prob_t1 = res['call_probabilities'].get('T=1.0', 0)
        print(f"   {barrier:.2%}   | {res['price']:.2f}   | {prob_t1:.2%}")
    
    print("\n" + "=" * 70)
    print("FIN DU PRICING")
    print("=" * 70)
    
    return result, greeks


if __name__ == "__main__":
    result, greeks = main()
