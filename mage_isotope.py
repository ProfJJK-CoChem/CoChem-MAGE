import logging
import math
from collections import defaultdict
from typing import Any, Dict

logger = logging.getLogger(__name__)


class HalogenIsotopeGenerator:
    """
    Segment 2.2a (HRMS): Full Isotope Pattern Generator for CoChem-MAGE (MAGE-12).
    Calculates exact-mass natural abundance isotope clusters for fragments
    containing C, H, N, O, S, Si, Cl, and Br using IUPAC natural abundance tables.
    """

    # Standard Terrestrial Natural Abundances & Exact Masses (IUPAC)
    C_BASE_MASS = 12.00000
    C_DELTA = 1.00335
    C_ABUNDANCE = {0: 0.9893, 1: 0.0107}  # 12C (98.93%), 13C (1.07%)

    H_BASE_MASS = 1.00783
    H_DELTA = 1.00628
    H_ABUNDANCE = {0: 0.99985, 1: 0.00015}  # 1H (99.985%), 2H (0.015%)

    N_BASE_MASS = 14.00307
    N_DELTA = 0.99703
    N_ABUNDANCE = {0: 0.9963, 1: 0.0037}  # 14N (99.63%), 15N (0.37%)

    O_ABUNDANCE = {0: 0.99757, 1: 0.00038, 2: 0.00205}  # 16O (99.757%), 17O (0.038%), 18O (0.205%)
    O_DELTAS = {0: 0.0, 1: 0.99913, 2: 2.00425}

    S_ABUNDANCE = {0: 0.9493, 1: 0.0076, 2: 0.0429}  # 32S (94.93%), 33S (0.76%), 34S (4.29%)
    S_DELTAS = {0: 0.0, 1: 0.99939, 2: 1.99580}

    SI_ABUNDANCE = {0: 0.9223, 1: 0.0468, 2: 0.0309}  # 28Si (92.23%), 29Si (4.68%), 30Si (3.09%)
    SI_DELTAS = {0: 0.0, 1: 0.99957, 2: 1.99684}

    CL_BASE_MASS = 34.96885
    CL_DELTA = 1.99705
    CL_ABUNDANCE = {0: 0.7578, 1: 0.2422}  # 35Cl (75.78%), 37Cl (24.22%)

    BR_BASE_MASS = 78.91834
    BR_DELTA = 1.99795
    BR_ABUNDANCE = {0: 0.5069, 1: 0.4931}  # 79Br (50.69%), 81Br (49.31%)

    _PRUNE_THRESHOLD = 1e-12

    def __init__(self) -> None:
        self._cache: Dict[Any, Dict[float, float]] = {}

    def _binomial_probability(self, n: int, k: int, p_light: float, p_heavy: float) -> float:
        coef = math.comb(n, k)
        return coef * (p_heavy ** k) * (p_light ** (n - k))

    def _get_single_element_cluster(
        self, n_atoms: int, delta: float, p_light: float, p_heavy: float
    ) -> Dict[float, float]:
        cluster: Dict[float, float] = defaultdict(float)
        for k_heavy in range(n_atoms + 1):
            prob = self._binomial_probability(n_atoms, k_heavy, p_light, p_heavy)
            if prob >= self._PRUNE_THRESHOLD:
                exact_shift = round(k_heavy * delta, 6)
                cluster[exact_shift] += prob
        return cluster

    def _convolve_distributions(
        self, dist_a: Dict[float, float], dist_b: Dict[float, float]
    ) -> Dict[float, float]:
        combined: Dict[float, float] = defaultdict(float)
        for shift_a, prob_a in dist_a.items():
            for shift_b, prob_b in dist_b.items():
                prod = prob_a * prob_b
                if prod >= self._PRUNE_THRESHOLD:
                    combined[round(shift_a + shift_b, 6)] += prod
        return combined

    def _get_multinomial_element_cluster(
        self,
        n_atoms: int,
        deltas: Dict[int, float],
        abundances: Dict[int, float],
    ) -> Dict[float, float]:
        """Exact multinomial isotope distribution for multi-isotope elements (O, S, Si)."""
        single_atom: Dict[float, float] = {
            round(float(deltas[idx]), 6): float(abundances[idx])
            for idx in sorted(abundances.keys())
            if abundances[idx] > 0.0
        }
        result: Dict[float, float] = {0.0: 1.0}
        base = single_atom
        exp = n_atoms
        while exp > 0:
            if exp & 1:
                result = self._convolve_distributions(result, base)
            exp >>= 1
            if exp > 0:
                base = self._convolve_distributions(base, base)
        return result

    def get_full_isotope_cluster(self, formula_dict: dict) -> Any:
        """
        Calculates isotope cluster distribution for general molecular formula dictionary.
        e.g. {'C': 6, 'H': 6, 'N': 1, 'O': 1, 'S': 1, 'Si': 0, 'Cl': 1, 'Br': 0}
        """
        if not isinstance(formula_dict, dict):
            formula_dict = {}
        cache_key = tuple(sorted(formula_dict.items()))
        if cache_key in self._cache:
            return self._cache[cache_key]

        current_dist: Dict[float, float] = {0.0: 1.0}

        binomial_elements = [
            ("C", self.C_DELTA, self.C_ABUNDANCE[0], self.C_ABUNDANCE[1]),
            ("H", self.H_DELTA, self.H_ABUNDANCE[0], self.H_ABUNDANCE[1]),
            ("N", self.N_DELTA, self.N_ABUNDANCE[0], self.N_ABUNDANCE[1]),
            ("Cl", self.CL_DELTA, self.CL_ABUNDANCE[0], self.CL_ABUNDANCE[1]),
            ("Br", self.BR_DELTA, self.BR_ABUNDANCE[0], self.BR_ABUNDANCE[1]),
        ]

        for elem, delta, p0, p1 in binomial_elements:
            raw_n = formula_dict.get(elem)
            try:
                n_atoms = int(raw_n) if raw_n is not None else 0
            except (ValueError, TypeError):
                n_atoms = 0
            if n_atoms > 0:
                elem_cluster = self._get_single_element_cluster(n_atoms, delta, p0, p1)
                current_dist = self._convolve_distributions(current_dist, elem_cluster)

        multinomial_elements = [
            ("O", self.O_DELTAS, self.O_ABUNDANCE),
            ("S", self.S_DELTAS, self.S_ABUNDANCE),
            ("Si", self.SI_DELTAS, self.SI_ABUNDANCE),
        ]

        for elem, deltas, abundances in multinomial_elements:
            raw_n = formula_dict.get(elem)
            try:
                n_atoms = int(raw_n) if raw_n is not None else 0
            except (ValueError, TypeError):
                n_atoms = 0
            if n_atoms > 0:
                elem_cluster = self._get_multinomial_element_cluster(n_atoms, deltas, abundances)
                current_dist = self._convolve_distributions(current_dist, elem_cluster)

        max_prob = max(current_dist.values()) if current_dist else 1.0
        normalized = {
            round(shift, 5): round((prob / max_prob) * 100.0, 2)
            for shift, prob in current_dist.items()
        }

        self._cache[cache_key] = normalized
        return normalized

    def get_isotope_cluster(self, num_cl: int, num_br: int) -> Any:
        """Backwards compatible interface for Cl/Br only."""
        return self.get_full_isotope_cluster({"Cl": num_cl, "Br": num_br})
