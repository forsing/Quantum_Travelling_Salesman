# Quantum_Travelling_Salesman 



# ======================================================================
# Quantum_Travelling_Salesman_V1.py
# ======================================================================
#
# Quantum Travelling Salesman Problem
# Conditional Edge Distribution | Quantum Interference | Exact k-TSP
#
# Loto 7/39
#
# Python 3.11.13
# Qiskit 1.4.4
# Apple M1 Pro | 16 GB RAM
#
# ======================================================================
#
# OSNOVNA IDEJA
#
# 39 brojeva predstavljaju 39 cvorova kompletnog grafa.
#
# Svaka istorijska kombinacija predstavlja neuredjen skup od 7 brojeva.
# Iz tog skupa dobijam svih 21 neuredjenih parova.
#
# Redosled brojeva u CSV fajlu ne predstavlja TSP putanju.
#
# Istorijski prelazi grupisu se prema slicnosti prethodnog kola
# sa trenutnim ulaznim kolom.
#
# Qiskit koristi cetiri koherentna kanala i 741 mogucu granu.
#
# Interferencija amplituda neposredno odredjuje raspodelu grana.
#
# Iz kvantne raspodele dobijam cenu svake grane.
#
# Exact k-TSP pronalazi zatvorenu turu kroz tacno 7 razlicitih
# cvorova sa najmanjom ukupnom cenom.
#
# ======================================================================


import random
import re

from pathlib import Path
from itertools import combinations, permutations
from functools import lru_cache
from dataclasses import dataclass

import numpy as np

from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector


# ======================================================================
# REPRODUKTIVNOST
# ======================================================================

random.seed(39)
np.random.seed(39)


# ======================================================================
# CSV FAJLOVI
# ======================================================================



FILES = (
    Path("/Users/4c/Desktop/GHQ/data/loto7_4736_k99.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4736_k99_loto_2990.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4736_k99_loto_plus_1746.csv"),
)



# ======================================================================
# KONFIGURACIJA
# ======================================================================

N = 39
K = 7

EDGE_QUBITS = 10
CHANNEL_QUBITS = 2

TOTAL_QUBITS = EDGE_QUBITS + CHANNEL_QUBITS

EDGE_SPACE = 1 << EDGE_QUBITS
CHANNEL_SPACE = 1 << CHANNEL_QUBITS

N_EDGES = N * (N - 1) // 2

EDGES_PER_DRAW = K * (K - 1) // 2

TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15

DETAILS = False

EPS = 1.0e-15


# ======================================================================
# MODEL PARAMETRI
#
# ratio odredjuje relativni doprinos kanala:
#
# kanal 0 : 1
# kanal 1 : ratio
# kanal 2 : ratio ** 2
# kanal 3 : ratio ** 3
#
# phase odredjuje relativnu kvantnu fazu kanala 2 i 3.
#
# Parametri se biraju iskljucivo na validacionom delu.
# ======================================================================

@dataclass(frozen=True)
class Parameters:
    ratio: float
    phase: float


PARAMETER_GRID = tuple(
    Parameters(ratio, phase)
    for ratio in (0.65, 1.00, 1.50, 2.25, 3.25)
    for phase in (
        0.0,
        np.pi / 4.0,
        np.pi / 2.0,
        3.0 * np.pi / 4.0,
    )
)


# ======================================================================
# GLOBALNA INDEKSACIJA GRANA
# ======================================================================

EDGE_U, EDGE_V = np.triu_indices(N, k=1)

EDGE_INDEX = np.full(
    (N, N),
    -1,
    dtype=np.int32
)

EDGE_INDEX[EDGE_U, EDGE_V] = np.arange(
    N_EDGES,
    dtype=np.int32
)

EDGE_INDEX[EDGE_V, EDGE_U] = np.arange(
    N_EDGES,
    dtype=np.int32
)

PAIR_LEFT, PAIR_RIGHT = np.triu_indices(K, k=1)

NODE_BITS = np.left_shift(
    np.uint64(1),
    np.arange(N, dtype=np.uint64)
)


# ======================================================================
# REZULTATI
# ======================================================================

@dataclass
class ModelResult:
    path: Path
    draws: np.ndarray
    parameters: Parameters
    validation: float
    test: float
    probabilities: np.ndarray
    tour: tuple
    next_numbers: tuple
    cost: float


# ======================================================================
# UCITAVANJE CSV FAJLOVA
# ======================================================================

def load_csv(path):

    if not path.is_file():
        raise FileNotFoundError(
            f"CSV fajl ne postoji: {path}"
        )

    rows = []

    with path.open(
        "r",
        encoding="utf-8-sig"
    ) as file:

        for line_number, line in enumerate(file, start=1):

            line = line.strip()

            if not line:
                continue

            line = line.replace('"', "")

            fields = re.split(
                r"[,;\s]+",
                line
            )

            if len(fields) != K:
                raise ValueError(
                    f"{path.name} | Red {line_number} "
                    f"| Ocekivano je tacno 7 brojeva."
                )

            try:
                numbers = tuple(int(x) for x in fields)

            except ValueError as error:
                raise ValueError(
                    f"{path.name} | Red {line_number} "
                    f"| Neispravna numericka vrednost."
                ) from error

            if len(set(numbers)) != K:
                raise ValueError(
                    f"{path.name} | Red {line_number} "
                    f"| Duplirani brojevi."
                )

            if min(numbers) < 1 or max(numbers) > N:
                raise ValueError(
                    f"{path.name} | Red {line_number} "
                    f"| Broj van intervala 1-39."
                )

            rows.append(sorted(numbers))

    draws = np.asarray(
        rows,
        dtype=np.int16
    )

    if len(draws) < 100:
        raise ValueError(
            f"{path.name} | Nedovoljno istorijskih kola."
        )

    # Interna indeksacija 0-38.

    return draws - 1


# ======================================================================
# ISTORIJSKA REPREZENTACIJA
# ======================================================================

class History:

    def __init__(self, draws):

        self.draws = draws
        self.size = len(draws)

        self.membership = np.zeros(
            (self.size, N),
            dtype=np.uint8
        )

        self.membership[
            np.arange(self.size)[:, None],
            draws
        ] = 1

        self.edge_ids = EDGE_INDEX[
            draws[:, PAIR_LEFT],
            draws[:, PAIR_RIGHT]
        ]

        if self.edge_ids.shape != (
            self.size,
            EDGES_PER_DRAW
        ):
            raise RuntimeError(
                "Pogresna dimenzija istorijskih grana."
            )

        if np.any(self.edge_ids < 0):
            raise RuntimeError(
                "Neispravna indeksacija istorijskih grana."
            )


# ======================================================================
# USLOVNI ISTORIJSKI PRELAZI
#
# Za predikciju kola t poznata su kola:
#
# 0, 1, ..., t-1
#
# Trenutni ulaz je kolo t-1.
#
# Dostupni istorijski prelazi:
#
# 0 -> 1
# 1 -> 2
# ...
# t-2 -> t-1
#
# Kolo t nikada ne ulazi u sopstvenu predikciju.
#
# Kanal 0 : nema zajednickih brojeva
# Kanal 1 : jedan zajednicki broj
# Kanal 2 : dva zajednicka broja
# Kanal 3 : tri ili vise zajednickih brojeva
#
# Svaki istorijski prelaz pripada tacno jednom kanalu.
# ======================================================================

def conditional_edge_counts(history, t):

    if not 2 <= t <= history.size:
        raise ValueError(
            "Neispravan indeks predikcije."
        )

    current = history.draws[t - 1]

    overlap = history.membership[
        :t - 1, current
    ].sum(
        axis=1,
        dtype=np.int16
    )

    channels = np.minimum(
        overlap,
        3
    ).astype(np.int32)

    target_edges = history.edge_ids[1:t]

    joint_indices = (
        channels[:, None] * N_EDGES
        + target_edges
    )

    counts = np.bincount(
        joint_indices.ravel(),
        minlength=CHANNEL_SPACE * N_EDGES
    )

    counts = counts.reshape(
        CHANNEL_SPACE,
        N_EDGES
    ).astype(np.float64)

    expected_mass = (
        (t - 1) * EDGES_PER_DRAW
    )

    if counts.sum() != expected_mass:
        raise RuntimeError(
            "Nepotpuna masa istorijskih prelaza."
        )

    return counts


# ======================================================================
# QUANTUM ENCODING
#
# 10 kubita za indeks grane:
#
# 2**10 = 1024
#
# Koristimo 741 validnu granu.
#
# 2 kubita za cetiri istorijska kanala.
#
# Ukupno 12 kubita:
#
# 2**12 = 4096 kompleksnih amplituda.
#
# Pocetna amplituda:
#
# a(c,e) = sqrt(count(c,e) / total_count)
#
# Nevalidne grane imaju amplitudu nula.
# ======================================================================

def encode_quantum_state(counts):

    total_mass = float(counts.sum())

    if not np.isfinite(total_mass) or total_mass <= 0.0:
        raise RuntimeError(
            "Neispravna pocetna kvantna masa."
        )

    amplitudes = np.zeros(
        (CHANNEL_SPACE, EDGE_SPACE),
        dtype=np.complex128
    )

    amplitudes[:, :N_EDGES] = np.sqrt(
        counts / total_mass
    )

    amplitudes = amplitudes.reshape(-1)

    norm = float(
        np.vdot(
            amplitudes,
            amplitudes
        ).real
    )

    if not np.isclose(
        norm,
        1.0,
        atol=1.0e-12,
        rtol=0.0
    ):
        raise RuntimeError(
            "Pocetno kvantno stanje nije normalizovano."
        )

    return Statevector(amplitudes)


# ======================================================================
# QUANTUM INTERFERENCE CIRCUIT
#
# Qubiti 0-9   : grane
# Qubit 10     : prvi bit kanala
# Qubit 11     : drugi bit kanala
#
# Fazna rotacija menja relativnu fazu kanala 2 i 3.
#
# RY rotacije koherentno mesaju istorijske kanale.
#
# Nakon interferencije izdvajamo komponentu |00>.
#
# Qiskit amplitude neposredno formiraju prediktivnu raspodelu.
# ======================================================================

@lru_cache(maxsize=None)
def build_quantum_circuit(parameters):

    ratio = parameters.ratio
    phase = parameters.phase

    if ratio <= 0.0:
        raise ValueError(
            "Quantum ratio mora biti pozitivan."
        )

    angle_low = 2.0 * np.arctan(ratio)

    angle_high = 2.0 * np.arctan(
        ratio * ratio
    )

    circuit = QuantumCircuit(
        TOTAL_QUBITS
    )

    circuit.p(
        phase,
        EDGE_QUBITS + 1
    )

    circuit.ry(
        -angle_low,
        EDGE_QUBITS
    )

    circuit.ry(
        -angle_high,
        EDGE_QUBITS + 1
    )

    return circuit


# ======================================================================
# KVANTNA RASPODELA GRANA
#
# P(e) = |A(00,e)|**2 / suma_j |A(00,j)|**2
#
# Raspodela je uslovna na izlaz kanala |00>.
#
# Nema merenja sa konacnim brojem pokusaja.
# Nema shots suma.
# Nema slucajnog uzorkovanja.
# ======================================================================

def quantum_edge_distribution(initial_state, parameters):

    circuit = build_quantum_circuit(
        parameters
    )

    evolved = initial_state.evolve(
        circuit
    )

    amplitudes = evolved.data[
        :N_EDGES
    ]

    probabilities = (
        amplitudes.real * amplitudes.real
        + amplitudes.imag * amplitudes.imag
    )

    mass = float(
        probabilities.sum()
    )

    if not np.isfinite(mass) or mass <= EPS:
        raise RuntimeError(
            "Nestala masa kvantnog izlaznog kanala."
        )

    probabilities = probabilities / mass

    if not np.all(
        np.isfinite(probabilities)
    ):
        raise RuntimeError(
            "Neispravne kvantne verovatnoce."
        )

    if np.any(probabilities < 0.0):
        raise RuntimeError(
            "Negativna verovatnoca grane."
        )

    if not np.isclose(
        probabilities.sum(),
        1.0,
        atol=1.0e-12,
        rtol=0.0
    ):
        raise RuntimeError(
            "Raspodela grana nije normalizovana."
        )

    return probabilities


# ======================================================================
# NEZAVISNA MATEMATICKA PROVERA KVANTNOG KOLA
#
# Ovaj izraz sluzi iskljucivo za proveru Qiskit amplituda.
#
# Predikcija koristi izlaz Qiskit simulatora.
# ======================================================================

def verify_quantum_distribution(
    counts,
    parameters,
    quantum_probabilities
):

    r = parameters.ratio

    phase = np.exp(
        1j * parameters.phase
    )

    roots = np.sqrt(counts)

    analytical_amplitude = (
        roots[0]
        + r * roots[1]
        + phase * (r ** 2) * roots[2]
        + phase * (r ** 3) * roots[3]
    )

    analytical_probabilities = (
        np.abs(analytical_amplitude) ** 2
    )

    mass = analytical_probabilities.sum()

    if mass <= EPS:
        raise RuntimeError(
            "Neispravna analiticka masa."
        )

    analytical_probabilities /= mass

    if not np.allclose(
        quantum_probabilities,
        analytical_probabilities,
        atol=1.0e-12,
        rtol=1.0e-10
    ):
        raise RuntimeError(
            "Qiskit interferencija ne odgovara "
            "matematickoj konstrukciji."
        )


# ======================================================================
# BRIER MERA RASPODELE PAROVA
#
# Ciljna raspodela jednog poznatog kola:
#
# 1/21 za svaku od njegovih 21 grana.
# 0 za ostale grane.
#
# Brier = suma_e (P(e) - Y(e))**2
#
# Racunamo ekvivalentan izraz bez formiranja velikog ciljnog
# vektora za svako kolo.
#
# Manja vrednost je bolja.
# ======================================================================

def edge_brier(probabilities, actual_edges):

    squared_norm = float(
        np.dot(
            probabilities,
            probabilities
        )
    )

    matching_mass = float(
        probabilities[actual_edges].sum()
    )

    score = (
        squared_norm
        - 2.0 * matching_mass / EDGES_PER_DRAW
        + 1.0 / EDGES_PER_DRAW
    )

    if not np.isfinite(score) or score < -1.0e-12:
        raise RuntimeError(
            "Neispravna Brier mera."
        )

    return max(score, 0.0)


# ======================================================================
# HRONOLOSKA VALIDACIJA
#
# Svako validaciono kolo prvo se predvidja.
# Tek posle predikcije njegov rezultat postaje poznata istorija.
#
# Test ne ucestvuje u izboru parametara.
# ======================================================================

def select_parameters(
    history,
    validation_start,
    validation_end
):

    losses = np.zeros(
        len(PARAMETER_GRID),
        dtype=np.float64
    )

    number_of_predictions = 0

    for t in range(
        validation_start,
        validation_end
    ):

        counts = conditional_edge_counts(
            history,
            t
        )

        initial_state = encode_quantum_state(
            counts
        )

        actual_edges = history.edge_ids[t]

        for index, parameters in enumerate(
            PARAMETER_GRID
        ):

            probabilities = quantum_edge_distribution(
                initial_state,
                parameters
            )

            losses[index] += edge_brier(
                probabilities,
                actual_edges
            )

        number_of_predictions += 1

    if number_of_predictions == 0:
        raise RuntimeError(
            "Prazan validacioni skup."
        )

    losses /= number_of_predictions

    best_index = int(
        np.argmin(losses)
    )

    return (
        PARAMETER_GRID[best_index],
        float(losses[best_index])
    )


# ======================================================================
# NEZAVISNI HRONOLOSKI TEST
#
# Parametri su zamrznuti.
#
# Prethodna poznata test kola mogu ucestvovati u narednim
# istorijskim prelazima.
#
# Buduca test kola nisu dostupna modelu.
# ======================================================================

def evaluate_test(
    history,
    test_start,
    parameters
):

    total_loss = 0.0
    number_of_predictions = 0

    for t in range(
        test_start,
        history.size
    ):

        counts = conditional_edge_counts(
            history,
            t
        )

        initial_state = encode_quantum_state(
            counts
        )

        probabilities = quantum_edge_distribution(
            initial_state,
            parameters
        )

        total_loss += edge_brier(
            probabilities,
            history.edge_ids[t]
        )

        number_of_predictions += 1

    if number_of_predictions == 0:
        raise RuntimeError(
            "Prazan test skup."
        )

    return total_loss / number_of_predictions


# ======================================================================
# QUANTUM EDGE COST
#
# C(i,j) = -log(P(i,j))
#
# Za zatvorenu turu:
#
# i0 -> i1 -> i2 -> i3 -> i4 -> i5 -> i6 -> i0
#
# Minimimizacija ukupne cene odgovara maksimizaciji proizvoda
# kvantnih verovatnoca sedam grana.
#
# Nulta verovatnoca predstavlja nedostupnu granu.
#
# Ne uvodimo vestacku uniformnu korekciju.
# ======================================================================

def build_cost_matrix(probabilities):

    if probabilities.shape != (N_EDGES,):
        raise RuntimeError(
            "Pogresna dimenzija raspodele grana."
        )

    costs = np.full(
        (N, N),
        np.inf,
        dtype=np.float64
    )

    valid = probabilities > 0.0

    edge_costs = -np.log(
        probabilities[valid]
    )

    costs[
        EDGE_U[valid],
        EDGE_V[valid]
    ] = edge_costs

    costs[
        EDGE_V[valid],
        EDGE_U[valid]
    ] = edge_costs

    if not np.array_equal(
        costs,
        costs.T
    ):
        raise RuntimeError(
            "TSP graf nije simetrican."
        )

    return costs


# ======================================================================
# PROVERA UZASTOPNIH BROJEVA
#
# Bit i oznacava prisustvo broja i+1.
#
# Pet uzastopnih jedinica nije dozvoljeno u NEXT rezultatu.
# ======================================================================

def has_five_consecutive(mask):

    mask = int(mask)

    return bool(
        mask
        & (mask >> 1)
        & (mask >> 2)
        & (mask >> 3)
        & (mask >> 4)
    )


def valid_tour(tour, n):

    if len(tour) != K:
        return False

    if len(set(tour)) != K:
        return False

    if min(tour) < 0 or max(tour) >= n:
        return False

    mask = 0

    for node in tour:
        mask |= 1 << int(node)

    return not has_five_consecutive(mask)


# ======================================================================
# CENA ZATVORENE TURE
# ======================================================================

def tour_cost(costs, tour):

    return float(
        sum(
            costs[
                tour[index],
                tour[(index + 1) % K]
            ]
            for index in range(K)
        )
    )


# ======================================================================
# INDEKSI PAROVA I TROJKI ZA TACNU TSP PRETRAGU
#
# Indeksi se generisu deterministicki.
#
# Ne generisu se slucajne loto kombinacije.
# ======================================================================

@lru_cache(maxsize=None)
def ordered_pairs(size):

    return np.asarray(
        list(
            permutations(
                range(size),
                2
            )
        ),
        dtype=np.int16
    )


@lru_cache(maxsize=None)
def ordered_triples(size):

    return np.asarray(
        list(
            permutations(
                range(size),
                3
            )
        ),
        dtype=np.int16
    )


# ======================================================================
# EXACT k-TSP
#
# MEET-IN-THE-MIDDLE OPTIMIZACIJA
#
# Zatvorenu turu razlazemo na dva puta:
#
# Levi put:
#
# s -> a -> b -> c
#
# Desni put:
#
# c -> d -> e -> f -> s
#
# Obe polovine imaju zajednicke krajnje tacke s i c.
#
# Unutrasnji cvorovi moraju biti disjunktni.
#
# s je najmanji broj u turi.
#
# Time svaka dozvoljena tura ima reprezentaciju u pretrazi.
#
# Za svaki levi put trazimo najjeftiniji kompatibilan desni put.
#
# Sortirane cene omogucavaju egzaktno odsecanje grana.
#
# Nema beam search.
# Nema greedy dopunjavanja.
# Nema ogranicenja na unapred izabrane brojeve.
# ======================================================================

def exact_k_tsp(costs):

    n = costs.shape[0]

    if costs.shape != (n, n):
        raise ValueError(
            "Neispravna matrica TSP troskova."
        )

    if n < K or n > N:
        raise ValueError(
            "Neispravan broj TSP cvorova."
        )

    best_cost = np.inf
    best_tour = None

    for s in range(n - K + 1):

        larger_nodes = np.arange(
            s + 1,
            n,
            dtype=np.int16
        )

        for c_value in larger_nodes:

            c = int(c_value)

            available = larger_nodes[
                larger_nodes != c
            ]

            size = len(available)

            if size < 5:
                continue

            # ----------------------------------------------------------
            # LEVI PUTEVI
            # ----------------------------------------------------------

            pairs = ordered_pairs(size)

            a = available[pairs[:, 0]]
            b = available[pairs[:, 1]]

            left_cost = (
                costs[s, a]
                + costs[a, b]
                + costs[b, c]
            )

            left_valid = np.flatnonzero(
                np.isfinite(left_cost)
            )

            if left_valid.size == 0:
                continue

            left_order = left_valid[
                np.argsort(
                    left_cost[left_valid],
                    kind="stable"
                )
            ]

            left_minimum = float(
                left_cost[left_order[0]]
            )

            # ----------------------------------------------------------
            # DESNI PUTEVI
            # ----------------------------------------------------------

            triples = ordered_triples(size)

            d = available[triples[:, 0]]
            e = available[triples[:, 1]]
            f = available[triples[:, 2]]

            right_cost = (
                costs[c, d]
                + costs[d, e]
                + costs[e, f]
                + costs[f, s]
            )

            right_valid = np.flatnonzero(
                np.isfinite(right_cost)
            )

            if right_valid.size == 0:
                continue

            right_minimum = float(
                np.min(
                    right_cost[right_valid]
                )
            )

            # Donja granica za sve ture sa istim s i c.

            if (
                left_minimum + right_minimum
                >= best_cost
            ):
                continue

            right_order = right_valid[
                np.argsort(
                    right_cost[right_valid],
                    kind="stable"
                )
            ]

            # ----------------------------------------------------------
            # BIT MASKE
            # ----------------------------------------------------------

            fixed_mask = (
                (1 << s)
                | (1 << c)
            )

            left_masks = (
                NODE_BITS[a]
                | NODE_BITS[b]
            )

            right_masks = (
                NODE_BITS[d]
                | NODE_BITS[e]
                | NODE_BITS[f]
            )

            # ----------------------------------------------------------
            # TACNO SPAJANJE DVA PUTA
            # ----------------------------------------------------------

            for left_index in left_order:

                current_left_cost = float(
                    left_cost[left_index]
                )

                if (
                    current_left_cost
                    + right_minimum
                    >= best_cost
                ):
                    break

                left_mask = int(
                    left_masks[left_index]
                )

                partial_mask = (
                    fixed_mask | left_mask
                )

                for right_index in right_order:

                    candidate_cost = (
                        current_left_cost
                        + float(
                            right_cost[right_index]
                        )
                    )

                    if candidate_cost >= best_cost:
                        break

                    right_mask = int(
                        right_masks[right_index]
                    )

                    # Unutrasnji cvorovi dva puta
                    # ne smeju da se ponavljaju.

                    if left_mask & right_mask:
                        continue

                    full_mask = (
                        partial_mask | right_mask
                    )

                    if has_five_consecutive(
                        full_mask
                    ):
                        continue

                    candidate_tour = (
                        s,
                        int(a[left_index]),
                        int(b[left_index]),
                        c,
                        int(d[right_index]),
                        int(e[right_index]),
                        int(f[right_index])
                    )

                    best_cost = candidate_cost
                    best_tour = candidate_tour

                    # Desne putanje su sortirane.
                    # Prva kompatibilna putanja ima najmanju
                    # cenu za ovu levu putanju.

                    break

    if best_tour is None:
        raise RuntimeError(
            "Ne postoji dozvoljena TSP tura "
            "sa konacnom cenom."
        )

    if not valid_tour(best_tour, n):
        raise RuntimeError(
            "Exact k-TSP je vratio neispravnu turu."
        )

    recomputed = tour_cost(
        costs,
        best_tour
    )

    if not np.isclose(
        recomputed,
        best_cost,
        atol=1.0e-10,
        rtol=1.0e-12
    ):
        raise RuntimeError(
            "Cena pronadjene TSP ture nije konzistentna."
        )

    return best_tour, recomputed


# ======================================================================
# NEZAVISNA PROVERA TSP OPTIMIZATORA
#
# Za mali deterministicki graf proveravamo sve dozvoljene ture.
#
# Rezultat potpune enumeracije mora odgovarati rezultatu
# meet-in-the-middle optimizatora.
#
# Provera se poziva jednom pri pokretanju programa.
# ======================================================================

def brute_force_small_tsp(costs):

    n = costs.shape[0]

    best = np.inf

    for subset in combinations(
        range(n),
        K
    ):

        if not valid_tour(subset, n):
            continue

        start = subset[0]

        for tail in permutations(
            subset[1:]
        ):

            # Simetrican graf:
            # obrnuti smer ima istu cenu.

            if tail[0] > tail[-1]:
                continue

            route = (start,) + tail

            value = tour_cost(
                costs,
                route
            )

            if value < best:
                best = value

    return best


def verify_tsp_optimizer():

    n = 9

    i, j = np.indices(
        (n, n)
    )

    costs = (
        1.0
        + (
            (i + j + 3) * (i * j + 7)
            + (i - j) ** 2
        ) % 97
        / 37.0
    ).astype(np.float64)

    np.fill_diagonal(
        costs,
        np.inf
    )

    _, optimized = exact_k_tsp(
        costs
    )

    exhaustive = brute_force_small_tsp(
        costs
    )

    if not np.isclose(
        optimized,
        exhaustive,
        atol=1.0e-10,
        rtol=1.0e-12
    ):
        raise RuntimeError(
            "Exact k-TSP kontrola minimuma nije prosla."
        )

    # Provera granicnog slucaja:
    # vise razlicitih optimalnih tura.

    equal_costs = np.ones(
        (n, n),
        dtype=np.float64
    )

    np.fill_diagonal(
        equal_costs,
        np.inf
    )

    route, value = exact_k_tsp(
        equal_costs
    )

    if not valid_tour(route, n):
        raise RuntimeError(
            "Pogresna tura pri jednakim cenama."
        )

    if not np.isclose(
        value,
        7.0
    ):
        raise RuntimeError(
            "Pogresna cena pri jednakim cenama grana."
        )


# ======================================================================
# PROVERA KVANTNIH GRANICNIH SLUCAJEVA
# ======================================================================

def verify_quantum_circuit():

    counts = np.zeros(
        (CHANNEL_SPACE, N_EDGES),
        dtype=np.float64
    )

    indices = np.arange(
        N_EDGES,
        dtype=np.int64
    )

    counts[0] = (indices % 19) + 1
    counts[1] = (indices % 13) + 2
    counts[2] = (indices % 11) + 3
    counts[3] = (indices % 7) + 4

    initial_state = encode_quantum_state(
        counts
    )

    for parameters in PARAMETER_GRID:

        probabilities = quantum_edge_distribution(
            initial_state,
            parameters
        )

        verify_quantum_distribution(
            counts,
            parameters,
            probabilities
        )

    # Jedan aktivan kanal i samo jedna aktivna grana.

    sparse_counts = np.zeros_like(
        counts
    )

    sparse_counts[3, 100] = 21.0

    sparse_state = encode_quantum_state(
        sparse_counts
    )

    sparse_probabilities = quantum_edge_distribution(
        sparse_state,
        PARAMETER_GRID[-1]
    )

    if not np.isclose(
        sparse_probabilities[100],
        1.0,
        atol=1.0e-12
    ):
        raise RuntimeError(
            "Greska u proveri izolovane kvantne grane."
        )

    if np.count_nonzero(
        sparse_probabilities
    ) != 1:
        raise RuntimeError(
            "Pojavila se nepostojeca kvantna grana."
        )


# ======================================================================
# DIJAGNOSTIKA KVANTNE RASPODELE
# ======================================================================

def distribution_diagnostics(probabilities):

    positive = probabilities[
        probabilities > 0.0
    ]

    if positive.size == 0:
        raise RuntimeError(
            "Prazna prediktivna raspodela."
        )

    entropy = -float(
        np.dot(
            positive,
            np.log(positive)
        )
    )

    effective_edges = float(
        np.exp(entropy)
    )

    spread = float(
        np.ptp(probabilities)
    )

    if spread <= 1.0e-15:
        raise RuntimeError(
            "Degeneracija prediktivne raspodele. "
            "Sve grane imaju istu verovatnocu."
        )

    return (
        entropy,
        effective_edges,
        spread
    )


# ======================================================================
# FORMATIRANJE
# ======================================================================

def format_numbers(numbers):

    return " ".join(
        f"{int(number):02d}"
        for number in numbers
    )


# ======================================================================
# JEDAN NEZAVISAN MODEL ZA JEDAN CSV
# ======================================================================

def run_model(path):

    draws = load_csv(
        path
    )

    history = History(
        draws
    )

    n = history.size

    validation_start = int(
        n * TRAIN_RATIO
    )

    test_start = int(
        n * (
            TRAIN_RATIO + VALIDATION_RATIO
        )
    )

    if not (
        2 <= validation_start
        < test_start
        < n
    ):
        raise RuntimeError(
            "Neispravna hronoloska podela."
        )

    # --------------------------------------------------------------
    # VALIDACIJA
    # --------------------------------------------------------------

    parameters, validation_loss = select_parameters(
        history,
        validation_start,
        test_start
    )

    # --------------------------------------------------------------
    # TEST
    # --------------------------------------------------------------

    test_loss = evaluate_test(
        history,
        test_start,
        parameters
    )

    # --------------------------------------------------------------
    # ZAVRSNO UCENJE
    #
    # Koristimo sve raspolozive istorijske prelaze.
    #
    # Poslednje poznato kolo je ulaz za NEXT.
    # --------------------------------------------------------------

    final_counts = conditional_edge_counts(
        history,
        n
    )

    final_state = encode_quantum_state(
        final_counts
    )

    probabilities = quantum_edge_distribution(
        final_state,
        parameters
    )

    verify_quantum_distribution(
        final_counts,
        parameters,
        probabilities
    )

    entropy, effective_edges, spread = (
        distribution_diagnostics(
            probabilities
        )
    )

    # --------------------------------------------------------------
    # QUANTUM TROSKOVI GRANA
    # --------------------------------------------------------------

    costs = build_cost_matrix(
        probabilities
    )

    # --------------------------------------------------------------
    # EXACT k-TSP
    # --------------------------------------------------------------

    tour, minimum_cost = exact_k_tsp(
        costs
    )

    next_numbers = tuple(
        sorted(
            int(node) + 1
            for node in tour
        )
    )

    if len(next_numbers) != K:
        raise RuntimeError(
            "NEXT ne sadrzi sedam brojeva."
        )

    if len(set(next_numbers)) != K:
        raise RuntimeError(
            "NEXT sadrzi duplikate."
        )

    if (
        min(next_numbers) < 1
        or max(next_numbers) > N
    ):
        raise RuntimeError(
            "NEXT sadrzi broj van intervala 1-39."
        )

    if not valid_tour(
        tour,
        N
    ):
        raise RuntimeError(
            "NEXT nije dozvoljena TSP tura."
        )

    # --------------------------------------------------------------
    # PROVERA PROIZVODA KVANTNIH VEROVATNOCA
    # --------------------------------------------------------------

    selected_edge_ids = np.asarray(
        [
            EDGE_INDEX[
                tour[index],
                tour[(index + 1) % K]
            ]
            for index in range(K)
        ],
        dtype=np.int32
    )

    if len(
        np.unique(selected_edge_ids)
    ) != K:
        raise RuntimeError(
            "Ponovljena grana u zatvorenoj turi."
        )

    selected_probabilities = probabilities[
        selected_edge_ids
    ]

    if np.any(
        selected_probabilities <= 0.0
    ):
        raise RuntimeError(
            "Izabrana je grana bez kvantne mase."
        )

    reconstructed_cost = -float(
        np.log(
            selected_probabilities
        ).sum()
    )

    if not np.isclose(
        reconstructed_cost,
        minimum_cost,
        atol=1.0e-10,
        rtol=1.0e-12
    ):
        raise RuntimeError(
            "Quantum raspodela i TSP minimum se ne slazu."
        )

    # --------------------------------------------------------------
    # KRATAK ISPIS
    # --------------------------------------------------------------

    print(path.name)

    print(
        f"VALIDACIJA | BRIER {validation_loss:.10f}"
    )

    print(
        f"TEST       | BRIER {test_loss:.10f}"
    )

    print(
        f"NEXT       | {format_numbers(next_numbers)}"
    )

    # --------------------------------------------------------------
    # OPCIONA DIJAGNOSTIKA
    # --------------------------------------------------------------

    if DETAILS:

        closed_tour = tuple(
            node + 1
            for node in tour
        ) + (tour[0] + 1,)

        print(
            f"KOLA       | {n}"
        )

        print(
            f"PRELAZI    | {n - 1}"
        )

        print(
            f"RATIO      | {parameters.ratio:.6f}"
        )

        print(
            f"FAZA       | {parameters.phase:.8f}"
        )

        print(
            f"ENTROPIJA  | {entropy:.8f}"
        )

        print(
            f"EFEKTIVNE  | {effective_edges:.4f}"
        )

        print(
            f"RASPON     | {spread:.12f}"
        )

        print(
            f"TSP CENA   | {minimum_cost:.10f}"
        )

        print(
            f"TURA       | {format_numbers(closed_tour)}"
        )

        print(
            "KANALI     |",
            tuple(
                int(value)
                for value in (
                    final_counts.sum(axis=1)
                    / EDGES_PER_DRAW
                )
            )
        )

    print()

    return ModelResult(
        path=path,
        draws=draws,
        parameters=parameters,
        validation=validation_loss,
        test=test_loss,
        probabilities=probabilities,
        tour=tour,
        next_numbers=next_numbers,
        cost=minimum_cost
    )


# ======================================================================
# PROVERA ISTIH NEXT REZULTATA
#
# Ne menjam rezultate samo zato sto su jednaki.
#
# Proveravam:
#
# 1. Da li su istorije identicne.
# 2. Da li su kvantne raspodele identicne.
# 3. Da li je pronadjena ista zatvorena tura.
# 4. Da li razlicite ture koriste isti skup brojeva.
# ======================================================================

def canonical_cycle(tour):

    tour = tuple(
        int(node)
        for node in tour
    )

    variants = []

    for direction in (
        tour,
        tour[::-1]
    ):

        for shift in range(len(direction)):

            rotated = (
                direction[shift:]
                + direction[:shift]
            )

            variants.append(rotated)

    return min(variants)


def check_duplicate_results(results):

    for first, second in combinations(
        results,
        2
    ):

        if first.next_numbers != second.next_numbers:
            continue

        same_history = np.array_equal(
            first.draws,
            second.draws
        )

        same_distribution = np.allclose(
            first.probabilities,
            second.probabilities,
            atol=1.0e-13,
            rtol=1.0e-11
        )

        same_cycle = (
            canonical_cycle(first.tour)
            == canonical_cycle(second.tour)
        )

        print(
            "PROVERA ISTOG NEXT REZULTATA"
        )

        print(first.path.name)
        print(second.path.name)

        if same_history:

            print(
                "Ulazne istorije su identicne."
            )

        elif same_distribution:

            print(
                "UPOZORENJE | Razlicite istorije daju "
                "istu kvantnu raspodelu."
            )

        elif same_cycle:

            print(
                "Razlicite kvantne raspodele imaju "
                "istu optimalnu TSP turu."
            )

        else:

            print(
                "Razlicite optimalne TSP ture koriste "
                "isti skup od sedam brojeva."
            )

        if DETAILS:

            distance = 0.5 * float(
                np.abs(
                    first.probabilities
                    - second.probabilities
                ).sum()
            )

            print(
                f"TV DISTANCE | {distance:.12f}"
            )

            print(
                f"CENA 1      | {first.cost:.10f}"
            )

            print(
                f"CENA 2      | {second.cost:.10f}"
            )

        print()


# ======================================================================
# MAIN
# ======================================================================

def main():

    print("=" * 66)
    print("Quantum Travelling Salesman V1")
    print("Conditional Edge Distribution | Quantum Interference")
    print("Qiskit 12 Qubits | Exact k-TSP | Closed Hamiltonian Tour")
    print("=" * 66)
    print()

    # Interne matematicke provere.
    #
    # Ne koriste CSV podatke.
    # Ne ucestvuju u izboru parametara.

    verify_quantum_circuit()

    verify_tsp_optimizer()

    results = []

    for path in FILES:

        result = run_model(
            path
        )

        results.append(result)

    check_duplicate_results(
        results
    )

    print("=" * 66)


if __name__ == "__main__":
    main()



"""
==================================================================
Quantum Travelling Salesman V1
Conditional Edge Distribution | Quantum Interference
Qiskit 12 Qubits | Exact k-TSP | Closed Hamiltonian Tour
==================================================================

loto7_4736_k99.csv
VALIDACIJA | BRIER 0.0462757490
TEST       | BRIER 0.0462781091
NEXT       | 08 22 23 26 28 34 35

loto7_4736_k99_loto_2990.csv
VALIDACIJA | BRIER 0.0462925934
TEST       | BRIER 0.0462801782
NEXT       | 03 05 08 23 28 32 35

loto7_4736_k99_loto_plus_1746.csv
VALIDACIJA | BRIER 0.0463107604
TEST       | BRIER 0.0462885166
NEXT       | 02 07 08 11 32 33 34

==================================================================
"""



"""
k-TSP (k-Travelling Salesman Problem).
- 39 brojeva predstavljaju čvorove grafa.
- Iz istorijskih kola učim promenljive odnose između brojeva.
- Qiskit amplitude određuju troškove povezivanja čvorova.
- Tražim optimalnu zatvorenu putanju kroz tačno sedam različitih čvorova.
NEXT nastaje zajedničkom optimizacijom cele kombinacije. Redosled obilaska ostaje interna promenljiva modela.


- Quantum: Qiskit simulacija sa 12 kubita. Interferencija amplituda određuje troškove povezivanja brojeva.
- Učenje: uslovna raspodela 741 para na osnovu istorijskih prelaza.
- Optimizacija: egzaktni k-TSP kroz sedam različitih čvorova, sa zatvaranjem ture.
- Validacija i test: hronološki, pomoću Brier mere raspodele parova.
- NEXT: zasebna optimizacija za svaki CSV.


Matematička posebnost V1: optimizator razmatra svih 39 čvorova i traži globalni minimum cene zatvorene ture. Qiskit amplitude direktno određuju svih 741 troškova grana.

Brier meri kvalitet predikcije parova. Proizvod verovatnoća grana predstavlja kriterijum optimizacije ture, bez tvrdnje da je to normalizovana verovatnoća cele sedmorke.
"""
