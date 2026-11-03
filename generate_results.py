"""
generate_results.py
Pipeline:  Generate -> Weedout1 -> Jonesp -> Weedout2 -> Merge   ==>  results.csv

NOTAZIONE (unica per tutto il progetto, quella di GridPyM):
  - X e O sono liste di lunghezza n, con valori in {0, ..., n-1}.
  - X[i] = posizione (colonna, da sinistra, partendo da 0) della croce nella i-esima riga,
    con le righe numerate dal basso. Idem per O.
  - Un grafo per GridPyM e' quindi G = [X, O]  (come in draw_grid(G, markings='XO')).
  - diag = +1  -> simmetria rispetto alla diagonale
    diag = -1  -> simmetria rispetto all'antidiagonale

FILE (tutti .csv, senza intestazione tranne il database):
  generate.csv / W1.csv / W2.csv, una riga per griglia:
      id, n, diag, O, X, c_-25, ..., c_25, signature   (51 coefficienti di Jones + segnatura)
  (l'ultima colonna puo' mancare, per esempio in un generate.csv vecchio: vale 0 finche'
  jonesp non la calcola)
  con O e X scritte come '2-0-1' (niente virgole, per non rompere il csv)
  finaldatabase.csv (database online): Name, Crossing Number, Signature, Arc Index, Jones,
      Grid Notation
  results.csv: vedi RESULTS_COLUMNS
"""

import csv
import itertools
import multiprocessing
import os
import re
import sys
import time
from dataclasses import dataclass, field
from typing import Dict, Iterable, Iterator, List, Optional, Tuple

import matplotlib.pyplot as plt
from GridPythonModule import draw_grid, Gauss_code, convert_to_braid

try:  # Sage serve solo per il polinomio di Jones
    from sage.all import Knot, BraidGroup
except ImportError:
    Knot = None
    BraidGroup = None

# ----------------------------------------------------------------------------
# Costanti
# ----------------------------------------------------------------------------
MAX_N = 11                       # taglia massima delle griglie generate (n=10: ~13 GB di
                                 # generate.csv, n=11: ~180 GB senza dedupe)
DB_FLIP_ROWS = True              # vedi points_to_grid (chiralita' del database)
SIG_SIGN = 1                     # +1 o -1: moltiplica la segnatura di Sage per ottenere la
                                 # convenzione del database (3_1 -> -2). Controllare con
                                 # bench_jones.py e, se serve, mettere -1.
DIAG = 1
ANTIDIAG = -1

JONES_MIN_EXP = -25
JONES_MAX_EXP = 25
JONES_LEN = JONES_MAX_EXP - JONES_MIN_EXP + 1       # 51

GENERATE_CSV = "generate.csv"
W1_CSV = "W1.csv"
W2_CSV = "W2.csv"
JONES_CACHE_CSV = "jones_sig_cache_braid.csv"  # (Jones, segnatura) gia' calcolati, uno per
                                               # parola di treccia
FINAL_DB_CSV = "finaldatabase.csv"
PARSED_DB_CSV = "finaldatabase_parsed.csv"
RESULTS_CSV = "results.csv"

# colonne di results.csv (importate anche da analysis.py)
COL_NAME = "Name"
COL_CROSSING = "Crossing Number"
COL_SIGNATURE = "Signature"           # intero: invariante di chiralita'
COL_ARC = "Arc Index"
COL_JONES = "Jones"                   # vettore di 51 interi separati da ';'
COL_GRID = "Grid"                     # griglia non simmetrica del database, 'O|X'
COL_SYM_DIAG = "Sym Grid Diagonal"    # 'O|X' oppure 'N/A'
COL_SYM_ANTIDIAG = "Sym Grid Antidiagonal"
RESULTS_COLUMNS = [COL_NAME, COL_CROSSING, COL_SIGNATURE, COL_ARC, COL_JONES, COL_GRID,
                   COL_SYM_DIAG, COL_SYM_ANTIDIAG]
NA = "N/A"

Perm = List[int]
JonesVec = List[int]


# ----------------------------------------------------------------------------
# Struttura dati: griglia planare
# ----------------------------------------------------------------------------
@dataclass
class PlanarGrid:
    X: Perm
    O: Perm
    diag: int = DIAG
    id: int = 0
    jones: JonesVec = field(default_factory=lambda: [0] * JONES_LEN)
    signature: int = 0

    @property
    def n(self) -> int:
        return len(self.X)

    def as_gridpym(self) -> List[Perm]:
        """Formato richiesto da GridPyM: [X, O]."""
        return [list(self.X), list(self.O)]

    def invariants(self) -> JonesVec:
        """Polinomio di Jones come vettore di 51 coefficienti (da t^-25 a t^25)."""
        return compute_jones_vector(self.as_gridpym())

    def kprint(self) -> None:
        """Stampa la griglia con GridPyM (draw_grid usa matplotlib)."""
        draw_grid(self.as_gridpym(), markings='XO')
        plt.show()   # fuori da Jupyter serve per aprire la finestra

    def to_row(self) -> list:
        return [self.id, self.n, self.diag, perm_to_str(self.O), perm_to_str(self.X),
                *self.jones, self.signature]

    @staticmethod
    def from_row(row: List[str]) -> "PlanarGrid":
        return PlanarGrid(
            id=int(row[0]),
            diag=int(row[2]),
            O=str_to_perm(row[3]),
            X=str_to_perm(row[4]),
            jones=[int(c) for c in row[5:5 + JONES_LEN]],
            signature=int(row[5 + JONES_LEN]) if len(row) > 5 + JONES_LEN else 0,
        )


# ----------------------------------------------------------------------------
# Parser e conversioni
# ----------------------------------------------------------------------------
def perm_to_str(p: Iterable[int]) -> str:
    """[2, 0, 1] -> '2-0-1'"""
    return "-".join(str(x) for x in p)


def str_to_perm(s: str) -> Perm:
    return [int(x) for x in s.split("-")]


def vec_to_str(v: Iterable[int]) -> str:
    """Vettore di Jones -> '0;0;1;...' (una cella di csv)."""
    return ";".join(str(x) for x in v)


def str_to_vec(s: str) -> JonesVec:
    return [int(x) for x in s.split(";")]


def grid_to_cell(g: PlanarGrid) -> str:
    """Griglia -> 'O|X' (per le colonne di results.csv)."""
    return perm_to_str(g.O) + "|" + perm_to_str(g.X)


def cell_to_grid(cell: str, diag: int = DIAG) -> Optional[PlanarGrid]:
    """'O|X' -> PlanarGrid, oppure None se la cella e' 'N/A'."""
    if cell == NA:
        return None
    o, x = cell.split("|")
    return PlanarGrid(X=str_to_perm(x), O=str_to_perm(o), diag=diag)


def _split_terms(s: str) -> List[str]:
    """Spezza un polinomio in termini con segno, senza rompere 't^(-2)' o 't^-2'."""
    terms, cur, depth = [], "", 0
    for i, ch in enumerate(s):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        if ch in "+-" and depth == 0 and i > 0 and s[i - 1] != "^":
            terms.append(cur)
            cur = ""
        cur += ch
    if cur:
        terms.append(cur)
    return terms


def _exp_of(tok: str) -> int:
    """'t' -> 1, 't^3' -> 3, 't^(-2)' -> -2, 't^-2' -> -2."""
    if "^" in tok:
        return int(tok.split("^")[1].strip("()"))
    return 1


def parse_jones(s: str) -> JonesVec:
    """
    Da stringa del polinomio di Jones a vettore di 51 coefficienti
    (posizione k  <->  esponente k - 25).
    Gestisce: 't+ t^3-t^4', 't^(-2)-t^(-1)+ 1-t+ t^2', '2/t', '2*t^-2', ...
    Solleva ValueError su termini non riconosciuti o esponenti fuori range
    (per esempio esponenti semi-interi, tipici dei link).
    """
    vec = [0] * JONES_LEN
    s = s.replace(" ", "").replace("−", "-")
    if not s:
        raise ValueError("polinomio vuoto")
    for term in _split_terms(s):
        sign = -1 if term[0] == "-" else 1
        body = term.lstrip("+-")
        m = re.fullmatch(r"(\d+)?\*?(t(?:\^\(?-?\d+\)?)?)?(?:/(t(?:\^\(?\d+\)?)?))?", body)
        if not body or not m:
            raise ValueError(f"termine non riconosciuto: {term!r} in {s!r}")
        coeff = int(m.group(1)) if m.group(1) else 1
        exp = 0
        if m.group(2):
            exp += _exp_of(m.group(2))
        if m.group(3):
            exp -= _exp_of(m.group(3))
        if not JONES_MIN_EXP <= exp <= JONES_MAX_EXP:
            raise ValueError(f"esponente {exp} fuori da [{JONES_MIN_EXP}, {JONES_MAX_EXP}]")
        vec[exp - JONES_MIN_EXP] += sign * coeff
    return vec


def parse_points_string(s: str) -> List[Tuple[int, int]]:
    """'[[1;1];[1;3];...]' -> [(1,1), (1,3), ...]   (coordinate (colonna, riga), da 1)."""
    s = s.replace(" ", "")
    return [(int(a), int(b)) for a, b in re.findall(r"\[(\d+);(\d+)\]", s)]


def points_to_grid(points: List[Tuple[int, int]]) -> Tuple[Perm, Perm]:
    """
    Da punti cartesiani (colonna, riga), da 1, alla notazione GridPyM (X, O).
    Si parte da un punto (preso come X), ci si sposta in verticale sull'unico altro
    punto della colonna (una O), poi in orizzontale sull'unico altro punto della riga
    (una X), e cosi' via alternando, finche' si torna al punto di partenza.
    Se X e O fossero scambiati rispetto al dataset si ottiene lo stesso nodo con
    l'orientazione invertita (stesso nodo non orientato).
    Solleva ValueError se il percorso non copre tutti i punti (cioe' e' un link).
    Chiralita': letta con le righe dal basso, la griglia del 3_1 del database e' l'immagine
    speculare del nodo che ha il Jones scritto nel database; con le righe ribaltate
    (X[::-1], O[::-1]) il Jones coincide. Per questo, con DB_FLIP_ROWS = True (default) le
    righe vengono ribaltate alla fine. Se bench_jones.py (sezione "braid contro database")
    mostra 'specchio' su molti nodi, mettere DB_FLIP_ROWS = False.
    """
    n = len(points) // 2
    by_col: Dict[int, List[Tuple[int, int]]] = {}
    by_row: Dict[int, List[Tuple[int, int]]] = {}
    for p in points:
        by_col.setdefault(p[0], []).append(p)
        by_row.setdefault(p[1], []).append(p)
    if len(points) != 2 * n or any(len(v) != 2 for v in by_col.values()) \
            or any(len(v) != 2 for v in by_row.values()):
        raise ValueError("griglia non valida: serve una X e una O per riga e colonna")

    X, O = [-1] * n, [-1] * n
    start = points[0]
    cur, visited = start, 0
    while True:
        X[cur[1] - 1] = cur[0] - 1                                  # croce
        o = next(p for p in by_col[cur[0]] if p != cur)             # verticale
        O[o[1] - 1] = o[0] - 1                                      # cerchio
        cur = next(p for p in by_row[o[1]] if p != o)               # orizzontale
        visited += 2
        if cur == start:
            break
    if visited != 2 * n:
        raise ValueError("il percorso non copre tutti i punti: e' un link")
    if DB_FLIP_ROWS:
        X, O = X[::-1], O[::-1]
    return X, O


# ----------------------------------------------------------------------------
# Jones (GridPyM + Sage)
# ----------------------------------------------------------------------------
def compute_jones_vector(G: List[Perm], route: str = "braid") -> JonesVec:
    """
    Jones di una griglia G = [X, O] (notazione GridPyM) come vettore di 51 coefficienti.
    route = "braid" (default): convert_to_braid di GridPyM -> BraidGroup -> Knot ->
        jones_polynomial() di Sage. La parola di treccia e' corta (2-6 filamenti) e Sage
        la usa cosi' com'e'.
    route = "gauss": Gauss_code di GridPyM -> Knot -> jones_polynomial(). Qui Sage deve
        prima ricostruire una treccia dal diagramma: e' il percorso lento (e con errori
        di ricorsione) visto nella prima versione. Resta per fare confronti.
    """
    if route == "braid":
        return jones_from_braid_word(convert_to_braid(G))
    if route != "gauss":
        raise ValueError(f"route sconosciuta: {route!r}")
    if Knot is None:
        raise RuntimeError("Sage non disponibile: eseguire questo script con Sage")
    return parse_jones(str(Knot(Gauss_code(G)).jones_polynomial()))


def _knot_from_braid_word(word):
    if Knot is None:
        raise RuntimeError("Sage non disponibile: eseguire questo script con Sage")
    word = [int(a) for a in word]
    return Knot(BraidGroup(max(abs(a) for a in word) + 1)(word))


def jones_from_braid_word(word) -> JonesVec:
    """Jones (vettore di 51 coefficienti) della chiusura della treccia 'word'
    (lista di generatori, come da convert_to_braid), calcolato da Sage."""
    return parse_jones(str(_knot_from_braid_word(word).jones_polynomial()))


def signature_from_braid_word(word) -> int:
    """Segnatura della chiusura della treccia 'word' (Link.signature() di Sage, moltiplicata
    per SIG_SIGN per allinearla alla convenzione del database). Cambia segno con
    l'immagine speculare, a differenza del Jones che in quel caso si rovescia (t -> t^-1)."""
    return SIG_SIGN * int(_knot_from_braid_word(word).signature())


def invariants_from_braid_word(word) -> Tuple[JonesVec, int]:
    """(Jones, segnatura) con un solo oggetto Knot."""
    L = _knot_from_braid_word(word)
    return parse_jones(str(L.jones_polynomial())), SIG_SIGN * int(L.signature())


# ----------------------------------------------------------------------------
# Hashing
# ----------------------------------------------------------------------------
def jones_key(jones: Iterable[int]) -> Tuple[int, ...]:
    """Chiave hashabile del polinomio di Jones."""
    return tuple(jones)


def inv_key(jones: Iterable[int], signature: int) -> Tuple[Tuple[int, ...], int]:
    """Chiave (jones, segnatura): identifica il nodo, immagine speculare compresa."""
    return (jones_key(jones), int(signature))


def mirror_key(jones: Iterable[int], signature: int) -> Tuple[Tuple[int, ...], int]:
    """Chiave dell'immagine speculare: Jones rovesciato (t -> t^-1), segnatura cambiata di segno."""
    return (jones_key(list(jones)[::-1]), -int(signature))


def inv_diag_key(jones: Iterable[int], signature: int, diag: int):
    """Chiave (jones, segnatura, diagonale) usata da Weedout2."""
    return (inv_key(jones, signature), diag)


def build_jones_index(rows: Iterable[Dict[str, str]]) -> Dict[Tuple[Tuple[int, ...], int], Dict[str, str]]:
    """Hash (vettore di Jones, segnatura) -> riga (dict) del database; usata da Merge.
    Se due nodi del database hanno la stessa coppia si tiene il primo (con avviso)."""
    index: Dict[Tuple[Tuple[int, ...], int], Dict[str, str]] = {}
    for r in rows:
        key = inv_key(str_to_vec(r[COL_JONES]), int(r[COL_SIGNATURE]))
        if key in index:
            print(f"[build_jones_index] {index[key][COL_NAME]} e {r[COL_NAME]} hanno lo "
                  f"stesso (Jones, segnatura): tengo {index[key][COL_NAME]}")
            continue
        index[key] = r
    return index


# ----------------------------------------------------------------------------
# I/O csv
# ----------------------------------------------------------------------------
def read_grids(path: str) -> Iterator[PlanarGrid]:
    with open(path, newline="") as f:
        for row in csv.reader(f):
            if row:
                yield PlanarGrid.from_row(row)


def write_grids(path: str, grids: Iterable[PlanarGrid]) -> None:
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        for g in grids:
            w.writerow(g.to_row())


def read_dict_rows(path: str) -> List[Dict[str, str]]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def write_dict_rows(path: str, rows: Iterable[Dict[str, str]], columns: List[str]) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        w.writerows(rows)


def parse_data(in_path: str = FINAL_DB_CSV, out_path: str = PARSED_DB_CSV) -> None:
    """
    ParseData: rende leggibile il database online. Per ogni riga converte il Jones in
    vettore di 51 coefficienti (colonna 'Jones', separati da ';'), la 'Signature' in intero e la 'Grid Notation'
    in griglia 'O|X' (colonna 'Grid', notazione GridPyM). Le righe non convertibili
    (link, esponenti fuori range, ...) vengono saltate con un avviso.
    """
    out = []
    for r in read_dict_rows(in_path):
        try:
            vec = parse_jones(r["Jones"])
            sig = int(float(r["Signature"]))
            X, O = points_to_grid(parse_points_string(r["Grid Notation"]))
        except (ValueError, StopIteration, KeyError) as e:
            print(f"[parse_data] riga {r.get('Name')} saltata: {e}")
            continue
        out.append({COL_NAME: r["Name"], COL_CROSSING: r["Crossing Number"],
                    COL_SIGNATURE: sig, COL_ARC: r["Arc Index"], COL_JONES: vec_to_str(vec),
                    COL_GRID: perm_to_str(O) + "|" + perm_to_str(X)})
    write_dict_rows(out_path, out,
                    [COL_NAME, COL_CROSSING, COL_SIGNATURE, COL_ARC, COL_JONES, COL_GRID])


# ----------------------------------------------------------------------------
# Fase 1: generazione
# ----------------------------------------------------------------------------
def is_symmetric(X: Perm, O: Perm, diag: int) -> bool:
    """
    Algorithm 2 (simmetrica): due matrici, M con i segmenti verticali e K con quelli
    orizzontali. La griglia e' simmetrica se la riflessa dei verticali e' l'insieme degli
    orizzontali, cioe' M == K^T (per diag = -1 si ribaltano prima M e K verticalmente).
    Si assume una griglia legale (regola 3: nessuna casella con X e O insieme).
    Per ogni riga i: la X e' in colonna m = X[i]; la O della stessa colonna e' nella riga
    l = O^-1(m): segmento verticale da X a O (colonna m, righe da i a l) in M.
    Poi dalla O (riga l) si va orizzontalmente alla X della riga l, in colonna X[l]:
    segmento orizzontale (riga l, colonne da m a X[l]) in K. Al variare di i si
    disegnano tutti i verticali e tutti gli orizzontali (righe e colonne da 0, come GridPyM).
    Verificato contro il criterio del Lemma 2.1 (la riflessa di ogni X/O e' una X o una O)
    su tutte le griglie legali fino a n = 6, per entrambe le diagonali.
    Nota sugli indici: nel LaTeX l'intervallo e' scritto {(i,m),...,(i,l)} e il secondo
    passo come m = sigma_X^-1(l), con righe e colonne mischiate (l e' una riga). Qui si
    usano gli indici come in GridPyM: verticale in colonna m tra le righe i e l,
    orizzontale in riga l tra le colonne m e X[l].
    """
    n = len(X)
    o_inv = [0] * n
    for r, c in enumerate(O):
        o_inv[c] = r
    M = [[0] * n for _ in range(n)]      # segmenti verticali
    K = [[0] * n for _ in range(n)]      # segmenti orizzontali
    for i in range(n):
        m = X[i]
        l = o_inv[m]
        for r in range(min(i, l), max(i, l) + 1):      # verticale: da X a O
            M[r][m] = 1
        m2 = X[l]
        for c in range(min(m, m2), max(m, m2) + 1):    # orizzontale: da O a X
            K[l][c] = 1
    if diag != DIAG:
        M = M[::-1]
        K = K[::-1]
    return all(M[r][c] == K[c][r] for r in range(n) for c in range(n))


def symmetric_completions(X: Perm) -> Iterator[Perm]:
    """
    Dato sigma_X, restituisce tutte le sigma_O che rendono la griglia simmetrica rispetto
    alla diagonale (diag = +1). Ragionamento (osservazione sul completamento):
      - la riflessione di una X in (r, X[r]) e' la casella (X[r], r), cioe' nella riga c
        c'e' la riflessa in colonna X^-1[c]. Va coperta da una X o da una O.
      - riga c "libera" (componente simmetrica di sigma_X): X[X[c]] == c, cioe' c e' un
        punto fisso o sta in un 2-ciclo di sigma_X (m = |fixed(sigma_X)| righe in tutto).
        La riflessa e' gia' una X, quindi la O di quella riga non e' forzata.
      - riga c non libera: la riflessa non e' una X, quindi deve essere una O:
        O[c] = X^-1[c] (forzata).
      - sulle righe libere F le colonne rimaste sono proprio F, e la simmetria impone
        che O ristretta a F sia un'involuzione (O[d] = c <=> O[c] = d), con O[c] != X[c]
        (regola 3). Qui si cerca solo tra le involuzioni, non in tutto S_m.
    Se F e' vuoto la sigma_O e' unica (la trasposta X^-1).
    """
    n = len(X)
    O = [0] * n
    for r, c in enumerate(X):
        O[c] = r                                   # X^-1
    free = [c for c in range(n) if X[X[c]] == c]
    if not free:
        yield O
        return

    def involutions(rest: List[int]) -> Iterator[Perm]:
        if not rest:
            yield O[:]
            return
        c, others = rest[0], rest[1:]
        if X[c] != c:                              # O sulla diagonale in (c, c)
            O[c] = c
            yield from involutions(others)
        for k, d in enumerate(others):             # c e d scambiati
            if X[c] != d and X[d] != c:
                O[c], O[d] = d, c
                yield from involutions(others[:k] + others[k + 1:])

    yield from involutions(free)


def symmetric_grids(n: int) -> Iterator[Tuple[Perm, Perm]]:
    """Tutte le griglie (X, O) di taglia n simmetriche rispetto alla diagonale."""
    for X in itertools.permutations(range(n)):
        for O in symmetric_completions(X):
            yield list(X), O


def generate(max_n: int = MAX_N, out_path: str = GENERATE_CSV, dedupe: bool = True) -> None:
    """
    Algorithm 1. Per ogni taglia n = 1..max_n scorre le n! permutazioni sigma_X e per
    ognuna costruisce i completamenti sigma_O simmetrici (symmetric_completions).
    Ogni griglia simmetrica rispetto alla diagonale viene scritta con diag = +1; la sua
    versione con le righe ribaltate (X e O invertite come liste) e' simmetrica rispetto
    all'antidiagonale e viene scritta con diag = -1: cosi' una sola passata copre le due
    diagonali. Righe: id=0, n, diag, O, X, 51 zeri, 0 (segnatura). Il file e' in ordine di taglia
    (weedout2 tiene la prima occorrenza, quindi la piu' piccola).
    Nell'Algorithm 1 'sigma_X in S_1' va letto S_n, e 'sigma_1 in S_{n-m}' sono le
    involuzioni sulle m righe libere (vedi symmetric_completions).
    NB: generate non chiama is_symmetric: le griglie sono costruite direttamente col
    criterio del Lemma 2.1, che is_symmetric riconosce (verificato fino a n = 6).
    dedupe = True (default): scrive solo i nodi (is_link) e, per ogni taglia e diagonale,
    una sola griglia per classe (torus_canonical): griglie della stessa classe hanno lo
    stesso Jones, e weedout2 ne terrebbe comunque una sola per (Jones, diagonale).
    Il risultato finale non cambia, ma il file e' ~20 volte piu' piccolo.
    dedupe = False: scrive tutte le griglie simmetriche, link compresi.
    """
    zeros = [0] * JONES_LEN
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        for n in range(1, max_n + 1):
            visited = 0
            written = [0, 0]
            seen = (set(), set())              # chiavi viste: diag +1, diag -1
            for X, O in symmetric_grids(n):
                visited += 1
                Xf, Of = X[::-1], O[::-1]
                if dedupe:
                    if is_link(X, O):          # il ribaltamento non cambia le componenti
                        continue
                    k_plus = torus_canonical(X, O)
                    k_minus = torus_canonical(Xf, Of)
                    write_plus = k_plus not in seen[0]
                    write_minus = k_minus not in seen[1]
                    if write_plus:
                        seen[0].add(k_plus)
                    if write_minus:
                        seen[1].add(k_minus)
                else:
                    write_plus = write_minus = True
                if write_plus:
                    w.writerow([0, n, DIAG, perm_to_str(O), perm_to_str(X), *zeros])
                    written[0] += 1
                if write_minus:
                    w.writerow([0, n, ANTIDIAG, perm_to_str(Of), perm_to_str(Xf), *zeros])
                    written[1] += 1
            print(f"[generate] n={n}: {visited} griglie simmetriche per diagonale, scritte "
                  f"{written[0]} (diag +1) e {written[1]} (diag -1)")


# ----------------------------------------------------------------------------
# Fase 2: pulizia
# ----------------------------------------------------------------------------
def is_link(X: Perm, O: Perm) -> bool:
    """
    Algorithm 4. True se la griglia ha piu' di una componente.
    Il nodo si percorre alternando verticale (X -> O, stessa colonna) e orizzontale
    (O -> X, stessa riga): dalla riga i si passa alla riga j con O[j] = X[i], cioe'
    row -> O^-1(X(row)). Si e' un nodo se il ciclo che parte dalla riga 0 tocca tutte
    le n righe.
    (Il solo ciclo di X non basta: la griglia del trefoil con X = id e
    O = [3,4,0,1,2] e' un nodo, ma X ha n punti fissi.)
    """
    n = len(X)
    o_inv = [0] * n
    for row, col in enumerate(O):
        o_inv[col] = row
    row, passi = 0, 0
    while True:
        row = o_inv[X[row]]
        passi += 1
        if row == 0:
            break
    return passi != n


def weedout1(in_path: str = GENERATE_CSV, out_path: str = W1_CSV) -> None:
    """Algorithm 3. Legge generate.csv, toglie i link e scrive il nuovo file W1.csv."""
    write_grids(out_path, (g for g in read_grids(in_path) if not is_link(g.X, g.O)))


def torus_canonical(X: Perm, O: Perm) -> Tuple[int, ...]:
    """
    Rappresentante canonico di una griglia a meno di mosse che non cambiano il nodo:
    permutazioni cicliche delle righe (rotazione delle liste), permutazioni cicliche delle
    colonne (somma di h modulo n) e scambio dei nomi X <-> O (stesso diagramma non
    orientato). Griglie con la stessa chiave hanno lo stesso polinomio di Jones, quindi
    basta calcolarlo una volta. La chiave e' la tupla X + O della forma lessicograficamente
    minima.
    """
    n = len(X)
    best = None
    for A, B in ((X, O), (O, X)):
        for v in range(n):
            Av, Bv = A[v:] + A[:v], B[v:] + B[:v]
            for h in range(n):
                cand = tuple([(a + h) % n for a in Av] + [(b + h) % n for b in Bv])
                if best is None or cand < best:
                    best = cand
    return best


def _braid_word(key: Tuple[int, ...]) -> Tuple[int, ...]:
    """Parola di treccia (convert_to_braid di GridPyM) della griglia con chiave X + O."""
    n = len(key) // 2
    return tuple(int(a) for a in convert_to_braid([list(key[:n]), list(key[n:])]))


def _jones_job(word: Tuple[int, ...]):
    """Lavoro di un processo: (Jones, segnatura) di una parola di treccia.
    Restituisce (word, vettore | None, segnatura | None, errore | None)."""
    sys.setrecursionlimit(10000)
    try:
        vec, sig = invariants_from_braid_word(word)
        return word, vec, sig, None
    except Exception as e:  # Sage / parse_jones possono sollevare errori diversi
        return word, None, None, f"{type(e).__name__}: {e}"


def jonesp(path: str = W1_CSV, cache_path: str = JONES_CACHE_CSV,
           workers: Optional[int] = None) -> None:
    """
    Calcola il Jones e la segnatura delle griglie di W1.csv e riscrive il file con i 51
    coefficienti e la segnatura (ultima colonna). La segnatura e' l'invariante di chiralita'
    che affianca il Jones (vedi weedout2).
    Rispetto al calcolo griglia per griglia:
      - le griglie si raggruppano in classi (torus_canonical): griglie della stessa classe
        sono lo stesso nodo;
      - di ogni classe si prende la parola di treccia (convert_to_braid) e il Jones si
        calcola una volta sola per parola distinta: classi diverse danno spesso la stessa
        treccia (a n=9: 44428 classi, 24487 trecce);
      - le trecce si calcolano in parallelo con 'workers' processi (default: tutti i core);
      - ogni risultato viene aggiunto subito a cache_path (parola -> Jones, segnatura): se si
        interrompe, rilanciando riparte da dove si era arrivati;
      - le griglie la cui treccia fallisce vengono saltate con un avviso (a un rilancio si
        riprovano). W1.csv viene riscritto passando da un file temporaneo.
    """
    if Knot is None:
        raise RuntimeError("Sage non disponibile: eseguire questo script con Sage")
    if workers is None:
        workers = os.cpu_count() or 1

    # 1) classi presenti in W1.csv e loro parola di treccia
    keys = {torus_canonical(g.X, g.O) for g in read_grids(path)}
    key_word: Dict[Tuple[int, ...], Tuple[int, ...]] = {}
    for k in keys:
        try:
            key_word[k] = _braid_word(k)
        except Exception as e:
            print(f"[jonesp] classe n={len(k) // 2} senza treccia: {type(e).__name__}: {e}")
    words = set(key_word.values())

    # 2) risultati gia' in cache (parola -> Jones)
    cache: Dict[Tuple[int, ...], Tuple[Tuple[int, ...], int]] = {}
    if os.path.exists(cache_path):
        with open(cache_path, newline="") as f:
            for row in csv.reader(f):
                if len(row) == 2 + JONES_LEN:      # parola, 51 coefficienti, segnatura
                    cache[tuple(int(a) for a in row[0].split())] = \
                        (tuple(int(c) for c in row[1:1 + JONES_LEN]), int(row[1 + JONES_LEN]))
    todo = sorted((wd for wd in words if wd not in cache), key=lambda wd: (len(wd), wd))
    print(f"[jonesp] {len(keys)} classi, {len(words)} trecce distinte, "
          f"{len(words) - len(todo)} gia' in cache, {len(todo)} da calcolare "
          f"con {workers} processi")

    # 3) calcolo (parallelo), con salvataggio incrementale
    errors = 0
    with open(cache_path, "a", newline="") as cf:
        cw = csv.writer(cf)
        if workers > 1 and todo:
            pool = multiprocessing.Pool(workers)
            results = pool.imap_unordered(_jones_job, todo, chunksize=10)
        else:
            pool, results = None, map(_jones_job, todo)
        try:
            for done, (word, vec, sig, err) in enumerate(results, start=1):
                if vec is None:
                    errors += 1
                    print(f"[jonesp] treccia {list(word)} saltata: {err}")
                else:
                    cache[word] = (tuple(vec), sig)
                    cw.writerow([" ".join(str(a) for a in word), *vec, sig])
                if done % 500 == 0:
                    cf.flush()
                    print(f"[jonesp] {done}/{len(todo)} trecce calcolate")
        finally:
            if pool is not None:
                pool.terminate()

    # 4) riscrittura di W1.csv con i polinomi
    tmp = path + ".tmp"
    skipped = 0
    with open(tmp, "w", newline="") as f:
        w = csv.writer(f)
        for g in read_grids(path):
            word = key_word.get(torus_canonical(g.X, g.O))
            res = cache.get(word) if word is not None else None
            if res is None:
                skipped += 1
                continue
            g.jones, g.signature = list(res[0]), res[1]
            w.writerow(g.to_row())
    os.replace(tmp, path)
    print(f"[jonesp] finito: {errors} trecce fallite, {skipped} griglie saltate")


def weedout2(in_path: str = W1_CSV, out_path: str = W2_CSV) -> None:
    """
    Algorithm 5. Scende il file (in ordine di taglia) tenendo una tabella di hash delle
    chiavi (jones, segnatura, diagonale) gia' viste; scrive in W2.csv solo la prima
    occorrenza, cioe' la griglia piu' piccola. Il Jones da solo non distingue un nodo dalla
    sua immagine speculare quando e' palindromo (es. 9_42): la segnatura, che cambia segno,
    lo distingue. Lo stesso nodo ottenuto su diagonale e antidiagonale ha lo stesso id
    (colonna 'id' = indice della coppia (Jones, segnatura), da 1).
    """
    seen = set()
    ids: Dict[Tuple[Tuple[int, ...], int], int] = {}
    kept = []
    for g in read_grids(in_path):
        key = inv_diag_key(g.jones, g.signature, g.diag)
        if key in seen:
            continue
        seen.add(key)
        g.id = ids.setdefault(inv_key(g.jones, g.signature), len(ids) + 1)
        kept.append(g)
    write_grids(out_path, kept)


def merge(w2_path: str = W2_CSV, db_path: str = PARSED_DB_CSV,
          out_path: str = RESULTS_CSV) -> None:
    """
    Algorithm 6. Copia il database in results.csv aggiungendo le colonne
    COL_SYM_DIAG e COL_SYM_ANTIDIAG (inizialmente N/A), poi per ogni griglia di W2.csv
    cerca la riga con la stessa coppia (Jones, segnatura) (hash) e scrive la griglia nella colonna della sua
    diagonale (se ce n'e' piu' di una resta la piu' piccola).
    Chiralita': l'immagine speculare ha Jones rovesciato (t -> t^-1) e segnatura opposta.
    Se una griglia non trova la sua coppia ma trova quella speculare, rappresenta
    l'immagine speculare del nodo del database: la sua versione
    con le righe ribaltate (X[::-1], O[::-1]) rappresenta il nodo ed e' simmetrica rispetto
    all'altra diagonale, quindi si scrive quella nella colonna opposta.
    """
    rows = read_dict_rows(db_path)
    for r in rows:
        r[COL_SYM_DIAG] = NA
        r[COL_SYM_ANTIDIAG] = NA
    index = build_jones_index(rows)

    non_abbinate = 0
    speculari = 0
    for g in read_grids(w2_path):
        X, O, diag = g.X, g.O, g.diag
        row = index.get(inv_key(g.jones, g.signature))
        if row is None:
            row = index.get(mirror_key(g.jones, g.signature))
            if row is not None:
                X, O, diag = X[::-1], O[::-1], -diag
                speculari += 1
        if row is None:
            non_abbinate += 1
            continue
        col = COL_SYM_DIAG if diag == DIAG else COL_SYM_ANTIDIAG
        cand = PlanarGrid(X=X, O=O, diag=diag)
        old = cell_to_grid(row[col])
        if old is None or cand.n < old.n:
            row[col] = grid_to_cell(cand)

    write_dict_rows(out_path, rows, RESULTS_COLUMNS)
    trovati_d = sum(r[COL_SYM_DIAG] != NA for r in rows)
    trovati_a = sum(r[COL_SYM_ANTIDIAG] != NA for r in rows)
    print(f"[merge] {len(rows)} nodi nel database; griglia simmetrica trovata per "
          f"{trovati_d} (diagonale) e {trovati_a} (antidiagonale); "
          f"{non_abbinate} griglie di {w2_path} senza nodo corrispondente "
          f"({speculari} abbinate tramite l'immagine speculare)")


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def ask(prompt: str) -> bool:
    return input(f"{prompt} [s/N] ").strip().lower() in ("s", "si", "y", "yes")


def run_step(label: str, func, expected_output: Optional[str] = None) -> None:
    """Chiede se eseguire il passo, lo esegue aspettando che finisca e controlla che il
    file atteso esista (altrimenti si ferma, invece di far fallire il passo dopo)."""
    if not ask(f"Eseguire {label}?"):
        return
    print(f"[{label}] avvio...")
    t0 = time.time()
    func()
    print(f"[{label}] finito in {time.time() - t0:.1f} s")
    if expected_output and not os.path.exists(expected_output):
        raise SystemExit(f"[{label}] ERRORE: {expected_output} non e' stato creato")


def main() -> None:
    run_step("ParseData", parse_data, PARSED_DB_CSV)
    run_step("Generate", generate, GENERATE_CSV)
    run_step("Weedout1", weedout1, W1_CSV)
    run_step("Jonesp", jonesp, W1_CSV)
    run_step("Weedout2", weedout2, W2_CSV)
    run_step("Merge", merge, RESULTS_CSV)
    if os.path.exists(RESULTS_CSV):
        print(f"Risultati in {RESULTS_CSV}")


if __name__ == "__main__":
    main()