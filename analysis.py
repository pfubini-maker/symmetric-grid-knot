"""
analysis.py
Legge results.csv (prodotto da generate_results.py) e produce i risultati finali:
  Check, printdifference, grafico symmetric arc index, searchAndPrint.

Notazione: quella di GridPyM (vedi generate_results.py). Le griglie si disegnano con
PlanarGrid.kprint(), che usa draw_grid(G, markings='XO') con G = [X, O].
"""

import os
import re
import webbrowser
from dataclasses import dataclass
from typing import List, Optional, Tuple

import plotly.graph_objects as go

from generate_results import (
    ANTIDIAG, DIAG, JONES_MIN_EXP, RESULTS_CSV, PlanarGrid,
    COL_NAME, COL_CROSSING, COL_SIGNATURE, COL_ARC, COL_JONES, COL_GRID, COL_SYM_DIAG, COL_SYM_ANTIDIAG,
    cell_to_grid, read_dict_rows, str_to_vec,
)

DIAG_LABELS = ((DIAG, "diagonale"), (ANTIDIAG, "antidiagonale"))


# ----------------------------------------------------------------------------
# Struttura dati
# ----------------------------------------------------------------------------
@dataclass
class KnotRecord:
    name: str
    crossing: int
    signature: int
    arc_index: int
    jones: List[int]
    grid: Optional[PlanarGrid]            # griglia non simmetrica (arc index)
    sym_diag: Optional[PlanarGrid]        # griglia simmetrica sulla diagonale
    sym_antidiag: Optional[PlanarGrid]    # griglia simmetrica sull'antidiagonale

    def sym_grid(self, diag: int) -> Optional[PlanarGrid]:
        return self.sym_diag if diag == DIAG else self.sym_antidiag

    def sym_grid_number(self, diag: int) -> Optional[int]:
        """Symmetric grid number rispetto alla diagonale scelta (None se non trovato)."""
        g = self.sym_grid(diag)
        return g.n if g is not None else None

    @staticmethod
    def from_row(r: dict) -> "KnotRecord":
        return KnotRecord(
            name=r[COL_NAME],
            crossing=int(r[COL_CROSSING]),
            signature=int(r[COL_SIGNATURE]),
            arc_index=int(r[COL_ARC]),
            jones=str_to_vec(r[COL_JONES]),
            grid=cell_to_grid(r[COL_GRID]),
            sym_diag=cell_to_grid(r[COL_SYM_DIAG], DIAG),
            sym_antidiag=cell_to_grid(r[COL_SYM_ANTIDIAG], ANTIDIAG),
        )


def canonical_key(name: str) -> Tuple[int, str, int]:
    """Ordine canonico dei nodi: '3_1' < '4_1' < '10_3' < '11a_5' < '11n_2'."""
    m = re.fullmatch(r"(\d+)([an]?)_(\d+)", name)
    if not m:
        return (10 ** 6, name, 0)
    return (int(m.group(1)), m.group(2), int(m.group(3)))


def load_results(path: str = RESULTS_CSV) -> List[KnotRecord]:
    """Carica results.csv, ordinando i nodi in ordine canonico."""
    records = [KnotRecord.from_row(r) for r in read_dict_rows(path)]
    return sorted(records, key=lambda r: canonical_key(r.name))


def find_record(records: List[KnotRecord], name: str) -> Optional[KnotRecord]:
    return next((r for r in records if r.name == name), None)


def jones_to_str(vec: List[int]) -> str:
    """Vettore di 51 coefficienti -> stringa leggibile, per esempio 't + t^3 - t^4'."""
    out = ""
    for k, c in enumerate(vec):
        if c == 0:
            continue
        e = k + JONES_MIN_EXP
        if e == 0:
            body = str(abs(c))
        else:
            mon = "t" if e == 1 else (f"t^({e})" if e < 0 else f"t^{e}")
            body = mon if abs(c) == 1 else f"{abs(c)}*{mon}"
        if not out:
            out = ("-" if c < 0 else "") + body
        else:
            out += (" - " if c < 0 else " + ") + body
    return out or "0"


# ----------------------------------------------------------------------------
# Funzioni di analisi
# ----------------------------------------------------------------------------
def check(records: List[KnotRecord], name: str) -> None:
    """Dato il nome di un nodo stampa nome, polinomio di Jones e griglia associata
    (la griglia non simmetrica e le eventuali griglie simmetriche)."""
    r = find_record(records, name)
    if r is None:
        print(f"Nodo {name!r} non trovato in results.csv")
        return
    print(f"Nome: {r.name}")
    print(f"Polinomio di Jones: {jones_to_str(r.jones)}")
    print(f"Segnatura: {r.signature}")
    if r.grid is not None:
        print(f"Griglia (grid number {r.grid.n}):")
        r.grid.kprint()
    for diag, label in DIAG_LABELS:
        g = r.sym_grid(diag)
        if g is None:
            print(f"Griglia simmetrica sulla {label}: N/A")
        else:
            print(f"Griglia simmetrica sulla {label} (taglia {g.n}):")
            g.kprint()


def printdifference(records: List[KnotRecord], diag: int = DIAG) -> None:
    """Per ogni nodo stampa crossing number c, arc index g, symmetric grid number s
    rispetto alla diagonale scelta, e le differenze s - g e s - c."""
    label = dict(DIAG_LABELS)[diag]
    print(f"Symmetric grid number rispetto alla {label}")
    print(f"{'Nodo':<10}{'c':>4}{'g':>4}{'s':>4}{'s-g':>6}{'s-c':>6}")
    for r in records:
        s = r.sym_grid_number(diag)
        if s is None:
            print(f"{r.name:<10}{r.crossing:>4}{r.arc_index:>4}{'N/A':>4}")
        else:
            print(f"{r.name:<10}{r.crossing:>4}{r.arc_index:>4}{s:>4}"
                  f"{s - r.arc_index:>6}{s - r.crossing:>6}")


def plot_symmetric_arc_index(records: List[KnotRecord], n: int = 0) -> None:
    """
    Grafico con plotly: sulle x i nodi in ordine canonico; sulle y, in nero il crossing
    number, in rosso l'arc index, in blu il symmetric grid number (linea continua per la
    diagonale, tratteggiata per l'antidiagonale). I nodi senza griglia simmetrica
    restano vuoti.
    """
    if n == 0:
        n = len(records)
    names = [r.name for r in records[:n]]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=names, y=[r.crossing for r in records[:n]],
                             mode="lines+markers", name="crossing number",
                             line=dict(color="black")))
    fig.add_trace(go.Scatter(x=names, y=[r.arc_index for r in records[:n]],
                             mode="lines+markers", name="arc index",
                             line=dict(color="red")))
    for diag, label in DIAG_LABELS:
        fig.add_trace(go.Scatter(
            x=names, y=[r.sym_grid_number(diag) for r in records[:n]],
            mode="lines+markers", name=f"symmetric grid number ({label})",
            line=dict(color="blue", dash="solid" if diag == DIAG else "dash"),
            connectgaps=False))
    fig.update_layout(xaxis_title="nodo", yaxis_title="valore",
                      xaxis=dict(type="category"))
    # fig.show() puo' restare bloccato se non c'e' un browser (WSL, ambienti senza
    # schermo): si salva sempre il file HTML e si prova ad aprirlo senza bloccare.
    out = os.path.abspath("symmetric_arc_index.html")
    fig.write_html(out)
    print(f"Grafico salvato in {out}")
    try:
        webbrowser.open("file://" + out)
    except Exception:
        pass


def search_and_print(records: List[KnotRecord]) -> None:
    """
    Chiede il nome del nodo; se esiste stampa: nome, crossing number, arc index, griglia
    non simmetrica, symmetric grid number e griglia simmetrica (per ciascuna diagonale).
    """
    name = input("Nome del nodo: ").strip()
    r = find_record(records, name)
    if r is None:
        print(f"Nodo {name!r} non trovato")
        return
    print(f"Nome: {r.name}")
    print(f"Crossing number: {r.crossing}")
    print(f"Arc index: {r.arc_index}")
    print(f"Segnatura: {r.signature}")
    if r.grid is not None:
        r.grid.kprint()
    for diag, label in DIAG_LABELS:
        g = r.sym_grid(diag)
        if g is None:
            print(f"Symmetric grid number ({label}): N/A")
        else:
            print(f"Symmetric grid number ({label}): {g.n}")
            g.kprint()


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main() -> None:
    records = load_results()
    while True:
        print("\n1) check   2) printdifference   3) grafico   4) searchAndPrint   0) esci")
        choice = input("> ").strip()
        if choice == "1":
            check(records, input("Nome del nodo: ").strip())
        elif choice == "2":
            printdifference(records, int(input("Diagonale (1 / -1): ")))
        elif choice == "3":
            print("Quanti nodi vuoi visualizzare? (0 = tutti)")
            n = int(input("> "))
            plot_symmetric_arc_index(records, n)
        elif choice == "4":
            search_and_print(records)
        elif choice == "0":
            break


if __name__ == "__main__":
    main()