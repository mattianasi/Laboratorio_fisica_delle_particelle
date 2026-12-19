import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import SpanSelector

# uso: python script/plot_spectrum.py spettro.txt [output.png] [--log] [--select]
#   --log     asse y logaritmico
#   --select  seleziona le finestre col mouse (trascina sul grafico)

inFile = sys.argv[1]
outPng = next((a for a in sys.argv[2:] if not a.startswith("--")), None)
logy = "--log" in sys.argv
select = "--select" in sys.argv
# --rebin=N  raggruppa N canali (solo per il grafico)
rebin = next((int(a.split("=")[1]) for a in sys.argv if a.startswith("--rebin=")), 1)

nome = inFile.split("/")[-1].lower()   # confronto senza maiuscole/minuscole

# ===================== FINESTRE MANUALI =====================
# (canale_min, canale_max, etichetta, colore)
# canale_max = None  -> solo soglia inferiore (finestra fino a fine spettro)
if "dx" in nome:
    FINESTRE = [
        (220, 600, "Spalla fotone 511 keV", "tab:orange"),
    ]
    xmax = 2000
elif "sx" in nome:
    FINESTRE = [
        (1800, None, "Spalla fotone 1275 keV", "tab:green"),
    ]
    xmax = 5000
else:
    FINESTRE = []
    xmax = None
# ===========================================================

ch, counts = np.loadtxt(inFile, unpack=True)

def fai_rebin(x, y, n):
    """Somma y a gruppi di n canali; x = canale medio del gruppo.
    Gli ultimi canali che non completano un gruppo vengono scartati."""
    m = len(y) // n * n
    return x[:m].reshape(-1, n).mean(axis=1), y[:m].reshape(-1, n).sum(axis=1)

ch_p, counts_p = fai_rebin(ch, counts, rebin) if rebin > 1 else (ch, counts)


def disegna_finestra(ax, lo, hi, label, color):
    """Colora la zona [lo, hi] e stampa l'integrale dei conteggi.
    Se hi è None la finestra va da lo fino all'ultimo canale."""
    aperta = hi is None
    if aperta:
        hi = ch[-1]
    lo, hi = sorted((lo, hi))
    mask = (ch >= lo) & (ch <= hi)
    integrale = counts[mask].sum()
    testo = f"[{lo:.0f}, +∞)" if aperta else f"[{lo:.0f}, {hi:.0f}]"
    ax.axvspan(lo, hi, color=color, alpha=0.25,
                label=f"{label}  N = {integrale:.0f}")
    ax.axvline(lo, color=color, ls="--", lw=1)
    if not aperta:
        ax.axvline(hi, color=color, ls="--", lw=1)
    print(f"{label}: canali {testo}  conteggi integrati = {integrale:.0f}")


# se non impostato sopra: fino all'ultimo canale non nullo (+5%)
if xmax is None:
    nz = np.nonzero(counts)[0]
    xmax = ch[nz[-1]] * 1.05 if len(nz) else ch[-1]

fig, ax = plt.subplots(figsize=(10, 5))
ax.errorbar(ch_p, counts_p, yerr=np.sqrt(counts_p), fmt=".", ms=2, lw=0.5,
            color="tab:blue", label="Spettro")
ax.set_xlabel("Canale")
ax.set_ylabel("Conteggi" if rebin == 1 else f"Conteggi / {rebin} canali")
if "dx" in nome:
    ax.set_title("Spettro PMT cristallo scintillatore sottile")
elif "sx" in nome:
    ax.set_title("Spettro PMT cristallo scintillatore spesso")
if logy:
    ax.set_yscale("log")
    ax.set_ylim(bottom=0.5)
ax.grid(alpha=0.3)

for lo, hi, label, color in FINESTRE:
    disegna_finestra(ax, lo, hi, label, color)
ax.set_xlim(0, xmax)   # dopo le finestre, così axvspan non allarga l'asse
ax.legend(loc="upper right", fontsize=9)

# ---------- selezione interattiva col mouse ----------
if select:
    colori = ["tab:red", "tab:purple", "tab:brown", "tab:pink", "tab:olive", "tab:cyan"]
    n_sel = [0]

    def on_select(lo, hi):
        if abs(hi - lo) < 1:
            return
        i = n_sel[0]
        disegna_finestra(ax, lo, hi, f"Sel {i+1}", colori[i % len(colori)])
        ax.set_xlim(0, xmax)
        ax.legend(loc="upper right", fontsize=9)
        fig.canvas.draw_idle()
        n_sel[0] += 1

    span = SpanSelector(ax, on_select, "horizontal", useblit=True,
                        props=dict(alpha=0.2, facecolor="gray"))
    print("Trascina col mouse sul grafico per selezionare una finestra.")
    print("Le soglie vengono stampate qui: copiale in FINESTRE per renderle fisse.")

fig.tight_layout()

if outPng:
    fig.savefig(outPng, dpi=150)
    print("Salvato in", outPng)
