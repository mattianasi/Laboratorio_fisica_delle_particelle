#!/usr/bin/env python3
"""
Passo 2 - Caratterizzazione dello spettro senza modello.
 
Parte da spettro_netto.txt (prodotto da plot_spectrum.py) e misura:
  - posizione del picco: parabola fittata su log(conteggi) nella sola cima
  - altezza del picco e FWHM (interpolazione lineare a metà altezza)
  - asimmetria = (destra del picco a metà altezza) / (sinistra del picco a metà altezza)
  - percentili della distribuzione (dallo spettro cumulativo)
  - media troncata: media degli eventi sotto un dato percentile
    (la media di una Landau non è definita: quella troncata è la stima robusta)
  - media e RMS nell'intervallo di analisi (dipendono dal taglio, solo come riferimento)
 
Errori:
  - statistico: bootstrap, cioè si ripete la misura su N repliche dello spettro in cui
    ogni canale è variato entro il suo errore
  - sistematico (picco, FWHM, asimmetria): variazione delle scelte arbitrarie
    (rebin e frazione della cima usata per la parabola): metà della differenza max-min
 
Uso (da dentro landau/):
  python scripts/characteriz.py --file data/spettro_netto.txt --out plots
  python scripts/characteriz.py --file data/spettro_netto.txt --out plots --max 6000 --boot 300
 
Produce:
  caratterizzazione.json         risultati (usati dal passo 3)
  caratterizzazione_picco.png    spettro lineare con picco, FWHM e percentili
  caratterizzazione_cumul.png    distribuzione cumulativa con i percentili
"""
import argparse
import json
import os
 
import numpy as np
import matplotlib.pyplot as plt
 
PERC = [5, 10, 25, 50, 75, 90, 95]
TRUNC = [50, 70, 80, 90]
 
 
def rebin(a, n):
    m = len(a) // n * n
    return a[:m].reshape(-1, n).sum(axis=1)
 
 
# --------------------------------------------------------------------------
# misure su uno spettro (array di conteggi per canale)
# --------------------------------------------------------------------------
def peak_parabola(y, ch, rb, frac):
    """Picco: parabola su log(y) nei bin sopra frac*max. Ritorna (posizione, altezza/canale)."""
    yr = rebin(y, rb) / rb
    xr = rebin(ch, rb) / rb                      # centro del bin, in canali
    i = int(np.argmax(yr))
    lo = i
    while lo > 0 and yr[lo - 1] > frac * yr[i]:
        lo -= 1
    hi = i
    while hi < len(yr) - 1 and yr[hi + 1] > frac * yr[i]:
        hi += 1
    xs, ys = xr[lo:hi + 1], yr[lo:hi + 1]
    if len(xs) < 3:
        return float(xr[i]), float(yr[i])
    p = np.polyfit(xs - xr[i], np.log(np.clip(ys, 1e-9, None)), 2)
    x0 = -p[1] / (2 * p[0])
    return float(xr[i] + x0), float(np.exp(np.polyval(p, x0)))
 
 
def half_max_points(y, ch, rb, x_peak, h_peak):
    """Punti a metà altezza a sinistra e a destra del picco (interpolazione lineare)."""
    yr = rebin(y, rb) / rb
    xr = rebin(ch, rb) / rb
    half = h_peak / 2
    ip = int(np.searchsorted(xr, x_peak))
    j = ip
    while j > 0 and yr[j] > half:
        j -= 1
    xl = xr[j] + (half - yr[j]) * (xr[j + 1] - xr[j]) / (yr[j + 1] - yr[j])
    j = ip
    while j < len(yr) - 1 and yr[j] > half:
        j += 1
    xr_ = xr[j - 1] + (half - yr[j - 1]) * (xr[j] - xr[j - 1]) / (yr[j] - yr[j - 1])
    return float(xl), float(xr_)
 
 
def percentiles(y, ch):
    w = np.clip(y, 0, None)
    cdf = np.cumsum(w)
    cdf /= cdf[-1]
    # cdf al bordo destro di ogni canale -> interpolazione
    edges = ch + 0.5
    return {p: float(np.interp(p / 100, cdf, edges)) for p in PERC}, cdf
 
 
def trunc_mean(y, ch, p):
    w = np.clip(y, 0, None)
    cdf = np.cumsum(w) / w.sum()
    cut = np.searchsorted(cdf, p / 100)
    ww = w[:cut + 1].copy()
    # frazione dell'ultimo canale per arrivare esattamente al percentile
    prev = cdf[cut - 1] if cut > 0 else 0
    ww[-1] *= (p / 100 - prev) / max(cdf[cut] - prev, 1e-12)
    return float(np.sum(ww * ch[:cut + 1]) / ww.sum())
 
 
def measure(y, ch, rb, frac):
    xp, hp = peak_parabola(y, ch, rb, frac)
    xl, xr = half_max_points(y, ch, rb, xp, hp)
    perc, _ = percentiles(y, ch)
    w = np.clip(y, 0, None)
    mean = float(np.sum(w * ch) / w.sum())
    rms = float(np.sqrt(np.sum(w * (ch - mean) ** 2) / w.sum()))
    out = dict(picco=xp, altezza=hp, mezza_sx=xl, mezza_dx=xr, fwhm=xr - xl,
               asimmetria=(xr - xp) / (xp - xl), media=mean, rms=rms)
    for p in PERC:
        out[f"P{p}"] = perc[p]
    for p in TRUNC:
        out[f"media_tronc_{p}"] = trunc_mean(y, ch, p)
    return out
 
 
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min", type=int, help="primo canale (default: soglia, primo canale non nullo)")
    ap.add_argument("--max", type=int, default=6000,
                    help="ultimo canale (default 6000: oltre c'è solo fondo)")
    ap.add_argument("--rebin", type=int, default=4, help="rebin di riferimento (default 4)")
    ap.add_argument("--frac", type=float, default=0.9,
                    help="frazione dell'altezza sopra cui fittare la parabola (default 0.9)")
    ap.add_argument("--boot", type=int, default=300, help="repliche bootstrap (default 300)")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
 
    d = np.loadtxt(a.file)
    ch_all, net_all, err_all = d[:, 0], d[:, 1], d[:, 2]
    lo = a.min if a.min is not None else int(np.argmax(net_all > 0))
    sel = slice(lo, a.max)
    ch, y, e = ch_all[sel], net_all[sel], err_all[sel]
    print(f"Intervallo di analisi: canali {lo} - {a.max}  ({y.sum():.0f} eventi netti)")
    print(f"Fuori dall'intervallo: {net_all.sum() - y.sum():.0f} eventi netti\n")
 
    ref = measure(y, ch, a.rebin, a.frac)
 
    # ---- errore statistico: bootstrap ----
    rng = np.random.default_rng(a.seed)
    boot = {k: [] for k in ref}
    for _ in range(a.boot):
        yb = y + e * rng.standard_normal(len(y))
        mb = measure(yb, ch, a.rebin, a.frac)
        for k in ref:
            boot[k].append(mb[k])
    stat = {k: float(np.std(v, ddof=1)) for k, v in boot.items()}
 
    # ---- errore sistematico: scelte arbitrarie ----
    var = {k: [] for k in ("picco", "altezza", "fwhm", "asimmetria", "mezza_sx", "mezza_dx")}
    for rb in (2, 4, 8, 16):
        for fr in (0.8, 0.85, 0.9, 0.95):
            m = measure(y, ch, rb, fr)
            for k in var:
                var[k].append(m[k])
    syst = {k: float((max(v) - min(v)) / 2) for k, v in var.items()}
 
    # ---- stampa ----
    nomi = [("picco", "Posizione del picco"), ("altezza", "Altezza del picco [cont./canale]"),
            ("fwhm", "FWHM"), ("mezza_sx", "  metà altezza, sinistra"),
            ("mezza_dx", "  metà altezza, destra"), ("asimmetria", "Asimmetria (dx/sx)")]
    print(f"{'grandezza':36s} {'valore':>10s} {'stat':>8s} {'sist':>8s}   [canali]")
    for k, nm in nomi:
        print(f"{nm:36s} {ref[k]:10.2f} {stat[k]:8.2f} {syst.get(k, 0):8.2f}")
    print()
    for p in PERC:
        print(f"{'Percentile ' + str(p) + '%':36s} {ref[f'P{p}']:10.2f} {stat[f'P{p}']:8.2f}")
    print()
    for p in TRUNC:
        k = f"media_tronc_{p}"
        print(f"{'Media troncata al ' + str(p) + '%':36s} {ref[k]:10.2f} {stat[k]:8.2f}")
    print(f"{'Media (fino al canale ' + str(a.max) + ')':36s} {ref['media']:10.2f} {stat['media']:8.2f}")
    print(f"{'RMS   (fino al canale ' + str(a.max) + ')':36s} {ref['rms']:10.2f} {stat['rms']:8.2f}")
    print(f"\nRapporti utili:  FWHM/picco = {ref['fwhm'] / ref['picco']:.3f}   "
          f"mediana/picco = {ref['P50'] / ref['picco']:.3f}   "
          f"media tronc. 70%/picco = {ref['media_tronc_70'] / ref['picco']:.3f}")
    print("(errori: stat = bootstrap con", a.boot, "repliche; sist = rebin 2-16 e cima 80-95%)")
 
    out = dict(intervallo=[lo, a.max], rebin=a.rebin, frac=a.frac, valori=ref,
               stat=stat, sist=syst)
    with open(os.path.join(a.out, "caratterizzazione.json"), "w") as f:
        json.dump(out, f, indent=2)
 
    # ---- grafico 1: picco, FWHM, percentili ----
    rb = 8
    yr = rebin(y, rb) / rb
    xr = rebin(ch, rb) / rb
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.step(xr, yr, where="mid", color="tab:blue", lw=1, label="spettro netto")
    ax.axvline(ref["picco"], color="tab:red", lw=1.2,
               label=f"picco = {ref['picco']:.1f} ± {stat['picco']:.1f} (stat) ± {syst['picco']:.1f} (sist)")
    ax.annotate("", xy=(ref["mezza_sx"], ref["altezza"] / 2), xytext=(ref["mezza_dx"], ref["altezza"] / 2),
                arrowprops=dict(arrowstyle="<->", color="tab:green", lw=1.3))
    ax.plot([], [], color="tab:green",
            label=f"FWHM = {ref['fwhm']:.1f} ± {stat['fwhm']:.1f} ± {syst['fwhm']:.1f}")
    cols = plt.cm.Greys(np.linspace(0.4, 0.8, len(PERC)))
    for p, c in zip(PERC, cols):
        ax.axvline(ref[f"P{p}"], color=c, ls=":", lw=1)
        ax.text(ref[f"P{p}"], ref["altezza"] * 1.03, f"{p}%", rotation=90, fontsize=8,
                ha="right", va="bottom", color="0.3")
    ax.axvline(ref["media_tronc_70"], color="tab:purple", ls="--", lw=1,
               label=f"media troncata 70% = {ref['media_tronc_70']:.1f}")
    ax.set_xlim(0, ref["P95"] * 1.15)
    ax.set_ylim(0, ref["altezza"] * 1.25)
    ax.set_xlabel("canale")
    ax.set_ylabel("conteggi / canale")
    ax.set_title(f"Caratterizzazione senza modello (asimmetria dx/sx = {ref['asimmetria']:.2f})")
    ax.legend(fontsize=9, loc="center right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "caratterizzazione_picco.png"), dpi=150)
 
    # ---- grafico 2: cumulativa ----
    _, cdf = percentiles(y, ch)
    fig2, ax2 = plt.subplots(figsize=(10, 6))
    ax2.plot(ch + 0.5, cdf * 100, color="tab:blue", lw=1.2)
    for p in PERC:
        ax2.plot([0, ref[f"P{p}"], ref[f"P{p}"]], [p, p, 0], color="0.6", ls=":", lw=0.9)
        ax2.text(ref[f"P{p}"], p + 1.5, f" {p}%: {ref[f'P{p}']:.0f}", fontsize=8, color="0.3")
    ax2.set_xlim(lo, ref["P95"] * 1.6)
    ax2.set_ylim(0, 101)
    ax2.set_xlabel("canale")
    ax2.set_ylabel("frazione cumulativa degli eventi [%]")
    ax2.set_title("Distribuzione cumulativa e percentili")
    ax2.grid(alpha=0.3)
    fig2.tight_layout()
    fig2.savefig(os.path.join(a.out, "caratterizzazione_cumul.png"), dpi=150)
    print("\nSalvati: caratterizzazione.json, caratterizzazione_picco.png, caratterizzazione_cumul.png")
 
 
if __name__ == "__main__":
    main()
 