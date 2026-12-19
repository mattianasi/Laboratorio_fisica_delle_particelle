#!/usr/bin/env python3
"""
Passo 1 - Spettro, fondo (misura senza sorgente) e sottrazione.

  N_netto(i)     = N_sorgente(i) - k * N_fondo(i)
  sigma_netto(i) = sqrt( N_sorgente(i) + k^2 * N_fondo(i) )
  k              = live_time(sorgente) / live_time(fondo)

Uso (da dentro landau/):
  python scripts/plot_spectrum.py --sorgente data/landau.Chn --fondo data/background2.Chn --netto data/spettro_netto.txt --out plots
  python scripts/plot_spectrum.py --sorgente data/landau.Chn --fondo data/background2.Chn --netto data/spettro_netto.txt --out plots --rebin 16

Produce:
  spettro_fondo_log.png    spettro intero, scala logaritmica
  spettro_fondo_lin.png    zona del picco, scala lineare
  spettro_netto.txt        spettro sottratto canale per canale: canale, netto, errore
                           (lo useremo nei passi successivi)
"""
import argparse
import os
import struct

import numpy as np
import matplotlib.pyplot as plt


def read_chn(path):
    """Legge un file .Chn di ORTEC Maestro: (conteggi, live time [s], real time [s])."""
    with open(path, "rb") as f:
        data = f.read()
    if struct.unpack_from("<h", data, 0)[0] != -1:
        raise ValueError(f"{path} non è un file .Chn di Maestro")
    real_20ms, live_20ms = struct.unpack_from("<ii", data, 8)   # unità di 20 ms
    nch = struct.unpack_from("<h", data, 30)[0]
    nch = nch if nch > 0 else nch + 65536
    counts = np.array(struct.unpack_from(f"<{nch}i", data, 32), dtype=float)
    return counts, live_20ms * 0.02, real_20ms * 0.02


def rebin(a, n):
    m = len(a) // n * n
    return a[:m].reshape(-1, n).sum(axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sorgente", required=True)
    ap.add_argument("--fondo", required=True)
    ap.add_argument("--netto", required=True, help="file di uscita dello spettro netto")
    ap.add_argument("--out", required=True, help="cartella dei grafici")
    ap.add_argument("--rebin", type=int, default=16, help="canali per bin nel grafico")
    ap.add_argument("--zoom", type=float, default=6000, help="canale massimo nel pannello lineare")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    S, live_s, real_s = read_chn(a.sorgente)
    B, live_b, real_b = read_chn(a.fondo)
    k = live_s / live_b

    net = S - k * B
    err = np.sqrt(S + k ** 2 * B)
    ch = np.arange(len(S))

    # ---- riepilogo ----
    print(f"Sorgente: {a.sorgente}")
    print(f"  live = {live_s:.2f} s, real = {real_s:.2f} s, dead time = {1 - live_s / real_s:.2%}")
    print(f"  conteggi = {S.sum():.0f}, tasso = {S.sum() / live_s:.3f} Hz")
    print(f"Fondo: {a.fondo}")
    print(f"  live = {live_b:.2f} s, real = {real_b:.2f} s, dead time = {1 - live_b / real_b:.2%}")
    print(f"  conteggi = {B.sum():.0f}, tasso = {B.sum() / live_b:.4f} Hz")
    print(f"Fattore di scala k = live_sorgente / live_fondo = {k:.5f}")
    print(f"Fondo atteso nella misura = {k * B.sum():.0f} conteggi "
          f"({k * B.sum() / S.sum():.4%} del totale)")
    print(f"Spettro netto: {net.sum():.0f} ± {np.sqrt((err ** 2).sum()):.0f} conteggi\n")
    print(f"{'canali':>15s} {'sorgente':>12s} {'fondo scal.':>12s} {'fondo/sorg.':>12s}")
    for lo, hi in [(0, 650), (650, 1800), (1800, 4600), (4600, 5500), (5500, len(S))]:
        s_, b_ = S[lo:hi].sum(), k * B[lo:hi].sum()
        print(f"{lo:6d} - {hi:6d} {s_:12.0f} {b_:12.1f} {b_ / max(s_, 1):12.2%}")

    np.savetxt(a.netto, np.column_stack([ch, net, err]),
               fmt=["%d", "%.4f", "%.4f"], header="canale  netto  errore   (k = %.6f)" % k)

    # ---- grafico ----
    n = a.rebin
    x = rebin(ch.astype(float), n) / n          # centro del bin (media dei canali)
    Sr, Br, Nr = rebin(S, n), k * rebin(B, n), rebin(net, n)
    Er = np.sqrt(rebin(err ** 2, n))

    titolo = f"{a.sorgente}: live {live_s:.0f} s  |  {a.fondo}: live {live_b:.0f} s"

    # --- figura 1: spettro intero, scala logaritmica ---
    fig1, ax1 = plt.subplots(figsize=(10, 6))
    ax1.step(x, Sr, where="mid", color="0.2", lw=0.9, label="con sorgente ⁹⁰Sr")
    ax1.step(x, np.where(Br > 0, Br, np.nan), where="mid", color="tab:red", lw=0.9,
             label=f"fondo (senza sorgente) × k = {k:.3f}")
    ax1.step(x, np.where(Nr > 0, Nr, np.nan), where="mid", color="tab:blue", lw=0.9,
             label="netto = sorgente − k·fondo")
    ax1.set_yscale("log")
    ax1.set_ylim(0.3, Sr.max() * 3)
    ax1.set_xlim(0, len(S))
    ax1.set_xlabel("canale")
    ax1.set_ylabel(f"conteggi / {n} canali")
    ax1.set_title("Spettro intero, scala logaritmica\n" + titolo, fontsize=11)
    ax1.legend(fontsize=9)
    ax1.grid(alpha=0.3)
    fig1.tight_layout()
    fig1.savefig(os.path.join(a.out, "spettro_fondo_log.png"), dpi=150)

    # --- figura 2: zona del picco, scala lineare ---
    fig2, ax2 = plt.subplots(figsize=(10, 6))
    z = x <= a.zoom
    ax2.step(x[z], Sr[z], where="mid", color="0.2", lw=0.9, label="con sorgente")
    ax2.errorbar(x[z], Nr[z], yerr=Er[z], fmt="none", ecolor="tab:blue", elinewidth=0.8)
    ax2.step(x[z], Nr[z], where="mid", color="tab:blue", lw=0.9, label="netto")
    ax2.step(x[z], Br[z] * 1000, where="mid", color="tab:red", lw=0.9,
             label="fondo × k × 1000 ")
    ax2.set_xlim(0, a.zoom)
    ax2.set_ylim(0, Sr.max() * 1.1)
    ax2.set_xlabel("canale")
    ax2.set_ylabel(f"conteggi / {n} canali")
    ax2.set_title("Misura della curva di Landau e fondo")
    ax2.legend(fontsize=9)
    ax2.grid(alpha=0.3)
    fig2.tight_layout()
    fig2.savefig(os.path.join(a.out, "spettro_fondo_lin.png"), dpi=150)
    print("\nSalvati: spettro_fondo_log.png, spettro_fondo_lin.png, spettro_netto.txt")


if __name__ == "__main__":
    main()