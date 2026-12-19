#!/usr/bin/env python3
"""
Passo 3 - Fit dello spettro netto con una Landau e con una Langaus
(Landau convoluta con una gaussiana), su più intervalli di fit.
 
Convenzione della Landau: come ROOT (TMath::Landau)
  MPV = valore più probabile, eta = parametro di scala xi, FWHM(Landau) = 4.018 * eta
Langaus: la gaussiana (sigma) rappresenta rumore elettronico e ogni altro
allargamento simmetrico. Il massimo della curva convoluta NON coincide con il
parametro MPV: entrambi vengono riportati.
 
Intervalli di fit: definiti dai dati, come i punti in cui lo spettro scende a
una frazione dell'altezza del picco a sinistra e a destra (es. "20%/10%").
Così il confronto tra intervalli è riproducibile.
 
Per ogni fit si confrontano, sulla curva fittata, posizione del massimo e FWHM
con i valori misurati senza modello al passo 2 (caratterizzazione.json).
 
Uso (da dentro landau/):
  python scripts/fit.py --file data/spettro_netto.txt --car plots/caratterizzazione.json --out plots
  python scripts/fit.py --file data/spettro_netto.txt --car plots/caratterizzazione.json --out plots --rebin 8 --rif 2
 
Produce:
  fit_risultati.json           tutti i risultati
  plots/fit_landau.png               fit Landau sull'intervallo di riferimento
  plots/fit_langaus.png              fit Langaus sull'intervallo di riferimento
  plots/fit_stabilita.png            MPV e chi2/ndf al variare dell'intervallo
"""
import argparse
import os
import json
 
import numpy as np
import matplotlib.pyplot as plt
 
from scipy.optimize import curve_fit
from scipy.stats import landau as _sc_landau
from scipy.stats import chi2 as _chi2
 
# intervalli: (frazione a sinistra, frazione a destra) dell'altezza del picco
RANGES = [(0.5, 0.5), (0.3, 0.3), (0.2, 0.2), (0.2, 0.1), (0.1, 0.05)]
 
 
# --------------------------------------------------------------------------
# Landau e Langaus
# --------------------------------------------------------------------------
def phi(lam):
    """Landau standard phi(lambda) (convenzione di Landau/ROOT)."""
    return (2 / np.pi) * _sc_landau.pdf((2 / np.pi) * (np.asarray(lam) - np.log(np.pi / 2)))
 
 
_l = np.linspace(-3, 3, 60001)
PHI_MODE = _l[np.argmax(phi(_l))]          # = -0.2228
 
 
def landau(x, A, mpv, eta):
    """Densità (per canale) di A eventi distribuiti come una Landau."""
    return A * phi((x - mpv) / eta + PHI_MODE) / eta
 
 
def langaus(x, A, mpv, eta, sigma):
    sigma = abs(sigma)
    lo = x.min() - 7 * sigma - 6 * eta
    hi = x.max() + 7 * sigma + 6 * eta
    step = min(eta, sigma) / 8
    n = int(np.clip((hi - lo) / step, 2000, 200000))
    g = np.linspace(lo, hi, n)
    dx = g[1] - g[0]
    half = int(np.ceil(6 * sigma / dx))
    k = np.exp(-0.5 * (np.arange(-half, half + 1) * dx / sigma) ** 2)
    conv = np.convolve(landau(g, 1.0, mpv, eta), k / k.sum(), mode="same")
    return A * np.interp(x, g, conv)
 
 
def curve_peak_fwhm(f, p, lo, hi):
    xx = np.linspace(lo, hi, 40001)
    yy = f(xx, *p)
    i = int(np.argmax(yy))
    above = np.nonzero(yy >= yy[i] / 2)[0]
    return xx[i], xx[above[-1]] - xx[above[0]]
 
 
# --------------------------------------------------------------------------
def rebin(a, n):
    m = len(a) // n * n
    return a[:m].reshape(-1, n).sum(axis=1)
 
 
def range_from_fractions(x, y, fl, fr):
    i = int(np.argmax(y))
    lo = i
    while lo > 0 and y[lo] > fl * y[i]:
        lo -= 1
    hi = i
    while hi < len(y) - 1 and y[hi] > fr * y[i]:
        hi += 1
    return x[lo], x[hi]
 
 
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", required=True)
    ap.add_argument("--car", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rebin", type=int, default=8)
    ap.add_argument("--rif", type=int, default=2,
                    help=f"indice dell'intervallo di riferimento in {RANGES} (default 2)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
 
    d = np.loadtxt(a.file)
    ch, net, err = d[:, 0], d[:, 1], d[:, 2]
    rb = a.rebin
    x = rebin(ch, rb) / rb                          # centro del bin
    y = rebin(net, rb) / rb                         # conteggi per canale
    ey = np.sqrt(rebin(err ** 2, rb)) / rb
    car = json.load(open(a.car))
    ref_peak, ref_fwhm = car["valori"]["picco"], car["valori"]["fwhm"]
    ref_peak_e = np.hypot(car["stat"]["picco"], car["sist"]["picco"])
    ref_fwhm_e = np.hypot(car["stat"]["fwhm"], car["sist"]["fwhm"])
    ys = np.convolve(y, np.ones(5) / 5, mode="same")
 
    # stime iniziali dai valori del passo 2
    A0 = net.sum()
    results = []
    for fl, fr in RANGES:
        lo, hi = range_from_fractions(x, ys, fl, fr)
        s = (x >= lo) & (x <= hi) & (ey > 0)
        xf, yf, ef = x[s], y[s], ey[s]
        row = dict(range=[float(lo), float(hi)], frazioni=[fl, fr])
        # --- Landau ---
        p0 = [A0, ref_peak, ref_fwhm / 4.018]
        pL, cL = curve_fit(landau, xf, yf, p0=p0, sigma=ef, absolute_sigma=True, maxfev=20000)
        c2 = float(np.sum(((yf - landau(xf, *pL)) / ef) ** 2))
        pk, fw = curve_peak_fwhm(landau, pL, lo - 2000, hi + 4000)
        row["landau"] = dict(par=dict(A=pL[0], MPV=pL[1], eta=pL[2]),
                             err=dict(zip(["A", "MPV", "eta"], np.sqrt(np.diag(cL)))),
                             chi2=c2, ndf=len(xf) - 3, picco=pk, fwhm=fw)
        # --- Langaus ---
        p0 = [A0, ref_peak * 0.95, ref_fwhm / 4.018 * 0.5, ref_fwhm / 2.355 * 0.5]
        pG, cG = curve_fit(langaus, xf, yf, p0=p0, sigma=ef, absolute_sigma=True, maxfev=20000,
                           bounds=([0, lo - 500, 1, 1], [np.inf, hi, 5000, 5000]))
        c2 = float(np.sum(((yf - langaus(xf, *pG)) / ef) ** 2))
        pk, fw = curve_peak_fwhm(langaus, pG, lo - 2000, hi + 4000)
        row["langaus"] = dict(par=dict(A=pG[0], MPV=pG[1], eta=pG[2], sigma=abs(pG[3])),
                              err=dict(zip(["A", "MPV", "eta", "sigma"], np.sqrt(np.diag(cG)))),
                              chi2=c2, ndf=len(xf) - 4, picco=pk, fwhm=fw)
        results.append(row)
 
    # ---- stampa ----
    print(f"Riferimento senza modello (passo 2): picco = {ref_peak:.1f} ± {ref_peak_e:.1f}, "
          f"FWHM = {ref_fwhm:.1f} ± {ref_fwhm_e:.1f}  [canali]\n")
    for mod in ("landau", "langaus"):
        print(f"=== {mod.upper()} ===")
        hdr = f"{'intervallo':>13s} {'frazioni':>9s} {'MPV':>15s} {'eta':>13s}"
        if mod == "langaus":
            hdr += f" {'sigma':>13s}"
        hdr += f" {'chi2/ndf':>15s} {'max curva':>10s} {'FWHM curva':>11s}"
        print(hdr)
        for r in results:
            m = r[mod]
            line = (f"{r['range'][0]:6.0f}-{r['range'][1]:<6.0f} "
                    f"{r['frazioni'][0]:.0%}/{r['frazioni'][1]:.0%}".ljust(24) +
                    f" {m['par']['MPV']:8.1f}±{m['err']['MPV']:<5.1f}"
                    f" {m['par']['eta']:7.1f}±{m['err']['eta']:<5.1f}")
            if mod == "langaus":
                line += f" {m['par']['sigma']:7.1f}±{m['err']['sigma']:<5.1f}"
            line += (f" {m['chi2']:8.0f}/{m['ndf']:<4d}={m['chi2'] / m['ndf']:<6.1f}"
                     f" {m['picco']:10.1f} {m['fwhm']:11.1f}")
            print(line)
        mpv = [r[mod]["par"]["MPV"] for r in results]
        pk = [r[mod]["picco"] for r in results]
        print(f"  MPV: {np.mean(mpv):.1f}, variazione tra intervalli ±{(max(mpv) - min(mpv)) / 2:.1f}"
              f"   |   massimo curva: {np.mean(pk):.1f} ± {(max(pk) - min(pk)) / 2:.1f}\n")
 
    def clean(o):
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, (np.floating, np.integer)):
            return float(o)
        return o
    json.dump(clean(dict(intervalli=RANGES, rebin=rb, risultati=results)),
              open(os.path.join(a.out, "fit_risultati.json"), "w"), indent=2)
 
    # ---- grafici del fit di riferimento ----
    r = results[a.rif]
    lo, hi = r["range"]
    xm = np.linspace(max(lo - 600, x[0]), min(hi + 1500, 6000), 3000)
    for mod, f, col in (("landau", landau, "tab:orange"), ("langaus", langaus, "tab:red")):
        m = r[mod]
        p = list(m["par"].values())
        fig, ax = plt.subplots(figsize=(10, 6))
        z = (x >= xm[0]) & (x <= xm[-1])
        ax.errorbar(x[z], y[z], yerr=ey[z], fmt=".", ms=2.5, color="0.2", elinewidth=0.6,
                    label="spettro netto")
        ax.plot(xm, f(xm, *p), color=col, lw=1.6, label=mod.capitalize())
        ax.axvspan(lo, hi, color="tab:blue", alpha=0.07, label="intervallo di fit")
        txt = [f"{k} = {v:.1f} ± {m['err'][k]:.1f}" for k, v in m["par"].items() if k != "A"]
        txt += [f"χ²/ndf = {m['chi2']:.0f}/{m['ndf']}", f"massimo curva = {m['picco']:.1f}",
                f"FWHM curva = {m['fwhm']:.1f}",
                f"(senza modello: picco {ref_peak:.1f}, FWHM {ref_fwhm:.1f})"]
        ax.text(0.98, 0.96, "\n".join(txt), transform=ax.transAxes, ha="right", va="top",
                fontsize=9, family="monospace", bbox=dict(fc="white", ec="0.7"))
        ax.set_ylabel(f"conteggi / canale (rebin {rb})")
        ax.set_title(f"Fit {mod.capitalize()}, intervallo {lo:.0f}-{hi:.0f} "
                     f"({r['frazioni'][0]:.0%}/{r['frazioni'][1]:.0%} dell'altezza)")
        ax.legend(loc="center right", fontsize=9)
        ax.set_xlim(xm[0], xm[-1])
        ax.set_ylim(0, y.max() * 1.15)
        ax.set_xlabel("canale")
        ax.grid(alpha=0.3)
        fig.savefig(os.path.join(a.out, f"fit_{mod}.png"), dpi=150, bbox_inches="tight")
 
    # ---- stabilità al variare dell'intervallo ----
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    lab = [f"{fl:.0%}/{fr:.0%}" for fl, fr in RANGES]
    xi = np.arange(len(RANGES))
    for mod, col, off in (("landau", "tab:orange", -0.08), ("langaus", "tab:red", 0.08)):
        mpv = [rr[mod]["par"]["MPV"] for rr in results]
        empv = [rr[mod]["err"]["MPV"] for rr in results]
        pk = [rr[mod]["picco"] for rr in results]
        a1.errorbar(xi + off, mpv, yerr=empv, fmt="o", color=col, label=f"{mod}: parametro MPV")
        a1.plot(xi + off, pk, "s", mfc="none", color=col, label=f"{mod}: massimo della curva")
        a2.plot(xi, [rr[mod]["chi2"] / rr[mod]["ndf"] for rr in results], "o-", color=col, label=mod)
    a1.axhspan(ref_peak - ref_peak_e, ref_peak + ref_peak_e, color="tab:blue", alpha=0.15,
               label="picco senza modello (passo 2)")
    a1.set_ylabel("canale")
    a1.legend(fontsize=8)
    a1.grid(alpha=0.3)
    a1.set_title("Stabilità dei fit al variare dell'intervallo")
    a2.set_yscale("log")
    a2.set_ylabel("χ²/ndf")
    a2.set_xticks(xi, lab)
    a2.set_xlabel("intervallo (frazione dell'altezza del picco: sinistra/destra)")
    a2.legend(fontsize=8)
    a2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "fit_stabilita.png"), dpi=150)
    print("Salvati: fit_risultati.json; in plots/: fit_landau.png, fit_langaus.png, fit_stabilita.png")
    plt.show()
 
 
if __name__ == "__main__":
    main()
 