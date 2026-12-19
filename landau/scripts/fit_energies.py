#!/usr/bin/env python3
"""
Passo 4 - Fit con l'ipotesi di elettroni di energie diverse.
 
Gli elettroni di 90Sr/90Y non hanno tutti la stessa energia: ogni energia T produce
la sua Landau, con MPV e larghezza diversi (gli elettroni lenti ionizzano di più).
Lo spettro atteso è quindi la somma
 
  f(E) = Somma_T  w(T) * Landau( E ; Dp(T), kw*xi(T) )   convoluta con  Gauss(sigma)
 
  w(T)       spettro beta di 90Sr (Q = 0.546 MeV) + 90Y (Q = 2.280 MeV), stessa attività,
             per la probabilità di fare coincidenza: l'elettrone deve uscire dal primo
             piano con energia > Tcut (gradino morbido)
  Dp, xi     MPV e larghezza della Landau per 200 µm di Si (formula di Landau-Vavilov, PDG),
             calcolati all'energia che l'elettrone ha a metà del sensore
  incidenza  perpendicolare (i dati preferiscono angoli piccoli, vedi analisi precedente)
 
Parametri liberi (4 + normalizzazione):
  gain   canali/keV   -> CALIBRAZIONE del rivelatore
  sigma  keV          rumore elettronico
  Tcut   MeV          energia minima in uscita per avere la coincidenza
  kw                  allargamento della Landau rispetto alla teoria (1 = teoria esatta)
 
Confronto: stesso spettro, stessi intervalli e stesso metodo del passo 3 (Langaus).
 
Uso (da dentro landau/):
  python scripts/fit_energies.py --file data/spettro_netto.txt --car plots/caratterizzazione.json --fit3 plots/fit_risultati.json --out plots
  python scripts/fit_energies.py --file data/spettro_netto.txt --car plots/caratterizzazione.json --fit3 plots/fit_risultati.json --out plots --spessore 200 --rif 2
 
Produce:
  fit_energie.json
  plots/fit_energie.png              fit, con i contributi per fasce di energia
  plots/fit_energie_isotopi.png      fit, con i contributi di ⁹⁰Sr e ⁹⁰Y
  plots/fit_energie_confronto.png    chi2/ndf e picco: Langaus vs somma di energie, per intervallo
"""
import argparse
import os
import json
 
import numpy as np
import matplotlib.pyplot as plt
 
from scipy.optimize import curve_fit, differential_evolution
from scipy.stats import landau as _sc_landau
 
RANGES = [(0.5, 0.5), (0.3, 0.3), (0.2, 0.2), (0.2, 0.1), (0.1, 0.05)]
 
# ---------------------------------------------------------------- costanti fisiche
ME = 0.51099895                 # MeV
ALPHA = 1 / 137.035999
K = 0.307075                    # MeV cm^2/mol
SI = dict(ZA=14 / 28.0855, rho=2.329, I=173e-6,
          x0=0.2015, x1=2.8716, C=4.4355, a=0.14921, k=3.2546, d0=0.14)
Q_SR, Z_SR = 0.546, 39          # 90Sr -> 90Y
Q_Y, Z_Y = 2.2801, 40           # 90Y  -> 90Zr
 
 
def phi(lam):
    """Landau standard (convenzione di Landau/ROOT)."""
    return (2 / np.pi) * _sc_landau.pdf((2 / np.pi) * (np.asarray(lam) - np.log(np.pi / 2)))
 
 
_l = np.linspace(-3, 3, 60001)
PHI_MODE = _l[np.argmax(phi(_l))]
_ZT = np.concatenate([np.linspace(-4, 30, 6000), np.geomspace(30.01, 5e4, 3000)])
_PT = phi(_ZT)
 
 
def phi_fast(z):
    return np.interp(z, _ZT, _PT, left=0.0, right=0.0)
 
 
def density_si(bg):
    X = np.log10(bg)
    d = 2 * np.log(10) * X - SI["C"]
    d = np.where((X >= SI["x0"]) & (X < SI["x1"]), d + SI["a"] * (SI["x1"] - X) ** SI["k"], d)
    return np.where(X < SI["x0"], SI["d0"] * 10 ** (2 * (X - SI["x0"])), d)
 
 
def landau_vavilov(T, thick_um):
    """MPV e xi (keV) per elettroni di energia T (MeV) in thick_um di Si."""
    gam = 1 + T / ME
    bg = np.sqrt(gam ** 2 - 1)
    b2 = (bg / gam) ** 2
    x = SI["rho"] * thick_um * 1e-4
    xi = 0.5 * K * SI["ZA"] * x / b2
    dp = xi * (np.log(2 * ME * bg ** 2 / SI["I"]) + np.log(xi / SI["I"]) + 0.2 - b2 - density_si(bg))
    return dp * 1e3, xi * 1e3
 
 
def stopping_power(T):
    """Potere frenante medio (collisioni) di elettroni in Si, MeV cm^2/g."""
    T = np.maximum(T, 1e-3)
    tau = T / ME
    gam = tau + 1
    b2 = 1 - 1 / gam ** 2
    F = 1 - b2 + (tau ** 2 / 8 - (2 * tau + 1) * np.log(2)) / (tau + 1) ** 2
    return 0.5 * K * SI["ZA"] / b2 * (np.log(tau ** 2 * (tau + 2) / (2 * (SI["I"] / ME) ** 2))
                                      + F - density_si(np.sqrt(gam ** 2 - 1)))
 
 
def traverse(T, thick_um, nstep=10):
    """Energia a metà sensore e in uscita (perdita media, a passi)."""
    dx = SI["rho"] * thick_um * 1e-4 / nstep
    Tc = T.copy()
    Tm = None
    for i in range(nstep):
        Tc = Tc - stopping_power(Tc) * dx
        if i == nstep // 2 - 1:
            Tm = Tc.copy()
    return np.maximum(Tm, 1e-3), Tc
 
 
def beta_spectrum(T, Q, Z):
    """Spettro beta "unique first forbidden" con funzione di Fermi, normalizzato a 1."""
    W, W0 = 1 + T / ME, 1 + Q / ME
    p = np.sqrt(np.maximum(W ** 2 - 1, 1e-12))
    eta = ALPHA * Z * W / p
    F = 2 * np.pi * eta / (1 - np.exp(-2 * np.pi * eta))
    q = np.clip(W0 - W, 0, None)
    N = p * W * q ** 2 * F * (q ** 2 + p ** 2)
    N[T >= Q] = 0
    return N / np.trapezoid(N, T)
 
 
class EnergyMix:
    def __init__(self, thick_um, dT=0.05, nT=300):
        self.T = np.linspace(0.05, Q_Y, nT)
        self.S = beta_spectrum(self.T, Q_SR, Z_SR) + beta_spectrum(self.T, Q_Y, Z_Y)
        self.S_sr = beta_spectrum(self.T, Q_SR, Z_SR)
        self.S_y = beta_spectrum(self.T, Q_Y, Z_Y)
        Tm, self.Tout = traverse(self.T, thick_um)
        self.dp, self.xi = landau_vavilov(Tm, thick_um)
        self.dT = dT
 
    def weights(self, Tcut):
        acc = 0.5 * (1 + np.tanh((self.Tout - Tcut) / self.dT))
        return self.S * acc
 
    def pdf_kev(self, E, sigma, Tcut, kw, w=None):
        """Densità per keV dell'energia depositata nei punti E (keV)."""
        sigma = abs(sigma)
        if w is None:
            w = self.weights(Tcut)
        xi = self.xi * kw
        lo, hi = E.min() - 8 * sigma, E.max() + 8 * sigma
        n = int(np.clip((hi - lo) / (min(sigma, xi.min()) / 4), 500, 20000))
        g = np.linspace(lo, hi, n)
        dx = g[1] - g[0]
        keep = w > 1e-9 * w.max()
        L = phi_fast((g[None, :] - self.dp[keep, None]) / xi[keep, None] + PHI_MODE) / xi[keep, None]
        mix = (w[keep] @ L) / self.weights(Tcut).sum()
        half = int(np.ceil(6 * sigma / dx))
        k = np.exp(-0.5 * (np.arange(-half, half + 1) * dx / sigma) ** 2)
        return np.interp(E, g, np.convolve(mix, k / k.sum(), mode="same"))
 
 
# ---------------------------------------------------------------- utilità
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
    ap.add_argument("--fit3", required=True, help="fit_risultati.json del passo 3")
    ap.add_argument("--out", required=True)
    ap.add_argument("--spessore", type=float, default=200.0, help="µm di silicio (default 200)")
    ap.add_argument("--rebin", type=int, default=8)
    ap.add_argument("--rif", type=int, default=2, help="intervallo di riferimento (indice)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
 
    d = np.loadtxt(a.file)
    ch, net, err = d[:, 0], d[:, 1], d[:, 2]
    rb = a.rebin
    x = rebin(ch, rb) / rb
    y = rebin(net, rb) / rb
    ey = np.sqrt(rebin(err ** 2, rb)) / rb
    ys = np.convolve(y, np.ones(5) / 5, mode="same")
    car = json.load(open(a.car))
    ref_peak = car["valori"]["picco"]
    ref_peak_e = np.hypot(car["stat"]["picco"], car["sist"]["picco"])
    ref_fwhm = car["valori"]["fwhm"]
 
    mod = EnergyMix(a.spessore)
    dp_mip = landau_vavilov(np.array([1.5]), a.spessore)[0][0]
 
    def model(xx, A, g, s, Tc, kw):
        return A * mod.pdf_kev(xx / g, s, Tc, kw) / g
 
    bounds = ([0, 1, 0.3, 0.0, 0.3], [np.inf, 100, 80, 2.0, 4.0])
    results = []
    start = None
    for idx in [a.rif] + [i for i in range(len(RANGES)) if i != a.rif]:
        fl, fr = RANGES[idx]
        lo, hi = range_from_fractions(x, ys, fl, fr)
        s = (x >= lo) & (x <= hi) & (ey > 0)
        xf, yf, ef = x[s], y[s], ey[s]
        w2 = 1 / ef ** 2
        if start is None:
            # ricerca globale (il chi2 ha minimi locali), con l'area calcolata analiticamente
            g0 = ref_peak / dp_mip
 
            def chi2_shape(q):
                m = mod.pdf_kev(xf / q[0], q[1], q[2], q[3]) / q[0]
                A = np.sum(yf * m * w2) / max(np.sum(m * m * w2), 1e-300)
                return np.sum((yf - A * m) ** 2 * w2)
 
            de = differential_evolution(chi2_shape, [(0.5 * g0, 1.5 * g0), (0.5, 40), (0.0, 1.5), (0.5, 2.5)],
                                        seed=1, maxiter=60, popsize=12, tol=1e-7, polish=False, init="sobol")
            m = mod.pdf_kev(xf / de.x[0], *de.x[1:]) / de.x[0]
            start = [np.sum(yf * m * w2) / np.sum(m * m * w2)] + list(de.x)
        p, c = curve_fit(model, xf, yf, p0=start, sigma=ef, absolute_sigma=True,
                         bounds=bounds, maxfev=4000, x_scale="jac")
        if idx == a.rif:
            start = list(p)
        chi2 = float(np.sum(((yf - model(xf, *p)) / ef) ** 2))
        xx = np.linspace(lo - 500, hi + 2000, 20001)
        yy = model(xx, *p)
        above = np.nonzero(yy >= yy.max() / 2)[0]
        frac_sr = float((mod.S_sr * (0.5 * (1 + np.tanh((mod.Tout - p[3]) / mod.dT)))).sum()
                        / mod.weights(p[3]).sum())
        results.append(dict(indice=idx, frazioni=[fl, fr], range=[float(lo), float(hi)],
                            par=dict(zip(["A", "gain", "sigma", "Tcut", "kw"], map(float, p))),
                            err=dict(zip(["A", "gain", "sigma", "Tcut", "kw"], map(float, np.sqrt(np.diag(c))))),
                            chi2=chi2, ndf=int(len(xf) - 5), picco=float(xx[np.argmax(yy)]),
                            fwhm=float(xx[above[-1]] - xx[above[0]]), frazione_sr90=frac_sr))
        print(f"  intervallo {fl:.0%}/{fr:.0%} fatto")
    results.sort(key=lambda r: r["indice"])
 
    # ---------------------------------------------------------------- stampa
    try:
        f3 = json.load(open(a.fit3))["risultati"]
    except (FileNotFoundError, KeyError):
        f3 = None
    print(f"\nSomma di Landau su energie (⁹⁰Sr/⁹⁰Y, {a.spessore:.0f} µm Si, incidenza perpendicolare)")
    print(f"Riferimento senza modello: picco = {ref_peak:.1f} ± {ref_peak_e:.1f}, FWHM = {ref_fwhm:.1f}\n")
    print(f"{'intervallo':>14s} {'gain [ch/keV]':>15s} {'sigma [keV]':>12s} {'Tcut [MeV]':>12s} "
          f"{'kw':>11s} {'chi2/ndf':>16s} {'max curva':>10s}  {'Langaus chi2/ndf':>16s}")
    for i, r in enumerate(results):
        P, E = r["par"], r["err"]
        lg = f"{f3[i]['langaus']['chi2'] / f3[i]['langaus']['ndf']:.1f}" if f3 else "-"
        print(f"{r['frazioni'][0]:.0%}/{r['frazioni'][1]:.0%} {r['range'][0]:5.0f}-{r['range'][1]:<5.0f}"
              f" {P['gain']:8.3f}±{E['gain']:<6.3f} {P['sigma']:6.2f}±{E['sigma']:<5.2f}"
              f" {P['Tcut']:6.3f}±{E['Tcut']:<5.3f} {P['kw']:5.3f}±{E['kw']:<5.3f}"
              f" {r['chi2']:8.0f}/{r['ndf']:<3d}={r['chi2'] / r['ndf']:<5.1f} {r['picco']:9.1f}  {lg:>16s}")
    gains = [r["par"]["gain"] for r in results]
    rr = results[a.rif]
    g, eg = rr["par"]["gain"], rr["err"]["gain"]
    gsys = (max(gains) - min(gains)) / 2
    print(f"\nCalibrazione (intervallo di riferimento): gain = {g:.3f} ± {eg:.3f} (stat) "
          f"± {gsys:.3f} (sist, intervallo) canali/keV")
    print(f"  -> 1 canale = {1000 / g:.2f} eV;  picco dello spettro = {ref_peak / g:.1f} keV")
    print(f"  -> MPV di una MIP in {a.spessore:.0f} µm (teoria) = {dp_mip:.1f} keV = {dp_mip * g:.0f} canali")
    print(f"  frazione di eventi da ⁹⁰Sr = {rr['frazione_sr90']:.1%}")
    print("  (attenzione: la calibrazione dipende dallo spessore assunto, circa come 1/spessore)")
 
    json.dump(dict(spessore=a.spessore, intervalli=RANGES, risultati=results,
                   gain_sist=gsys), open(os.path.join(a.out, "fit_energie.json"), "w"), indent=2)
 
    # ---------------------------------------------------------------- grafico del fit
    P = rr["par"]
    lo, hi = rr["range"]
    xm = np.linspace(max(lo - 600, 340), min(hi + 1500, 6000), 2500)
    w_all = mod.weights(P["Tcut"])
    bands = [(0, 0.55, "T < 0,55 MeV", "tab:green"), (0.55, 1.0, "0,55–1 MeV", "tab:olive"),
             (1.0, 1.5, "1–1,5 MeV", "tab:orange"), (1.5, 2.3, "1,5–2,28 MeV", "tab:purple")]
    w_sr = mod.S_sr * (0.5 * (1 + np.tanh((mod.Tout - P["Tcut"]) / mod.dT)))
    w_y = mod.S_y * (0.5 * (1 + np.tanh((mod.Tout - P["Tcut"]) / mod.dT)))
    comp_energie = [(np.where((mod.T >= t0) & (mod.T < t1), w_all, 0), f"elettroni {lab}", col)
                    for t0, t1, lab, col in bands]
    comp_isotopi = [(w_sr, "elettroni da ⁹⁰Sr (Q = 0,546 MeV)", "tab:green"),
                    (w_y, "elettroni da ⁹⁰Y (Q = 2,280 MeV)", "tab:purple")]
    E = rr["err"]
    txt = [f"gain  = {P['gain']:.3f} ± {E['gain']:.3f} ch/keV", f"sigma = {P['sigma']:.2f} ± {E['sigma']:.2f} keV",
           f"Tcut  = {P['Tcut']:.3f} ± {E['Tcut']:.3f} MeV", f"kw    = {P['kw']:.3f} ± {E['kw']:.3f}",
           f"χ²/ndf = {rr['chi2']:.0f}/{rr['ndf']}", f"massimo curva = {rr['picco']:.1f}"]
 
    def plot_fit(componenti, titolo, nomefile):
        fig, ax = plt.subplots(figsize=(10, 6))
        z = (x >= xm[0]) & (x <= xm[-1])
        ax.errorbar(x[z], y[z], yerr=ey[z], fmt=".", ms=2.5, color="0.2", elinewidth=0.6,
                    label="spettro netto")
        ax.plot(xm, model(xm, *P.values()), color="tab:red", lw=1.8, label="somma su energie")
        for wb, lab, col in componenti:
            frac = wb.sum() / w_all.sum()
            ax.plot(xm, P["A"] * mod.pdf_kev(xm / P["gain"], P["sigma"], P["Tcut"], P["kw"], w=wb) / P["gain"],
                    "--", color=col, lw=1.2, label=f"{lab} ({frac:.0%})")
        ax.axvspan(lo, hi, color="tab:blue", alpha=0.07, label="intervallo di fit")
        ax.text(0.98, 0.96, "\n".join(txt), transform=ax.transAxes, ha="right", va="top", fontsize=9,
                family="monospace", bbox=dict(fc="white", ec="0.7"))
        sec = ax.secondary_xaxis("top", functions=(lambda c: c / P["gain"], lambda e: e * P["gain"]))
        sec.set_xlabel("energia depositata [keV]")
        ax.set_title(titolo, fontsize=11)
        ax.set_xlim(xm[0], xm[-1])
        ax.set_ylim(0, y.max() * 1.15)
        ax.set_ylabel(f"conteggi / canale (rebin {rb})")
        ax.legend(loc="center right", fontsize=8.5)
        ax.set_xlabel("canale")
        ax.grid(alpha=0.3)
        fig.savefig(os.path.join(a.out, nomefile), dpi=150, bbox_inches="tight")
 
    plot_fit(comp_energie, "Contributi per energia iniziale dell'elettrone", "fit_energie.png")
    plot_fit(comp_isotopi, "Contributi per isotopo (⁹⁰Sr e ⁹⁰Y, in equilibrio secolare)",
             "fit_energie_isotopi.png")
 
    # ---------------------------------------------------------------- confronto con Langaus
    if f3:
        fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
        xi_ = np.arange(len(RANGES))
        lab = [f"{fl:.0%}/{fr:.0%}" for fl, fr in RANGES]
        a1.plot(xi_, [r["langaus"]["chi2"] / r["langaus"]["ndf"] for r in f3], "o-", color="0.5",
                label="Langaus (una Landau + gaussiana)")
        a1.plot(xi_, [r["chi2"] / r["ndf"] for r in results], "o-", color="tab:red",
                label="somma di Landau su energie")
        a1.set_yscale("log")
        a1.set_ylabel("χ²/ndf")
        a1.legend(fontsize=9)
        a1.grid(alpha=0.3)
        a1.set_title("Langaus contro somma su energie, al variare dell'intervallo")
        a2.axhspan(ref_peak - ref_peak_e, ref_peak + ref_peak_e, color="tab:blue", alpha=0.15,
                   label="picco senza modello")
        a2.plot(xi_, [r["langaus"]["picco"] for r in f3], "s", mfc="none", color="0.5",
                label="Langaus: massimo curva")
        a2.plot(xi_, [r["picco"] for r in results], "o", color="tab:red", label="energie: massimo curva")
        a2.set_ylabel("canale")
        a2.set_xticks(xi_, lab)
        a2.set_xlabel("intervallo (frazione dell'altezza del picco: sinistra/destra)")
        a2.legend(fontsize=9)
        a2.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, "fit_energie_confronto.png"), dpi=150)
    print("\nSalvati: fit_energie.json; in plots/: fit_energie.png, fit_energie_isotopi.png"
          + (", fit_energie_confronto.png" if f3 else ""))
    plt.show()
 
 
if __name__ == "__main__":
    main()
 