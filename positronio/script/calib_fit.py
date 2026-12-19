import sys
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from scipy.signal import find_peaks
from scipy.ndimage import gaussian_filter1d

# uso: python script/calib_fit.py spettro.txt [output.png] [--log]
# Input: file a due colonne "canale conteggi" (quello prodotto da create_files.py).

# ======================= PARAMETRI =======================
REBIN = 8        # canali sommati per bin (1 = nessun rebin); utile con pochi conteggi
SMOOTH = 3           # sigma (in bin) dello smoothing usato SOLO per trovare i picchi
PROMINENZA = 0.15    # prominenza minima di un picco, come frazione del massimo
DIST_MIN = 200       # distanza minima tra due picchi (in canali)
FIT_SX = 2.0         # il fit usa la zona [mu - FIT_SX*sigma, mu + FIT_DX*sigma]
FIT_DX = 2.0         # (asimmetrica: il picco ha una coda a destra)
FONDO = True        # True: gaussiana + fondo lineare
PICCHI_MANUALI = []  # es. [6450, 9000] -> salta la ricerca automatica e usa questi canali
XLIM = (0, 16384)          # es. (4000, 9000); None = automatico attorno ai picchi

# --------------------- CALIBRAZIONE ---------------------
# Valori noti associati ai picchi, nello STESSO ORDINE dei picchi trovati (da sinistra
# a destra, cioè per canale crescente). Lascia [] per non fare la calibrazione.
# Calibrazione in tempo: ritardi dei cavi rispetto alla configurazione di riferimento,
# quindi il primo è 0. Es. [0, 4.0, 8.0, 16.0] ns
TEMPI = [0,8, 16, 24, 32]
DTEMPI = [0.05,0.05,0.05,0.05,0.05]      # incertezze sui ritardi, es. [0.1, 0.1, 0.1, 0.1]; None = trascurabili
GRANDEZZA = "Tempo"  # etichetta dell'asse ("Energia" per una calibrazione in energia)
UNITA = "ns"
ORIGINE = False      # True: retta per l'origine (NON usarlo in tempo: lo zero non è al canale 0)
# =========================================================

inFile = sys.argv[1]
outPng = next((a for a in sys.argv[2:] if not a.startswith("--")), None)
logy = "--log" in sys.argv


def rebin(ch, cnt, n):
    if n <= 1:
        return ch, cnt
    m = len(cnt) // n * n
    return ch[:m].reshape(-1, n).mean(axis=1), cnt[:m].reshape(-1, n).sum(axis=1)


def gauss(x, A, mu, sigma):
    return A * np.exp(-0.5 * ((x - mu) / sigma) ** 2)


def gauss_fondo(x, A, mu, sigma, a, b):
    return gauss(x, A, mu, sigma) + a + b * (x - mu)


ch, counts = np.loadtxt(inFile, unpack=True)   # file a due colonne: canale conteggi
x, y = rebin(ch, counts, REBIN)
passo = x[1] - x[0]

# ---------- ricerca dei picchi ----------
if PICCHI_MANUALI:
    idx_picchi = [int(np.argmin(abs(x - p))) for p in PICCHI_MANUALI]
else:
    ys = gaussian_filter1d(y, SMOOTH)
    idx_picchi, _ = find_peaks(ys, prominence=PROMINENZA * ys.max(),
                               distance=max(1, int(DIST_MIN / passo)))
print(f"Trovati {len(idx_picchi)} picchi")

# ---------- fit ----------
colori = plt.cm.tab10(np.arange(10))
risultati = []
for n, i in enumerate(idx_picchi):
    mu0, A0 = x[i], y[i]
    # stima di sigma dalla larghezza a metà altezza
        # (solo la zona CONTIGUA al picco, per non includere i picchi vicini)
    ysm = gaussian_filter1d(y, SMOOTH)
    meta = ysm[i] / 2
    sx = i
    while sx > 0 and ysm[sx - 1] > meta:
        sx -= 1
    dx = i
    while dx < len(ysm) - 1 and ysm[dx + 1] > meta:
        dx += 1
    sig0 = max(passo, (x[dx] - x[sx]) / 2.355)
    # due iterazioni: la seconda ricentra la zona di fit sul risultato della prima
    for _ in range(4):
        sel = (x > mu0 - FIT_SX * sig0) & (x < mu0 + FIT_DX * sig0)
        xs, ys_ = x[sel], y[sel]
        err = np.sqrt(np.maximum(ys_, 1))           # errori di Poisson
        f = gauss_fondo if FONDO else gauss
        p0 = [A0, mu0, sig0] + ([0, 0] if FONDO else [])
        popt, pcov = curve_fit(f, xs, ys_, p0=p0, sigma=err, absolute_sigma=True, maxfev=10000)
        A0, mu0, sig0 = popt[0], popt[1], abs(popt[2])

    perr = np.sqrt(np.diag(pcov))
    chi2 = np.sum(((ys_ - f(xs, *popt)) / err) ** 2)
    ndf = len(xs) - len(popt)
    A, mu, sigma = popt[0], popt[1], abs(popt[2])
    dA, dmu, dsigma = perr[:3]
    fwhm, dfwhm = 2.3548 * sigma, 2.3548 * dsigma
    # area in conteggi (divido per la larghezza del bin)
    area = A * sigma * np.sqrt(2 * np.pi) / passo
    darea = area * np.sqrt((dA / A) ** 2 + (dsigma / sigma) ** 2)
    ris = dict(n=n + 1, A=A, dA=dA, mu=mu, dmu=dmu, sigma=sigma, dsigma=dsigma,
               fwhm=fwhm, dfwhm=dfwhm, res=fwhm / mu * 100, dres=fwhm / mu * 100 * np.sqrt((dfwhm/fwhm)**2 + (dmu/mu)**2),
               area=area, darea=darea, chi2=chi2, ndf=ndf, popt=popt, f=f, xs=xs)
    if FONDO:
        ris.update(a=popt[3], da=perr[3], b=popt[4], db=perr[4])
    risultati.append(ris)

    print(f"\n--- Picco {n+1} ---")
    print(f"  Ampiezza A   = {A:.2f} ± {dA:.2f}  conteggi/bin")
    print(f"  Media  mu    = {mu:.2f} ± {dmu:.2f}  canali")
    print(f"  Sigma        = {sigma:.2f} ± {dsigma:.2f}  canali")
    print(f"  FWHM         = {fwhm:.2f} ± {dfwhm:.2f}  canali")
    print(f"  Risoluzione  = {ris['res']:.2f} ± {ris['dres']:.2f} %  (FWHM/mu)")
    print(f"  Area         = {area:.0f} ± {darea:.0f}  conteggi")
    if FONDO:
        print(f"  Fondo        = {popt[3]:.2f} ± {perr[3]:.2f} + ({popt[4]:.4f} ± {perr[4]:.4f})·(x-mu)")
    print(f"  chi2/ndf     = {chi2:.1f}/{ndf} = {chi2/ndf:.2f}")

risultati.sort(key=lambda r: r["mu"])
for k, r in enumerate(risultati):
    r["n"] = k + 1

# ---------- calibrazione E = m·ch + q ----------
calib = None
if TEMPI:
    npt = min(len(TEMPI), len(risultati))
    if len(TEMPI) != len(risultati):
        print(f"\nATTENZIONE: {len(TEMPI)} TEMPI ma {len(risultati)} picchi: "
              f"uso i primi {npt} (in ordine di canale)")
    C = np.array([r["mu"] for r in risultati[:npt]])
    dC = np.array([r["dmu"] for r in risultati[:npt]])
    E = np.array(TEMPI[:npt], float)
    dE = np.zeros(npt) if DTEMPI is None else np.array(DTEMPI[:npt], float)
    origine = ORIGINE
    if npt < 2 and not ORIGINE:
        sys.exit("\nERRORE: per la retta di calibrazione servono almeno 2 picchi "
                 "(es. ritardo 0 e un altro ritardo).")

    if origine:
        lin = lambda c, m: m * c
        p0 = [E[0] / C[0]]
    else:
        lin = lambda c, m, q: m * c + q
        p0 = [(E[-1] - E[0]) / (C[-1] - C[0]), 0.0]

    # varianza efficace: l'errore sul canale viene propagato sull'energia (m·dC)
    pc, pcc = p0, None
    for _ in range(5):
        sE = np.sqrt(dE**2 + (pc[0] * dC) ** 2)
        pc, pcc = curve_fit(lin, C, E, p0=pc, sigma=sE, absolute_sigma=True)
    epc = np.sqrt(np.diag(pcc))
    m, dm = pc[0], epc[0]
    q, dq = (pc[1], epc[1]) if not origine else (0.0, 0.0)
    rho = pcc[0, 1] / (epc[0] * epc[1]) if not origine else 0.0
    res_E = E - lin(C, *pc)
    chi2c = np.sum((res_E / sE) ** 2)
    ndfc = npt - len(pc)
    calib = dict(m=m, q=q, lin=lin, pc=pc, pcc=pcc, C=C, dC=dC, E=E, sE=sE,
                 res=res_E, chi2=chi2c, ndf=ndfc, origine=origine)

    print("\n========== CALIBRAZIONE ==========")
    for c_, dc_, e_ in zip(C, dC, E):
        print(f"  canale {c_:9.2f} ± {dc_:5.2f}  ->  {e_:.2f} {UNITA}")
    print(f"  m = {m:.5e} ± {dm:.2e}  {UNITA}/canale   (1/m = {1/m:.2f} ± {dm/m**2:.2f} canali/{UNITA})")
    if not origine:
        print(f"  q = {q:.3f} ± {dq:.3f}  {UNITA}")
        print(f"  correlazione(m, q) = {rho:.3f}")
    print(f"  chi2/ndf = {chi2c:.2f}/{ndfc}" + ("  (retta per i punti, nessun test di bontà)" if ndfc == 0 else ""))
    # media e sigma dei picchi in energia (errore su sigma: solo statistico + m)
    for r in risultati:
        Ecal = m * r["mu"] + q
        J = np.array([r["mu"], 1.0])[:len(pc)]
        dEcal = np.sqrt(J @ pcc @ J + (m * r["dmu"]) ** 2)
        sE_ = m * r["sigma"]
        dsE_ = sE_ * np.sqrt((r["dsigma"] / r["sigma"]) ** 2 + (dm / m) ** 2)
        print(f"  Picco {r['n']}: {GRANDEZZA} = {Ecal:.3f} ± {dEcal:.3f} {UNITA},  "
              f"σ = {sE_:.3f} ± {dsE_:.3f} {UNITA},  FWHM = {2.3548*sE_:.3f} {UNITA}")

# ---------- plot ----------
fig, ax = plt.subplots(figsize=(10, 5))
ax.step(x, y, where="mid", lw=0.8, color="gray",
        label=f"Spettro (rebin {REBIN})" if REBIN > 1 else "Spettro")
ax.fill_between(x, y - np.sqrt(y), y + np.sqrt(y), step="mid", color="gray", alpha=0.3,
                label="±√N")
for r in risultati:
    c = colori[(r["n"] - 1) % 10]
    xf = np.linspace(r["xs"].min(), r["xs"].max(), 500)
    ax.plot(xf, r["f"](xf, *r["popt"]), color=c, lw=2,
            label=(f"Picco {r['n']}: μ = {r['mu']:.1f} ± {r['dmu']:.1f}\n"
                   f"σ = {r['sigma']:.1f} ± {r['dsigma']:.1f},  "
                   f"χ²/ndf = {r['chi2']:.0f}/{r['ndf']} = {r['chi2']/r['ndf']:.2f}"))
    ax.axvline(r["mu"], color=c, ls=":", lw=1)

if XLIM:
    ax.set_xlim(*XLIM)
elif risultati:
    # zona dove lo spettro (lisciato) supera l'1% del massimo, più un margine del 10%
    ys_l = gaussian_filter1d(y, SMOOTH)
    dentro = np.where(ys_l > 0.01 * ys_l.max())[0]
    lo, hi = x[dentro.min()], x[dentro.max()]
    margine = 0.1 * (hi - lo)
    ax.set_xlim(max(0, lo - margine), hi + margine)
ax.set_xlabel("Canale")
if calib and calib["m"] > 0:
    sec = ax.secondary_xaxis("top", functions=(lambda c: calib["m"] * c + calib["q"],
                                               lambda e: (e - calib["q"]) / calib["m"]))
    sec.set_xlabel(f"{GRANDEZZA} [{UNITA}]")
ax.set_ylabel(f"Conteggi / {REBIN} canali" if REBIN > 1 else "Conteggi")
ax.set_title("Calibrazione temporale")
if logy:
    ax.set_yscale("log")
    ax.set_ylim(bottom=0.5)
ax.grid(alpha=0.3)
if not logy:
    ax.set_ylim(top=ax.get_ylim()[1] * 1.35)   # spazio per la legenda
ax.legend(loc="upper left", fontsize=9)
fig.tight_layout()

# ---------- plot della retta di calibrazione ----------
if calib:
    figc, (axc, axr) = plt.subplots(2, 1, figsize=(7, 6), sharex=True,
                                    gridspec_kw=dict(height_ratios=[3, 1]))
    cc = np.linspace(0, max(calib["C"]) * 1.15, 200)
    lab = (f"y = m·ch\nm = {calib['m']:.4e} {UNITA}/ch" if calib["origine"] else
           f"y = m·ch + q\nm = {calib['m']:.4e} {UNITA}/ch\nq = {calib['q']:.2f} {UNITA}")
    if calib["ndf"] > 0:
        lab += f"\nχ²/ndf = {calib['chi2']:.1f}/{calib['ndf']} = {calib['chi2']/calib['ndf']:.2f}"
    axc.plot(cc, calib["lin"](cc, *calib["pc"]), color="tab:red", lw=1.5, label=lab)
    for r, c_, dc_, e_, se_ in zip(risultati, calib["C"], calib["dC"], calib["E"], calib["sE"]):
        col = colori[(r["n"] - 1) % 10]
        axc.errorbar(c_, e_, xerr=dc_, fmt="o", color=col, ms=6, capsize=3)
        axr.errorbar(c_, e_ - calib["lin"](c_, *calib["pc"]), yerr=se_, fmt="o",
                     color=col, ms=6, capsize=3)
    axc.set_ylabel(f"{GRANDEZZA} [{UNITA}]")
    axc.set_title("Retta di calibrazione")
    axc.set_xlim(0, cc[-1])
    axc.set_ylim(calib["q"])
    axc.grid(alpha=0.3)
    axc.legend(loc="upper left", fontsize=9)
    axr.axhline(0, color="tab:red", lw=1)
    axr.set_xlabel("Canale")
    axr.set_ylabel(f"Residui [{UNITA}]")
    axr.grid(alpha=0.3)
    figc.tight_layout()

if outPng:
    fig.savefig(outPng, dpi=150)
    print("\nSalvato in", outPng)
    if calib:
        outCal = outPng.rsplit(".", 1)[0] + "_calib.png"
        figc.savefig(outCal, dpi=150)
        print("Salvato in", outCal)
else:
    plt.show()