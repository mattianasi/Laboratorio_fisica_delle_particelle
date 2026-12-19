"""
Fit dello spettro di vita media (22Na) con una somma di esponenziali convoluta
con la risposta gaussiana del rivelatore (come nelle relazioni):

    y(t) = sum_k N_k · [ (1/tau_k) e^{-(t'-mu)/tau_k} θ(t'-mu) ] ⊗ N(t'; t, sigma) · dt  +  B

La convoluzione è fatta analiticamente (exponentially modified gaussian):

    g(x; tau, sigma) = 1/(2 tau) · exp(sigma²/(2 tau²) - x/tau) · erfc( (sigma/tau - x/sigma)/√2 ),
    x = t - mu

ogni g è normalizzata ad area 1, quindi N_k = conteggi totali della componente k
e il peso relativo è C_k = N_k / sum N. Per due componenti C = C_1 è il peso
della componente veloce (quella con tau minore), come nelle relazioni.

Parametri liberi: mu (posizione), sigma (risoluzione), N_k e tau_k per ogni
esponenziale, B (fondo piatto di coincidenze casuali, conteggi/bin).
Il numero di esponenziali è dato da quanti valori ci sono in TAU0.

Errori: fit a massima verosimiglianza di Poisson (corretto anche con pochi
conteggi per bin); errore statistico dalla matrice di Fisher; errore di
calibrazione separato (tau e sigma scalano con m).

uso:
    python script/analysis.py spettro.txt [output.png]          fit singolo
    python script/analysis.py spettro.txt [output.png] --lin    fit singolo, plot in scala lineare
    python script/analysis.py spettro.txt [output.png] --scan   tau in funzione dell'inizio del fit
"""
import sys
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from scipy.special import erfc, erfcx

# ======================= PARAMETRI =======================
CAL_M = 3.1776e-3     # ns/canale (retta di calibrazione)
CAL_DM = 6.46e-6      # errore su m
REBIN = 8             # canali sommati per bin
T_INIZIO = -2.0       # ns rispetto al massimo del picco: inizio del fit (prima del fronte di salita)
T_FINE = 25.0         # ns rispetto al massimo del picco: fine del fit
TAU0 = [1.0, 1.0]     # ns, valori iniziali: uno per esponenziale ([2.0] = un solo tau)
SIGMA0 = 0.15         # ns, valore iniziale della risoluzione
SCAN = np.arange(-2.0, -0.39, 0.2)   # inizi del fit provati con --scan (ns)
X_MAX_LIN = 8.0       # ns dopo il picco: fine dell'asse x nel plot con --lin
# =========================================================

inFile = sys.argv[1]
outPng = next((a for a in sys.argv[2:] if not a.startswith("--")), None)

ch, counts = np.loadtxt(inFile, unpack=True)
n = len(counts) // REBIN * REBIN
t_all = ch[:n].reshape(-1, REBIN).mean(axis=1) * CAL_M     # ns
y_all = counts[:n].reshape(-1, REBIN).sum(axis=1)
dt = t_all[1] - t_all[0]
t_pk = t_all[np.argmax(np.convolve(y_all, np.ones(5) / 5, mode="same"))]

K = len(TAU0)
NP = 2 * K + 3                    # parametri: mu, sigma, N1, tau1, ..., NK, tauK, B
I_MU, I_SIG, I_B = 0, 1, NP - 1
I_N = [2 + 2 * k for k in range(K)]
I_TAU = [3 + 2 * k for k in range(K)]


def emg(x, tau, sigma):
    """Esponenziale (area 1) convoluto con gaussiana, in forma numericamente stabile."""
    z = (sigma / tau - x / sigma) / np.sqrt(2)
    out = np.empty_like(x, dtype=float)
    pos = z >= 0              # lato sinistro/picco: erfcx evita exp(grande)·erfc(piccolo)
    out[pos] = np.exp(-0.5 * (x[pos] / sigma) ** 2) * erfcx(z[pos])
    neg = ~pos                # coda: erfc(z) tra 1 e 2, esponenziale ben definito
    out[neg] = np.exp(0.5 * (sigma / tau) ** 2 - x[neg] / tau) * erfc(z[neg])
    return out / (2 * tau)


def componente(t, p, k):
    return p[I_N[k]] * dt * emg(t - p[I_MU], p[I_TAU[k]], p[I_SIG])


def modello(t, p):
    out = np.full_like(t, p[I_B], dtype=float)
    for k in range(K):
        out += componente(t, p, k)
    return out


def fit(t_inizio, t_fine):
    """Fit di Poisson sulla zona [t_pk + t_inizio, t_pk + t_fine]."""
    sel = (t_all >= t_pk + t_inizio) & (t_all <= t_pk + t_fine)
    t, y = t_all[sel], y_all[sel]
    B0 = max(np.mean(y[-max(5, len(y) // 10):]), 0.1)        # coda finale ~ fondo
    Ntot = max(np.sum(y - B0), 10.0)
    frazioni = [0.8] + [0.2 / (K - 1)] * (K - 1) if K > 1 else [1.0]
    p0 = [t_pk - 0.1, SIGMA0]
    for f, tau in zip(frazioni, sorted(TAU0)):
        p0 += [f * Ntot, tau]
    p0 = np.array(p0 + [B0])
    s_ = np.abs(p0)
    s_[I_MU] = 0.1                       # mu varia di frazioni di ns, non in relativo

    def nll(p):                                              # -2 ln L (Baker-Cousins)
        if p[I_SIG] <= 0 or np.any(p[I_TAU] <= 0) or np.any(p[I_N] < 0) or p[I_B] < 0:
            return 1e30
        mu = modello(t, p)
        if np.any(~np.isfinite(mu)) or np.any(mu <= 0):
            return 1e30
        term = np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / mu), 0.0)
        return 2 * np.sum(mu - y + term)

    q0 = p0 / s_
    r = minimize(lambda q: nll(q * s_), q0, method="Nelder-Mead",
                 options=dict(xatol=1e-9, fatol=1e-9, maxiter=50000, maxfev=100000))
    r = minimize(lambda q: nll(q * s_), r.x, method="Nelder-Mead",      # ripartenza
                 options=dict(xatol=1e-10, fatol=1e-10, maxiter=50000, maxfev=100000))
    r = minimize(lambda q: nll(q * s_), r.x, method="BFGS")              # rifinitura
    p = r.x * s_
    # ordina gli esponenziali per tau crescente
    ordine = np.argsort(p[I_TAU])
    p = np.concatenate([p[:2]] + [p[2 + 2 * k:4 + 2 * k] for k in ordine] + [p[-1:]])

    # errori: matrice di Fisher per Poisson, F = J^T diag(1/mu) J
    mu = modello(t, p)
    J = np.empty((len(t), NP))
    for j in range(NP):
        h = 1e-6 * max(abs(p[j]), 1e-3)
        pp, pm = p.copy(), p.copy()
        pp[j] += h; pm[j] -= h
        J[:, j] = (modello(t, pp) - modello(t, pm)) / (2 * h)
    try:
        cov = np.linalg.inv(J.T @ (J / mu[:, None]))
    except np.linalg.LinAlgError:          # es. una componente è sparita (N_k = 0)
        cov = np.full((NP, NP), np.nan)
    return dict(p=p, err=np.sqrt(np.abs(np.diag(cov))), cov=cov, chi2=nll(p),
                ndf=len(y) - NP, t=t, y=y, mu=mu)


def pesi(r):
    """Pesi relativi C_k = N_k / sum N con errore propagato dalla covarianza."""
    p, cov = r["p"], r["cov"]
    Nk = p[I_N]
    S = Nk.sum()
    C, dC = [], []
    for k in range(K):
        g = np.zeros(NP)
        for j in range(K):
            g[I_N[j]] = ((S if j == k else 0) - Nk[k]) / S ** 2
        C.append(Nk[k] / S)
        dC.append(np.sqrt(g @ cov @ g))
    return np.array(C), np.array(dC)


def stampa(r, t_inizio):
    p, e = r["p"], r["err"]
    print(f"Zona di fit: {t_inizio:+.1f} – {T_FINE:.1f} ns rispetto al picco "
          f"({len(r['y'])} bin da {dt*1000:.0f} ps)")
    for k in range(K):
        tau, dtau = p[I_TAU[k]], e[I_TAU[k]]
        dcal = tau * CAL_DM / CAL_M
        print(f"  tau{k+1}     = {tau:.4f} ± {dtau:.4f} (stat) ± {dcal:.4f} (cal) ns"
              f"   [totale ± {np.hypot(dtau, dcal):.4f}]")
    C, dC = pesi(r)
    for k in range(K):
        print(f"  C{k+1}       = {C[k]:.4f} ± {dC[k]:.4f}   (N{k+1} = {p[I_N[k]]:.0f} ± {e[I_N[k]]:.0f} conteggi)")
    if K > 1:
        c = r["cov"]
        i1, i2 = I_TAU[0], I_TAU[1]
        print(f"  correlazione(tau1, tau2) = {c[i1, i2] / np.sqrt(c[i1, i1] * c[i2, i2]):+.2f}")
    sig, dsig = p[I_SIG], e[I_SIG]
    print(f"  sigma    = {sig:.4f} ± {dsig:.4f} ns   (FWHM = {2.3548*sig*1000:.0f} ± {2.3548*dsig*1000:.0f} ps)")
    print(f"  mu       = {p[I_MU]:.4f} ± {e[I_MU]:.4f} ns")
    print(f"  fondo B  = {p[I_B]:.2f} ± {e[I_B]:.2f}  conteggi/bin")
    print(f"  chi2/ndf = {r['chi2']:.1f}/{r['ndf']} = {r['chi2']/r['ndf']:.2f}  (Poisson)")


# ---------------------------------------------------------------
if "--scan" in sys.argv:
    # stabilità: se la gaussiana non descrive bene il fronte di salita
    # (risposta asimmetrica), i tau cambiano spostando l'inizio del fit
    print(f"{'inizio [ns]':>11}" + "".join(f"{'tau'+str(k+1)+' [ns]':>12}{'± stat':>8}" for k in range(K))
          + f"{'sigma [ns]':>12}{'chi2/ndf':>10}")
    righe = []
    for ti in SCAN:
        r = fit(ti, T_FINE)
        righe.append([ti] + [v for k in range(K) for v in (r["p"][I_TAU[k]], r["err"][I_TAU[k]])])
        print(f"{ti:11.1f}" + "".join(f"{r['p'][I_TAU[k]]:12.4f}{r['err'][I_TAU[k]]:8.4f}" for k in range(K))
              + f"{r['p'][I_SIG]:12.4f}{r['chi2']/r['ndf']:10.2f}"
              + ("   <- fit degenere" if np.isnan(r["err"]).any() else ""))
    righe = np.array(righe)
    fig, axs = plt.subplots(K, 1, figsize=(7, 3 * K + 1), sharex=True, squeeze=False)
    for k in range(K):
        ax = axs[k, 0]
        ok = np.isfinite(righe[:, 2 + 2*k])        # esclude i fit degeneri
        ax.errorbar(righe[ok, 0], righe[ok, 1 + 2*k], yerr=righe[ok, 2 + 2*k], fmt="o",
                    capsize=3, color=plt.cm.tab10(k))
        ax.set_ylabel(f"τ{k+1} [ns]")
        ax.grid(alpha=0.3)
    axs[0, 0].set_title("Stabilità dei τ al variare dell'inizio del fit")
    axs[-1, 0].set_xlabel("Inizio del fit [ns rispetto al picco]")
    fig.tight_layout()
else:
    r = fit(T_INIZIO, T_FINE)
    print(f"File: {inFile}")
    stampa(r, T_INIZIO)
    p, e = r["p"], r["err"]
    B = p[I_B]
    C, dC = pesi(r)

    fig, ax = plt.subplots(figsize=(10, 6))
    x_all = t_all - t_pk
    ax.step(x_all, y_all, where="mid", color="gray", lw=0.7, label=f"Dati (rebin {REBIN})")
    ax.fill_between(x_all, y_all - np.sqrt(y_all), y_all + np.sqrt(y_all), step="mid",
                    color="gray", alpha=0.3, lw=0, label="±√N")
    ax.plot(r["t"] - t_pk, r["mu"], color="black", lw=2,
            label=f"Fit totale,  χ²/ndf = {r['chi2']:.0f}/{r['ndf']} = {r['chi2']/r['ndf']:.2f}")
    for k in range(K):
        comp = componente(r["t"], p, k) + B
        ax.plot(r["t"] - t_pk, comp, "--", color=plt.cm.tab10(k), lw=1.5,
                label=f"τ{k+1} = {p[I_TAU[k]]:.3f} ± {e[I_TAU[k]]:.3f} ns,  "
                      f"C{k+1} = {C[k]:.3f} ± {dC[k]:.3f}  ") #(+ fondo)")
    #ax.axhline(B, color="tab:blue", ls=":", label=f"Fondo = {B:.1f} /bin")
    ax.plot([], [], " ", label=f"σ = {p[I_SIG]*1000:.0f} ± {e[I_SIG]*1000:.0f} ps")
    ax.axvspan(T_INIZIO, T_FINE, color="yellow", alpha=0.1, label="Zona di fit")
    if "--lin" in sys.argv:                  # scala lineare: zoom sul picco
        ax.set_ylim(bottom=0, top=y_all.max() * 1.15)
        ax.set_xlim(T_INIZIO - 0.5, X_MAX_LIN)
    else:
        ax.set_yscale("log")
        ax.set_ylim(bottom=max(0.3, 0.3 * B), top=y_all.max() * 3)
        ax.set_xlim(T_INIZIO - 1, T_FINE + 2)
    ax.set_ylabel(f"Conteggi / {dt*1000:.0f} ps")
    ax.set_title("Misura del tempo di decadimento  —  Fit")
    ax.grid(alpha=0.3, which="both")
    ax.legend(loc="upper right", fontsize=9)
    ax.set_xlabel("t − t_picco [ns]")
    fig.tight_layout()

if outPng:
    fig.savefig(outPng, dpi=150)
    print("Salvato in", outPng)
else:
    plt.show()