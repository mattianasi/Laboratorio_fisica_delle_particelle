# Laboratorio di Fisica delle Particelle

Codice e dati delle analisi di laboratorio:

- **landau/**: spettro di energia depositata da elettroni di ⁹⁰Sr/⁹⁰Y in un sensore al silicio, con fit Landau, Langaus e somma su energie
- **positronio/**: calibrazione temporale e misura della vita media con sorgente di ²²Na

## Requisiti

```bash
pip install -r requirements.txt
```

---

## Landau

```
landau/
├── data/      file grezzi .Chn (sorgente e fondo) e spettro netto
├── plots/     grafici e risultati (.png, .json)
└── scripts/   analisi, da eseguire in ordine
```

Gli script si lanciano da dentro `landau/`. I file di ingresso si passano da riga di comando, e tutte le uscite vanno nella cartella indicata con `--out`.

| Passo | Script | Cosa fa | Produce |
|---|---|---|---|
| 1 | `plot_spectrum.py` | Sottrae il fondo, scalato per il live time | `spettro_netto.txt`, `spettro_fondo_*.png` |
| 2 | `characteriz.py` | Caratterizza il picco senza modello: FWHM, percentili, medie troncate | `caratterizzazione.json`, `caratterizzazione_*.png` |
| 3 | `fit.py` | Fit Landau e Langaus su più intervalli | `fit_risultati.json`, `fit_landau.png`, `fit_langaus.png`, `fit_stabilita.png` |
| 4 | `fit_energies.py` | Fit con una somma di Landau sulle energie dello spettro beta, che dà la calibrazione in keV | `fit_energie.json`, `fit_energie*.png` |

```bash
cd landau
python scripts/plot_spectrum.py --sorgente data/landau.Chn --fondo data/background2.Chn --netto data/spettro_netto.txt --out plots
python scripts/characteriz.py --file data/spettro_netto.txt --out plots
python scripts/fit.py --file data/spettro_netto.txt --car plots/caratterizzazione.json --out plots
python scripts/fit_energies.py --file data/spettro_netto.txt --car plots/caratterizzazione.json --fit3 plots/fit_risultati.json --out plots
```

Per le opzioni facoltative (rebin, intervallo di riferimento, spessore del sensore, ...) usa `python scripts/<script>.py --help`.

---

## Positronio

```
positronio/
├── dati/
│   ├── raw/         file grezzi dell'MCA (.Txt, .Chn)
│   └── processed/   spettri convertiti in due colonne "canale conteggi"
├── plots/           grafici
└── script/
```

| Script | Cosa fa |
|---|---|
| `create_files.py` | Converte uno o più file grezzi dell'MCA in un file a due colonne. Se riceve più file, li somma |
| `calib_fit.py` | Fit gaussiano dei picchi e retta di calibrazione canale → tempo |
| `analysis.py` | Fit della vita media: somma di esponenziali convoluta con la risoluzione gaussiana |
| `plot_spectrum.py` | Plot di uno spettro, con finestre di integrazione e selezione col mouse |

Esempi, da dentro `positronio/`:

```bash
# file grezzo -> due colonne (l'ultimo argomento è il file di uscita)
python script/create_files.py dati/raw/misura_definitiva.Txt dati/processed/misura_definitiva_leggibile.txt

# calibrazione temporale
python script/calib_fit.py dati/processed/calib_def_5pt.txt plots/calib_def_5pt.png

# fit della vita media (--lin: scala lineare, --scan: stabilità al variare dell'inizio del fit)
python script/analysis.py dati/processed/misura_definitiva_leggibile.txt plots/ris_misura_definitiva.png

# spettro di un PMT
python script/plot_spectrum.py dati/processed/PMTDx_CristSottile_spettroTot.txt plots/PMTDx_spettro.png --log
```

**Nota:** la calibrazione usata da `analysis.py` (`CAL_M`, `CAL_DM`) è scritta a mano in cima allo script ed è presa dall'output di `calib_fit.py`. Se rifai la calibrazione, va aggiornata.