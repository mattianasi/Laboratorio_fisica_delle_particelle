import sys

## lanciare in linea di comando con:
##   python script/create_files.py filein.txt fileout.txt                    (un file)
##   python script/create_files.py filein2.txt ... fileout.txt   (somma di più file)
## L'ultimo argomento è sempre il file di uscita.

if len(sys.argv) < 3:
    sys.exit("Uso: python parsing.py filein1.txt [filein2.txt ...] fileout.txt")

inFiles = sys.argv[1:-1]
outFile = sys.argv[-1]


def leggi_spettro(path):
    """Legge un file grezzo dell'MCA e restituisce {canale: conteggi}."""
    spettro = {}
    reached_spectrum = False
    with open(path, 'r') as file:
        for line in file:
            # flag check
            if not reached_spectrum:
                if line.strip().startswith("SPECTRUM"):
                    reached_spectrum = True
                continue
            if not line.strip():          # salta righe vuote
                continue
            # parsing
            parts = line.split(":")
            if len(parts) == 2:
                x = int(parts[0].strip())
                y = [int(val) for val in parts[1].split()]
                for k, val in enumerate(y):
                    spettro[x + k] = val
            else:
                print(f"[{path}] Error parsing line:", line)
    if not reached_spectrum:
        print(f"[{path}] ATTENZIONE: riga 'SPECTRUM' non trovata, file vuoto?")
    return spettro


# ---------- lettura e somma ----------
totale = {}
for path in inFiles:
    sp = leggi_spettro(path)
    print(f"{path}: {len(sp)} canali, {sum(sp.values())} conteggi")
    if totale and set(sp) != set(totale):
        print(f"  ATTENZIONE: {path} ha canali diversi dai file precedenti "
              f"({len(sp)} invece di {len(totale)}); sommo canale per canale")
    for ch, c in sp.items():
        totale[ch] = totale.get(ch, 0) + c

if len(inFiles) > 1:
    print(f"Somma: {len(totale)} canali, {sum(totale.values())} conteggi")

## print to file
with open(outFile, 'w') as g:
    for b in sorted(totale):
        g.write(f"{b} {totale[b]}\n")
print("Scritto", outFile)