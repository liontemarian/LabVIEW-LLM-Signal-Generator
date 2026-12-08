"""
semnal_din_imagine.py  -  backend pentru proiectul LabVIEW + LLM  (v2)

Primeste calea unei imagini cu un semnal desenat si genereaza semnalul
asa cum a fost desenat:
  1. urmareste curba direct din pixelii imaginii (coloana cu coloana);
  2. modelul vision local (Ollama) citeste axele: intervalul de timp si
     valorile minima/maxima ale curbei, plus ce tip de semnal pare;
  3. combina cele doua -> esantioane cu timp si amplitudine reale.
Daca nu reuseste sa gaseasca o curba in imagine, foloseste doar parametrii
de la LLM (sinus, dreptunghi, formula etc.).

Iesire pentru LabVIEW (System Exec.vi):
  stdout -> 2 randuri separate prin TAB: randul 0 = timp (s), randul 1 = valoare
  stderr -> o linie cu ce a facut / a inteles modelul (sau mesajul de eroare)
  exit code 0 = OK, 1 = eroare

Utilizare:
  py -3 semnal_din_imagine.py "C:\\cale\\desen.png"
  py -3 semnal_din_imagine.py desen.png --mod parametric     (doar parametrii LLM)
  py -3 semnal_din_imagine.py desen.png --params "{\"t_start\":0,\"t_end\":1,\"valoare_min\":-2,\"valoare_max\":2}"
                                                              (test fara LLM)

PNG merge doar cu biblioteca standard. Pentru JPG (poze cu telefonul):
  py -3 -m pip install pillow
"""

import argparse
import base64
import io
import json
import math
import struct
import sys
import urllib.error
import urllib.request
import warnings
import zlib

warnings.filterwarnings("ignore")  # stderr e afisat in LabVIEW, il pastram curat

OLLAMA = "http://localhost:11434"
MODEL_IMPLICIT = "qwen2.5vl:7b"
N_ESANTIOANE = 1000
LATIME_MAX = 1400  # imaginile mai mari se micsoreaza (doar cu Pillow)

TIPURI = [
    "sinus", "dreptunghi", "triunghi", "dinte_fierastrau", "impuls",
    "treapta", "sinus_amortizat", "formula", "puncte",
]

SCHEMA = {
    "type": "object",
    "properties": {
        "t_start": {"type": "number"},
        "t_end": {"type": "number"},
        "valoare_min": {"type": "number"},
        "valoare_max": {"type": "number"},
        "tip": {"type": "string", "enum": TIPURI},
        "amplitudine": {"type": "number"},
        "frecventa": {"type": "number"},
        "offset": {"type": "number"},
        "faza_grade": {"type": "number"},
        "factor_umplere": {"type": "number"},
        "amortizare": {"type": "number"},
        "formula": {"type": "string"},
        "descriere": {"type": "string"},
    },
    "required": ["t_start", "t_end", "valoare_min", "valoare_max",
                 "tip", "amplitudine", "frecventa", "offset", "descriere"],
}

PROMPT = """You are reading a plot of a signal (hand-drawn or generated).
Read the AXES carefully, using the tick labels:
- t_start: time value where the drawn curve starts (left end), in seconds.
- t_end: time value where the drawn curve ends (right end), in seconds.
- valoare_min: the LOWEST value the curve reaches, read on the vertical axis.
- valoare_max: the HIGHEST value the curve reaches, read on the vertical axis.
If there are no tick labels, use t_start=0, t_end=1, valoare_min=-1, valoare_max=1.

Then describe the overall shape:
- tip: closest of sinus, dreptunghi (square), triunghi, dinte_fierastrau (sawtooth),
  impuls, treapta (step), sinus_amortizat (damped sine), formula, puncte (irregular / modified shape).
  Look closely: if part of the curve is different from the rest (a flat or straight segment,
  a gap, a change), choose puncte.
- amplitudine, frecventa (Hz), offset, faza_grade, factor_umplere (%), amortizare (1/s) for the
  dominant periodic part; formula as a Python expression of t if tip is formula.
- descriere: one short English sentence, mentioning any irregular part.
Return ONLY JSON.
"""


def eroare(msg):
    sys.stderr.write("EROARE: " + msg + "\n")
    sys.exit(1)


# ---------------- citirea imaginii ----------------

def _decode_png(date):
    """Decodor PNG minimal (fara interlace), doar biblioteca standard."""
    if date[:8] != b"\x89PNG\r\n\x1a\n":
        return None
    pos, idat, plte, trns = 8, [], None, None
    w = h = bd = ct = il = 0
    while pos < len(date):
        ln = int.from_bytes(date[pos:pos + 4], "big")
        tip = date[pos + 4:pos + 8]
        corp = date[pos + 8:pos + 8 + ln]
        pos += 12 + ln
        if tip == b"IHDR":
            w, h = struct.unpack(">II", corp[:8])
            bd, ct, il = corp[8], corp[9], corp[12]
        elif tip == b"PLTE":
            plte = [tuple(corp[i:i + 3]) for i in range(0, len(corp), 3)]
        elif tip == b"tRNS":
            trns = corp
        elif tip == b"IDAT":
            idat.append(corp)
        elif tip == b"IEND":
            break
    if il:
        eroare("PNG interlaced nu e suportat fara Pillow. Ruleaza: py -3 -m pip install pillow")
    canale = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}[ct]
    biti_px = canale * bd
    bpp = max(1, biti_px // 8)
    pas = (w * biti_px + 7) // 8
    brut = zlib.decompress(b"".join(idat))
    pixeli = []
    prev = bytearray(pas)
    i = 0
    for _ in range(h):
        f = brut[i]
        lin = bytearray(brut[i + 1:i + 1 + pas])
        i += 1 + pas
        if f == 1:
            for x in range(bpp, pas):
                lin[x] = (lin[x] + lin[x - bpp]) & 255
        elif f == 2:
            for x in range(pas):
                lin[x] = (lin[x] + prev[x]) & 255
        elif f == 3:
            for x in range(pas):
                a = lin[x - bpp] if x >= bpp else 0
                lin[x] = (lin[x] + ((a + prev[x]) >> 1)) & 255
        elif f == 4:
            for x in range(pas):
                a = lin[x - bpp] if x >= bpp else 0
                b = prev[x]
                c = prev[x - bpp] if x >= bpp else 0
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                lin[x] = (lin[x] + pr) & 255
        prev = lin
        # esantioane pe 8 biti
        if bd == 8:
            s = lin
        elif bd == 16:
            s = lin[0::2]
        else:
            masca = (1 << bd) - 1
            s = []
            for octet in lin:
                for k in range(8 // bd - 1, -1, -1):
                    s.append((octet >> (k * bd)) & masca)
            if ct == 0:
                s = [v * 255 // masca for v in s]
        if ct == 0:
            pixeli.extend((v, v, v) for v in s[:w])
        elif ct == 2:
            pixeli.extend(zip(s[0:3 * w:3], s[1:3 * w:3], s[2:3 * w:3]))
        elif ct == 3:
            for idx in s[:w]:
                r, g, b = plte[idx]
                a = trns[idx] if trns and idx < len(trns) else 255
                pixeli.append(tuple((c * a + 255 * (255 - a)) // 255 for c in (r, g, b)))
        elif ct == 4:
            for k in range(w):
                v, a = s[2 * k], s[2 * k + 1]
                v = (v * a + 255 * (255 - a)) // 255
                pixeli.append((v, v, v))
        elif ct == 6:
            for k in range(w):
                r, g, b, a = s[4 * k:4 * k + 4]
                pixeli.append(tuple((c * a + 255 * (255 - a)) // 255 for c in (r, g, b)))
    return w, h, pixeli


def incarca_imagine(cale):
    """Returneaza (latime, inaltime, lista pixeli RGB, octeti imagine pentru LLM)."""
    try:
        with open(cale, "rb") as f:
            date = f.read()
    except OSError as e:
        eroare("Nu pot citi imaginea: %s" % e)
    try:
        from PIL import Image, ImageOps
        im = Image.open(io.BytesIO(date))
        im = ImageOps.exif_transpose(im)
        if im.mode in ("RGBA", "LA", "P"):
            im = im.convert("RGBA")
            fundal = Image.new("RGBA", im.size, (255, 255, 255, 255))
            im = Image.alpha_composite(fundal, im)
        im = im.convert("RGB")
        if im.width > LATIME_MAX:
            im = im.resize((LATIME_MAX, round(im.height * LATIME_MAX / im.width)))
            buf = io.BytesIO()
            im.save(buf, "PNG")
            date = buf.getvalue()
        citeste = getattr(im, "get_flattened_data", None) or im.getdata
        return im.width, im.height, list(citeste()), date
    except ImportError:
        rez = _decode_png(date)
        if rez is None:
            eroare("Imaginea nu e PNG. Pentru JPG ruleaza: py -3 -m pip install pillow "
                   "(sau salveaza desenul ca PNG).")
        w, h, px = rez
        return w, h, px, date


# ---------------- urmarirea curbei ----------------

def urmareste_curba(w, h, px):
    """Returneaza {coloana: y_centru} pentru pixelii curbei, sau None."""
    n = w * h
    # 1) curba colorata (albastru, rosu...) pe fundal alb/gri
    masca = bytearray(1 if (max(p) - min(p) > 60 and max(p) > 60) else 0 for p in px)
    mod = "culoare"
    if sum(masca) < 0.001 * n:
        # 2) curba inchisa la culoare (pix/creion pe hartie)
        masca = bytearray(1 if (p[0] * 299 + p[1] * 587 + p[2] * 114) < 110000 else 0 for p in px)
        mod = "contrast"
    # elimina linii lungi orizontale/verticale (axe, grila)
    for y in range(h):
        rand = masca[y * w:(y + 1) * w]
        if sum(rand) > 0.4 * w:
            masca[y * w:(y + 1) * w] = bytes(w)
    ax_y = -1  # coloana axei verticale (in stanga ei sunt doar etichete)
    for x in range(w):
        if sum(masca[x::w]) > 0.4 * h:
            for y in range(h):
                masca[y * w + x] = 0
            if x < w / 3:
                ax_y = x
    if ax_y >= 0 and mod == "contrast":
        for y in range(h):
            masca[y * w:y * w + ax_y + 1] = bytes(ax_y + 1)

    # segmentele verticale de pixeli din fiecare coloana
    segs = []
    for x in range(w):
        col = masca[x::w]
        s, st = [], None
        for y in range(h):
            if col[y] and st is None:
                st = y
            elif not col[y] and st is not None:
                s.append((st, y - 1))
                st = None
        if st is not None:
            s.append((st, h - 1))
        segs.append(s)

    # pornim din mai multe puncte ale desenului si urmarim curba spre stanga si spre
    # dreapta, alegand mereu segmentul cel mai apropiat; salturile mari = text/zgomot
    salt_max = 0.2 * h

    def urmareste(x_start):
        a, b = max(segs[x_start], key=lambda s: s[1] - s[0])
        centre = {x_start: (a + b) / 2}
        for directie in (1, -1):
            anterior, lipsa = centre[x_start], 0
            x = x_start + directie
            while 0 <= x < w and lipsa <= max(3, int(0.03 * w)):
                if segs[x]:
                    a, b = min(segs[x], key=lambda s: abs((s[0] + s[1]) / 2 - anterior))
                    c = (a + b) / 2
                    if abs(c - anterior) <= salt_max or (b - a) > salt_max:
                        centre[x] = c
                        anterior = c
                        lipsa = 0
                    else:
                        lipsa += 1
                else:
                    lipsa += 1
                x += directie
        return centre

    # incercam mai multe puncte de pornire si pastram urmarirea cea mai lunga
    cu = [x for x in range(w) if segs[x]]
    if len(cu) < 0.15 * w:
        return None, mod
    centre = max((urmareste(cu[int(len(cu) * q)]) for q in (0.2, 0.35, 0.5, 0.65, 0.8)), key=len)
    if len(centre) < 0.15 * w:
        return None, mod
    return centre, mod


def esantioneaza_curba(centre, p):
    xs = sorted(centre)
    x0, x1 = xs[0], xs[-1]
    # completeaza coloanele lipsa prin interpolare
    plin = {}
    for a, b in zip(xs, xs[1:]):
        ya, yb = centre[a], centre[b]
        for x in range(a, b):
            plin[x] = ya + (yb - ya) * (x - a) / (b - a)
    plin[x1] = centre[x1]
    cmin, cmax = min(plin.values()), max(plin.values())

    t0 = num(p, "t_start", 0.0)
    t1 = num(p, "t_end", 1.0)
    vmin = num(p, "valoare_min", -1.0)
    vmax = num(p, "valoare_max", 1.0)
    if t1 <= t0:
        t0, t1 = 0.0, 1.0
    if vmax <= vmin:
        vmin, vmax = -1.0, 1.0

    timp, val = [], []
    for i in range(N_ESANTIOANE):
        t = t0 + (t1 - t0) * i / (N_ESANTIOANE - 1)
        xf = x0 + (x1 - x0) * i / (N_ESANTIOANE - 1)
        xa = int(math.floor(xf))
        xb = min(xa + 1, x1)
        c = plin[xa] + (plin[xb] - plin[xa]) * (xf - xa) if xb != xa else plin[xa]
        v = vmax - (c - cmin) / (cmax - cmin) * (vmax - vmin) if cmax > cmin else (vmin + vmax) / 2
        timp.append(t)
        val.append(v)
    return timp, val


# ---------------- LLM ----------------

def http_json(url, payload=None, timeout=300):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def alege_model(cerut):
    try:
        modele = [m["name"] for m in http_json(OLLAMA + "/api/tags", timeout=10).get("models", [])]
    except urllib.error.URLError:
        eroare("Ollama nu raspunde pe localhost:11434. Porneste aplicatia Ollama.")
    if cerut in modele or (cerut + ":latest") in modele:
        return cerut
    for m in modele:
        try:
            if "vision" in http_json(OLLAMA + "/api/show", {"model": m}, timeout=20).get("capabilities", []):
                return m
        except Exception:
            continue
    eroare("Niciun model vision instalat. Ruleaza: ollama pull " + MODEL_IMPLICIT)


def intreaba_llm(octeti_imagine, model):
    model = alege_model(model)
    payload = {
        "model": model,
        "prompt": PROMPT,
        "images": [base64.b64encode(octeti_imagine).decode("ascii")],
        "format": SCHEMA,
        "stream": False,
        "options": {"temperature": 0.1},
    }
    try:
        rasp = http_json(OLLAMA + "/api/generate", payload)
    except urllib.error.HTTPError as e:
        eroare("Ollama a raspuns cu %s: %s" % (e.code, e.read().decode("utf-8", "replace")[:200]))
    except urllib.error.URLError as e:
        eroare("Nu ma pot conecta la Ollama: %s" % e)
    try:
        return json.loads(rasp["response"]), model
    except (KeyError, json.JSONDecodeError):
        eroare("Modelul nu a intors JSON valid: %r" % rasp.get("response", "")[:200])


# ---------------- generare parametrica (rezerva) ----------------

MATH_OK = {k: getattr(math, k) for k in (
    "sin", "cos", "tan", "exp", "sqrt", "log", "log10", "tanh", "sinh", "cosh",
    "atan", "asin", "acos", "floor", "ceil", "pi", "e")}
MATH_OK["abs"] = abs
MATH_OK["sign"] = lambda x: (x > 0) - (x < 0)


def num(p, cheie, implicit):
    try:
        v = float(p.get(cheie, implicit))
    except (TypeError, ValueError):
        return implicit
    return v if math.isfinite(v) else implicit


def genereaza_parametric(p):
    tip = p.get("tip", "sinus")
    A = num(p, "amplitudine", 1.0)
    f = max(num(p, "frecventa", 1.0), 0.0)
    off = num(p, "offset", 0.0)
    faza = math.radians(num(p, "faza_grade", 0.0))
    duty = min(max(num(p, "factor_umplere", 50.0), 0.0), 100.0) / 100.0
    alfa = num(p, "amortizare", 0.0)
    t0 = num(p, "t_start", 0.0)
    t1 = num(p, "t_end", t0 + (3.0 / f if f > 0 else 1.0))
    if t1 <= t0:
        t1 = t0 + (3.0 / f if f > 0 else 1.0)
    T = t1 - t0

    fn_formula = None
    if tip == "formula":
        expr = str(p.get("formula", "sin(2*pi*t)"))
        try:
            cod = compile(expr, "<formula>", "eval")
        except SyntaxError:
            eroare("Formula de la model nu e valida: %s" % expr)
        for nume in cod.co_names:
            if nume != "t" and nume not in MATH_OK:
                eroare("Formula foloseste '%s', care nu e permis." % nume)
        fn_formula = lambda t: eval(cod, {"__builtins__": {}}, dict(MATH_OK, t=t))

    timp, val = [], []
    for i in range(N_ESANTIOANE):
        t = t0 + T * i / (N_ESANTIOANE - 1)
        c = ((f * t + faza / (2 * math.pi)) % 1.0) if f > 0 else 0.0
        if tip == "dreptunghi":
            y = A if c < duty else -A
        elif tip == "triunghi":
            y = A * (4 * c - 1 if c < 0.5 else 3 - 4 * c)
        elif tip == "dinte_fierastrau":
            y = A * (2 * c - 1)
        elif tip == "impuls":
            y = A if (t0 + 0.25 * T <= t <= t0 + (0.25 + duty * 0.5) * T) else 0.0
        elif tip == "treapta":
            y = A if t >= t0 + 0.2 * T else 0.0
        elif tip == "sinus_amortizat":
            y = A * math.exp(-alfa * (t - t0)) * math.sin(2 * math.pi * f * t + faza)
        elif tip == "formula":
            try:
                y = float(fn_formula(t))
            except Exception:
                y = float("nan")
        else:
            y = A * math.sin(2 * math.pi * f * t + faza)
        timp.append(t)
        val.append(y + off)
    return timp, val


# ---------------- formula matematica ----------------

def _rezolva(A, b):
    """Eliminare Gauss pentru sisteme mici (normal equations)."""
    n = len(b)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(M[r][c]))
        if abs(M[p][c]) < 1e-12:
            return None
        M[c], M[p] = M[p], M[c]
        for r in range(n):
            if r != c:
                k = M[r][c] / M[c][c]
                for j in range(c, n + 1):
                    M[r][j] -= k * M[c][j]
    return [M[i][n] / M[i][i] for i in range(n)]


def _cmmp(baze, y, masca=None):
    """Cele mai mici patrate: y ~ sum(c_k * baza_k), doar pe punctele din masca."""
    n = len(baze)
    idx = range(len(y)) if masca is None else [i for i in range(len(y)) if masca[i]]
    A = [[sum(baze[i][k] * baze[j][k] for k in idx) for j in range(n)] for i in range(n)]
    b = [sum(baze[i][k] * y[k] for k in idx) for i in range(n)]
    c = _rezolva(A, b)
    if c is None:
        return None, None
    model = [sum(c[k] * baze[k][i] for k in range(n)) for i in range(len(y))]
    return c, model


def _eroare_robusta(y, model, frac=0.8):
    r = sorted((a - b) ** 2 for a, b in zip(y, model))
    k = max(1, int(len(r) * frac))
    return sum(r[:k]) / k


def _dreptunghi(x):
    return 1.0 if (x % (2 * math.pi)) < math.pi else -1.0


def _triunghi(x):
    return 2 / math.pi * math.asin(max(-1.0, min(1.0, math.sin(x))))


def _dinte(x):
    return ((x / (2 * math.pi)) % 1.0) * 2 - 1


def _f(x):
    """Format numeric scurt."""
    if abs(x) < 5e-4:
        return "0"
    return ("%.3g" % x)


def _semn(x):
    return ("+ %s" % _f(x)) if x >= 0 else ("- %s" % _f(-x))


def _model_periodic(t, v):
    """Cauta cel mai bun model periodic (sinus / dreptunghi / triunghi / dinte),
    potrivit robust: portiunile care nu se potrivesc sunt excluse iterativ."""
    T = t[-1] - t[0]
    N = len(t)
    if T <= 0:
        return None
    gama = (max(v) - min(v)) or 1.0
    prag = 0.08 * gama
    unu = [1.0] * N

    def fit_sin(f, masca=None):
        w = 2 * math.pi * f
        coef, m = _cmmp([[math.sin(w * x) for x in t], [math.cos(w * x) for x in t], unu], v, masca)
        if m is None:
            return float("inf"), None, None
        idx = range(N) if masca is None else [i for i in range(N) if masca[i]]
        return sum((v[i] - m[i]) ** 2 for i in idx) / max(1, len(idx)), coef, m

    # frecventa: grila grosiera + fina
    f0 = min((k * 0.1 / T for k in range(5, 601)), key=lambda f: fit_sin(f)[0])
    f0 = min((f0 + k * 0.005 / T for k in range(-20, 21) if f0 + k * 0.005 / T > 0),
             key=lambda f: fit_sin(f)[0])

    forme = {"sinus": math.sin, "dreptunghi": _dreptunghi, "triunghi": _triunghi, "dinte": _dinte}
    rezultate = []
    for nume, fn in forme.items():
        masca = None
        f = f0
        rez = None
        for _ in range(5):
            if nume == "sinus":
                # rafinam si frecventa pe punctele bune
                f = min((f + k * 0.002 / T for k in range(-15, 16) if f + k * 0.002 / T > 0),
                        key=lambda q: fit_sin(q, masca)[0])
                _, (a, b, c0), m = fit_sin(f, masca)
                A, faza, off = math.hypot(a, b), math.atan2(b, a), c0
            else:
                w = 2 * math.pi * f
                best = None
                for k in range(72):
                    ph = 2 * math.pi * k / 72
                    coef, mm = _cmmp([[fn(w * x + ph) for x in t], unu], v, masca)
                    if mm is None:
                        continue
                    idx = range(N) if masca is None else [i for i in range(N) if masca[i]]
                    e = sum((v[i] - mm[i]) ** 2 for i in idx)
                    if coef[0] > 0 and (best is None or e < best[0]):
                        best = (e, coef[0], ph, coef[1], mm)
                if best is None:
                    break
                _, A, faza, off, m = best
            noua = [abs(a - b) <= prag for a, b in zip(v, m)]
            if sum(noua) < 0.3 * N:
                break
            rez = (nume, f, A, faza, off, m, sum(noua) / N)
            if noua == masca:
                break
            masca = noua
        if rez and nume != "sinus":
            # rafinare fina a frecventei si fazei pentru formele nesinusoidale
            _, f, A, faza, off, m, _fr = rez
            best = None
            for df in range(-15, 16):
                fq = f * (1 + df * 0.002)
                w = 2 * math.pi * fq
                for dk in (-2, -1, 0, 1, 2):
                    ph = faza + dk * 2 * math.pi / 360
                    coef, mm = _cmmp([[fn(w * x + ph) for x in t], unu], v, masca)
                    if mm is None or coef[0] <= 0:
                        continue
                    nb = sum(abs(a - b) <= prag for a, b in zip(v, mm))
                    if best is None or nb > best[0]:
                        best = (nb, fq, coef[0], ph, coef[1], mm)
            if best:
                nb, f, A, faza, off, m = best
                rez = (nume, f, A, faza, off, m, nb / N)
        if rez:
            rezultate.append(rez)
    if not rezultate:
        return None
    nume, f, A, faza, off, model, frac = max(rezultate, key=lambda r: r[6])
    return nume, f, A, faza % (2 * math.pi) if nume != "sinus" else faza, off, model


def _rotunjeste(f, A, faza, off):
    """Rotunjiri 'frumoase' cand valorile sunt foarte aproape de numere rotunde."""
    for pas in (1.0, 0.5, 0.1):
        if abs(f - round(f / pas) * pas) < 0.015 * max(f, 1e-9):
            f = round(f / pas) * pas
            break
    if abs(A - round(A, 1)) < 0.02 * max(A, 1e-9):
        A = round(A, 1)
    faza = math.atan2(math.sin(faza), math.cos(faza))
    for k in range(-4, 5):
        if abs(faza - k * math.pi / 2) < 0.06:
            faza = k * math.pi / 2
            break
    if abs(off) < 0.02 * max(A, 1e-9):
        off = 0.0
    elif abs(off - round(off, 1)) < 0.01 * max(A, 1e-9):
        off = round(off, 1)
    return f, A, faza, off


def _text_periodic(nume, f, A, faza, off):
    fct = {"sinus": "sin", "dreptunghi": "sgn(sin", "triunghi": "tri", "dinte": "saw"}[nume]
    arg = "2*pi*%s*t" % _f(f)
    if faza != 0:
        k = faza / (math.pi / 2)
        if abs(k - round(k)) < 1e-9:
            arg += {1: " + pi/2", 2: " + pi", -1: " - pi/2", -2: " - pi"}.get(int(round(k)), " " + _semn(faza))
        else:
            arg += " " + _semn(faza)
    if nume == "dreptunghi":
        s = "%s*sgn(sin(%s))" % (_f(A), arg)
    else:
        s = "%s*%s(%s)" % (_f(A), fct, arg)
    if abs(off) >= 5e-4:
        s += " " + _semn(off)
    return s


def _rdp(pts, eps):
    if len(pts) < 3:
        return pts
    (x0, y0), (x1, y1) = pts[0], pts[-1]
    dmax, idx = 0.0, 0
    for i in range(1, len(pts) - 1):
        x, y = pts[i]
        if x1 == x0:
            d = abs(y - y0)
        else:
            d = abs(y - (y0 + (y1 - y0) * (x - x0) / (x1 - x0)))
        if d > dmax:
            dmax, idx = d, i
    if dmax <= eps:
        return [pts[0], pts[-1]]
    return _rdp(pts[:idx + 1], eps)[:-1] + _rdp(pts[idx:], eps)


def _text_liniar(ta, tb, ya, yb):
    panta = (yb - ya) / (tb - ta) if tb != ta else 0.0
    if abs(panta) * (tb - ta) < 1e-3 * max(1.0, abs(ya)):
        return _f(ya)
    return "%s %s*(t - %s)" % (_f(ya), _semn(panta).replace("+ ", "+ ").strip(), _f(ta))


def formula_semnal(t, v):
    """Returneaza un text cu formula (eventual pe bucati) care genereaza semnalul."""
    N = len(t)
    if N < 10:
        return "x(t) = (prea putine puncte)"
    vmin, vmax = min(v), max(v)
    gama = (vmax - vmin) or 1.0
    linii = []
    per = _model_periodic(t, v)
    if per:
        nume, f, A, faza, off, model = per
        f, A, faza, off = _rotunjeste(f, A, faza, off)
        prag = 0.04 * gama
        abatere = [abs(a - b) > prag for a, b in zip(v, model)]
        # regiuni cu abatere mare (netezire: ignoram bucati foarte scurte)
        minim = max(3, N // 50)
        regiuni, i = [], 0
        while i < N:
            if abatere[i]:
                j = i
                while j < N and (abatere[j] or any(abatere[j:j + minim])):
                    j += 1
                if j - i >= minim:
                    regiuni.append((i, min(j, N) - 1))
                i = j
            else:
                i += 1
        frac_ok = 1 - sum(b - a + 1 for a, b in regiuni) / N
        bun = [k for k in range(N) if not abatere[k]]
        ss_tot = sum((v[k] - sum(v[q] for q in bun) / len(bun)) ** 2 for k in bun) if bun else 0
        ss_res = sum((v[k] - model[k]) ** 2 for k in bun)
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0
        if frac_ok >= 0.6 and r2 >= 0.97:
            baza = _text_periodic(nume, f, A, faza, off)
            if not regiuni:
                linii.append("x(t) = " + baza + "     (%s, f = %s Hz)" % (nume, _f(f)))
            else:
                bucati, start = [], 0
                for a, b in regiuni:
                    if a > start:
                        bucati.append(("periodic", start, a))
                    bucati.append(("liniar", a, b))
                    start = b + 1
                if start < N:
                    bucati.append(("periodic", start, N - 1))
                for k, (tip, a, b) in enumerate(bucati):
                    ta = t[a]
                    tb = t[bucati[k + 1][1]] if k + 1 < len(bucati) else t[b]
                    if tip == "periodic":
                        expr = baza
                    else:
                        expr = _text_liniar(ta, tb, v[a], v[b])
                    op = "<=" if k == len(bucati) - 1 else "<"
                    linii.append("x(t) = %-40s  pentru %s <= t %s %s" % (expr, _f(ta), op, _f(tb)))
                linii.insert(0, "Semnal pe bucati (baza: %s, f = %s Hz, A = %s):" % (nume, _f(f), _f(A)))
            return "\n".join(linii)
    # rezerva: aproximare liniara pe bucati
    pts = list(zip(t, v))
    eps = 0.02 * gama
    seg = _rdp(pts, eps)
    while len(seg) - 1 > 12:
        eps *= 1.5
        seg = _rdp(pts, eps)
    linii.append("Aproximare liniara pe %d bucati:" % (len(seg) - 1))
    for k, ((ta, ya), (tb, yb)) in enumerate(zip(seg, seg[1:])):
        op = "<=" if k == len(seg) - 2 else "<"
        linii.append("x(t) = %-40s  pentru %s <= t %s %s" % (_text_liniar(ta, tb, ya, yb), _f(ta), op, _f(tb)))
    return "\n".join(linii)


# ---------------- main ----------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("imagine", nargs="?", help="calea imaginii cu semnalul")
    ap.add_argument("--model", default=MODEL_IMPLICIT)
    ap.add_argument("--params", help="JSON cu parametri (test fara LLM)")
    ap.add_argument("--mod", choices=["auto", "digitizare", "parametric"], default="auto")
    a = ap.parse_args()

    if not a.imagine and not a.params:
        eroare("Da calea unei imagini.")

    img = incarca_imagine(a.imagine) if a.imagine else None

    if a.params:
        try:
            p = json.loads(a.params)
        except json.JSONDecodeError:
            eroare("--params nu e JSON valid")
        model = "fara LLM"
    else:
        p, model = intreaba_llm(img[3], a.model)

    folosit = "parametric"
    timp = None
    if img and a.mod in ("auto", "digitizare"):
        centre, mod_masca = urmareste_curba(img[0], img[1], img[2])
        if centre:
            timp, val = esantioneaza_curba(centre, p)
            folosit = "curba din imagine (%d coloane, %s)" % (len(centre), mod_masca)
        elif a.mod == "digitizare":
            eroare("Nu am gasit nicio curba in imagine. Deseneaza mai gros / cu alta culoare.")
    if timp is None:
        timp, val = genereaza_parametric(p)

    iesire = ("\t".join("%.6g" % x for x in timp) + "\n" +
              "\t".join("%.6g" % x for x in val) + "\n")
    sys.stdout.buffer.write(iesire.encode("ascii"))
    sys.stdout.flush()

    rezumat = "[%s] %s | axe: t=%s..%ss, valori %s..%s | pare: %s, A=%s, f=%sHz" % (
        model, folosit, p.get("t_start"), p.get("t_end"),
        p.get("valoare_min"), p.get("valoare_max"),
        p.get("tip"), p.get("amplitudine"), p.get("frecventa"))
    if p.get("descriere"):
        rezumat += " | " + str(p.get("descriere"))
    try:
        formula = formula_semnal(timp, [x if math.isfinite(x) else 0.0 for x in val])
    except Exception as e:  # formula e un bonus; nu stricam semnalul
        formula = "(nu am putut calcula formula: %s)" % e
    text = rezumat + "\nFORMULA_GENERARE\n" + formula + "\n"
    sys.stderr.write(text.encode("ascii", "replace").decode("ascii"))


if __name__ == "__main__":
    main()
