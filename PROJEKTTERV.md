# Projektterv – Automatikus dokumentumfeldolgozó rendszer (DocProc)

**Téma:** 21. Automatikus dokumentumfeldolgozás
**Nyelv / környezet:** Python 3.12, scikit-learn, pandas, numpy, matplotlib, pypdf, Streamlit, pytest

---

## 1. A megoldandó probléma

Egy szervezetnél (vagy akár egy hallgatónál) sok, vegyes formátumú dokumentum gyűlik össze: PDF-ek,
szöveges fájlok, CSV-táblázatok. Kézzel átnézni, kategorizálni és belőlük adatot kigyűjteni lassú és
hibalehetőségekkel teli. A projekt egy olyan rendszert készít, amely egy mappányi dokumentumot
automatikusan:

1. **beolvas** (PDF, TXT, CSV – egységes belső formátumra hozva),
2. **statisztikát készít** róla (szószám, mondatszám, leggyakoribb szavak, olvashatóság, nyelv),
3. **kereshetővé tesz** (kulcsszavas, logikai, reguláris kifejezéses és TF-IDF szerint rangsorolt keresés),
4. **információt gyűjt ki** belőle (e-mail, telefonszám, dátum, pénzösszeg, URL, IBAN, adószám, kulcsszavak),
5. **kategorizál** gépi tanulással (felügyelt osztályozás, több modell összehasonlításával),
6. **csoportosít** felügyelet nélkül (klaszterezés + témamodellezés címkézetlen dokumentumokra),
7. az eredményeket **riportba** exportálja (JSON / CSV / HTML), és egy **webes felületen** is bemutatja.

## 2. Funkcionális követelmények

| # | Funkció | Megvalósítás |
|---|---------|--------------|
| F1 | PDF / TXT / CSV beolvasás | `pypdf`, kódolásfelismerő TXT-olvasó, `pandas` |
| F2 | Szöveg-előfeldolgozás | tisztítás, tokenizálás, magyar + angol stopszólista, egyszerű nyelvfelismerés |
| F3 | Statisztikák | szó-/mondat-/karakterszám, szógyakoriság, lexikai diverzitás, olvashatósági index, ábrák |
| F4 | Keresés | invertált index, AND/OR/kifejezés-keresés, regex, TF-IDF rangsor, kontextus-kiemelés |
| F5 | Információkinyerés | regex alapú kinyerők (e-mail, telefon, dátum, összeg, URL, IBAN, adószám), TF-IDF kulcsszavak |
| F6 | Kategorizálás (ML) | scikit-learn `Pipeline`, több modell + összehasonlítás, mentett modell betöltése |
| F7 | Klaszterezés (ML) | K-Means + TruncatedSVD 2D vizualizáció, NMF témamodellezés |
| F8 | Riport | kötegelt feldolgozás, JSON / CSV / HTML export |
| F9 | Felületek | parancssori (CLI, `argparse`) és webes (Streamlit) felület |

## 3. Gépi tanulási rész

### 3.1 Adatforrás
- **Fő adathalmaz:** *20 Newsgroups* (scikit-learn `fetch_20newsgroups`) – valós, nyilvános, címkézett
  szöveges adathalmaz, egy paranccsal letölthető, így a projekt **reprodukálható**. Ebből ~6 jól
  elkülöníthető kategóriát választunk (pl. technológia, sport, tudomány/orvostudomány, politika, vallás,
  autók), hogy a feladat a „dokumentumok témakör szerinti kategorizálása” legyen.
- **Saját adat támogatása:** a tanító szkript tetszőleges mappaszerkezetből is tud tanítani
  (`almappa neve = kategória`), így a rendszer saját (akár magyar nyelvű) dokumentumokra is újratanítható.
- **Demó dokumentumok:** egy szkript generál néhány minta PDF / TXT / CSV fájlt (számla, szerződés,
  jegyzőkönyv stb.) az információkinyerés és a felület bemutatásához.

### 3.2 Előkészítés
Tisztítás (fejlécek, e-mail-idézetek, aláírások eltávolítása), kisbetűsítés, tokenizálás, stopszavak
szűrése, vektorizálás: **Bag-of-Words (CountVectorizer)** vs. **TF-IDF**, n-gramok (1–2).

### 3.3 Modellek (összehasonlítás)
- Multinomial Naive Bayes (alapmodell)
- Logisztikus regresszió
- Lineáris SVM (LinearSVC)
- Random Forest
- k-legközelebbi szomszéd (kNN, koszinusz-távolság)

### 3.4 Tanítás és tesztelés
- Rétegzett train/test felosztás (80/20), rögzített `random_state`
- 5-szörös keresztvalidáció a modellek összehasonlítására
- `GridSearchCV` hiperparaméter-hangolás a legjobb 1–2 modellre

### 3.5 Teljesítménymutatók
Accuracy, precision, recall, **makro F1**, confusion matrix, osztályonkénti riport, tanítási idő.
Klaszterezésnél: silhouette-érték, Adjusted Rand Index (a valódi címkékhez képest).

### 3.6 Eredmények értelmezése
Összehasonlító táblázat és ábrák a `reports/` mappában; a leginformatívabb szavak kategóriánként
(lineáris modell súlyai); hibásan osztályozott példák elemzése; mely kategóriák keverednek és miért.

## 4. Felhasznált programozási elemek (a tantárgy anyagából)

- **OOP:** absztrakt ősosztály a beolvasóknak (`abc.ABC`), öröklődés, `dataclass` a dokumentum-modellhez
- **Dekorátor:** beolvasók regisztrálása fájlkiterjesztés szerint (`@register_loader(".pdf")`)
- **Generátorok:** mappák lusta bejárása, nagy fájlok soronkénti feldolgozása
- **Kivételkezelés:** saját kivételosztályok (pl. sérült / nem támogatott fájl)
- **Reguláris kifejezések:** információkinyerés, keresés
- **Fájlkezelés, `pathlib`, `logging`, `argparse`, típusannotációk**
- **Adatszerkezetek:** szótárak, halmazok, `collections.Counter`, invertált index
- **numpy, pandas, matplotlib, scikit-learn** (Pipeline, vektorizálók, modellek, metrikák)
- **Egységtesztek:** `pytest`
- **Webes felület:** Streamlit

## 5. Könyvtárszerkezet

```
HaladoBeadDokOlvasas/
├── README.md                  # leírás, telepítés, használat, eredmények
├── PROJEKTTERV.md             # ez a dokumentum
├── requirements.txt           # szükséges csomagok
├── .gitignore
├── src/docproc/
│   ├── __init__.py
│   ├── config.py              # útvonalak, konstansok
│   ├── document.py            # Document dataclass
│   ├── exceptions.py          # saját kivételek
│   ├── loaders/               # base.py, txt_loader.py, csv_loader.py, pdf_loader.py, registry.py
│   ├── preprocessing.py       # tisztítás, tokenizálás, stopszavak, nyelvfelismerés
│   ├── statistics.py          # szövegstatisztikák
│   ├── visualization.py       # ábrák
│   ├── search.py              # invertált index, TF-IDF keresés
│   ├── extraction.py          # regex kinyerők, kulcsszavak
│   ├── classification.py      # tanítás, értékelés, modellmentés, predikció
│   ├── clustering.py          # K-Means, NMF témamodellezés
│   ├── pipeline.py            # teljes feldolgozási lánc egy dokumentumra / mappára
│   ├── report.py              # JSON / CSV / HTML export
│   └── cli.py                 # parancssori felület
├── app/streamlit_app.py       # webes felület
├── scripts/
│   ├── generate_samples.py    # demó dokumentumok generálása
│   ├── train.py               # modellek tanítása és összehasonlítása
│   └── cluster.py             # klaszterezési kísérlet
├── data/
│   ├── samples/               # demó PDF / TXT / CSV (verziókezelve)
│   └── raw/                   # letöltött adatok (gitignore)
├── models/                    # mentett modell (.joblib)
├── reports/
│   ├── figures/               # ábrák (verziókezelve)
│   └── results/               # metrikák táblázatai (CSV / JSON)
└── tests/                     # pytest tesztek
```

## 6. Fejlesztési ütemterv és commit-mérföldkövek

Minden mérföldkő egy önállóan működő, tesztelhető állapot, külön commit(ok)ban. A mérföldköveket
**külön alkalmakkal** érdemes feltölteni (push), hogy a GitHub-előzmény a fokozatos fejlődést mutassa.
A javasolt hetek a beadási határidőhöz igazíthatók.

| Alkalom | Mérföldkő | Tartalom | Javasolt commit üzenet |
|---|---|---|---|
| **1.** (46. hét) | M1 – Projektváz | repo, `.gitignore`, `requirements.txt`, csomagstruktúra, README-váz, projektterv | `Projektváz és projektterv` |
| | M2 – Beolvasók | `Document` modell, absztrakt beolvasó, TXT / CSV / PDF beolvasó, regisztráló dekorátor, mappa-bejáró generátor, tesztek, demó fájlok generálása | `Dokumentumbeolvasók (PDF, TXT, CSV)` |
| **2.** (47. hét) | M3 – Előfeldolgozás | tisztítás, tokenizálás, HU/EN stopszavak, nyelvfelismerés, tesztek | `Szöveg-előfeldolgozás és nyelvfelismerés` |
| | M4 – Statisztikák | szövegstatisztikák, szógyakoriság, olvashatóság, ábrák, CLI `stats` parancs | `Szövegstatisztikák és vizualizáció` |
| **3.** (47–48. hét) | M5 – Keresés | invertált index, logikai és kifejezés-keresés, regex, TF-IDF rangsor, kontextus-kiemelés, CLI `search` | `Kulcsszavas és TF-IDF keresés` |
| | M6 – Információkinyerés | regex kinyerők, kulcsszó-kinyerés, CLI `extract`, tesztek | `Információkinyerés (regex, kulcsszavak)` |
| **4.** (48. hét) | M7 – Adat + alapmodell | 20 Newsgroups betöltése, adatfeltárás (ábrák), TF-IDF + Naive Bayes alapmodell, metrikák, modellmentés | `ML: adatelőkészítés és alapmodell` |
| | M8 – Modell-összehasonlítás | 5 modell × 2 vektorizáló, keresztvalidáció, GridSearch, confusion matrix, eredménytáblák | `ML: modellek összehasonlítása és hangolása` |
| **5.** (49. hét) | M9 – Klaszterezés | K-Means, TruncatedSVD 2D ábra, NMF témák, silhouette, ARI | `ML: klaszterezés és témamodellezés` |
| | M10 – Pipeline + riport | teljes feldolgozási lánc, kötegelt mappa-feldolgozás, JSON / CSV / HTML riport, CLI `process` | `Feldolgozási lánc és riportgenerálás` |
| **6.** (50. hét) | M11 – Webes felület | Streamlit app: feltöltés, statisztika, keresés, kinyerés, kategória + valószínűségek, riport letöltése | `Streamlit webes felület` |
| | M12 – Véglegesítés | tesztek bővítése, refaktor, logolás, hibakezelés, README eredményekkel és ábrákkal, prezentációvázlat | `Dokumentáció és véglegesítés` |

Egy-egy mérföldkövön belül több kisebb commit is lehet (pl. „PDF beolvasó”, „Tesztek a beolvasókhoz”),
ez még jobban mutatja a folyamatos munkát.

## 7. Futtatás (tervezett)

```bash
pip install -r requirements.txt
python scripts/generate_samples.py          # demó dokumentumok
python scripts/train.py                     # modellek tanítása + összehasonlítás
python -m docproc.cli process data/samples  # mappa feldolgozása, riport
python -m docproc.cli search data/samples "szerződés AND határidő"
streamlit run app/streamlit_app.py          # webes felület
pytest                                      # tesztek
```

## 8. Prezentáció vázlata (a végén kidolgozandó)

1. Probléma és motiváció
2. A rendszer felépítése (architektúra-ábra)
3. Beolvasás, előfeldolgozás, keresés, információkinyerés – technikai megoldások
4. Gépi tanulás: adat, előkészítés, modellek, metrikák, összehasonlítás, értelmezés
5. Klaszterezés / témamodellezés eredményei
6. Élő demó (Streamlit + CLI)
7. Korlátok és továbbfejlesztési lehetőségek (OCR szkennelt PDF-ekhez, magyar nyelvű tanítóadat, transzformer alapú modellek)
