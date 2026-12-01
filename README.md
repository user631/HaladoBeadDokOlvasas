# DocProc – Automatikus dokumentumfeldolgozó rendszer

Python alapú rendszer PDF, TXT és CSV dokumentumok automatikus feldolgozására: beolvasás,
statisztikák, kulcsszavas keresés, információkinyerés, valamint gépi tanulással történő
kategorizálás és csoportosítás.

## Dokumentumok

| Dokumentum | Tartalom |
|------------|----------|
| [dokumentacio/DocProc_dokumentacio.docx](dokumentacio/DocProc_dokumentacio.docx) | a projekt dokumentációja (Word): felépítés, megoldások, gépi tanulás, tesztelés, képernyőképek, források |
| [dokumentacio/DocProc_bemutato.pptx](dokumentacio/DocProc_bemutato.pptx) | a bemutató diasora (PowerPoint), a diák jegyzeteiben a narrációval |
| [PROJEKTTERV.md](PROJEKTTERV.md) | a projekt terve és ütemezése |
| [AI_USAGE.md](AI_USAGE.md) | az MI-eszközök használatának dokumentációja |

## Gyors kipróbálás

```bash
pip install -r requirements.txt
python scripts/train.py
streamlit run app/streamlit_app.py
```

A böngészőben megnyíló felületen a minta dokumentumok azonnal elemezhetők, vagy saját PDF, TXT és CSV fájlok tölthetők fel.

## Architektúra

```mermaid
flowchart LR
    F[PDF / TXT / CSV fájlok] --> L[loaders: beolvasók]
    L --> D[Document]
    D --> P[preprocessing: tisztítás, tokenizálás, nyelv]
    P --> S[statistics: statisztikák]
    P --> X[extraction: adatkinyerés, kulcsszavak]
    P --> I[search: invertált index, BM25]
    P --> C[classification: kategorizálás]
    P --> K[clustering: K-Means, NMF]
    S & X & C & K --> R[pipeline: CorpusReport]
    R --> E[report: JSON / CSV / HTML]
    R --> U[Streamlit felület]
    I --> U
    R --> CLI[parancssori felület]
```

A rendszer rétegei egymásra épülnek: a **beolvasók** egységes `Document` objektumot állítanak elő, erre épül az
**előfeldolgozás**, és erre az elemző modulok (statisztika, kinyerés, keresés, gépi tanulás). A **feldolgozási lánc**
(`DocumentPipeline`) összefogja a modulokat, az eredményt pedig a **riport**, a **parancssori felület** és a
**webes felület** jeleníti meg.

## Állapot

- [x] Projektváz
- [x] Dokumentumbeolvasók (PDF, TXT, CSV)
- [x] Szöveg-előfeldolgozás
- [x] Szövegstatisztikák
- [x] Keresés
- [x] Információkinyerés
- [x] Gépi tanulás: osztályozás
- [x] Gépi tanulás: klaszterezés
- [x] Feldolgozási lánc és riport
- [x] Webes felület

## Telepítés

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

## Használat

Demó dokumentumok generálása a `data/samples` mappába:

```bash
python scripts/generate_samples.py
```

Dokumentumok beolvasása és összesítő megjelenítése (egy fájl vagy egy teljes mappa):

```bash
python -m docproc.cli load data/samples
python -m docproc.cli load data/samples/szamla_2026_0142.pdf --preview 300
```

Szövegstatisztikák és ábrák (a PNG-k a `reports/figures` mappába kerülnek):

```bash
python -m docproc.cli stats data/samples
python -m docproc.cli stats data/samples --plot --prefix minta --top 15
python -m docproc.cli stats data/samples/berleti_szerzodes.pdf --stem --json
```

Keresés (logikai operátorok, kifejezés, előtag, reguláris kifejezés) és kulcsszavak számlálása:

```bash
python -m docproc.cli search data/samples "szerződés AND (bérleti OR ajánlat) NOT számla"
python -m docproc.cli search data/samples "\"bérleti díj\" VAGY webáruház" --ranking tfidf
python -m docproc.cli search data/samples "szerz*"
python -m docproc.cli search data/samples "\d{8}-\d-\d{2}" --regex
python -m docproc.cli count data/samples "bérleti díj" számla webáruház
```

Információkinyerés (a táblázat a `reports/results` mappába kerül):

```bash
python -m docproc.cli extract data/samples --csv reports/results/minta_kinyert_adatok.csv
python -m docproc.cli extract data/samples/szamla_2026_0142.pdf --kinds iban,tax_number,amount --json
```

Gépi tanulás: a modellek tanítása, összehasonlítása és a végső modell mentése (kb. 2-3 perc, első futáskor
letölti a 20 Newsgroups adathalmazt a `data/raw` mappába), majd dokumentumok kategorizálása:

```bash
python scripts/train.py
python scripts/train.py --quick
python scripts/train.py --data-dir sajat_dokumentumok --language hu
python -m docproc.cli classify data/demo_en
```

Felügyelet nélküli csoportosítás (K-Means, NMF) a 20 Newsgroups adathalmazon, illetve tetszőleges mappán:

```bash
python scripts/cluster.py
python -m docproc.cli cluster data/samples
```

Teljes feldolgozás egy lépésben: beolvasás, statisztika, információkinyerés, kulcsszavak, kategorizálás, csoportosítás,
majd riport JSON, CSV és HTML formátumban (alapértelmezés szerint az `output/<mappa neve>` mappába):

```bash
python -m docproc.cli process data/samples
python -m docproc.cli process data/demo_en --output output/angol --formats html,json
```

Webes felület (Streamlit):

```bash
streamlit run app/streamlit_app.py
```

Tesztek futtatása:

```bash
pytest
pytest tests/test_search.py -v
```

## Könyvtárszerkezet

```
src/docproc/          a rendszer forráskódja
  document.py         egységes dokumentum-modell
  exceptions.py       saját kivételosztályok
  loaders/            formátumonkénti beolvasók (TXT, CSV, PDF) és regisztráló
  preprocessing.py    tisztítás, tokenizálás, mondatokra bontás, nyelvfelismerés, szótövezés
  statistics.py       szöveg- és gyűjteményszintű statisztikák
  visualization.py    ábrák (matplotlib)
  search.py           invertált index, lekérdezés-értelmező, BM25 / TF-IDF rangsorolás, regex keresés
  extraction.py       reguláris kifejezéses adatkinyerés és TF-IDF kulcsszavak
  datasets.py         adathalmazok betöltése és tisztítása (20 Newsgroups, saját mappa)
  classification.py   scikit-learn pipeline-ok, kiértékelés, összehasonlítás, hangolás, modellmentés
  clustering.py       K-Means klaszterezés, NMF témamodellezés, klaszterszám-választás, kiértékelés
  pipeline.py         teljes feldolgozási lánc dokumentumokra és gyűjteményekre
  report.py           riportok exportálása (JSON, CSV, HTML)
  resources/          magyar és angol stopszólisták
  cli.py              parancssori felület
app/streamlit_app.py  webes felület (Streamlit)
.streamlit/           a webes felület beállításai (téma)
scripts/              segédszkriptek (demó adatok generálása, modelltanítás, klaszterezési kísérlet)
data/samples/         demó dokumentumok
data/demo_en/         angol nyelvű demó szövegek a kategorizáláshoz
models/               a betanított modell (nincs verziókezelve, a train.py állítja elő)
reports/figures/      generált ábrák
reports/results/      generált eredménytáblák
reports/minta_riport/ a demó dokumentumokból készült minta riport (JSON, CSV, HTML)
tests/                pytest tesztek
dokumentacio/         a projekt dokumentációja (Word) és a bemutató diasora (PowerPoint)
```

## Szöveg-előfeldolgozás

- **Tisztítás:** Unicode-normalizálás, URL-ek és e-mail-címek eltávolítása, kisbetűsítés, opcionális ékezetmentesítés.
- **Tokenizálás:** reguláris kifejezéssel, a kötőjeles szavak (pl. `e-mail`, `átadás-átvétel`) egyben maradnak.
- **Mondatokra bontás:** figyelembe veszi a magyar rövidítéseket (`Kft.`, `Bt.`, `pl.`, `dr.`), a dátumokban és sorszámokban
  szereplő pontot (`2026. december 1.`), a felsorolásokat, a címsorokat és a PDF-ekben eltört sorokat.
- **Nyelvfelismerés:** stopszavak aránya alapján (magyar / angol / ismeretlen), a magyarban egyedi `ő`, `ű` betűk figyelembevételével.
- **Szótövezés:** egyszerű, szabályalapú toldalékleválasztás magyarra (pl. `számlákat → számla`) és angolra (`categories → category`).

## Szövegstatisztikák

| Mutató | Jelentés |
|--------|----------|
| szavak, egyedi szavak, mondatok, bekezdések | alapvető terjedelmi adatok |
| átlagos szó- és mondathossz | a szöveg tömörsége |
| lexikai diverzitás | egyedi szavak / összes szó (type-token ratio) |
| LIX index | szavak/mondatok + 100 × hosszú szavak aránya (7+ betű); nyelvfüggetlen olvashatósági mutató |
| leggyakoribb tartalmas szavak | stopszavak nélküli szógyakoriság |
| numerikus oszlopok leírása | CSV-fájloknál a számoszlopok statisztikái (átlag, szórás, kvartilisek) |

A magyar szövegek LIX értéke a toldalékoló nyelvtan miatt (hosszabb szóalakok) általában magasabb, mint az azonos nehézségű
angol szövegeké, ezért az értékeket elsősorban egymáshoz viszonyítva érdemes értelmezni.

![Leggyakoribb szavak](reports/figures/minta_gyakori_szavak.png)
![Olvashatóság](reports/figures/minta_olvashatosag.png)

## Támogatott formátumok

| Formátum | Beolvasó | Megjegyzés |
|----------|----------|------------|
| `.txt`   | `TxtLoader` | automatikus kódolásfelismerés (UTF-8, UTF-8 BOM, Windows-1250, Latin-2) |
| `.csv`   | `CsvLoader` | elválasztó automatikus felismerése, a táblázat `pandas.DataFrame`-ként is elérhető |
| `.pdf`   | `PdfLoader` | oldalankénti szövegkinyerés, metaadatok (cím, szerző, oldalszám) |

## Keresés

A dokumentumokból **invertált index** készül: minden normalizált szóhoz (kisbetűsítés, szótövezés, ékezetmentesítés)
eltároljuk, mely dokumentumokban és milyen pozíciókon fordul elő. A pozíciók teszik lehetővé a kifejezéskeresést
és a találatok környezetének kiemelését.

| Szintaxis | Jelentés |
|-----------|----------|
| `szerződés bérleti` | mindkét szó szerepel (alapértelmezett ÉS kapcsolat) |
| `a AND b`, `a ÉS b` | logikai ÉS |
| `a OR b`, `a VAGY b` | logikai VAGY |
| `NOT a`, `NEM a` | tagadás |
| `( ... )` | csoportosítás |
| `"bérleti díj"` | pontos kifejezés (egymást követő szavak) |
| `szerz*` | előtagra illeszkedés |

A lekérdezést egy rekurzív alászálló értelmező szintaxisfává alakítja (precedencia: `NOT` > `AND` > `OR`), a találatokat
pedig **BM25** (alapértelmezett) vagy **TF-IDF** pontszám szerint rangsorolja a program. A `--regex` kapcsolóval tetszőleges
reguláris kifejezés kereshető, sorszámmal és kontextussal.

## Információkinyerés

| Adattípus | Példa | Ellenőrzés |
|-----------|-------|------------|
| e-mail, webcím | `info@example.com`, `https://example.com` | – |
| telefonszám | `+36 30 123 4567`, `06-1-234-5678` | egységes `+36` formátumra alakítva |
| dátum | `2026.10.15.`, `2026. december 1.`, `2026-10-29` | érvényes naptári dátum, ISO formátumra alakítva |
| pénzösszeg | `425 000 Ft`, `1 250,50 EUR` | pénznem egységesítve (HUF, EUR, USD) |
| százalék | `27%` | – |
| IBAN | `HU42 1177 3016 1111 1018 0000 0000` | mod-97 ellenőrzőösszeg |
| belföldi bankszámlaszám | `11773016-11111018` | 9-7-3-1 súlyozású ellenőrző számjegy |
| adószám | `12345678-2-43` | áfakód (1–5) és megyekód ellenőrzése |
| postacím | `1117 Budapest, Kőrösi utca 12` | – |
| cégnév | `Napfény Irodaszer Kft.` | cégforma alapján (Kft., Bt., Zrt., ...) |
| mezők | `Fizetési határidő: 2026.10.29.` | „kulcs: érték” párok |

A **kulcsszavak** TF-IDF súlyozással készülnek: egy szó annál fontosabb egy dokumentumban, minél gyakoribb benne és minél
kevesebb másik dokumentumban fordul elő. A legalább kétszer előforduló szópárok (pl. `bérleti díj`) is kulcsszóvá válhatnak.

## Gépi tanulás: dokumentumok kategorizálása

### Probléma és adatforrás

A cél a dokumentumok automatikus besorolása témakör szerint. Tanítóadatként a nyilvános, címkézett
**20 Newsgroups** adathalmaz 6 jól elkülönülő kategóriáját használjuk (a scikit-learn `fetch_20newsgroups`
függvénye tölti le, így a kísérlet bárhol reprodukálható):

| Eredeti csoport | Kategória |
|-----------------|-----------|
| comp.graphics | technológia |
| rec.autos | autók |
| rec.sport.hockey | sport |
| sci.med | orvostudomány |
| soc.religion.christian | vallás |
| talk.politics.misc | politika |

A `--data-dir` kapcsolóval a teljes kísérlet saját, akár magyar nyelvű dokumentumokon is lefuttatható
(az almappák neve a kategória).

### Adatok előkészítése

- a levélfejlécek, aláírások és idézett válaszok eltávolítása (`remove=("headers", "footers", "quotes")`), így a modell
  nem a feladó címéből vagy a csoport nevéből „csal”;
- e-mail-címek, URL-ek, idézőjelek (`>`) és díszítő karaktersorok törlése;
- az 50 karakternél rövidebb és a duplikált szövegek kiszűrése (5724 → **5409** dokumentum);
- rétegzett 80/20 felosztás: **4327** tanító- és **1082** tesztdokumentum, rögzített `random_state` mellett.

![Osztályeloszlás](reports/figures/ml_osztalyeloszlas.png)
![Dokumentumhosszok](reports/figures/ml_dokumentumhossz.png)

### Modellek és tanítás

A szövegből két vektorizálóval készül jellemzővektor: **Bag-of-Words** (szógyakoriság) és **TF-IDF**
(szublineáris tf súlyozással), angol stopszavak nélkül, a legalább 2 dokumentumban előforduló szavakkal.
Öt osztályozót hasonlítunk össze, mindegyiket egy scikit-learn `Pipeline`-ban:

- Multinomial Naive Bayes (alapmodell)
- Logisztikus regresszió
- Lineáris SVM
- Random Forest
- k-legközelebbi szomszéd (koszinusz-távolság)

Lépések: (1) alapmodell, (2) 5 modell × 2 vektorizáló 5-szörös rétegzett keresztvalidációval a tanítóhalmazon,
(3) a két legjobb modell hiperparaméter-hangolása `GridSearchCV`-vel (szó-n-gramok, regularizáció),
(4) a legjobb modell valószínűség-kalibrálása (`CalibratedClassifierCV`), (5) egyszeri kiértékelés a félretett teszthalmazon.

### Eredmények

| Modell | Vektorizáló | CV makro F1 (átlag ± szórás) | Teszt makro F1 |
|--------|-------------|------------------------------|----------------|
| Lineáris SVM | TF-IDF | 0,909 ± 0,012 | 0,925 |
| Logisztikus regresszió | TF-IDF | 0,908 ± 0,007 | 0,917 |
| Naive Bayes | Bag-of-Words | 0,907 ± 0,004 | 0,912 |
| k-legközelebbi szomszéd | TF-IDF | 0,901 ± 0,006 | 0,919 |
| Random Forest | TF-IDF | 0,840 ± 0,015 | 0,839 |

![Modellek összehasonlítása](reports/figures/ml_modell_osszehasonlitas.png)

A hangolás után a **lineáris SVM** (TF-IDF, egy- és kétszavas kifejezések, C = 0,3) lett a végső modell:

| Mutató | Alapmodell (TF-IDF + Naive Bayes) | Végső modell (hangolt lineáris SVM) |
|--------|-----------------------------------|-------------------------------------|
| pontosság (accuracy) | 0,908 | **0,928** |
| makro precision | – | **0,928** |
| makro recall | – | **0,925** |
| makro F1 | 0,904 | **0,926** |

![Tévesztési mátrix](reports/figures/ml_confusion_matrix.png)
![Legjellemzőbb szavak](reports/figures/ml_legjellemzobb_szavak.png)

A részletes táblázatok a `reports/results` mappában vannak (`modell_osszehasonlitas.csv`, `hangolas_*.csv`,
`teszthalmaz_eredmenyek.csv`, `vegso_modell_riport.csv`, `legjellemzobb_szavak.csv`, `hibas_besorolasok.csv`).

### Értelmezés

- **A TF-IDF szinte minden modellnél jobb a nyers szógyakoriságnál**, mert visszaszorítja a minden témában gyakori
  szavakat. Kivétel a Naive Bayes, amelynek valószínűségi modellje eleve darabszámokra épül.
- **A lineáris modellek (SVM, logisztikus regresszió) a legjobbak**: a szöveges adat nagyon sok dimenziós és ritka,
  ilyenkor a kategóriák jól elválaszthatók egy-egy hipersíkkal. A Random Forest ebben a térben gyengébb és lassabb
  (≈ 12 mp tanítás a többi modell ≈ 1 mp-ével szemben).
- **A kétszavas kifejezések** bevonása és az erősebb regularizáció (C = 0,3) kb. 0,5 százalékponttal javított a
  keresztvalidált F1-en.
- **A legnehezebb kategória a politika** (recall 0,83): a tévesztési mátrix szerint a hibák főleg a vallás (9) és az
  orvostudomány (8) felé mennek. A `hibas_besorolasok.csv` alapján a tévesztések egy része tartalmilag valóban átfedő
  (vallási témájú hozzászólás a politikai csoportban), más része nagyon rövid vagy témától eltérő üzenet
  (pl. „I agree with you.”), amelyet ember sem tudna biztosan besorolni.
- **A legjellemzőbb szavak többsége szakmailag értelmes** (car, engine; doctor, disease; hockey, team), de látszanak az
  adathalmaz sajátosságai is: az orvostudományban az „msg” (nátrium-glutamát, egy hosszú vitaszál témája) és a
  „photography” (egy Kirlian-fotográfiáról szóló vitaszál) is a fontos szavak között van. Ez jó példa arra, hogy a modell
  az egyes vitaszálak témáit is megtanulja, ami más forrású dokumentumokra nem feltétlenül általánosítható.
- **Korlát:** a modell angol nyelvű szövegeken tanult, magyar dokumentumokra nem alkalmazható; a `classify` parancs
  ilyenkor figyelmeztet. Magyar kategorizáláshoz saját címkézett adat kell (`--data-dir`).

## Gépi tanulás: felügyelet nélküli csoportosítás

Ha nincsenek címkék, a dokumentumokat a tartalmuk alapján csoportosítjuk. A `scripts/cluster.py` ugyanazon a
20 Newsgroups adathalmazon futtatja a módszereket, a valós kategóriákat **csak a kiértékeléshez** használja.

**Módszer:** TF-IDF vektorok → LSA (TruncatedSVD, 100 dimenzió, normalizálás) → **K-Means**; mellette
**NMF** (nemnegatív mátrixfaktorizáció) témamodell közvetlenül a TF-IDF mátrixon. A klaszterszámot a könyökmódszerrel
(inercia) és a sziluett-értékkel vizsgáljuk k = 2..10 között.

![Klaszterszám](reports/figures/ml_klaszter_k_valasztas.png)

| Módszer | k | Sziluett | ARI | NMI | Homogenitás | Teljesség |
|---------|---|----------|-----|-----|-------------|-----------|
| K-Means (a kategóriák száma) | 6 | 0,085 | 0,526 | 0,630 | 0,620 | 0,642 |
| K-Means (legjobb sziluett) | 9 | 0,094 | 0,479 | 0,597 | 0,642 | 0,557 |
| NMF témamodell | 6 | 0,088 | 0,549 | 0,610 | 0,581 | 0,642 |

*ARI: Adjusted Rand Index (1 = tökéletes egyezés a kategóriákkal, 0 = véletlen), NMI: normalizált kölcsönös információ.*

![Klaszterek és kategóriák](reports/figures/ml_klaszter_kontingencia.png)
![Klaszterek két dimenzióban](reports/figures/ml_klaszterek_2d.png)
![NMF témák](reports/figures/ml_nmf_temak.png)

**Értelmezés**

- A K-Means címkék nélkül is **öt kategóriát szinte tisztán megtalál**: sport (100%), autók (99%), vallás (98%),
  orvostudomány (95%) és technológia (78%) – a klaszterek legfontosabb szavai (game, team, hockey; car, engine;
  god, jesus; graphics, file) önmagukban is megnevezik a témát.
- A **politika nem alkot külön klasztert**: helyette egy „általános vita” klaszter jön létre (people, don, just, think),
  amelybe a politikai hozzászólások 44%-a mellett minden más témából is kerülnek viták. A politikai szövegek szókincse
  kevésbé egyedi, mint például a hokié.
- Az orvostudományi klaszter legfontosabb szavai (gordon, banks, skepticism, chastity) **egyetlen gyakori hozzászóló
  aláírásából** származnak („Gordon Banks … Skepticism is the chastity of the intellect…”), amely 73 dokumentumban szerepel.
  A klaszterezés így a tisztítás után megmaradt adathibát is láthatóvá teszi.
- A sziluett-érték alacsony (0,08–0,09), ami szövegeknél megszokott: a dokumentumok sok közös szót használnak, a csoportok
  nem különülnek el élesen. A legjobb sziluett k = 9-nél van, de ez rosszabbul egyezik a valós kategóriákkal (ARI 0,48),
  mert több kisebb altémára bontja a szöveget. A **felügyelt modell (F1 = 0,93) messze jobb**, ami mutatja a címkézett
  tanítóadat értékét.
- Az NMF hasonló minőségű (ARI 0,55), és a témák szólistái közvetlenül értelmezhetők.

## Feldolgozási lánc és riport

A `DocumentPipeline` osztály egy lépésben végigviszi a mappa összes dokumentumát a teljes folyamaton:

1. beolvasás (a hibás fájlok listába kerülnek, a feldolgozás nem áll le),
2. szövegstatisztika és nyelvfelismerés,
3. információkinyerés és TF-IDF kulcsszavak (a gyűjtemény egészéhez viszonyítva),
4. kategorizálás a betanított modellel – csak akkor, ha a dokumentum nyelve egyezik a modell tanítási nyelvével,
5. csoportosítás K-Means-szel (legalább 4 dokumentum esetén, automatikus klaszterszámmal).

Az eredmény háromféle formában menthető: **JSON** (minden adat, gépi feldolgozáshoz), **CSV** (dokumentumonkénti
összesítő és a kinyert adatok táblázata) és **HTML** (önálló, beágyazott ábrákat tartalmazó riport, amely böngészőben
megnyitható). A demó dokumentumokból készült riport a `reports/minta_riport` mappában található.

## Webes felület

A `streamlit run app/streamlit_app.py` paranccsal induló felület a teljes rendszert elérhetővé teszi a böngészőből.
A bal oldali sávban választható a dokumentumok forrása (saját fájlok feltöltése vagy a minta gyűjtemények), és
ki-be kapcsolható a kategorizálás és a csoportosítás.

| Fül | Tartalom |
|-----|----------|
| Áttekintés | összesítő mutatók, dokumentumonkénti táblázat, gyakori szavak, terjedelem és olvashatóság ábrái |
| Dokumentum | egy dokumentum statisztikái, kategóriája, kulcsszavai, kinyert adatai, CSV esetén a táblázat és leírása |
| Keresés | logikai és kifejezéskeresés BM25 vagy TF-IDF rangsorral, reguláris kifejezés, kiemelt találatok, kulcsszószámlálás |
| Kinyert adatok | az összes kinyert adat szűrhető táblázata, CSV letöltés |
| Csoportosítás | K-Means automatikus vagy kézi klaszterszámmal, klaszterenkénti kulcsszavak és ábrák |
| Kategorizálás | a modell adatai és teljesítménye, tetszőleges szöveg besorolása valószínűségekkel |
| Riport | a teljes riport letöltése HTML, JSON és CSV formátumban |

## Tesztelés

A projekt **236 automatikus tesztet** tartalmaz (`pytest`), amelyek minden modult lefednek: a beolvasókat
(kódolások, sérült és üres fájlok), az előfeldolgozást (mondathatárok, rövidítések, szótövezés), a statisztikákat,
a lekérdezés-értelmezőt és a rangsorolást, a reguláris kifejezéses kinyerőket és ellenőrzőösszegeket, a gépi tanulási
modulokat (szintetikus adathalmazon, így letöltés nélkül futnak), a feldolgozási láncot és a riportokat, a parancssori
felületet és a webes felületet (Streamlit `AppTest`).
