# Az MI-eszközök használata

## Használt eszköz

| Eszköz | Felhasználás módja |
|---|---|
| **Claude** (Anthropic), a Claude Code fejlesztői környezetben, a Claude asztali alkalmazáson keresztül | a projekt tervezése, a kód és a tesztek megírása, hibakeresés, magyarázatok terén történő segítség|

Más generatív MI-eszközt (ChatGPT, Copilot, Gemini stb.) nem használtam.

## Mire használtam

A projektet MI-támogatással készítettem: a Claude írta a kód és a tesztek egy részét, én adtam meg a témát,
a követelményeket és a kereteket.

| Feladat | Mit adott az MI | Mit csináltam én |
|---|---|---|
| Projektterv | a [PROJEKTTERV.md](PROJEKTTERV.md): funkciók, ML-terv, könyvtárszerkezet, 12 mérföldkő commitnevekkel | a feladatkiírás és a 21. téma kiválasztása, az ütemezés jóváhagyása |
| Projektváz, `.gitignore`, `requirements.txt` | a kezdeti fájlok és a csomagstruktúra | a GitHub-repó létrehozása és minden commit, push saját kézzel |
| Beolvasók, előfeldolgozás, statisztika (M2–M4) | `loaders/`, `preprocessing.py` | futtatás, a minta dokumentumok és ábrák átnézése, `statistics.py`, `visualization.py` és tesztjeik |
| Keresés és információkinyerés (M5–M6) | `search.py` (invertált index, lekérdezés-értelmező, BM25) | parancssori kipróbálás a minta fájlokon, `extraction.py` (regexek, IBAN- és bankszámla-ellenőrzés) |
| Gépi tanulás (M7–M9) | `datasets.py`, `classification.py`, `clustering.py` | `scripts/train.py`, `scripts/cluster.py`, a tanítás lefuttatása, az eredménytáblák és ábrák átnézése |
| Feldolgozási lánc, riport, felületek (M10–M11) | `pipeline.py`, `report.py` | `cli.py`, Streamlit-alkalmazás, a webes felület és a riport kipróbálása böngészőben |
| Fejlesztői környezet | segítség az IntelliJ-futtatási konfiguráció beállításához és egy commitolási hiba megoldásához | a hibák jelzése, a javítás kipróbálása |
| Továbbfejlesztési ötletek | egy nyilvános OCR-projekt átnézése és ötletek a DocProc bővítésére | annak eldöntése, mi fér bele a projektbe |
| Megértés, felkészülés a védésre | összefoglaló a projektről, a generált kódok magyarázása | a magyarázatok átolvasása, kérdések a kódról |
| Dokumentáció és bemutató | README-szakaszok, Word-dokumentáció és PPT bemutató vázolása | a dokumentáció és a bemutatók elkészítése |
