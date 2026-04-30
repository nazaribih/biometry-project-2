// Report: Sprawozdanie z Projektu 2 – Rozpoznawanie teczowki
// Font: Arial 13pt | Page: A4 | Style: simple, clean

const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell,
  AlignmentType, WidthType, BorderStyle, ShadingType, HeadingLevel,
  PageNumber, Header, Footer, LevelFormat, TabStopType, TabStopPosition,
  PositionalTab, PositionalTabAlignment, PositionalTabRelativeTo, PositionalTabLeader,
  PageBreak, VerticalAlign,
} = require('docx');
const fs = require('fs');

// ── constants ────────────────────────────────────────────────────────────────
const PT   = sz => sz * 2;          // half-points
const DXA  = cm => Math.round(cm / 2.54 * 1440);

const FONT   = "Arial";
const SZ     = PT(13);              // 13 pt body
const SZ_H1  = PT(13);             // headings same size, just bold
const SZ_H2  = PT(13);
const MARGIN = DXA(2.5);           // 2.5 cm all sides
const PAGE_W = 11906;
const PAGE_H = 16838;
const CONTENT_W = PAGE_W - 2 * MARGIN;  // ~9072 DXA

const SPACING = { line: 360, lineRule: "auto", after: 160 };  // 1.5 line spacing
const SPACING_TIGHT = { line: 276, lineRule: "auto", after: 80 };

// ── helpers ──────────────────────────────────────────────────────────────────
const run = (text, opts = {}) =>
  new TextRun({ text, font: FONT, size: SZ, ...opts });

const bold = text => run(text, { bold: true });
const italic = text => run(text, { italics: true });
const runSub = (text) => new TextRun({ text, font: FONT, size: PT(9), subScript: true });
const runSup = (text) => new TextRun({ text, font: FONT, size: PT(9), superScript: true });

const para = (children, opts = {}) =>
  new Paragraph({
    spacing: SPACING,
    children: Array.isArray(children) ? children : [run(children)],
    ...opts,
  });

const paraC = (children, opts = {}) =>
  para(children, { alignment: AlignmentType.CENTER, ...opts });

const blank = (n = 1) =>
  Array.from({ length: n }, () =>
    new Paragraph({ spacing: { after: 0, line: 240 }, children: [] }));

const pageBreak = () =>
  new Paragraph({ children: [new PageBreak()] });

const h1 = (text, num) =>
  new Paragraph({
    spacing: { before: 320, after: 160, line: 360, lineRule: "auto" },
    children: [bold(`${num}. ${text}`)],
  });

const h2 = (text, num) =>
  new Paragraph({
    spacing: { before: 240, after: 120, line: 360, lineRule: "auto" },
    children: [bold(`${num} ${text}`)],
  });

// ── table helper ─────────────────────────────────────────────────────────────
const border = { style: BorderStyle.SINGLE, size: 1, color: "CCCCCC" };
const borders = { top: border, bottom: border, left: border, right: border };
const cell = (text, w, { header = false, right = false } = {}) =>
  new TableCell({
    borders,
    width: { size: w, type: WidthType.DXA },
    shading: header
      ? { fill: "E8E8E8", type: ShadingType.CLEAR }
      : { fill: "FFFFFF", type: ShadingType.CLEAR },
    margins: { top: 80, bottom: 80, left: 120, right: 120 },
    children: [
      new Paragraph({
        spacing: SPACING_TIGHT,
        alignment: right ? AlignmentType.RIGHT : AlignmentType.LEFT,
        children: [new TextRun({ text, font: FONT, size: PT(12), bold: header })],
      }),
    ],
  });

const tableRow = (cols, widths, opts = {}) =>
  new TableRow({
    children: cols.map((c, i) => cell(c, widths[i], opts)),
  });

// ── TOC entry ─────────────────────────────────────────────────────────────────
const tocEntry = (label, page) =>
  new Paragraph({
    spacing: { line: 300, after: 60 },
    tabStops: [{ type: TabStopType.RIGHT, position: CONTENT_W, leader: TabStopType.DOT }],
    children: [
      new TextRun({ text: label, font: FONT, size: SZ }),
      new TextRun({ text: "\t" + page, font: FONT, size: SZ }),
    ],
  });

// ─────────────────────────────────────────────────────────────────────────────
// DOCUMENT CONTENT
// ─────────────────────────────────────────────────────────────────────────────

const children = [

  // ── TITLE PAGE ─────────────────────────────────────────────────────────────
  ...blank(2),
  paraC([bold("Politechnika Warszawska")]),
  paraC([run("Wydział Matematyki i Nauk Informacyjnych")]),
  paraC([run("Biometria")]),
  ...blank(4),
  paraC([bold("SPRAWOZDANIE Z PROJEKTU 2")], { spacing: { line: 360, after: 120 } }),
  paraC([run("Projekt i implementacja systemu rozpoznawania człowieka")]),
  paraC([run("na podstawie obrazu tęczówki")]),
  ...blank(8),
  paraC([run("Autor: Nazarii Bihniak")]),
  paraC([run("Data: 30 kwietnia 2026 r.")]),

  // ── TABLE OF CONTENTS ──────────────────────────────────────────────────────
  pageBreak(),
  para([bold("Spis treści")], { spacing: { before: 0, after: 240, line: 360 } }),
  tocEntry("1. Wstęp", "3"),
  tocEntry("2. Interfejs użytkownika i architektura aplikacji", "3"),
  tocEntry("3. Segmentacja tęczówki", "4"),
  tocEntry("4. Generowanie kodu tęczówki – algorytm Daugmana", "5"),
  tocEntry("5. Porównywanie tęczówek – odległość Hamminga", "6"),
  tocEntry("6. Ocena skuteczności na zbiorze MMU Iris Database", "7"),
  tocEntry("7. Wnioski", "8"),

  // ── 1. WSTEP ───────────────────────────────────────────────────────────────
  pageBreak(),
  h1("Wstęp", "1"),

  h2("Cel projektu", "1.1."),
  para([
    run("Projekt polegał na napisaniu aplikacji webowej do biometrycznego rozpoznawania osób na podstawie zdjęć tęczówki oka. Zaimplementowano dwa etapy: segmentację tęczówki (na ocenę 4.0) oraz algorytm Daugmana z porównywaniem kodów tęczówek i oceną skuteczności na zbiorze danych MMU Iris Database (na ocenę 5.0)."),
  ]),

  h2("Środowisko programistyczne i wykorzystane biblioteki", "1.2."),
  para([
    run("Aplikacja napisana jest w Pythonie. Jako interfejs sieciowy użyto Flaska, który pozwala zbudować aplikację webową bez potrzeby instalowania oddzielnego programu okienkowego. Przetwarzanie obrazów opiera się na następujących bibliotekach:"),
  ]),
  para([run("NumPy – macierzowe operacje na obrazach i wektoryzacja obliczeń;")],
    { numbering: { reference: "bullets", level: 0 } }),
  para([run("OpenCV (cv2) – binaryzacja, operacje morfologiczne, praca z konturami;")],
    { numbering: { reference: "bullets", level: 0 } }),
  para([run("SciPy – wypełnianie dziur w maskach binarnych, etykietowanie składowych spójnych;")],
    { numbering: { reference: "bullets", level: 0 } }),
  para([run("Pillow (PIL) – wczytywanie plików BMP, JPG i PNG;")],
    { numbering: { reference: "bullets", level: 0 } }),
  para([run("Matplotlib – wykresy w notebooku ewaluacyjnym.")],
    { numbering: { reference: "bullets", level: 0 } }),

  // ── 2. INTERFEJS ───────────────────────────────────────────────────────────
  h1("Interfejs użytkownika i architektura aplikacji", "2"),
  para([
    run("Kod podzielono na dwa pliki: "),
    italic("iris_processor.py"),
    run(" zawiera całą logikę algorytmiczną, a "),
    italic("app.py"),
    run(" obsługuje żądania HTTP i odsyła wyniki w formacie JSON. Interfejs webowy ("),
    italic("index.html"),
    run(") działa bez żadnego zewnętrznego frameworku JavaScript."),
  ]),
  para([run("Strona ma dwie zakładki:")]),
  para([bold("Segmentacja"), run(" – po wczytaniu zdjęcia oka wyświetlane są kolejne etapy przetwarzania: oryginalny obraz, obraz z zaznaczonymi okręgami granic, maski binarne źrenicy i tęczówki, rozwinięcie pierścienia do prostokąta oraz wizualizacja 2048-bitowego kodu tęczówki jako paska czarno-białych pikseli.")],
    { numbering: { reference: "bullets", level: 0 } }),
  para([bold("Porównanie"), run(" – dwa wczytane obrazy są przetwarzane niezależnie, a wynik porównania – odległość Hamminga – wyświetlany jest z werdyktem MATCH lub NO MATCH oraz paskiem pokazującym wartość na tle progu decyzyjnego.")],
    { numbering: { reference: "bullets", level: 0 } }),
  para([
    run("Parametry algorytmu – "),
    italic("X"),
    runSub("I"),
    run(", "),
    italic("X"),
    runSub("P"),
    run(", częstotliwość Gabora i próg decyzyjny – regulowane są suwakami w panelu bocznym. Przetwarzanie uruchamiane jest przyciskiem, a wyniki zwracane asynchronicznie (fetch API)."),
  ]),

  // ── 3. SEGMENTACJA ─────────────────────────────────────────────────────────
  h1("Segmentacja tęczówki", "3"),

  h2("Konwersja do skali szarości i binaryzacja", "3.1."),
  para([
    run("Obraz RGB zamieniany jest na skalę szarości. Wyznaczana jest średnia jasność całego obrazu:"),
  ]),
  para([
    run("P = (1 / h·w) × Σ A(i, j)"),
  ], { alignment: AlignmentType.CENTER, spacing: { line: 360, before: 120, after: 120 } }),
  para([
    run("Na tej podstawie wyznaczane są dwa progi binaryzacji – osobno dla źrenicy i dla tęczówki, zgodnie ze wzorami podanymi w specyfikacji:"),
  ]),
  para([
    run("P"),
    runSub("P"),
    run(" = P / X"),
    runSub("P"),
    run("   (domyślnie X"),
    runSub("P"),
    run(" = 2,5)   i   P"),
    runSub("I"),
    run(" = P / X"),
    runSub("I"),
    run("   (domyślnie X"),
    runSub("I"),
    run(" = 1,5)"),
  ], { alignment: AlignmentType.CENTER, spacing: { line: 360, before: 120, after: 120 } }),
  para([
    run("Wartości X"),
    runSub("I"),
    run(" i X"),
    runSub("P"),
    run(" dobrano eksperymentalnie na próbce obrazów ze zbioru MMU."),
  ]),

  h2("Detekcja granic źrenicy", "3.2."),
  para([
    run("Obraz binaryzowany jest z progiem P"),
    runSub("P"),
    run(" (binaryzacja odwrócona – ciemne piksele dostają wartość 255). Następnie stosowane są operacje morfologiczne:"),
  ]),
  para([run("zamknięcie (MORPH_CLOSE, jądro eliptyczne 9×9, 3 iteracje) – scala dziury wewnątrz obszaru źrenicy;")],
    { numbering: { reference: "numbers", level: 0 } }),
  para([run("otwarcie (MORPH_OPEN, jądro 5×5, 2 iteracje) – usuwa małe jasne obszary poza źrenicą;")],
    { numbering: { reference: "numbers", level: 0 } }),
  para([run("wypełnienie dziur (binary_fill_holes z SciPy);")],
    { numbering: { reference: "numbers", level: 0 } }),
  para([run("zachowanie tylko największej składowej spójnej.")],
    { numbering: { reference: "numbers", level: 0 } }),
  para([
    run("Środek źrenicy wyznaczany jest projekcjami: kolumna z maksymalną sumą białych pikseli daje współrzędną "),
    italic("c"),
    runSub("x"),
    run(", wiersz z maksimum – "),
    italic("c"),
    runSub("y"),
    run(". Promień szacowany jest z szerokości i wysokości zaznaczonego obszaru."),
  ]),

  h2("Detekcja granicy tęczówki", "3.3."),
  para([
    run("Procedura analogiczna jak dla źrenicy, z progiem P"),
    runSub("I"),
    run(" i większym jądrem zamknięcia (13×13). Środek tęczówki dziedziczy współrzędne środka źrenicy. Promień zewnętrzny obliczany jest jako mediana odległości punktów konturu od środka."),
  ]),

  h2("Rozwinięcie do prostokąta", "3.4."),
  para([
    run("Pierścień tęczówki próbkowany jest w układzie biegunowym: 360 kątów × 64 poziomy radialne. Każdy punkt przeliczany jest na współrzędne kartezjańskie i interpolowany dwuliniowo:"),
  ]),
  para([
    run("x = c"),
    runSub("x"),
    run(" + r·cos(θ),    y = c"),
    runSub("y"),
    run(" + r·sin(θ)"),
  ], { alignment: AlignmentType.CENTER, spacing: { line: 360, before: 120, after: 120 } }),
  para([
    run("Wynikiem jest prostokąt 64×360 pikseli, gdzie wiersze odpowiadają kierunkowi radialnym (od źrenicy do zewnętrznej krawędzi tęczówki), a kolumny – kątowemu (0°–360°). Przykładowy wynik rozwinięcia widoczny jest bezpośrednio w interfejsie aplikacji po przetworzeniu obrazu."),
  ]),

  // ── 4. KOD TECZOWKI ────────────────────────────────────────────────────────
  pageBreak(),
  h1("Generowanie kodu tęczówki – algorytm Daugmana", "4"),

  h2("Podział na 8 pasów i maski kątowe", "4.1."),
  para([
    run("Prostokąt tęczówki dzielony jest na 8 równych pasów radialnych. Na każdy pas nakładana jest maska kątowa, która wyklucza obszary zasłonięte przez powieki i rzęsy:"),
  ]),
  para([run("pasy 1–4 (wewnętrzne): 330° – wykluczony sektor 30° poniżej źrenicy;")],
    { numbering: { reference: "bullets", level: 0 } }),
  para([run("pasy 5–6: 226° – symetrycznie, bez obszaru powiek górnych;")],
    { numbering: { reference: "bullets", level: 0 } }),
  para([run("pasy 7–8 (zewnętrzne): 180° – tylko dolna połowa tęczówki.")],
    { numbering: { reference: "bullets", level: 0 } }),

  h2("Uśrednianie radialne z oknem Gaussa", "4.2."),
  para([
    run("Każdy pas sprowadzany jest do sygnału jednowymiarowego przez ważone uśrednianie pikseli w kolumnach. Wagi gaussowskie preferują środkowe wiersze pasa, redukując wpływ obszarów brzegowych. Sygnał jest następnie centrowany – odejmowana jest jego średnia wartość. Ten krok okazał się niezbędny: bez odjęcia średniej znaki współczynników Gabora zależą wyłącznie od kształtu fali nośnej, nie od tekstury, i separacja między różnymi osobami spada do zera."),
  ]),

  h2("Falki Gabora", "4.3."),
  para([
    run("Dla każdego z 128 punktów x"),
    runSub("0"),
    run(" obliczany jest współczynnik:"),
  ]),
  para([
    run("c(x"),
    runSub("0"),
    run(") = Σ (I(x"),
    runSub("j"),
    run(") – I̅) · exp(–(x"),
    runSub("j"),
    run(" – x"),
    runSub("0"),
    run(")² / σ²) · exp(–i·2πf·x"),
    runSub("j"),
    run(")"),
  ], { alignment: AlignmentType.CENTER, spacing: { line: 360, before: 120, after: 120 } }),
  para([
    run("gdzie x ∈ [0, 1] (znormalizowane), σ = ½πf (zgodnie ze specyfikacją – nie 1/(2πf)), f = 0,1."),
  ]),
  para([
    run("Obliczenia zwektoryzowano: gaussowskie otoczki liczone są jako macierz N×N przez "),
    italic("np.dot"),
    run(" zamiast operatora "),
    italic("@"),
    run(", który na tej platformie wywołuje ostrzeżenia arytmetyki FP z warstwy BLAS przy rzadkich macierzach."),
  ]),

  h2("Kodowanie bitowe", "4.4."),
  para([
    run("Każdy współczynnik c (liczba zespolona) kodowany jest dwoma bitami na podstawie znaku jego części rzeczywistej i urojonej: b"),
    runSub("1"),
    run(" = 1, jeśli Re(c) < 0; b"),
    runSub("2"),
    run(" = 1, jeśli Im(c) < 0. Łącznie: 8 pasów × 128 punktów × 2 bity = 2048 bitów."),
  ]),

  // ── 5. HAMMING ─────────────────────────────────────────────────────────────
  h1("Porównywanie tęczówek – odległość Hamminga", "5"),
  para([
    run("Dwa kody C i C' porównywane są znormalizowaną odległością Hamminga:"),
  ]),
  para([
    run("d(C, C') = (1/2048) × Σ |b"),
    runSub("i"),
    run(" ⊕ b'"),
    runSub("i"),
    run("|"),
  ], { alignment: AlignmentType.CENTER, spacing: { line: 360, before: 120, after: 120 } }),
  para([
    run("Wartość d = 0 oznacza identyczne kody, d ≈ 0,5 – kody niezależne (różne osoby). Domyślny próg decyzyjny wynosi 0,30; pary z d < 0,30 traktowane są jako MATCH. Próg można zmieniać suwakiem w zakładce Porównanie."),
  ]),

  // ── 6. EWALUACJA ───────────────────────────────────────────────────────────
  pageBreak(),
  h1("Ocena skuteczności na zbiorze MMU Iris Database", "6"),

  h2("Opis zbioru danych", "6.1."),
  para([
    run("MMU Iris Database zawiera 450 obrazów BMP (320×240 px) od 45 osób, po 5 zdjęć lewego i prawego oka – łącznie 90 klas biometrycznych."),
  ]),

  h2("Metodologia", "6.2."),
  para([
    run("Dla każdej klasy wyliczane są wszystkie C(5,2) = 10 par obrazów tego samego oka (pary autentyczne). Jako pary impostorów losowo próbkowanych jest 5000 par z różnych klas. Odległości Hamminga obliczane są dla wszystkich par, po czym zamiatany jest próg od 0 do 0,7 w celu wyznaczenia krzywych FAR i FRR. Wyniki podano przy domyślnych parametrach: X"),
    runSub("I"),
    run(" = 1,5; X"),
    runSub("P"),
    run(" = 2,5; f = 0,1."),
  ]),

  h2("Wyniki", "6.3."),
  para([run("Tabela 1. Zestawienie wyników ewaluacji na zbiorze MMU Iris Database.")],
    { spacing: { before: 160, after: 120, line: 276 } }),

  new Table({
    width: { size: CONTENT_W, type: WidthType.DXA },
    columnWidths: [Math.round(CONTENT_W * 0.62), Math.round(CONTENT_W * 0.38)],
    rows: [
      tableRow(["Metryka", "Wartość"],
        [Math.round(CONTENT_W * 0.62), Math.round(CONTENT_W * 0.38)],
        { header: true }),
      tableRow(["Liczba par autentycznych", "900"],
        [Math.round(CONTENT_W * 0.62), Math.round(CONTENT_W * 0.38)]),
      tableRow(["Liczba par impostorów (próbka)", "5 000"],
        [Math.round(CONTENT_W * 0.62), Math.round(CONTENT_W * 0.38)]),
      tableRow(["Średnia odległość – pary autentyczne", "0,184"],
        [Math.round(CONTENT_W * 0.62), Math.round(CONTENT_W * 0.38)]),
      tableRow(["Średnia odległość – impostorzy", "0,344"],
        [Math.round(CONTENT_W * 0.62), Math.round(CONTENT_W * 0.38)]),
      tableRow(["Separacja (różnica średnich)", "0,160"],
        [Math.round(CONTENT_W * 0.62), Math.round(CONTENT_W * 0.38)]),
      tableRow(["Udział jedynek w kodzie", "0,51"],
        [Math.round(CONTENT_W * 0.62), Math.round(CONTENT_W * 0.38)]),
      tableRow(["EER (Equal Error Rate)", "28,0% przy progu 0,223"],
        [Math.round(CONTENT_W * 0.62), Math.round(CONTENT_W * 0.38)]),
      tableRow(["AUC (pole pod krzywą ROC)", "0,734"],
        [Math.round(CONTENT_W * 0.62), Math.round(CONTENT_W * 0.38)]),
      tableRow(["FAR przy progu 0,30", "46,1%"],
        [Math.round(CONTENT_W * 0.62), Math.round(CONTENT_W * 0.38)]),
      tableRow(["FRR przy progu 0,30", "18,6%"],
        [Math.round(CONTENT_W * 0.62), Math.round(CONTENT_W * 0.38)]),
      tableRow(["Dokładność przy progu 0,30", "58,1%"],
        [Math.round(CONTENT_W * 0.62), Math.round(CONTENT_W * 0.38)]),
    ],
  }),

  para([
    run("Średnia odległość dla par autentycznych (0,184) jest wyraźnie niższa niż dla impostorów (0,344) – rozkłady są separowalne, co potwierdza, że algorytm rozróżnia osoby. Wartość AUC = 0,734 wskazuje na realną zdolność dyskryminacyjną (losowy klasyfikator dałby AUC = 0,500)."),
  ], { spacing: { before: 160, after: 160, line: 360 } }),

  h2("Ograniczenia uproszczonej implementacji", "6.4."),
  para([
    run("Uzyskane wyniki (EER ≈ 28%) są gorsze od wyników oryginalnego algorytmu Daugmana (EER < 1%). Wynika to z trzech uproszczeń zastosowanych w projekcie:"),
  ]),
  para([run("uproszczona segmentacja przez binaryzację i morfologię zamiast oryginalnej procedury całkowej Daugmana;")],
    { numbering: { reference: "numbers2", level: 0 } }),
  para([run("jednowymiarowe falki Gabora na uśrednionym sygnale radialnym zamiast pełnej dekompozycji dwuwymiarowej;")],
    { numbering: { reference: "numbers2", level: 0 } }),
  para([run("brak kompensacji rotacji – Daugman generuje 7 przesuniętych wersji kodu i bierze najlepszy wynik przy porównaniu.")],
    { numbering: { reference: "numbers2", level: 0 } }),

  // ── 7. WNIOSKI ─────────────────────────────────────────────────────────────
  pageBreak(),
  h1("Wnioski", "7"),

  para([
    bold("Centrowanie sygnału."),
    run(" Odjęcie średniej przed zastosowaniem falek Gabora jest warunkiem koniecznym. Bez tego kroku bity kodu zależą wyłącznie od kształtu fali nośnej – przy zawsze dodatnich wartościach pikseli – a separacja między różnymi osobami spada do zera. Po dodaniu centrowania separacja wzrosła do 0,16."),
  ]),
  para([
    bold("Normalizacja współrzędnych."),
    run(" Użycie x ∈ [0, 1] zamiast x ∈ [0, 127] sprawia, że parametr σ = ½πf ma interpretację geometryczną niezależną od rozdzielczości obrazu wejściowego."),
  ]),
  para([
    bold("Dobór częstotliwości."),
    run(" Przeszukano zakres f ∈ {0,05; 0,1; 0,2; 0,5; 1,0; 2,0}. Wartość f = 0,1 dała najlepszy kompromis: separacja 0,126 przy proporcji jedynek 0,51 – bliskiej idealnej 0,50 charakterystycznej dla niezależnych bitów."),
  ]),
  para([
    bold("Architektura."),
    run(" Wydzielenie iris_processor.py pozwala na import tego samego kodu zarówno przez aplikację webową, jak i przez notebook ewaluacyjny. Wyniki na zbiorze MMU są więc bezpośrednio zgodne z tym, co robi interfejs."),
  ]),
  para([
    bold("Wnioski z ewaluacji."),
    run(" Rozkłady odległości Hamminga dla par autentycznych i impostorów są separowalne (AUC = 0,734). Różnica w stosunku do oryginalnego algorytmu Daugmana wynika z uproszczonej segmentacji, 1D falek zamiast 2D i braku kompensacji rotacji – nie z błędów koncepcyjnych."),
  ]),

];

// ── DOCUMENT ─────────────────────────────────────────────────────────────────
const doc = new Document({
  numbering: {
    config: [
      {
        reference: "bullets",
        levels: [{
          level: 0, format: LevelFormat.BULLET, text: "–",
          alignment: AlignmentType.LEFT,
          style: { paragraph: { indent: { left: 480, hanging: 240 } } },
        }],
      },
      {
        reference: "numbers",
        levels: [{
          level: 0, format: LevelFormat.DECIMAL, text: "%1.",
          alignment: AlignmentType.LEFT,
          style: { paragraph: { indent: { left: 480, hanging: 240 } } },
        }],
      },
      {
        reference: "numbers2",
        levels: [{
          level: 0, format: LevelFormat.DECIMAL, text: "%1.",
          alignment: AlignmentType.LEFT,
          style: { paragraph: { indent: { left: 480, hanging: 240 } } },
        }],
      },
    ],
  },

  styles: {
    default: {
      document: { run: { font: FONT, size: SZ } },
    },
  },

  sections: [{
    properties: {
      page: {
        size: { width: PAGE_W, height: PAGE_H },
        margin: { top: MARGIN, right: MARGIN, bottom: MARGIN, left: MARGIN },
      },
    },
    footers: {
      default: new Footer({
        children: [new Paragraph({
          alignment: AlignmentType.CENTER,
          spacing: { before: 0, after: 0 },
          children: [
            new TextRun({ children: [PageNumber.CURRENT], font: FONT, size: PT(10) }),
          ],
        })],
      }),
    },
    children,
  }],
});

// ── OUTPUT ───────────────────────────────────────────────────────────────────
const OUT = "/Users/nazariibihniak/Desktop/Uni projects/Biometria/Project 2/Sprawozdanie_Projekt2.docx";

Packer.toBuffer(doc).then(buf => {
  fs.writeFileSync(OUT, buf);
  console.log("Written:", OUT);
}).catch(err => {
  console.error("ERROR:", err.message);
  process.exit(1);
});
