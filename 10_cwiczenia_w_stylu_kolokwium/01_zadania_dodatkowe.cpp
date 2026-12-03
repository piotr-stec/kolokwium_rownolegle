// =============================================================================
// 10 – ZADANIA DODATKOWE W STYLU KOLOKWIUM (z rozwiązaniami)
// =============================================================================
// Zbiór krótkich zadań, które pokrywają „wzorce” często pojawiające się na
// kolokwiach z OpenMP. Spróbuj najpierw napisać SAM (zasłoń kod), potem porównaj.
//
//  Z1  histogram  (reduction po tablicy / atomic / prywatne histogramy)
//  Z2  liczba pierwszych w [2,N] (schedule dynamic – nierówne iteracje)
//  Z3  suma prefiksowa (scan) – dwa przebiegi z barierą i `single`
//  Z4  minimum, maksimum I ich indeksy jednocześnie (critical z parą)
//  Z5  mnożenie macierz–wektor + norma wyniku (dwie fazy, `parallel` + 2×`for`)
//  Z6  zliczanie wystąpień znaków w tekście (reduction na tablicy 256)
//  Z7  numeryczne całkowanie metodą Simpsona (reduction)
//  Z8  „co wypisze program?” – pytania teoretyczne w kodzie
// =============================================================================
#include <cstdio>
#include <cmath>
#include <vector>
#include <string>
#include <climits>
#include <omp.h>
using namespace std;

bool ok = true;
#define SPRAWDZ(warunek, opis) do { bool _w = (warunek); printf("  [%s] %s\n", _w ? "OK" : "BLAD", opis); ok &= _w; } while (0)

// ---------------------------------------------------------------------------
// Z1. Histogram: dla tablicy a[n] wartości z [0,K) policz ile razy występuje każda wartość.
//   (a) reduction(+ : h[:K])   – OpenMP ≥ 4.5: każdy wątek ma prywatną kopię h (K liczników)
//   (b) prywatny histogram + critical przy scalaniu (działa w każdej wersji OpenMP)
//   (c) atomic na wspólnym h – poprawne, wolne przy dużej rywalizacji
// ---------------------------------------------------------------------------
void Z1() {
    printf("Z1 histogram\n");
    const int n = 5000000, K = 16;
    vector<int> a(n);
    for (int i = 0; i < n; i++) a[i] = (i * 7 + i / 3) % K;

    vector<long> ref(K, 0);
    for (int i = 0; i < n; i++) ref[a[i]]++;

    long ha[K] = {0};
    #pragma omp parallel for reduction(+ : ha[:K])
    for (int i = 0; i < n; i++) ha[a[i]]++;

    long hb[K] = {0};
    #pragma omp parallel
    {
        long lok[K] = {0};
        #pragma omp for nowait
        for (int i = 0; i < n; i++) lok[a[i]]++;
        #pragma omp critical
        for (int k = 0; k < K; k++) hb[k] += lok[k];
    }

    long hc[K] = {0};
    #pragma omp parallel for
    for (int i = 0; i < n; i++) {
        #pragma omp atomic
        hc[a[i]]++;
    }
    bool zgodne = true;
    for (int k = 0; k < K; k++) zgodne &= (ha[k] == ref[k] && hb[k] == ref[k] && hc[k] == ref[k]);
    SPRAWDZ(zgodne, "histogram (a)(b)(c) zgodne z sekwencyjnym");
}

// ---------------------------------------------------------------------------
// Z2. Liczba liczb pierwszych ≤ N. Koszt testu pierwszości rośnie z i i jest
//     NIERÓWNY (parzyste odpadają od razu) → schedule(dynamic, k) lepsze niż static.
// ---------------------------------------------------------------------------
bool pierwsza(int x) {
    if (x < 2) return false;
    if (x % 2 == 0) return x == 2;
    for (int d = 3; (long)d * d <= x; d += 2)
        if (x % d == 0) return false;
    return true;
}
void Z2() {
    printf("Z2 liczby pierwsze\n");
    const int N = 3000000;
    long ile = 0;
    double t0 = omp_get_wtime();
    #pragma omp parallel for reduction(+ : ile) schedule(dynamic, 1000)
    for (int i = 2; i <= N; i++)
        if (pierwsza(i)) ile++;
    double td = omp_get_wtime() - t0;
    long ile2 = 0;
    t0 = omp_get_wtime();
    #pragma omp parallel for reduction(+ : ile2) schedule(static)
    for (int i = 2; i <= N; i++)
        if (pierwsza(i)) ile2++;
    double ts = omp_get_wtime() - t0;
    printf("  pi(%d) = %ld (dynamic: %.3fs, static: %.3fs)\n", N, ile, td, ts);
    SPRAWDZ(ile == 216816 && ile2 == 216816, "pi(3e6) = 216816");
}

// ---------------------------------------------------------------------------
// Z3. Suma prefiksowa p[i] = a[0]+...+a[i] (inclusive scan), dwa przebiegi:
//   1) każdy wątek liczy prefiks WE WŁASNYM bloku i zapisuje sumę bloku
//   2) (single) prefiks sum bloków → offsety
//   3) każdy wątek dodaje offset swojego bloku
//  Blok każdego wątku = ciągły fragment → schedule(static) lub ręczny podział.
// ---------------------------------------------------------------------------
void Z3() {
    printf("Z3 suma prefiksowa\n");
    const int n = 10000003;
    vector<long> a(n), p(n), ref(n);
    for (int i = 0; i < n; i++) a[i] = i % 10;
    ref[0] = a[0];
    for (int i = 1; i < n; i++) ref[i] = ref[i - 1] + a[i];

    int T = omp_get_max_threads();
    vector<long> sumy_blokow(T + 1, 0);
    #pragma omp parallel num_threads(T)
    {
        int t = omp_get_thread_num(), np = omp_get_num_threads();
        long l = (long)n * t / np, r = (long)n * (t + 1) / np;      // blok [l,r)
        long s = 0;
        for (long i = l; i < r; i++) { s += a[i]; p[i] = s; }       // faza 1: prefiks lokalny
        sumy_blokow[t + 1] = s;

        #pragma omp barrier
        #pragma omp single                                         // faza 2: offsety (T małe)
        for (int k = 1; k <= np; k++) sumy_blokow[k] += sumy_blokow[k - 1];
        // (single ma niejawną barierę → offsety gotowe)

        long offset = sumy_blokow[t];                               // faza 3
        for (long i = l; i < r; i++) p[i] += offset;
    }
    SPRAWDZ(p == ref, "prefiksy zgodne");
}

// ---------------------------------------------------------------------------
// Z4. Minimum i maksimum WRAZ Z INDEKSAMI. reduction(max) nie zwróci indeksu
//     (OpenMP 5 ma pary tylko przez własne reduction), więc: prywatna para +
//     jedno critical na wątek.
// ---------------------------------------------------------------------------
void Z4() {
    printf("Z4 min/max z indeksami\n");
    const int n = 3000000;
    vector<int> a(n);
    unsigned s = 5;
    for (int i = 0; i < n; i++) { s = s * 1664525u + 1013904223u; a[i] = (int)(s >> 8) % 1000000; }
    a[1234567] = -42; a[2345678] = 5000000;

    int mx = a[0], imx = 0, mn = a[0], imn = 0;
    #pragma omp parallel
    {
        int pmx = a[0], pimx = 0, pmn = a[0], pimn = 0;
        #pragma omp for nowait
        for (int i = 0; i < n; i++) {
            if (a[i] > pmx) { pmx = a[i]; pimx = i; }
            if (a[i] < pmn) { pmn = a[i]; pimn = i; }
        }
        #pragma omp critical(mm)
        {
            if (pmx > mx || (pmx == mx && pimx < imx)) { mx = pmx; imx = pimx; }
            if (pmn < mn || (pmn == mn && pimn < imn)) { mn = pmn; imn = pimn; }
        }
    }
    SPRAWDZ(mx == 5000000 && imx == 2345678 && mn == -42 && imn == 1234567, "min i max z indeksami");
}

// ---------------------------------------------------------------------------
// Z5. y = A·x, a następnie ||y||₂.  Dwie pętle w jednym regionie: druga potrzebuje
//     całego y → bariera między pętlami (domyślna!, więc NIE dawaj nowait).
// ---------------------------------------------------------------------------
void Z5() {
    printf("Z5 A*x i norma\n");
    const int m = 3000, n = 2000;
    vector<double> A((size_t)m * n, 0.5), x(n, 2.0), y(m, 0.0);
    double norma2 = 0;
    #pragma omp parallel shared(A, x, y, norma2)
    {
        #pragma omp for schedule(static)
        for (int i = 0; i < m; i++) {
            double s = 0;
            for (int j = 0; j < n; j++) s += A[(size_t)i * n + j] * x[j];
            y[i] = s;
        }
        // bariera
        #pragma omp for reduction(+ : norma2)
        for (int i = 0; i < m; i++) norma2 += y[i] * y[i];
    }
    double oczek = sqrt((double)m * (0.5 * 2.0 * n) * (0.5 * 2.0 * n));
    SPRAWDZ(fabs(sqrt(norma2) - oczek) < 1e-6, "norma y");
}

// ---------------------------------------------------------------------------
// Z6. Liczenie znaków: reduction po tablicy 256 liczników (alternatywa: lokalne
//     tablice + critical).
// ---------------------------------------------------------------------------
void Z6() {
    printf("Z6 zliczanie znakow\n");
    string tekst;
    for (int i = 0; i < 400000; i++) tekst += "Ala ma kota. ";
    long licz[256] = {0};
    int n = tekst.size();
    #pragma omp parallel for reduction(+ : licz[:256])
    for (int i = 0; i < n; i++) licz[(unsigned char)tekst[i]]++;
    SPRAWDZ(licz[(int)'A'] == 400000 && licz[(int)'a'] == 400000 * 3 && licz[(int)' '] == 400000 * 3,
            "A=400000, a=1200000, spacji=1200000");
}

// ---------------------------------------------------------------------------
// Z7. Całka ∫_0^π sin(x) dx = 2 metodą Simpsona: h/3 [f0 + 4f1 + 2f2 + ... + fn]
//     współczynniki 4 i 2 zależą od parzystości k – można w jednej pętli.
// ---------------------------------------------------------------------------
void Z7() {
    printf("Z7 Simpson\n");
    const long n = 20000000;                    // parzyste
    double a = 0, b = M_PI, h = (b - a) / n;
    double s = sin(a) + sin(b);
    #pragma omp parallel for reduction(+ : s)
    for (long k = 1; k < n; k++)
        s += (k % 2 ? 4.0 : 2.0) * sin(a + k * h);
    double wynik = s * h / 3.0;
    printf("  = %.12f\n", wynik);
    SPRAWDZ(fabs(wynik - 2.0) < 1e-12, "calka sin = 2");
}

// ---------------------------------------------------------------------------
// Z8. „Co wypisze program?” – pytania teoretyczne (odpowiedzi w komentarzach)
// ---------------------------------------------------------------------------
void Z8() {
    printf("Z8 co wypisze program?\n");

    // (a) private nie przenosi wartości
    int x = 5;
    #pragma omp parallel private(x) num_threads(2)
    { x = 1; }
    printf("  (a) x = %d  → 5, bo x było private (oryginał nietknięty)\n", x);

    // (b) firstprivate + modyfikacja
    int y = 5;
    #pragma omp parallel firstprivate(y) num_threads(2)
    { y++; }
    printf("  (b) y = %d  → 5, bo firstprivate to tylko kopia\n", y);

    // (c) shared z atomic
    int z = 0;
    #pragma omp parallel num_threads(4)
    {
        #pragma omp atomic
        z += 1;
    }
    printf("  (c) z = %d  → 4 (każdy z 4 wątków dodaje 1)\n", z);

    // (d) pętla BEZ `for` wewnątrz parallel – iteracje się DUPLIKUJĄ!
    int cnt = 0;
    #pragma omp parallel num_threads(4)
    {
        for (int i = 0; i < 3; i++) {
            #pragma omp atomic
            cnt++;
        }
    }
    printf("  (d) cnt = %d → 12 (4 wątki × 3 iteracje; brak omp for = brak podziału)\n", cnt);

    // (e) z `for`
    int cnt2 = 0;
    #pragma omp parallel num_threads(4)
    {
        #pragma omp for
        for (int i = 0; i < 3; i++) {
            #pragma omp atomic
            cnt2++;
        }
    }
    printf("  (e) cnt2 = %d → 3 (z omp for iteracje dzielone)\n", cnt2);

    // (f) lastprivate
    int l = 0;
    #pragma omp parallel for lastprivate(l) num_threads(4)
    for (int i = 0; i < 10; i++) l = i;
    printf("  (f) l = %d  → 9 (wartość z ostatniej iteracji)\n", l);

    // (g) reduction ze startową wartością
    int r = 100;
    #pragma omp parallel for reduction(+ : r) num_threads(4)
    for (int i = 0; i < 10; i++) r += 1;
    printf("  (g) r = %d → 110 (wartość początkowa 100 też wchodzi do sumy)\n", r);

    // (h) single + liczba wątków
    int ile = 0;
    #pragma omp parallel num_threads(4)
    {
        #pragma omp single
        ile = omp_get_num_threads();
    }
    printf("  (h) ile = %d → 4\n", ile);

    // (i) omp_get_num_threads() poza regionem
    printf("  (i) omp_get_num_threads() poza regionem = %d → 1\n", omp_get_num_threads());

    // (j) sections przy 1 wątku – nadal poprawnie
    int ss = 0;
    #pragma omp parallel sections num_threads(1)
    {
        #pragma omp section
        ss += 1;
        #pragma omp section
        ss += 10;
    }
    printf("  (j) ss = %d → 11 (jeden wątek wykona obie sekcje)\n", ss);

    ok &= (x == 5 && y == 5 && z == 4 && cnt == 12 && cnt2 == 3 && l == 9 && r == 110 && ile == 4 && ss == 11);
}

int main() {
    omp_set_num_threads(4);
    Z1(); Z2(); Z3(); Z4(); Z5(); Z6(); Z7(); Z8();
    printf("%s\n", ok ? "OK" : "BLAD");
    return ok ? 0 : 1;
}
