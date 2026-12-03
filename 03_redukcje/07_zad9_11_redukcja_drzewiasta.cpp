// =============================================================================
// ZADANIE 09.11 – samodzielna implementacja redukcji (bez klauzuli reduction)
//   „wątki generują wartości i umieszczają wyniki we wspólnej tablicy, następnie
//    przeprowadzana jest równoległa operacja redukcji, która sumuje wszystkie
//    indywidualne wartości do wspólnej sumy. W każdym kroku algorytmu liczba
//    wartości do zsumowania powinna zmniejszać się o ~połowę.”
// =============================================================================
// ALGORYTM (redukcja drzewiasta / „przez podwajanie”):
//
//   faza 1: każdy wątek t liczy swoją sumę częściową i zapisuje ją do tab[t]
//
//   faza 2: log2(T) kroków. W każdym kroku mamy m wartości w tab[0..m).
//           half = ceil(m/2).  Wątki i = 0 .. m-half-1 robią: tab[i] += tab[i+half]
//           potem m = half.       (m się ~ połowi: 8 → 4 → 2 → 1)
//           Między krokami BARIERA (kolejny krok czyta wyniki poprzedniego).
//
//       T=8:   [a0 a1 a2 a3 a4 a5 a6 a7]
//   krok 1:    [a0+a4  a1+a5  a2+a6  a3+a7]        (4 wartości)
//   krok 2:    [a0+a4+a2+a6   a1+a5+a3+a7]         (2 wartości)
//   krok 3:    [suma]                              (1 wartość)
//
//   Dla nieparzystego m (np. 5): half = 3, i = 0..1: tab[0]+=tab[3], tab[1]+=tab[4],
//   tab[2] zostaje → nowe m = 3.
//
// Złożoność: O(n/T + log T) zamiast O(n/T + T) przy dodawaniu sekwencyjnym przez mastera.
//
// W programie dwie wersje:
//   A) jawnie, w jednym regionie parallel z #pragma omp barrier (wątek = element tablicy)
//   B) „wygodnie”: pętla while + #pragma omp parallel for dla każdego kroku
//      (działa też dla tablicy większej niż liczba wątków)
//   C) redukcja drzewiasta wprost po dużej tablicy a[] (n >> T): kroki aż zostanie 1.
// =============================================================================
#include <cstdio>
#include <vector>
#include <omp.h>
using namespace std;
typedef long long ll;

// ---------- A) jawne bariery, T wątków, tab[t] = suma częściowa wątku t ----------
ll redukcja_A(const vector<ll>& a) {
    int n = a.size();
    int T = omp_get_max_threads();
    vector<ll> tab(T, 0);           // WSPÓLNA tablica wyników częściowych
    int kroki = 0;

    #pragma omp parallel num_threads(T) shared(tab, kroki)
    {
        int t  = omp_get_thread_num();
        int np = omp_get_num_threads();      // tu np == T

        // faza 1: wątek t sumuje swój kawałek (schedule static ręcznie)
        ll lok = 0;
        for (int i = t; i < n; i += np) lok += a[i];
        tab[t] = lok;

        #pragma omp barrier                  // wszystkie tab[t] muszą być gotowe

        // faza 2: redukcja drzewiasta
        int m = np;                          // ile wartości zostało
        while (m > 1) {
            int half = (m + 1) / 2;          // ceil(m/2)
            if (t < m - half)                // wątki 0 .. m-half-1 dodają
                tab[t] += tab[t + half];
            #pragma omp barrier              // przed następnym krokiem wszyscy skończyli
            m = half;                        // KAŻDY wątek aktualizuje swoją kopię m identycznie
            #pragma omp single nowait
            kroki++;
        }
    }
    printf("   [A] T=%d, krokow redukcji: %d\n", T, kroki);
    return tab[0];
}

// ---------- B) wartości w tablicy wspólnej, każdy krok = osobny parallel for ----------
ll redukcja_B(vector<ll> tab) {              // kopia, bo niszczymy zawartość
    int m = tab.size();
    while (m > 1) {
        int half = (m + 1) / 2;
        #pragma omp parallel for
        for (int i = 0; i < m - half; i++)
            tab[i] += tab[i + half];         // różne i → różne komórki: brak wyścigu
        m = half;                            // niejawna bariera na końcu parallel for
    }
    return tab[0];
}

// ---------- C) „wątki generują wartości do wspólnej tablicy” + drzewo ----------
//   n elementów generowanych równolegle (np. kwadraty), potem redukcja drzewiasta B.
ll sumuj_kwadraty(int n) {
    vector<ll> tab(n);
    #pragma omp parallel for
    for (int i = 0; i < n; i++) tab[i] = (ll)(i + 1) * (i + 1);   // „generowanie”
    return redukcja_B(std::move(tab));
}

int main() {
    const int n = 10000000;
    vector<ll> a(n);
    for (int i = 0; i < n; i++) a[i] = i % 7;
    ll oczek = 0; for (ll x : a) oczek += x;

    ll rA = redukcja_A(a);
    printf("A) drzewo z barierami   : %lld (oczekiwane %lld)\n", rA, oczek);

    ll rB = redukcja_B(a);
    printf("B) drzewo parallel for  : %lld (oczekiwane %lld)\n", rB, oczek);

    int m = 1000;
    ll rC = sumuj_kwadraty(m);
    ll eC = (ll)m * (m + 1) * (2 * m + 1) / 6;
    printf("C) suma kwadratow 1..%d : %lld (oczekiwane %lld)\n", m, rC, eC);

    // nietypowe liczby wątków (nieparzyste) – sprawdzenie obsługi nieparzystego m
    for (int T : {1, 3, 5, 7}) {
        omp_set_num_threads(T);
        ll r = redukcja_A(a);
        printf("   T=%d -> %lld %s\n", T, r, r == oczek ? "OK" : "BLAD");
        if (r != oczek) return 1;
    }
    bool ok = rA == oczek && rB == oczek && rC == eC;
    printf("%s\n", ok ? "OK" : "BLAD");
    return ok ? 0 : 1;
}
