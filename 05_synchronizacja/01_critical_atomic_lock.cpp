// =============================================================================
// 01_critical_atomic_lock.cpp – wyścig danych i mechanizmy wzajemnego wykluczania
// =============================================================================
//  Wyścig danych (data race): ≥2 wątki jednocześnie, co najmniej jeden pisze,
//  brak synchronizacji → wynik nieokreślony.  `counter++` to 3 kroki:
//  load → add → store; dwa wątki mogą oba załadować 5 i oba zapisać 6.
//
//  Narzędzia:
//   critical        – dowolny blok; wszystkie critical bez nazwy = JEDNA blokada
//   critical(nazwa) – niezależne blokady o różnych nazwach
//   atomic          – tylko prosta aktualizacja jednej zmiennej (x++, x += e, ...)
//   zamek omp_lock  – jawna kontrola (też zagnieżdżanie, test_lock, blokady w obiektach)
//   reduction       – najlepsze dla sum/max/min (brak rywalizacji w ogóle)
// =============================================================================
#include <cstdio>
#include <omp.h>

const long N = 4000000;

int main() {
    omp_set_num_threads(4);
    long cnt;
    double t0;

    // 0. Wyścig
    // (volatile wyłącza optymalizacje kompilatora, które mogłyby „przypadkiem” ukryć
    //  wyścig – każde ++ naprawdę robi load/add/store na pamięci współdzielonej)
    volatile long vcnt = 0;
    #pragma omp parallel for
    for (long i = 0; i < N; i++) vcnt = vcnt + 1;         // BŁĄD: wyścig danych
    printf("wyścig        : cnt = %ld (oczekiwane %ld) <- zwykle MNIEJSZE (nieokreślone!)\n", (long)vcnt, N);
    cnt = 0;

    // 1. critical
    cnt = 0; t0 = omp_get_wtime();
    #pragma omp parallel for
    for (long i = 0; i < N; i++) {
        #pragma omp critical
        cnt++;
    }
    printf("critical      : cnt = %ld  %.3fs\n", cnt, omp_get_wtime() - t0);

    // 2. atomic
    cnt = 0; t0 = omp_get_wtime();
    #pragma omp parallel for
    for (long i = 0; i < N; i++) {
        #pragma omp atomic
        cnt++;
    }
    printf("atomic        : cnt = %ld  %.3fs\n", cnt, omp_get_wtime() - t0);

    // 3. zamek
    cnt = 0; t0 = omp_get_wtime();
    omp_lock_t lock;
    omp_init_lock(&lock);
    #pragma omp parallel for
    for (long i = 0; i < N; i++) {
        omp_set_lock(&lock);
        cnt++;
        omp_unset_lock(&lock);
    }
    omp_destroy_lock(&lock);
    printf("omp_lock      : cnt = %ld  %.3fs\n", cnt, omp_get_wtime() - t0);

    // 4. reduction
    cnt = 0; t0 = omp_get_wtime();
    #pragma omp parallel for reduction(+ : cnt)
    for (long i = 0; i < N; i++) cnt++;
    printf("reduction(+)  : cnt = %ld  %.3fs   <- najszybsze\n", cnt, omp_get_wtime() - t0);
    bool ok = (cnt == N);

    // 5. critical NAZWANE – dwa niezależne liczniki nie blokują się wzajemnie
    long a = 0, b = 0;
    #pragma omp parallel for
    for (long i = 0; i < N / 4; i++) {
        #pragma omp critical(licznik_a)
        a++;
        #pragma omp critical(licznik_b)
        b += 2;
    }
    printf("critical(nazwa): a = %ld, b = %ld (oczekiwane %ld, %ld)\n", a, b, N / 4, N / 2);
    ok = ok && a == N / 4 && b == N / 2;

    // 6. Atomic – ograniczenia: chroni TYLKO operację na x, nie wyrażenie po prawej
    //    dozwolone: x++ ; x-- ; x += e ; x -= e ; x *= e ; x = x + e ; ... (e bez x)
    //    OpenMP 3.1+: atomic read / write / update / capture
    long licznik = 0, stary = 0;
    #pragma omp parallel num_threads(4)
    {
        long moj;
        #pragma omp atomic capture          // pobierz starą wartość i zwiększ ATOMOWO
        { moj = licznik; licznik++; }
        #pragma omp critical
        stary += moj;                       // suma pobranych: 0+1+2+3 = 6
    }
    printf("atomic capture: licznik = %ld, suma numerków = %ld (oczekiwane 4, 6)\n", licznik, stary);
    ok = ok && licznik == 4 && stary == 6;

    // 7. omp_test_lock – próba przejęcia BEZ czekania.
    //    Standard: zwraca != 0, gdy zamek został PRZEJĘTY (sukces), 0 gdy zajęty.
    //    (Skrypt opisuje to odwrotnie – to błąd/nieścisłość w skrypcie!)
    omp_lock_t l2; omp_init_lock(&l2);
    int ile_prob_nieudanych = 0;
    #pragma omp parallel num_threads(4) shared(ile_prob_nieudanych)
    {
        while (!omp_test_lock(&l2)) {       // nie czekamy – robimy coś innego
            #pragma omp atomic
            ile_prob_nieudanych++;
        }
        // zamek przejęty – sekcja chroniona
        omp_unset_lock(&l2);
    }
    omp_destroy_lock(&l2);
    printf("omp_test_lock : zakonczone bez zakleszczenia (nieudanych prob: %d)\n", ile_prob_nieudanych);

    printf("%s\n", ok ? "OK" : "BLAD");
    return ok ? 0 : 1;
}
