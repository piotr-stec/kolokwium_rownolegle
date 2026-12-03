// =============================================================================
// ZADANIE 4.6 – wykonaj funkcje f1..f5 równolegle, zwróć true gdy WSZYSTKIE się
//               powiodły. „Algorytm nie powinien wymuszać, aby każda funkcja
//               wykonana była przez osobny wątek.”
// =============================================================================
// Rozwiązanie 1: parallel sections – 5 bloków `section`, a wątków może być dowolnie
//   wiele (2, 4, 8…). Sekcje są rozdzielane DYNAMICZNIE: wolny wątek bierze następną.
//   Gdy wątków < sekcji, jeden wątek wykona kilka sekcji (to jest właśnie ta
//   „niewymuszona” własność z treści zadania).
//
// Rozwiązanie 2: taski (elastyczniejsze, patrz 08_taski) – `single` + 5 × `task`.
//
// Rozwiązanie 3: prostsze – reduction(&&:ok) w pętli po tablicy wskaźników na funkcje.
//
// UWAGI:
//  * zmienne wynikowe f1_wynik… są wspólne (shared), ale każdą zapisuje DOKŁADNIE
//    jeden wątek (jedna sekcja) → brak wyścigu. Odczyt dopiero po `parallel sections`
//    jest bezpieczny dzięki barierze na jego końcu.
//  * `nowait` przy `parallel sections` jest niedozwolone (skrypt 4.5.2).
//  * Nie używaj `&&` ze skracaniem wewnątrz sekcji: f1() && f2() uruchomi f2 tylko gdy
//    f1 się powiodła; chcemy wywołać WSZYSTKIE.
// =============================================================================
#include <cstdio>
#include <unistd.h>
#include <omp.h>

// funkcje „robocze” – każda coś liczy i sygnalizuje sukces
bool f1() { usleep(100000); printf("  f1 wykonał wątek %d\n", omp_get_thread_num()); return true; }
bool f2() { usleep(100000); printf("  f2 wykonał wątek %d\n", omp_get_thread_num()); return true; }
bool f3() { usleep(100000); printf("  f3 wykonał wątek %d\n", omp_get_thread_num()); return true; }
bool f4() { usleep(100000); printf("  f4 wykonał wątek %d\n", omp_get_thread_num()); return true; }
bool f5() { usleep(100000); printf("  f5 wykonał wątek %d\n", omp_get_thread_num()); return false; }  // ta zawodzi

// ---- Rozwiązanie 1: parallel sections ----
bool zad46_sections(bool (*zawodna)() = nullptr) {
    (void)zawodna;
    bool w1 = false, w2 = false, w3 = false, w4 = false, w5 = false;

    #pragma omp parallel sections shared(w1, w2, w3, w4, w5)
    {
        #pragma omp section
        w1 = f1();
        #pragma omp section
        w2 = f2();
        #pragma omp section
        w3 = f3();
        #pragma omp section
        w4 = f4();
        #pragma omp section
        w5 = f5();
    }   // bariera: tu wszystkie wyniki są gotowe
    return w1 && w2 && w3 && w4 && w5;
}

// ---- Rozwiązanie 2: taski ----
bool zad46_task() {
    bool w[5] = {false, false, false, false, false};
    #pragma omp parallel
    {
        #pragma omp single                 // jeden wątek tworzy 5 zadań, zespół je wykonuje
        {
            #pragma omp task shared(w)
            w[0] = f1();
            #pragma omp task shared(w)
            w[1] = f2();
            #pragma omp task shared(w)
            w[2] = f3();
            #pragma omp task shared(w)
            w[3] = f4();
            #pragma omp task shared(w)
            w[4] = f5();
        }   // bariera na końcu single/parallel kończy wszystkie taski
    }
    return w[0] && w[1] && w[2] && w[3] && w[4];
}

// ---- Rozwiązanie 3: reduction(&&) po tablicy wskaźników na funkcje ----
bool zad46_reduction() {
    bool (*fun[5])() = {f1, f2, f3, f4, f5};
    bool ok = true;                        // neutralny element dla && to true
    #pragma omp parallel for reduction(&& : ok) schedule(dynamic, 1)
    for (int i = 0; i < 5; i++)
    {
        bool r = fun[i]();                 // najpierw WYWOŁAJ (inaczej `ok && fun[i]()`
        ok = ok && r;                      // przy ok==false pominęłoby wywołanie – skracanie &&!)
    }
    return ok;
}

int main() {
    omp_set_num_threads(3);                // 3 wątki, 5 funkcji → niektóre wątki robią >1
    double t0;

    printf("[sections] 3 wątki / 5 sekcji:\n");
    t0 = omp_get_wtime();
    bool r1 = zad46_sections();
    printf("  wynik = %s, czas %.2fs (sekwencyjnie 0.5s)\n", r1 ? "true" : "false", omp_get_wtime() - t0);

    printf("[task] 3 wątki / 5 zadań:\n");
    bool r2 = zad46_task();
    printf("  wynik = %s\n", r2 ? "true" : "false");

    printf("[reduction(&&)]:\n");
    bool r3 = zad46_reduction();
    printf("  wynik = %s\n", r3 ? "true" : "false");

    // f5 zwraca false, więc wszystkie trzy rozwiązania muszą dać false
    bool ok = !r1 && !r2 && !r3;
    printf("%s\n", ok ? "OK (f5 zawodzi => false)" : "BLAD");
    return ok ? 0 : 1;
}
