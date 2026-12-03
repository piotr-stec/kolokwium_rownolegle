// =============================================================================
// 01_task_podstawy.cpp – #pragma omp task, taskwait, taskgroup, zasięg zmiennych,
//                        if(), final(), jak działa wzorzec parallel+single+task
// =============================================================================
// WZORZEC (zapamiętaj!):
//
//     #pragma omp parallel          // 1. tworzymy zespół wątków (pulę robotników)
//     {
//         #pragma omp single        // 2. JEDEN wątek generuje zadania
//         {
//             #pragma omp task ...  // 3. zadania trafiają do kolejki; wykona je
//             ...                   //    dowolny wolny wątek zespołu
//         }
//     }
//
// Bez `single` każdy z T wątków wygenerowałby WSZYSTKIE zadania → T-krotne powtórzenie.
// Bez `parallel` – brak zespołu → zadania wykonałby jeden wątek (poprawnie, ale sekwencyjnie).
//
// ZASIĘG ZMIENNYCH W TASKU (domyślnie):
//   * zmienna `shared` w kontekście otaczającym zostaje shared,
//   * w przeciwnym razie (np. zmienna lokalna funkcji, parametr) → firstprivate
//     (kopia wartości z MOMENTU UTWORZENIA zadania).
//   Konsekwencja: wynik zadania, którego ktoś potrzebuje, musi trafić do zmiennej
//   `shared` (jawnie shared(x)), a ten ktoś musi poczekać: `taskwait`.
// =============================================================================
#include <cstdio>
#include <unistd.h>
#include <omp.h>

int main() {
    omp_set_num_threads(4);

    // ---------- (1) Podstawy + taskwait ----------
    printf("--- task + taskwait ---\n");
    int x = 0, y = 0;
    #pragma omp parallel
    {
        #pragma omp single
        {
            #pragma omp task shared(x)
            { usleep(30000); x = 10; }
            #pragma omp task shared(y)
            { usleep(30000); y = 20; }

            #pragma omp taskwait               // czekamy na OBA dzieci
            printf("po taskwait: x+y = %d (oczekiwane 30)\n", x + y);
        }
    }

    // ---------- (2) firstprivate w tasku: wartość z chwili utworzenia ----------
    printf("--- firstprivate domyslnie w tasku ---\n");
    #pragma omp parallel
    {
        #pragma omp single
        {
            for (int i = 0; i < 4; i++) {
                #pragma omp task               // i jest lokalne → firstprivate (kopia i)
                {
                    #pragma omp critical
                    printf("  task dla i=%d wykonał wątek %d\n", i, omp_get_thread_num());
                }
            }
        }   // bariera końca single/parallel czeka na wszystkie taski
    }

    // ---------- (3) taskgroup czeka na WSZYSTKICH potomków, taskwait tylko na dzieci ----------
    printf("--- taskgroup vs taskwait ---\n");
    int licznik = 0;
    #pragma omp parallel
    {
        #pragma omp single
        {
            #pragma omp taskgroup
            {
                #pragma omp task shared(licznik)
                {
                    #pragma omp task shared(licznik)     // WNUK
                    {
                        usleep(50000);
                        #pragma omp atomic
                        licznik++;
                    }
                    #pragma omp atomic
                    licznik++;
                }
            }   // taskgroup: czeka też na wnuka
            printf("po taskgroup: licznik = %d (oczekiwane 2)\n", licznik);
        }
    }

    // ---------- (4) if(...) – wykonaj natychmiast, bez kolejki ----------
    printf("--- task if(0) ---\n");
    #pragma omp parallel
    {
        #pragma omp single
        {
            #pragma omp task if(0)             // „undeferred”: wątek wykonuje ją od razu
            {
                printf("  zadanie if(0) wykonał wątek %d (ten sam, który je utworzył)\n",
                       omp_get_thread_num());
            }
            printf("  (powyższa linia jest ZAWSZE przed tą)\n");
        }
    }

    // ---------- (5) Typowy błąd: brak single → zadania T razy ----------
    printf("--- bez single (BLAD) vs z single ---\n");
    int ile_bez = 0, ile_z = 0;
    #pragma omp parallel
    {
        #pragma omp task shared(ile_bez)       // każdy z 4 wątków tworzy zadanie
        {
            #pragma omp atomic
            ile_bez++;
        }
    }
    #pragma omp parallel
    {
        #pragma omp single
        {
            #pragma omp task shared(ile_z)
            {
                #pragma omp atomic
                ile_z++;
            }
        }
    }
    printf("  bez single: zadanie wykonało się %d razy (powinno 1), z single: %d\n", ile_bez, ile_z);

    // ---------- (6) Sprawdzenie, że taski mogą wykonywać różne wątki ----------
    return (x + y == 30 && licznik == 2 && ile_bez == 4 && ile_z == 1) ? 0 : 1;
}
