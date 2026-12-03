// =============================================================================
// 02_zasieg_zmiennych.cpp – shared / private / firstprivate / lastprivate /
//                           default(none) / threadprivate  (skrypt 4.3.2)
// =============================================================================
// ZASADY:
//   shared        – jedna kopia dla wszystkich (domyślnie dla zmiennych sprzed regionu)
//   private       – każdy wątek ma WŁASNĄ kopię, NIEZAINICJOWANĄ (śmieci!)
//                   po regionie oryginał jest NIETKNIĘTY
//   firstprivate  – własna kopia, zainicjowana wartością sprzed regionu
//   lastprivate   – własna kopia + po pętli oryginał = wartość z OSTATNIEJ
//                   iteracji (tej, która byłaby ostatnia w kodzie sekwencyjnym)
//   default(none) – każda zmienna musi mieć jawnie podany zasięg (dobra praktyka)
//   zmienne zadeklarowane wewnątrz bloku => zawsze prywatne
// =============================================================================
#include <cstdio>
#include <omp.h>

int licznik_global = 100;
#pragma omp threadprivate(licznik_global)   // każdy wątek ma własny trwały egzemplarz

int main() {
    // ---------- shared (domyślne) – wyścig! ----------
    int x = 0;
    #pragma omp parallel num_threads(4)
    {
        #pragma omp atomic          // bez atomic: wyścig danych, wynik < 4
        x++;
    }
    printf("shared + atomic: x = %d (oczekiwane 4)\n", x);

    // ---------- private: wartość początkowa NIEokreślona, oryginał nietknięty ----------
    int p = 42;
    #pragma omp parallel private(p) num_threads(3)
    {
        // Tu p jest niezainicjowane! Czytanie go to błąd. Ustawiamy je sami:
        p = omp_get_thread_num() * 10;
        #pragma omp critical
        printf("  private: wątek %d ma p=%d\n", omp_get_thread_num(), p);
    }
    printf("private: po regionie p = %d (oryginał nietknięty = 42)\n", p);

    // ---------- firstprivate: kopia z wartością początkową ----------
    int f = 42;
    #pragma omp parallel firstprivate(f) num_threads(3)
    {
        f += omp_get_thread_num();        // modyfikujemy WŁASNĄ kopię (startuje od 42)
        #pragma omp critical
        printf("  firstprivate: wątek %d ma f=%d\n", omp_get_thread_num(), f);
    }
    printf("firstprivate: po regionie f = %d (oryginał nietknięty)\n", f);

    // ---------- lastprivate: wartość z ostatniej iteracji wraca na zewnątrz ----------
    int last = -1;
    #pragma omp parallel for lastprivate(last) num_threads(4)
    for (int i = 0; i < 10; i++)
        last = i * i;                      // dowolny wątek, ale „ostatnia” to i == 9
    printf("lastprivate: last = %d (oczekiwane 81 = 9*9, nawet gdy liczył inny wątek)\n", last);

    // ---------- default(none): kompilator zmusza do opisu KAŻDEJ zmiennej ----------
    const int n = 8;
    int tab[n];
    int mnoznik = 3;
    #pragma omp parallel for default(none) shared(tab, mnoznik) firstprivate(n)
    for (int i = 0; i < n; i++)
        tab[i] = i * mnoznik;              // i - zmienna pętli: prywatna automatycznie
    printf("default(none): tab =");
    for (int i = 0; i < n; i++) printf(" %d", tab[i]);
    printf("\n");

    // ---------- zmienna zadeklarowana W bloku jest prywatna ----------
    #pragma omp parallel num_threads(3)
    {
        int lokalna = omp_get_thread_num();   // każdy ma swoją - bez żadnych klauzul
        (void)lokalna;
    }

    // ---------- threadprivate + copyin ----------
    omp_set_dynamic(0);                    // liczba wątków musi być stała między regionami
    #pragma omp parallel num_threads(3)
    {
        licznik_global += omp_get_thread_num();   // własny egzemplarz każdego wątku
    }
    #pragma omp parallel num_threads(3) copyin(licznik_global)
    {
        // copyin: kopiuje wartość mastera (tu 100+0) do wszystkich wątków
        #pragma omp critical
        printf("  threadprivate+copyin: wątek %d ma licznik_global=%d\n",
               omp_get_thread_num(), licznik_global);
    }

    // ---------- PUŁAPKA: private nie widzi wartości z zewnątrz ----------
    int sekret = 7;
    #pragma omp parallel num_threads(2) firstprivate(sekret)
    {
        // gdyby tu było private(sekret) – wypisałoby śmieci. firstprivate – 7.
        #pragma omp single
        printf("pulapka: z firstprivate sekret = %d (z private byloby niezdefiniowane)\n", sekret);
    }
    return 0;
}
