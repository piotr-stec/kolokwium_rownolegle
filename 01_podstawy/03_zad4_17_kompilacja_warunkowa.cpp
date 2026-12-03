// =============================================================================
// ZADANIE 4.17 – dyrektywy kompilacji warunkowej, żeby program działał BEZ OpenMP
// + Listing 4.2 (całka metodą trapezów z reduction)
// =============================================================================
// IDEA: pragmy omp kompilator bez OpenMP po prostu ignoruje, ale wywołania FUNKCJI
//       (omp_get_thread_num...) i #include <omp.h> już nie => chronimy je przez
//       #ifdef _OPENMP  (makro definiowane przez kompilator przy -fopenmp).
//
// Sprawdź obie wersje:
//   g++-16 -fopenmp -O2 03_zad4_17_kompilacja_warunkowa.cpp -o a_omp && ./a_omp
//   g++-16          -O2 03_zad4_17_kompilacja_warunkowa.cpp -o a_seq && ./a_seq
//
// UWAGA na błąd w skrypcie (Listing 4.2): `float s;` nie jest inicjowane przed
// regionem, ale działa, bo s jest zmienną redukcyjną (kopie prywatne startują od 0,
// a każdy wątek i tak przypisuje s=...). Bezpieczniej zainicjować s=0 przed regionem.
// =============================================================================
#include <cstdio>
#include <cmath>
#ifdef _OPENMP
#include <omp.h>
#endif

float f(float x) { return sinf(x); }

int main() {
    int iam = 0, np = 1;             // wartości domyślne dla wersji sekwencyjnej
    float a = 0, b = 1;
    float s = 0;                     // inicjalizacja (poprawka względem skryptu)

    // Całka ∫_a^b f(x)dx = Σ_{k=0}^{p-1} ∫_{x_k}^{x_{k+1}} f(x)dx,
    // gdzie każdy wątek liczy JEDEN podprzedział metodą trapezów: h*(f(xa)+f(xb))/2.
    #pragma omp parallel private(np, iam) shared(a, b) reduction(+ : s)
    {
        #ifdef _OPENMP
        iam = omp_get_thread_num();
        np  = omp_get_num_threads();
        #endif                       // bez OpenMP: iam=0, np=1 => jeden podprzedział [a,b]
        float h  = (b - a) / np;
        float xa = a + iam * h;
        float xb = xa + h;
        s = 0.5f * h * (f(xa) + f(xb));   // wynik wątku; reduction(+) je zsumuje
    }
    // Wartość dokładna: 1 - cos(1) = 0.459697...
    printf("Calka = %f   (dokladnie %f)\n", s, 1.0 - cos(1.0));
    // Przy małej liczbie wątków przybliżenie jest grube - to tylko ilustracja składni.

    #ifdef _OPENMP
    printf("(skompilowano Z OpenMP)\n");
    #else
    printf("(skompilowano BEZ OpenMP)\n");
    #endif
    return 0;
}
