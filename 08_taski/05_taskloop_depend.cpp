// =============================================================================
// 05_taskloop_depend.cpp – taskloop (grainsize/num_tasks), depend(in/out/inout),
//                          taskyield, priority
// =============================================================================
#include <cstdio>
#include <vector>
#include <omp.h>
using namespace std;

int main() {
    omp_set_num_threads(4);
    bool ok = true;

    // ---------- (1) taskloop: pętla podzielona na zadania ----------
    //   grainsize(g) – ile iteracji na zadanie;  num_tasks(k) – ile zadań w sumie
    //   (jak `omp for`, ale: wykonywane jako taski, bez stałego przydziału do wątków,
    //    pętla może być zagnieżdżona w tasku; domyślnie jest niejawny taskgroup)
    printf("--- taskloop ---\n");
    const int n = 1000000;
    vector<double> a(n);
    #pragma omp parallel
    {
        #pragma omp single
        {
            #pragma omp taskloop grainsize(10000)
            for (int i = 0; i < n; i++) a[i] = i * 0.5;
            // (niejawny taskgroup – po pętli wszystko policzone)
            double s = 0;
            for (int i = 0; i < n; i++) s += a[i];
            printf("suma = %.1f (oczekiwane %.1f)\n", s, 0.5 * (double)n * (n - 1) / 2);
            ok &= s == 0.5 * (double)n * (n - 1) / 2;
        }
    }

    // taskloop z redukcją (OpenMP 5.0)
    double suma = 0;
    #pragma omp parallel
    {
        #pragma omp single
        {
            #pragma omp taskloop num_tasks(8) reduction(+ : suma)
            for (int i = 0; i < n; i++) suma += a[i];
        }
    }
    printf("taskloop reduction: %.1f\n", suma);
    ok &= suma == 0.5 * (double)n * (n - 1) / 2;

    // ---------- (2) depend: graf zależności ----------
    //   a → b → d
    //   a → c → d   (b i c mogą działać równolegle; d czeka na b i c)
    printf("--- depend ---\n");
    int A = 0, B = 0, C = 0, D = 0;
    #pragma omp parallel
    {
        #pragma omp single
        {
            #pragma omp task depend(out : A)
            { A = 1; }
            #pragma omp task depend(in : A) depend(out : B)
            { B = A + 10; }
            #pragma omp task depend(in : A) depend(out : C)
            { C = A + 100; }
            #pragma omp task depend(in : B, C) depend(out : D)
            { D = B + C; }
        }
    }
    printf("A=%d B=%d C=%d D=%d (oczekiwane 1 11 101 112)\n", A, B, C, D);
    ok &= (A == 1 && B == 11 && C == 101 && D == 112);

    // ---------- (3) pipeline: ten sam depend(inout) na elemencie wymusza kolejność ----------
    printf("--- depend inout: kolejnosc na jednej zmiennej ---\n");
    int x = 1;
    #pragma omp parallel
    {
        #pragma omp single
        {
            #pragma omp task depend(inout : x)
            x = x + 1;          // 2
            #pragma omp task depend(inout : x)
            x = x * 10;         // 20
            #pragma omp task depend(inout : x)
            x = x - 5;          // 15
        }
    }
    printf("x = %d (oczekiwane 15 – kolejność zachowana)\n", x);
    ok &= x == 15;

    // ---------- (4) priority – podpowiedź dla schedulera ----------
    // #pragma omp task priority(10)  – wyższy priorytet zadania (wymaga OMP_MAX_TASK_PRIORITY>0)

    printf("%s\n", ok ? "OK" : "BLAD");
    return ok ? 0 : 1;
}
