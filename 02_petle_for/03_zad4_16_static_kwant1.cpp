// =============================================================================
// ZADANIE 4.16 – przykład pętli, która szybciej działa z schedule(static,1)
//                niż z schedule(static) (podział na ciągłe, równe bloki)
// =============================================================================
// POMYSŁ: koszt iteracji i rośnie wraz z i (np. pętla trójkątna: wewnętrzna pętla
//   robi i obrotów). Wtedy
//     static      → ostatni wątek dostaje najcięższy, ostatni blok => reszta czeka,
//     static,1    → iteracje „lekkie” i „ciężkie” rozdane na zmianę => równe obciążenie.
//   Typowy przykład: macierz trójkątna, suma elementów pod przekątną, mnożenie
//   macierzy dolnotrójkątnej przez wektor.
//
// Dlaczego nie dynamic? Dynamic by też wyrównał, ale ma narzut na kolejkę;
// static,1 daje wyrównanie BEZ narzutu, bo wzorzec kosztu jest znany z góry.
// =============================================================================
#include <cstdio>
#include <vector>
#include <omp.h>
using namespace std;

// y = L * x, gdzie L jest dolnotrójkątna (wiersz i ma i+1 niezerowych elementów)
double lt_mult(const vector<double>& L, const vector<double>& x, vector<double>& y,
               int n, int rodzaj /*0=static 1=static,1 2=dynamic*/) {
    double t0 = omp_get_wtime();
    if (rodzaj == 0) {
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < n; i++) {
            double s = 0;
            for (int j = 0; j <= i; j++) s += L[(size_t)i * n + j] * x[j];
            y[i] = s;
        }
    } else if (rodzaj == 1) {
        #pragma omp parallel for schedule(static, 1)
        for (int i = 0; i < n; i++) {
            double s = 0;
            for (int j = 0; j <= i; j++) s += L[(size_t)i * n + j] * x[j];
            y[i] = s;
        }
    } else {
        #pragma omp parallel for schedule(dynamic, 16)
        for (int i = 0; i < n; i++) {
            double s = 0;
            for (int j = 0; j <= i; j++) s += L[(size_t)i * n + j] * x[j];
            y[i] = s;
        }
    }
    return omp_get_wtime() - t0;
}

int main() {
    const int n = 12000;
    vector<double> L((size_t)n * n, 1.0), x(n, 1.0), y(n);
    printf("Wątków: %d, n = %d (macierz dolnotrójkątna)\n", omp_get_max_threads(), n);

    // rozgrzewka
    lt_mult(L, x, y, 2000, 0);

    double t_static  = lt_mult(L, x, y, n, 0);
    double t_static1 = lt_mult(L, x, y, n, 1);
    double t_dyn     = lt_mult(L, x, y, n, 2);
    printf("schedule(static)      : %.4f s\n", t_static);
    printf("schedule(static, 1)   : %.4f s   <- szybciej (równe obciążenie)\n", t_static1);
    printf("schedule(dynamic, 16) : %.4f s\n", t_dyn);

    // poprawność: y[i] = i+1
    bool ok = true;
    for (int i = 0; i < n; i++) ok &= (y[i] == i + 1);
    printf("%s\n", ok ? "OK" : "BLAD");

    // Dlaczego: przy T wątkach i static wątek T-1 liczy ~ (2T-1)/T^2 całej pracy,
    // a wątek 0 tylko ~1/T^2. Dla T=4: wątek 3 ma 7/16 pracy, wątek 0 – 1/16.
    return ok ? 0 : 1;
}
