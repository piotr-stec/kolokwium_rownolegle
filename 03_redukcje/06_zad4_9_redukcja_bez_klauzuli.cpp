// =============================================================================
// ZADANIE 4.9 – redukcja BEZ klauzuli reduction  (skrypt 4.6.3 + 4.7 zamki)
// =============================================================================
// Zadanie: suma Σ a[i], wszystkimi sposobami. Każdy wątek liczy sumę CZĘŚCIOWĄ na
// zmiennej prywatnej, a potem trzeba ją bezpiecznie dodać do wyniku wspólnego.
//
//  V0  reduction(+)                  – wzorzec do porównania
//  V1  prywatna suma + critical      – skrypt 4.6.3 (każdy wątek wchodzi RAZ)
//  V2  prywatna suma + atomic        – szybsze niż critical (pojedyncza aktualizacja)
//  V3  prywatna suma + zamek (lock)  – skrypt 4.7
//  V4  tablica sum częściowych       – sum[tid], potem master dodaje (bez synchronizacji
//                                     w czasie pętli; uwaga na FALSE SHARING → padding)
//  V5  ZŁA: critical w pętli          – poprawna, ale SEKWENCYJNA (skrypt: „właściwie
//                                     będzie działać sekwencyjnie”) – wolniejsza niż 1 wątek!
//  V6  ZŁA: brak synchronizacji       – wyścig danych, wynik błędny (pokazujemy dla nauki)
//
// Kluczowa myśl: synchronizacja kosztuje, więc rób ją RZADKO – raz na wątek, nie raz
// na element.
// =============================================================================
#include <cstdio>
#include <vector>
#include <omp.h>
using namespace std;

typedef long long ll;

ll v0(const vector<ll>& a) {
    ll s = 0; int n = a.size();
    #pragma omp parallel for reduction(+ : s)
    for (int i = 0; i < n; i++) s += a[i];
    return s;
}

ll v1_critical(const vector<ll>& a) {
    ll sum = 0; int n = a.size();
    #pragma omp parallel shared(sum)
    {
        ll priv_sum = 0;                          // prywatna (zadeklarowana w bloku)
        #pragma omp for nowait                    // nowait: nie czekamy po pętli
        for (int i = 0; i < n; i++) priv_sum += a[i];

        #pragma omp critical                      // tylko jeden wątek naraz dodaje
        {
            sum += priv_sum;
        }
    }
    return sum;
}

ll v2_atomic(const vector<ll>& a) {
    ll sum = 0; int n = a.size();
    #pragma omp parallel shared(sum)
    {
        ll priv_sum = 0;
        #pragma omp for nowait
        for (int i = 0; i < n; i++) priv_sum += a[i];

        #pragma omp atomic                        // atomowe  sum += priv_sum
        sum += priv_sum;
    }
    return sum;
}

ll v3_lock(const vector<ll>& a) {
    ll sum = 0; int n = a.size();
    omp_lock_t lck;
    omp_init_lock(&lck);                          // inicjalizacja PRZED regionem
    #pragma omp parallel shared(sum, lck)
    {
        ll priv_sum = 0;
        #pragma omp for nowait
        for (int i = 0; i < n; i++) priv_sum += a[i];

        omp_set_lock(&lck);                       // czeka, aż zamek wolny
        sum += priv_sum;
        omp_unset_lock(&lck);                     // zwolnienie – ZAWSZE!
    }
    omp_destroy_lock(&lck);
    return sum;
}

// padding do rozmiaru linii cache (64 B), żeby sąsiednie wątki nie pisały do jednej linii
struct alignas(64) Padded { ll v; };

ll v4_tablica_czesciowych(const vector<ll>& a) {
    int n = a.size();
    int T = omp_get_max_threads();
    vector<Padded> part(T);
    for (auto& p : part) p.v = 0;
    #pragma omp parallel
    {
        int t = omp_get_thread_num();
        ll lok = 0;                               // lokalnie (rejestr), potem 1 zapis
        #pragma omp for
        for (int i = 0; i < n; i++) lok += a[i];
        part[t].v = lok;                          // każdy wątek pisze do SWOJEGO elementu
    }                                             // bariera na końcu regionu
    ll sum = 0;
    for (int t = 0; t < T; t++) sum += part[t].v; // sekwencyjnie (T małe)
    return sum;
}

ll v5_zla_critical_w_petli(const vector<ll>& a) {
    ll sum = 0; int n = a.size();
    #pragma omp parallel for
    for (int i = 0; i < n; i++) {
        #pragma omp critical                      // KAŻDA iteracja czeka w kolejce
        sum += a[i];
    }
    return sum;
}

ll v6_wyscig(const vector<ll>& a) {
    ll sum = 0; int n = a.size();
    #pragma omp parallel for                      // BŁĄD: sum shared, brak synchronizacji
    for (int i = 0; i < n; i++) sum += a[i];
    return sum;
}

template <class F>
void test(const char* nazwa, F f, const vector<ll>& a, ll oczek, bool musi_byc_ok = true, bool* ok = nullptr) {
    double t0 = omp_get_wtime();
    ll r = f(a);
    double dt = omp_get_wtime() - t0;
    printf("%-34s suma=%-12lld %s  %.4fs\n", nazwa, r, r == oczek ? "poprawnie " : "BLEDNIE  ", dt);
    if (musi_byc_ok && ok && r != oczek) *ok = false;
}

int main() {
    const int n = 20000000;
    vector<ll> a(n);
    for (int i = 0; i < n; i++) a[i] = 1 + (i % 10);
    ll oczek = 0;
    for (ll x : a) oczek += x;

    bool ok = true;
    test("V0 reduction(+)", v0, a, oczek, true, &ok);
    test("V1 prywatna + critical", v1_critical, a, oczek, true, &ok);
    test("V2 prywatna + atomic", v2_atomic, a, oczek, true, &ok);
    test("V3 prywatna + zamek (lock)", v3_lock, a, oczek, true, &ok);
    test("V4 tablica sum czesciowych", v4_tablica_czesciowych, a, oczek, true, &ok);
    vector<ll> mala(a.begin(), a.begin() + 2000000);
    ll oczek_mala = 0; for (ll x : mala) oczek_mala += x;
    test("V5 ZLA: critical w petli (2e6)", v5_zla_critical_w_petli, mala, oczek_mala, true, &ok);
    test("V6 ZLA: wyscig (moze byc bledne)", v6_wyscig, a, oczek, false, &ok);

    printf("%s\n", ok ? "OK" : "BLAD");
    return ok ? 0 : 1;
}
