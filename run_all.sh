#!/bin/bash
# Kompiluje i uruchamia wszystkie programy w kolokwium/.
#   ./run_all.sh            – kompiluje i uruchamia wszystko (krótkie dane)
#   ./run_all.sh 03_redukcje  – tylko jeden katalog
#   ./run_all.sh -c         – tylko kompilacja
# Kompilator: g++-16 (Homebrew); zmień przez CXX=g++ ./run_all.sh
cd "$(dirname "$0")" || exit 1
CXX=${CXX:-g++-16}
FLAGS="-std=c++17 -fopenmp -O2 -Wall -Wextra -Wno-unknown-pragmas -Wno-deprecated-openmp -Wno-unused-but-set-variable"
ONLY_COMPILE=0
[ "$1" = "-c" ] && { ONLY_COMPILE=1; shift; }
# domyślnie bez 09 (Twoje oryginały: zad48 liczy 1e10 punktów – bardzo długo); uruchom ręcznie: ./run_all.sh 09_twoje_rozwiazania_z_zajec
DIRS=${1:-$(ls -d 0[1-8]_*/ 10_*/ | tr -d /)}
mkdir -p build
fail=0
for d in $DIRS; do
  for f in "$d"/*.cpp; do
    [ -e "$f" ] || continue
    exe="build/$(basename "${f%.cpp}")"
    echo "=================== $f"
    if ! $CXX $FLAGS "$f" -o "$exe"; then echo "!!! BLAD KOMPILACJI: $f"; fail=1; continue; fi
    [ $ONLY_COMPILE = 1 ] && continue
    if ! OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} "$exe" < /dev/null; then
      echo "!!! BLAD URUCHOMIENIA / TESTU: $f"; fail=1
    fi
  done
done
[ $fail = 0 ] && echo "######## WSZYSTKO OK" || echo "######## SA BLEDY"
exit $fail
