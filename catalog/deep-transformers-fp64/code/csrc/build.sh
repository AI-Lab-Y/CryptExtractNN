#!/usr/bin/env bash
set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"
OS="$(uname -s)"

# Note: -fno-fast-math -ffp-contract=off is CRITICAL for exact Knuth/Dekker double-double transforms!
if [[ "$OS" == "Darwin" ]]; then
    clang -O3 -fno-fast-math -ffp-contract=off -shared -fPIC \
        -I/opt/homebrew/include -L/opt/homebrew/lib \
        -Wl,-rpath,/opt/homebrew/lib \
        "$DIR/transformer_oracle.c" \
        -framework Accelerate -lmpfr -lgmp -lm -lpthread \
        -o "$DIR/libtransformer_oracle.dylib"
    echo "Built $DIR/libtransformer_oracle.dylib successfully."

    clang -O3 -shared -fPIC \
        "$DIR/fast_oracle.c" \
        -framework Accelerate -lm \
        -o "$DIR/libfast_oracle.dylib"
    echo "Built $DIR/libfast_oracle.dylib successfully."
else
    MKLROOT="${MKLROOT:-/data/apps/oneAPI/2025.3.2.21/mkl/latest}"
    MPFR_PREFIX="${MPFR_PREFIX:-/data/run01/scwd015/mpfr_local}"
    BLAS_INC="-I${MKLROOT}/include"
    BLAS_LIB="-L${MKLROOT}/lib -Wl,-rpath,${MKLROOT}/lib -Wl,--no-as-needed -lmkl_intel_lp64 -lmkl_sequential -lmkl_core -ldl"
    BLAS_DEF="-DUSE_MKL"
    if [[ ! -f "${MKLROOT}/include/mkl_cblas.h" ]]; then
        BLAS_INC=""
        BLAS_LIB="-lopenblas"
        BLAS_DEF=""
    fi
    MPFR_INC=""
    MPFR_LIB="-lmpfr -lgmp"
    if [[ -f "${MPFR_PREFIX}/include/mpfr.h" ]]; then
        MPFR_INC="-I${MPFR_PREFIX}/include"
        MPFR_LIB="-L${MPFR_PREFIX}/lib -Wl,-rpath,${MPFR_PREFIX}/lib -lmpfr -lgmp"
    fi
    gcc -O3 -march=x86-64-v3 -mfma -fno-fast-math -ffp-contract=off -shared -fPIC \
        $BLAS_DEF $BLAS_INC $MPFR_INC \
        "$DIR/transformer_oracle.c" \
        $BLAS_LIB $MPFR_LIB -lm -lpthread \
        -o "$DIR/libtransformer_oracle.so"
    echo "Built $DIR/libtransformer_oracle.so successfully."

    if gcc -O3 -march=x86-64-v3 -mfma -shared -fPIC \
        $BLAS_DEF $BLAS_INC \
        "$DIR/fast_oracle.c" \
        $BLAS_LIB -lm \
        -o "$DIR/libfast_oracle.so" 2>/dev/null; then
        echo "Built $DIR/libfast_oracle.so successfully."
    else
        echo "Note: skipped optional libfast_oracle.so (not required by R1SP benchmarks)."
    fi
fi
