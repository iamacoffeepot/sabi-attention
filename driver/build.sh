#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DRIVER="$ROOT/driver"
TARGET_DIR="$DRIVER/target"

MODE="all"
SABI="${SABI_ROOT:-}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        wasm|native|all)
            MODE="$1"
            shift
            ;;
        --sabi)
            SABI="$2"
            shift 2
            ;;
        -h|--help)
            echo "Usage: ./driver/build.sh [wasm|native|all] [--sabi <path-to-sabi-checkout>]"
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            exit 1
            ;;
    esac
done

if [[ -z "$SABI" ]]; then
    if [[ -L "$DRIVER/sabi" || -d "$DRIVER/sabi" ]]; then
        SABI="$(cd "$DRIVER/sabi" && pwd)"
    elif [[ -d "$ROOT/../sabi" ]]; then
        SABI="$(cd "$ROOT/../sabi" && pwd)"
    else
        echo "Missing Sabi checkout. Pass --sabi <path> or set SABI_ROOT=<path>." >&2
        exit 1
    fi
fi

SABI="$(cd "$SABI" && pwd)"
ln -sfn "$SABI" "$DRIVER/sabi"

UNWIND_SYSROOT="$SABI/build/sysroots/wasm32-wasip1-compiler"
TOOLCHAIN="${SABI_TOOLCHAIN:-1.100.1}"

VERBOSE="$(rustc "+$TOOLCHAIN" -vV)"
RELEASE="$(echo "$VERBOSE" | awk '/^release: /{print $2}')"
COMMIT="$(echo "$VERBOSE" | awk '/^commit-hash: /{print $2}')"
DATE="$(echo "$VERBOSE" | awk '/^commit-date: /{print $2}')"
HOST_TRIPLE="$(echo "$VERBOSE" | awk '/^host: /{print $2}')"
VERSION_LINE="$(rustc "+$TOOLCHAIN" -V)"
CFG_VERSION="${VERSION_LINE#rustc }"

export RUSTC_BOOTSTRAP=1
export CFG_RELEASE="$RELEASE"
export CFG_RELEASE_CHANNEL="stable"
export CFG_VERSION="$CFG_VERSION"
export CFG_VER_HASH="$COMMIT"
export CFG_VER_DATE="$DATE"
export CFG_VIRTUAL_RUST_SOURCE_BASE_DIR="/rustc/$COMMIT"
export CFG_VIRTUAL_RUSTC_DEV_SOURCE_BASE_DIR="/rustc-dev/$COMMIT"
export CARGO_TARGET_DIR="$TARGET_DIR"

cd "$DRIVER"

if [[ "$MODE" == "wasm" || "$MODE" == "all" ]]; then
    if [[ ! -d "$UNWIND_SYSROOT" ]]; then
        echo "Missing Sabi wasm32-wasip1 unwinding sysroot at $UNWIND_SYSROOT (build Sabi first)." >&2
        exit 1
    fi
    echo "==> building analyse.wasm (rustc $RELEASE, wasm32-wasip1)"
    CFG_COMPILER_HOST_TRIPLE="wasm32-wasip1"     RUSTC_WRAPPER="$DRIVER/rustc-any-directory"     RP_FACTORY_REPOSITORY="$SABI"     CARGO_TARGET_WASM32_WASIP1_RUSTFLAGS="--sysroot=$UNWIND_SYSROOT -Cpanic=unwind -Clink-arg=-zstack-size=67108864 -Clink-arg=--export=__stack_pointer -Cllvm-args=-phi-elim-split-all-critical-edges -Ctarget-feature=+simd128,+relaxed-simd,+nontrapping-fptoint,+sign-ext,+bulk-memory,+mutable-globals,+exception-handling -Ccodegen-units=16 -Cmetadata=sabi-attention-1"     cargo "+$TOOLCHAIN" build --release --target wasm32-wasip1 -p sabi-attention-driver --bin analyse
    echo "built: $TARGET_DIR/wasm32-wasip1/release/analyse.wasm"
fi

if [[ "$MODE" == "native" || "$MODE" == "all" ]]; then
    echo "==> building sabi-attention-rustc (rustc $RELEASE, $HOST_TRIPLE)"
    CFG_COMPILER_HOST_TRIPLE="$HOST_TRIPLE"     cargo "+$TOOLCHAIN" build --release --target "$HOST_TRIPLE" -p sabi-attention-driver --bin sabi-attention-rustc
    echo "built: $TARGET_DIR/$HOST_TRIPLE/release/sabi-attention-rustc"
fi
