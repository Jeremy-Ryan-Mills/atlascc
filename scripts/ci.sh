#!/usr/bin/env bash
set -euo pipefail
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
source "$HERE/scripts/pins.sh"
usage() { echo 'Usage: scripts/ci.sh [--shared INSTALL_CHECKOUT] /absolute/new/folder' >&2; exit 2; }
shared=
if [[ ${1:-} = --shared ]]; then
  [[ $# = 3 ]] || usage
  shared=$2
  shift 2
fi
[[ $# = 1 ]] || usage
work=$1
case "${work,,}/${shared,,}" in *hammer*|*vlsi*|*tstech16c*|*tstech16i*) exit 2;; esac
[[ $work = /* && ! -e $work && ! -L $work ]] || { echo 'Folder must be absolute and fresh' >&2; exit 2; }
mkdir -p "$work"
status=FAIL
trap 'printf "%s\n" "$status" > "$work/status"' EXIT
exec > >(tee "$work/check.log") 2>&1
revision=$(git -C "$HERE" rev-parse HEAD)
printf 'atlascc revision: %s\n' "$revision"
if [[ -n $shared ]]; then
  stale() { echo "Shared install is stale ($1)" >&2; exit 1; }
  shared=$(cd -- "$shared" && pwd -P) || stale 'source checkout'
  source "$shared/activate"
  [[ ${ATLASCC_SOURCE_ROOT:-} = "$shared" ]] || stale 'source checkout'
  requested=$(git -C "$shared" -c safe.directory="$shared" rev-parse HEAD) || stale 'checkout revision'
  [[ $requested = "$revision" && ${ATLASCC_INSTALLED_REVISION:-} = "$requested" ]] || stale 'checkout revision'
  install=$ATLASCC_INSTALL_ROOT
  [[ $(cat "$install/.pins-conda") = "$(conda_fingerprint "$HERE")" ]] || stale 'conda locks'
  recorded_pins "$HERE" > "$work/source-revisions"
  checkout_pins "$shared" > "$work/installed-revisions"
  cmp -s "$work/source-revisions" "$work/installed-revisions" || stale 'submodule revisions'
  expected=$(build_fingerprint "$HERE" "$work/source-revisions")
  [[ $(cat "$install/.pins-build") = "$expected" &&
     $(build_fingerprint "$shared" "$work/installed-revisions") = "$expected" ]] || stale 'build inputs'
  [[ $(command -v atlascc) = "$install/venv/bin/atlascc" ]] || stale 'atlascc entry point'
  printf 'atlascc installed revision: %s\n' "$requested"
  python -I "$HERE/scripts/verify_install.py"
else
  git -C "$HERE" clone --no-checkout --no-hardlinks "$HERE" "$work/repo"
  git -C "$work/repo" checkout HEAD -- . "${git_excludes[@]}"
  HERE=$work/repo
  export ATLASCC_PREFIX=$work/install
  "$HERE/setup.sh"
  source "$HERE/activate"
fi

for name in k32 k64 k32-jtag; do
  width=32
  transport=spi
  flags=()
  case "$name" in
    k64) width=64;;
    k32-jtag) transport=jtag; flags+=(--jtag);;
  esac
  export_dir=$work/k$width-export
  if [[ $name != k32-jtag ]]; then
    python "$HERE/examples/export_k32.py" "$export_dir" "$width"
  fi
  atlascc deploy "$export_dir" -o "$work/$name" "${flags[@]}"
  atlascc run "$work/$name" --simulate | tee "$work/$name-run.log"
  python "$HERE/scripts/check_evidence.py" "$work/$name" "$work/$name-run.log" "$transport"
done
(cd "$HERE" && ATLAS_DDR_DEPLOYMENT="$work/k32" python -m pytest tests)
status=PASS
