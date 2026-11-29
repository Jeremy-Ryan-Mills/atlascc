#!/usr/bin/env bash
# Install atlascc and the tools it runs into .atlascc beside this file (or into $ATLASCC_PREFIX).
# Needs Linux x86-64, bash, git, and conda, mamba, or micromamba on PATH. Rerunning resumes after the last finished step.
set -euo pipefail

TORCHAO=6400f1258dadc7c14ce623320062adda42cd826f       # atlas-torchao exporter commit that atlas-mlir pins
TORCH_INDEX=https://download.pytorch.org/whl/cpu

HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
L=$HERE/pins
P=${ATLASCC_PREFIX:-$HERE/.atlascc}
no_space() {  # the conda-forge compilers cannot run from a prefix whose path contains whitespace
  case "$1" in *[[:space:]]*)
    echo "atlascc setup: the install prefix $1 contains whitespace, which the conda-forge compilers cannot run from; set ATLASCC_PREFIX to a path without spaces" >&2
    exit 1;;
  esac
}
no_space "$P"
mkdir -p "$P"
P=$(cd -- "$P" && pwd -P)
no_space "$P"
LOG=$P/setup.log
step() { echo "atlascc setup: $*" | tee -a "$LOG"; }
die() { echo "atlascc setup: $*" | tee -a "$LOG" >&2; exit 1; }
done_mark() { touch "$P/.done-$1"; }
is_done() { test -e "$P/.done-$1"; }
q() { printf '%q' "$1"; }  # shell-quote one path

test "$(uname -s)-$(uname -m)" = Linux-x86_64 || die "only Linux x86-64 is supported"
command -v git > /dev/null || die "git is required"
CONDA=${ATLASCC_CONDA:-}
if test -z "$CONDA"; then
  for candidate in micromamba mamba conda; do
    if command -v "$candidate" > /dev/null; then CONDA=$(command -v "$candidate"); break; fi
  done
fi
test -n "$CONDA" || die "conda, mamba, or micromamba is required (Miniforge provides conda and mamba)"
step "prefix $P, package manager $CONDA"

export PYTHONNOUSERSITE=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONDONTWRITEBYTECODE=1
export CONDA_PKGS_DIRS=$P/conda-pkgs MAMBA_ROOT_PREFIX=$P/mamba-root
export PIP_CACHE_DIR=$P/cache/pip XDG_CACHE_HOME=$P/cache TMPDIR=$P/tmp
rm -f "$P/.done-setup"
mkdir -p "$TMPDIR" "$P/src" "$P/bin" "$P/wheels"
unset PYTHONPATH PYTHONHOME VIRTUAL_ENV CONDA_PREFIX ATLAS_MODEL_CHECKER

# A resumed setup must never keep a stage built from other pins. The conda locks fingerprint the environments; the
# pip locks, allowlists (with their commits), exporter pins, and qualification inputs fingerprint everything built
# after them. When a fingerprint differs from the one recorded, the stages it covers lose their markers and rebuild.
fingerprint() { sha256sum "$@" | cut -d' ' -f1 | sha256sum | cut -d' ' -f1; }
conda_pins=$(fingerprint "$L"/conda-*.txt)
printf '%s\n' "$TORCHAO" > "$P/tmp/exporter-pins"
build_pins=$(fingerprint "$L"/pip-*.txt "$L"/source-*.txt "$P/tmp/exporter-pins" "$L/memory-qualification.json")
if test "$(cat "$P/.pins-conda" 2> /dev/null)" != "$conda_pins"; then
  test ! -e "$P/.pins-conda" || step "the conda locks changed since the last setup; rebuilding every stage"
  rm -f "$P"/.done-*
  echo "$conda_pins" > "$P/.pins-conda"
fi
if test "$(cat "$P/.pins-build" 2> /dev/null)" != "$build_pins"; then
  test ! -e "$P/.pins-build" || step "the pins changed since the last setup; rebuilding the wheel, both Python environments, the crates, and the qualification"
  rm -f "$P/.done-wheel" "$P/.done-venv" "$P/.done-env-checker" "$P/.done-checker-python" "$P/.done-cargo" \
    "$P/.done-qualification" "$P/.done-spike"
  echo "$build_pins" > "$P/.pins-build"
fi

# Conda environments come from explicit lock files: exact package files, each checked against its MD5 digest.
env_create() {  # env_create NAME
  is_done "env-$1" && return
  rm -rf "$P/envs/$1"
  step "creating the $1 environment"
  "$CONDA" create -y -q -p "$P/envs/$1" --file "$L/conda-$1.txt" >> "$LOG" 2>&1 \
    || die "creating the $1 environment failed; see $LOG"
  done_mark "env-$1"
}
pip_locked() {  # pip_locked PYTHON LOCK: exact versions, each wheel checked against its SHA-256
  "$1" -m pip install -q --require-hashes --no-deps --only-binary :all: --extra-index-url "$TORCH_INDEX" -r "$L/$2"
}

# Every source is a checkout of one pinned commit restricted to an audited allowlist, pins/source-NAME.txt, the exact
# tracked files that dependency needs. tools/intake.py does every check and fails closed. Before fetching, the server
# must advertise filtering; the fetch is shallow and blob-filtered; the object store must then hold no file contents;
# and the allowlist is the sparse set before checkout. So only allowlisted file contents are downloaded and written.
# Git still downloads the commit's tree objects, which name every path in it.
# Temporary: the Baremetal-IDE allowlist keeps every file of platform/penguin26, driver, glossy, and lib, plus the
# top-level CMake files and the app, example, and test files that the top-level CMakeLists.txt configures. A
# source manifest that the deployment target declares, listing the platform files its builds read, replaces it.
allow_field() { sed -n '1s/^# atlascc allowlist //p' "$L/source-$1.txt" | cut -d' ' -f"$2"; }
intake() { "$INTAKE_PY" -I "$HERE/tools/intake.py" "$@"; }
sparse_init() {  # sparse_init NAME DIR: an empty repository whose sparse set is the allowlist
  rm -rf "$2"
  git init -q "$2"
  git -C "$2" config core.sparseCheckout true
  cp "$L/source-$1.txt" "$2/.git/info/sparse-checkout"
  git -C "$2" remote add origin "$(allow_field "$1" 2)"
}
fetch_filtered() {  # fetch_filtered DIR COMMIT
  intake filter-capable "$(git -C "$1" config remote.origin.url)" &&
    git -C "$1" -c protocol.version=2 fetch -q --depth 1 --filter=blob:none origin "$2" &&
    intake no-blobs "$1"
}
source_checkout() {  # source_checkout NAME DIR; an existing checkout is kept only when intake accepts it
  local commit
  commit=$(allow_field "$1" 3)
  intake check "$1" "$2" 2> /dev/null && return
  step "fetching $1 $commit"
  { sparse_init "$1" "$2" && fetch_filtered "$2" "$commit" && git -C "$2" checkout -q --detach "$commit"; } >> "$LOG" 2>&1 \
    || die "fetching $1 failed; see $LOG"
  intake check "$1" "$2" >> "$LOG" 2>&1 || die "$1 is not its pinned, allowlisted checkout; see $LOG"
}

# 1. Toolchains: MLIR, CMake, Rust, and a C++ compiler to build atlas-opt; the RISC-V tools; Python 3.14 and the
#    C compiler the exactness checker is qualified with.
env_create build
env_create riscv
env_create checker
B=$P/envs/build C=$P/envs/checker R=$P/envs/riscv
INTAKE_PY=$B/bin/python
for tool in gcc ar ld objcopy; do
  test -x "$R/riscv-tools/bin/riscv64-unknown-elf-$tool" || die "riscv64-unknown-elf-$tool is missing from $R/riscv-tools/bin"
  ! ldd "$R/riscv-tools/bin/riscv64-unknown-elf-$tool" | grep -q 'not found' || die "riscv64-unknown-elf-$tool cannot load its libraries"
done
for tool in cmake make ninja cargo rustc dtc; do ln -sfn "$B/bin/$tool" "$P/bin/$tool"; done
# `atlascc run --simulate` compiles its Spike device plugin with `g++`, the compiler Spike is built with below.
ln -sfn "$B/bin/x86_64-conda-linux-gnu-g++" "$P/bin/g++"
# The checker compiles its arithmetic library with `cc` and binds that binary's hash in its qualification.
ln -sfn "$C/bin/x86_64-conda-linux-gnu-gcc" "$P/bin/cc"

# 2. Sources at their pinned commits.
for name in atlas-mlir merlin model2MLIR npu_model Baremetal-IDE riscv-isa-sim; do source_checkout "$name" "$P/src/$name"; done
A=$P/src/atlas-mlir
grep -Fq "merlin/archive/$(allow_field merlin 3).zip" "$A/pyproject.toml" || die "atlas-mlir does not pin this Merlin"
grep -Fq "model2MLIR.git@$(allow_field model2MLIR 3)" "$A/pyproject.toml" || die "atlas-mlir does not pin this model2MLIR"
grep -Fq "\"atlas-torchao\": \"$TORCHAO\"" "$A/python/atlas_mlir/provenance.py" || die "atlas-mlir does not pin atlas-torchao $TORCHAO"
grep -Fq "\"npu-model\": \"$(allow_field npu_model 3)\"" "$A/python/atlas_mlir/provenance.py" || die "atlas-mlir does not pin this npu_model"
test "$(allow_field atlas-torchao 3)" = "$TORCHAO" || die "the atlas-torchao allowlist is not for $TORCHAO"

# 3. Build the atlas-mlir wheel (atlas-opt, atlas-emit, atlascc) against the MLIR above.
if ! is_done wheel; then
  step "building the atlas-mlir wheel, which compiles atlas-opt"
  rm -f "$P"/wheels/atlas_mlir-*.whl
  ( export PATH=$P/bin:$B/bin:$PATH CC=$B/bin/x86_64-conda-linux-gnu-cc CXX=$B/bin/x86_64-conda-linux-gnu-c++
    export CMAKE_ARGS="-DMLIR_DIR=$(q "$B/lib/cmake/mlir") -DLLVM_DIR=$(q "$B/lib/cmake/llvm")"
    export CMAKE_BUILD_PARALLEL_LEVEL=${CMAKE_BUILD_PARALLEL_LEVEL:-4}
    pip_locked "$B/bin/python" pip-build.txt
    "$B/bin/python" -m pip wheel -q --no-deps --no-build-isolation -w "$P/wheels" "$A" ) >> "$LOG" 2>&1 \
    || die "building atlas-mlir failed; see $LOG"
  done_mark wheel
fi
WHEEL=$(ls "$P"/wheels/atlas_mlir-*.whl)

# 3a. Spike, which `atlascc run --simulate` runs the host program on. The locked riscv-tools package has none, so it is
#     built from its pinned checkout with the build environment's compiler, linked against that environment's C++
#     runtime, outside the checkout so intake still accepts it.
S=$P/spike
if ! is_done spike; then
  step "building Spike from riscv-isa-sim $(allow_field riscv-isa-sim 3)"
  rm -rf "$S" "$P/build/spike"
  mkdir -p "$P/build/spike"
  ( cd "$P/build/spike"
    export PATH=$P/bin:$B/bin:$PATH CC=$B/bin/x86_64-conda-linux-gnu-cc CXX=$B/bin/x86_64-conda-linux-gnu-c++
    export LDFLAGS="-Wl,-rpath,$B/lib"
    "$P/src/riscv-isa-sim/configure" --prefix="$S" --without-boost --without-boost-asio --without-boost-regex &&
      make -j"${CMAKE_BUILD_PARALLEL_LEVEL:-4}" && make install ) >> "$LOG" 2>&1 || die "building Spike failed; see $LOG"
  rm -rf "$P/build/spike"
  done_mark spike
fi
test -x "$S/bin/spike" && test -f "$S/include/riscv/extension.h" || die "Spike is missing from $S"
! ldd "$S/bin/spike" | grep -q 'not found' || die "Spike cannot load its libraries"

# 4. The compiler environment. Its dependencies come from pins/pip-compiler.txt, and the wheel goes in without
#    dependency resolution, because its Merlin and model2MLIR requirements are URLs that pip would unpack whole; their
#    allowlisted checkouts are installed instead.
#    Temporary: Merlin is an editable install because the Merlin package leaves out the host math sources its native
#    snapshot binds. A Merlin package that includes its host-math files, pinned by atlas-mlir, replaces this.
if ! is_done venv; then
  step "installing atlascc and its capture stack"
  rm -rf "$P/venv"
  "$B/bin/python" -m venv "$P/venv"
  { pip_locked "$P/venv/bin/python" pip-compiler.txt &&
    "$P/venv/bin/python" -m pip install -q --no-deps --no-build-isolation -e "$P/src/merlin" -e "$P/src/model2MLIR" &&
    "$P/venv/bin/python" -m pip install -q --no-deps "$WHEEL"; } >> "$LOG" 2>&1 || die "installing atlascc failed; see $LOG"
  # Merlin's setup.py stages its build under out/. The editable install maps only src/, so the staging goes.
  rm -rf "$P/src/merlin/out"
  done_mark venv
fi

# 5. The checker environment runs the pinned numerical model on Python 3.14.
if ! is_done checker-python; then
  step "installing the exactness checker environment"
  { pip_locked "$C/bin/python" pip-checker.txt &&
    "$C/bin/python" -m pip install -q --no-deps "$WHEEL" &&
    "$C/bin/python" -m pip install -q --no-deps --no-build-isolation -e "$P/src/merlin"; } >> "$LOG" 2>&1 \
    || die "installing the checker failed; see $LOG"
  rm -rf "$P/src/merlin/out"
  done_mark checker-python
fi

# 6. Rust crates for Merlin's egg bridge, fetched once against Cargo.lock's checksums so compiles run offline.
if ! is_done cargo; then
  step "fetching the Rust crates Merlin's native snapshot builds with"
  CARGO_HOME=$P/cargo PATH=$P/bin:$PATH cargo fetch --locked \
    --manifest-path "$P/src/merlin/src/merlin/compiler/semantic/egg_bridge/Cargo.toml" >> "$LOG" 2>&1 \
    || die "cargo fetch failed; see $LOG"
  done_mark cargo
fi

# 7. Environment file, and the atlascc front door.
cat > "$P/env.sh" <<EOF
# Written by setup.sh. Source ./activate beside setup.sh, which sources this file.
export ATLASCC_PREFIX=$(q "$P")
export PATH=$(q "$P/bin"):$(q "$P/venv/bin"):$(q "$R/riscv-tools/bin")\${PATH:+:\$PATH}
export ATLAS_NPU_MODEL_ROOT=$(q "$P/src/npu_model") NPU_MODEL_ROOT=$(q "$P/src/npu_model")
export ATLAS_BAREMETAL_IDE=$(q "$P/src/Baremetal-IDE") ATLAS_TORCHAO_ROOT=$(q "$P/src/atlas-torchao")
export ATLAS_MODEL_CHECKER_PYTHON=$(q "$C/bin/python") ATLAS_MODEL_CHECKER_PYTHONPATH=$(q "$P/src/npu_model")
export COMPOSED_MODEL_PYTHON=$(q "$C/bin/python") ATLAS_CHECKER_QUALIFICATION=$(q "$P/qualification")
export SPIKE=$(q "$S/bin/spike") SPIKE_INCLUDE=$(q "$S/include")
export CARGO_HOME=$(q "$P/cargo") CARGO_NET_OFFLINE=true
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
# atlascc reads the pinned checkouts with git, which refuses repositories owned by another user, so trust them for a shared install.
_atlascc_git=\${GIT_CONFIG_COUNT:-0}
export GIT_CONFIG_KEY_\$_atlascc_git=safe.directory GIT_CONFIG_VALUE_\$_atlascc_git=$(q "$P/src/*") GIT_CONFIG_COUNT=\$((_atlascc_git + 1))
unset _atlascc_git
unset ATLAS_MODEL_CHECKER ATLAS_OOT_BIN_DIR ATLAS_ROOT MERLIN_NATIVE_SNAPSHOT
EOF
# The atlascc front door, tools/atlascc_front.py, run through a launcher whose paths are shell-quoted.
cat > "$P/bin/atlascc" <<EOF
#!/usr/bin/env bash
exec $(q "$P/venv/bin/python") -I $(q "$HERE/tools/atlascc_front.py") "\$@"
EOF
chmod +x "$P/bin/atlascc"

# 8. Qualify the checker's native arithmetic against the original Python model with this install's `cc`.
#    atlas-mlir's qualify.py does it, run by path from the installed checker directory the deploy gate loads, so it
#    qualifies the same qualified_native_dot files. A new atlas-mlir pin changes pins/source-atlas-mlir.txt and reruns it.
#    The memory adapter receipt is not rerun: pins/memory-qualification.json was recorded once against the
#    pinned Merlin and npu_model sources and is reused, and the checker verifies it against those sources.
if ! is_done qualification; then
  step "qualifying the exactness checker arithmetic"
  rm -rf "$P/qualification" "$P/cache/native"
  exactness=$("$P/venv/bin/python" -I -c 'import importlib.util as u; print(u.find_spec("atlas_mlir").submodule_search_locations[0])')/exactness \
    || die "the installed atlas-mlir has no checker directory"
  PATH=$P/bin:$PATH PYTHONPATH=$P/src/npu_model "$C/bin/python" "$exactness/qualify.py" --model-root "$P/src/npu_model" \
    --model-pin "$(allow_field npu_model 3)" --compiler "$P/bin/cc" --out "$P/qualification" --cache "$P/cache/native" \
    >> "$LOG" 2>&1 || die "checker qualification failed; see $LOG"
  cp "$L/memory-qualification.json" "$P/qualification/"
  done_mark qualification
fi

# 9. The pinned atlas-torchao exporter that capture reads, and the reference submodules its metadata names.
# shellcheck source=/dev/null
source "$P/env.sh"
T=$P/src/atlas-torchao
reference_paths() {
  "$P/venv/bin/python" -I -c 'import sys; from atlas_mlir.torchao import reference_submodules; print(*reference_submodules(sys.argv[1]))' "$T"
}
exporter_ok() {  # the exporter and every reference its metadata names pass intake
  local refs path
  intake check atlas-torchao "$T" || return 1
  refs=$(reference_paths) || return 1
  for path in $refs; do intake check "$(basename "$path")" "$T/$path" || return 1; done
}
# Revalidated on every run, so an exporter or reference tree changed after setup is fetched again.
if ! exporter_ok 2> /dev/null; then
  step "fetching the pinned atlas-torchao exporter"
  sparse_init atlas-torchao "$T" >> "$LOG" 2>&1 || die "fetching atlas-torchao failed; see $LOG"
  fetch_filtered "$T" "$TORCHAO" >> "$LOG" 2>&1 \
    || die "fetching atlas-torchao failed; see $LOG"
  git -C "$T" checkout -q --detach "$TORCHAO" >> "$LOG" 2>&1 || die "checking out atlas-torchao failed; see $LOG"
  intake check atlas-torchao "$T" >> "$LOG" 2>&1 || die "atlas-torchao is not its pinned, allowlisted checkout; see $LOG"
  # The reference submodules, their commits, and their URLs come from the exporter's own metadata (its PINS table,
  # gitlinks, and .gitmodules, cross-checked by atlas_mlir.torchao); each must match an audited allowlist.
  refs=$(reference_paths) || die "the exporter's reference submodule metadata is inconsistent"
  for path in $refs; do
    name=$(basename "$path")
    commit=$(git -C "$T" ls-files --stage -- "${path%/*}" \
      ':(exclude,icase)*ham''mer*' ':(exclude,icase)*vl''si*' \
      ':(exclude,icase)*tstech''16c*' ':(exclude,icase)*tstech''16i*' \
      | awk -v path="$path" '$1 == 160000 && $4 == path {print $2}')
    url=$(git -C "$T" config -f .gitmodules --get "submodule.$path.url")
    test -f "$L/source-$name.txt" || die "no allowlist for the exporter reference $name"
    test "$(allow_field "$name" 2)" = "$url" && test "$(allow_field "$name" 3)" = "$commit" \
      || die "the exporter names $name $url $commit, which differs from its allowlist"
    git -C "$T" submodule -q init "$path"
    if test -d "$T/$path" && ! test -e "$T/$path/.git"; then rmdir "$T/$path"; fi
    source_checkout "$name" "$T/$path"
  done
  exporter_ok >> "$LOG" 2>&1 || die "the exporter checkouts fail intake; see $LOG"
fi
"$P/bin/atlascc" setup-capture >> "$LOG" 2>&1 || die "atlascc setup-capture refused the atlas-torchao checkout; see $LOG"
atlascc doctor --capture >> "$LOG" 2>&1 || die "atlascc doctor failed; see $LOG"
done_mark setup
step "done. In each new shell, run: source $HERE/activate"
