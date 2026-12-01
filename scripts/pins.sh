# Shared by setup and the installation check. Pass the checkout as the first argument.
source_names=(atlas-mlir merlin model2MLIR atlas-torchao Baremetal-IDE npu_model riscv-isa-sim)
git_excludes=(':(exclude,icase)*hammer*' ':(exclude,icase)*vlsi*'
              ':(exclude,icase)*tstech16c*' ':(exclude,icase)*tstech16i*')

fingerprint() {
  sha256sum "$@" | cut -d' ' -f1 | sha256sum | cut -d' ' -f1
}

conda_fingerprint() {
  fingerprint "$1"/locks/conda-*.txt
}

build_fingerprint() {
  fingerprint "$1"/locks/pip-*.txt "$2" "$1/locks/memory-qualification.json" \
    "$1/setup.sh" "$1/.gitmodules" "$1/scripts/pins.sh" "$1/scripts/submodules.sh" \
    "$1/pyproject.toml"
}

checkout_pins() {
  local name
  for name in "${source_names[@]}"; do
    git -C "$1/sources/$name" rev-parse HEAD || return
  done
}

recorded_pins() {
  local entries name
  entries=$(git -C "$1" ls-files --stage -- sources "${git_excludes[@]}") || return
  for name in "${source_names[@]}"; do
    awk -v path="sources/$name" '$1 == "160000" && $3 == 0 && $4 == path {print $2}' <<< "$entries"
  done
}
