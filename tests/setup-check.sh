#!/usr/bin/env bash
set -euo pipefail
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
source "$repo/scripts/pins.sh"
scratch=$(mktemp -d "${TMPDIR:-/tmp}/atlascc-regression.XXXXXXXX")
cleanup() {
  find "$scratch" \( -iname '*hammer*' -o -iname '*vlsi*' -o -iname '*tstech16c*' -o -iname '*tstech16i*' \) -prune -o \
    \( -type d -print0 -o -exec rm -f -- '{}' + \) | tac -s '' | xargs -0 -r rmdir --
}
trap cleanup EXIT
mkdir -p "$scratch/setup/bin" "$scratch/mock"
cat > "$scratch/mock/uname" <<'STUB'
#!/usr/bin/env bash
echo Unsupported
STUB
cat > "$scratch/mock/hostname" <<'STUB'
#!/usr/bin/env bash
echo bwrc-ci-test
STUB
chmod +x "$scratch/mock/uname" "$scratch/mock/hostname"
for name in git atlascc atq; do
  printf 'unrelated %s\n' "$name" > "$scratch/setup/bin/$name"
  chmod +x "$scratch/setup/bin/$name"
done
rc=0
PATH="$scratch/mock:$PATH" ATLASCC_PREFIX="$scratch/setup" "$repo/setup.sh" > "$scratch/setup.log" 2>&1 || rc=$?
result=0
if [[ $rc != 1 ]] || ! grep -q 'only Linux x86-64 is supported' "$scratch/setup.log"; then
  echo 'FAIL: setup did not reach the platform check' >&2
  result=1
fi
for name in git atlascc atq; do
  if [[ ! -x "$scratch/setup/bin/$name" || $(cat "$scratch/setup/bin/$name") != "unrelated $name" ]]; then
    echo "FAIL: setup changed unrelated bin/$name" >&2
    result=1
  fi
done

a=$scratch/a b=$scratch/b install=$scratch/install
mkdir -p "$a/scripts" "$b" "$install/venv/bin"
cp "$repo/scripts/ci.sh" "$a/scripts/"
cp "$repo/activate" "$a/"
cp "$repo/activate" "$b/"
cat > "$a/scripts/pins.sh" <<'STUB'
conda_fingerprint() { echo conda; }
build_fingerprint() { echo build; }
recorded_pins() { echo pins; }
checkout_pins() { echo pins; }
STUB
git -C "$a" -c init.templateDir= init -q
git -C "$a" -c user.name=Test -c user.email=test@example.invalid commit -qm initial --allow-empty
git -C "$b" -c init.templateDir= init -q
git -C "$b" -c user.name=Test -c user.email=test@example.invalid commit -qm stale --allow-empty
printf 'conda\n' > "$install/.pins-conda"
printf 'build\n' > "$install/.pins-build"
touch "$install/.done-setup"
cat > "$install/env.sh" <<STUB
export ATLASCC_PREFIX=$install
export ATLASCC_SOURCE_ROOT=$a
export PATH=$install/venv/bin:\$PATH
STUB
for name in python atlascc; do
  printf '#!/usr/bin/env bash\nexit 0\n' > "$install/venv/bin/$name"
  chmod +x "$install/venv/bin/$name"
done
if PATH="$scratch/mock:$PATH" ATLASCC_PREFIX="$install" bash "$a/scripts/ci.sh" \
    --shared "$b" "$scratch/wrong" > "$scratch/wrong.log" 2>&1; then
  echo "FAIL: --shared $b reported $(cat "$scratch/wrong/status") with $a active" >&2
  result=1
elif ! grep -q 'Shared install is stale (source checkout)' "$scratch/wrong.log"; then
  cat "$scratch/wrong.log" >&2
  echo 'FAIL: --shared did not identify the source checkout mismatch' >&2
  result=1
fi

prefix=$scratch/prefix
managed=$prefix/install.12345678
mkdir -p "$prefix"
mv "$install" "$managed"
ln -s install.12345678/manifest "$prefix/.atlascc-manifest"
revision=$(git -C "$a" rev-parse HEAD)
printf '%s\n' "$a" "$revision" conda build > "$managed/manifest"
cat > "$managed/env.sh" <<STUB
export ATLASCC_PREFIX=$prefix
export ATLASCC_INSTALL_ROOT=$managed
export ATLASCC_SOURCE_ROOT=$a
export ATLASCC_INSTALLED_REVISION=$revision
export PATH=$managed/venv/bin:\$PATH
STUB
if ! PATH="$scratch/mock:$PATH" ATLASCC_PREFIX="$prefix" bash "$a/scripts/ci.sh" \
    --shared "$a/." "$scratch/matching" > "$scratch/matching.log" 2>&1 ||
    [[ $(cat "$scratch/matching/status") != PASS ]]; then
  cat "$scratch/matching.log" >&2
  echo 'FAIL: --shared rejected the matching install' >&2
  result=1
fi
git -C "$a" -c user.name=Test -c user.email=test@example.invalid commit -qm moved --allow-empty
if PATH="$scratch/mock:$PATH" ATLASCC_PREFIX="$prefix" bash "$a/scripts/ci.sh" \
    --shared "$a" "$scratch/old-revision" > "$scratch/old-revision.log" 2>&1 ||
    ! grep -q 'Shared install is stale (checkout revision)' "$scratch/old-revision.log"; then
  cat "$scratch/old-revision.log" >&2
  echo 'FAIL: --shared did not reject an old install for the same checkout' >&2
  result=1
fi
exit "$result"
