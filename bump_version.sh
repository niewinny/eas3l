#!/usr/bin/env bash
# Bump the Eas3l kernel's version in every place that carries it.
#
#   bump_version.sh 1.0.1        (run from anywhere)
#
# The version is major.minor.patch:
#   major  a change that breaks the Rust or Python API, or a saved or wire format
#   minor  something added, nothing broken
#   patch  a fix
#
# The places:
#   1. Cargo.toml                   workspace.package.version. Every crate inherits it,
#                                   and the schema crate publishes it as SCHEMA["VERSION"].
#   2. eas3l-py/pyproject.toml       the standalone wheel's version
#   3. eas3lpy/eas3l/_version.py     the version checked by the Python modeling API
#
# Both source hashes fold the version in, so every wheel that holds these crates is
# built again after a bump: the kernel-only one, and a host's (Chisel's
# scripts/build_wheels.sh). A host's own version is the host's and does not follow this one.
#
# Refuses a dirty folder, prints what it changed and commits nothing.

set -euo pipefail

if [[ $# -ne 1 ]]; then
    echo "usage: $0 <new-version>   e.g. $0 1.0.1" >&2
    exit 2
fi
NEW_VERSION="$1"
if [[ ! "$NEW_VERSION" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
    echo "error: version must look like X.Y.Z (no leading 'v'). got: $NEW_VERSION" >&2
    exit 2
fi

cd "$(dirname "${BASH_SOURCE[0]}")"

if ! git diff --quiet -- . || ! git diff --cached --quiet -- .; then
    echo "error: this folder has uncommitted changes. Commit them first, then re-run." >&2
    exit 1
fi

CURRENT_VERSION=$(sed -n -E '/^\[workspace\.package\]/,/^\[/ s/^version = "([0-9]+\.[0-9]+\.[0-9]+)"$/\1/p' Cargo.toml | head -1)
if [[ -z "$CURRENT_VERSION" ]]; then
    echo "error: failed to read the current version from Cargo.toml" >&2
    exit 1
fi
if [[ "$CURRENT_VERSION" == "$NEW_VERSION" ]]; then
    echo "error: the version is already $NEW_VERSION." >&2
    exit 1
fi
echo "Eas3l $CURRENT_VERSION -> $NEW_VERSION"

replace() {
    # replace FILE SED-EXPRESSION: the file must change, or a place was missed.
    local file="$1" before
    before="$(cksum < "$file")"
    sed -i.bak -E "$2" "$file"
    rm "$file.bak"
    if [[ "$(cksum < "$file")" == "$before" ]]; then
        echo "error: $file did not carry $CURRENT_VERSION where expected" >&2
        exit 1
    fi
}

replace Cargo.toml "/^\[workspace\.package\]/,/^\[/ s/^version = \"$CURRENT_VERSION\"/version = \"$NEW_VERSION\"/"
replace eas3l-py/pyproject.toml "s/^version = \"$CURRENT_VERSION\"$/version = \"$NEW_VERSION\"/"
replace eas3lpy/eas3l/_version.py "s/^VERSION = \"$CURRENT_VERSION\"$/VERSION = \"$NEW_VERSION\"/"

# Cargo.lock names every crate's version too. Offline, so no dependency moves.
if ! cargo metadata --format-version 1 --offline >/dev/null 2>&1; then
    echo "note: Cargo.lock was not refreshed here; the next cargo command rewrites it."
fi

echo
git diff --stat -- .
echo
echo "next: build the wheels again (both hashes moved), run the tests, commit the bump with them."
echo "      A host that links these crates carries the version in its own Cargo.lock:"
echo "      its next cargo command rewrites it, and that belongs in the same commit."
