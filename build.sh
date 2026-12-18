#!/usr/bin/env sh
# Build entry point. Picks a .NET 10 SDK (the demo's ShaderGen references
# FShade, whose projects pin the .NET 10 SDK), then runs the FAKE build.
#
#   ./build.sh                # ShaderGen -> BuildRelease -> Fable (Default)
#   ./build.sh -t ShaderGen   # regenerate the WGSL/F# shaders only
#   ./build.sh -t Pack        # pack the library
#
# Override the SDK with DOTNET_ROOT if needed.
set -eu
cd "$(dirname "$0")"

if [ -n "${DOTNET_ROOT:-}" ] && [ -x "$DOTNET_ROOT/dotnet" ]; then
  SDK_DIR="$DOTNET_ROOT"
elif [ -x /usr/local/share/dotnet/dotnet ]; then
  SDK_DIR="/usr/local/share/dotnet"
else
  SDK_DIR=""
fi

if [ -n "$SDK_DIR" ]; then
  PATH="$SDK_DIR:$PATH"
  export PATH
  DOTNET="$SDK_DIR/dotnet"
else
  DOTNET="dotnet"
fi

# Make sure the Paket/Fable/Fantomas tools are available.
"$DOTNET" tool restore

# First run only: let Paket generate .paket/Paket.Restore.targets and paket.lock.
if [ ! -f paket.lock ]; then
  "$DOTNET" paket install
fi

exec "$DOTNET" run --project Build.fsproj -- "$@"
