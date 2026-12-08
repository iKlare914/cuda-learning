#!/usr/bin/env bash

set -o pipefail

demangler=$1
shift

"$@" 2>&1 | "$demangler" -p
