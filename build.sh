#!/bin/bash
set -e

path=samplers/attack/PQClean/crypto_sign/ml-dsa-44/clean
pathattack="samplers/attack/"

cp samplers/attack/libmakefile "${path}/Makefile"
(cd "$path" && make)
(cd "$pathattack" && make)
(cd "$path" && git stash -- Makefile)

(cd bp && maturin develop --release)
