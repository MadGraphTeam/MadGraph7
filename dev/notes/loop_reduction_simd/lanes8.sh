#!/bin/bash
# lanes8.sh <vendor/ninjars with lanes.patch applied>: makes the 8-lane (AVX-512) copy of the 4-lane engine; its math.rs and mod.rs are in the patch
cd "$1/src" || exit 1
for f in engine jets subs; do sed 's/enable = "avx2"/enable = "avx512f,avx512dq,avx512vl"/; s/crate::lanes::/crate::lanes8::/g' lanes/$f.rs > lanes8/$f.rs; done
