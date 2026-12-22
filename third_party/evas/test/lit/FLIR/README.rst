`中文版 <README_cn.rst>`_ | English

FLIR compatibility fixtures
===========================

These nine small upstream regression inputs verify FLIR compatibility against
FlagTree's ``triton-opt``. ``provenance.json`` records the upstream revision,
paths and SHA-256 values; ``LICENSE`` preserves their source license. They are
standalone test fixtures, not a build dependency on that repository.

The lane-mask test uses the FLIR command interface without
``enable-make-gather-scatter=false``; its input and FileCheck assertions are
unchanged. Five known limitations are marked XFAIL with explicit reasons. An
unexpected pass fails the suite so that the marker is reviewed when updating
FLIR. XFAIL does not establish backend support.

The pointer-use fixture intentionally runs raw FLIR without EVAS normalization.
The EVAS regression in ``Transform/normalize-pointer-types`` separately verifies
that normalization preserves both byte and BF16 loads in either use order.
The full byte-buffer pipeline regression remains a required passing test.
