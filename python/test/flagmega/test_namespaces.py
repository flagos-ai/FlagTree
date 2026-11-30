# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: MIT


def test_public_namespaces_import():
    import flagtree.flagmega
    import flagtree.flagmega.diagnostics
    import flagtree.flagmega.egraph
    import flagtree.flagmega.evaluator
    import flagtree.flagmega.importer
    import flagtree.flagmega.ir
    import flagtree.flagmega.passes
    import flagtree.flagmega.pattern_match
    import flagtree.flagmega.rules
    import flagtree.flagmega.runtime
    import flagtree.flagmega.targets

    assert flagtree.flagmega.__version__.startswith("0.1")
    assert flagtree.flagmega.load is flagtree.flagmega.runtime.load
    assert flagtree.flagmega.DumpFlags.PassIR is flagtree.flagmega.DumpFlags.PASS_IR
