============
Installation
============

For supported platform/OS and supported hardware, review the `Compatibility <https://github.com/triton-lang/triton?tab=readme-ov-file#compatibility>`_ section on Github.

--------------------
Binary Distributions
--------------------

You can install the latest stable release of Triton from pip:

.. code-block:: bash

      pip install triton

Binary wheels are available for CPython 3.10-3.14.

-----------
From Source
-----------

++++++++++++++
Python Package
++++++++++++++

You can install the Python package from source by running the following commands:

.. code-block:: bash

      git clone https://github.com/triton-lang/triton.git
      cd triton

      pip install -r python/requirements.txt # build-time dependencies
      pip install -e .

Note that, if llvm is not present on your system, the setup.py script will download the official LLVM static libraries and link against that.

For building with a custom LLVM, review the `Building with a custom LLVM <https://github.com/triton-lang/triton?tab=readme-ov-file#building-with-a-custom-llvm>`_ section on Github.

You can then test your installation by running the tests:

.. code-block:: bash

      # One-time setup
      make dev-install

      # To run all tests (requires a GPU)
      make test

      # Or, to run tests without a GPU
      make test-nogpu

+++++++++++++++++++++++
LLVM download settings
+++++++++++++++++++++++

For the automatic, revision-pinned LLVM archive download, set
``FLAGTREE_LLVM_MIRROR`` to a trusted HTTP(S) directory serving the same
archive filenames as the default LLVM distribution server:

.. code-block:: bash

      export FLAGTREE_LLVM_MIRROR=https://mirror.example.org/llvm-builds
      pip install -e .

Leave the variable unset to use the default server. It does not change the
pinned LLVM revision, the cache identity, or custom LLVM/offline build options.
Only use a mirror you trust to serve the original archive.

The downloader reports bytes received, transfer speed, and (when the size
is known) percentage and estimated remaining time. Interrupted downloads
are kept under ``$TRITON_HOME/.triton/llvm-downloads`` (or under
``~/.triton/llvm-downloads`` by default). On the next build, the downloader
resumes only when the server provides a matching strong ETag and byte
range; otherwise it downloads the archive again. The partial archive is
not extracted. Completed archives are removed after extraction. Allow disk
space for both the downloaded archive and its extracted contents. As with
other build caches, use separate ``TRITON_HOME`` directories for concurrent
independent builds.
