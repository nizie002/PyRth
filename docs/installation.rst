Installation
============

Use **Python 3.12 or later**. Run the commands below in a terminal.
A virtual environment keeps PyRth and its dependencies separate from
your other projects. If you already have an active Python or Conda
environment for this project, go straight to installing the package.

Create an environment
---------------------

On Linux, macOS or Windows Subsystem for Linux (WSL), run the following
in your project directory. Check that the first command reports at least
Python 3.12. If needed, use a specific interpreter such as ``python3.12``
for both commands that start with ``python3``.

.. code-block:: bash

   python3 --version
   python3 -m venv .venv
   source .venv/bin/activate

In Windows Command Prompt, the equivalent commands are

.. code-block:: bat

   py --version
   py -m venv .venv
   .venv\Scripts\activate.bat

When you open a new terminal, return to that directory and run just the
activation command again.

Install the package
-------------------

For the published release, run

.. code-block:: bash

   python -m pip install PyRth

If you are reading the documentation in a source checkout, install that
checkout to get the matching version. Open the directory containing
``pyproject.toml`` and run

.. code-block:: bash

   python -m pip install --editable .

This links your environment to that directory. If you also want to run the
tests and build the documentation, use
``python -m pip install --editable ".[dev,docs]"`` in the same directory.

Check the installation
----------------------

Run this command outside the source directory so Python has to find the
installed package.

.. code-block:: bash

   python -c "import sys, PyRth; from importlib.metadata import version; print(sys.executable, version('PyRth'), PyRth.__file__)"

The output names the Python interpreter, PyRth version and imported file.
If an example uses a setting your copy does not recognize, check that the
version matches the documentation. In a notebook, select the kernel that
uses the same interpreter.

Try :ref:`first_steps` for a complete analysis without a measurement file.
To load your own recording, see :ref:`measurement_inputs`.

What gets installed?
--------------------

The package installs its scientific dependencies automatically. NumPy
and SciPy handle arrays and numerical calculations. Matplotlib draws
figures. Numba compiles some calculations on first use, so creating the
first ``Evaluation`` can take longer. Some network conversions use gmpy2
for extra precision. Sparse fits use scikit-learn.

Optional FFTW acceleration
--------------------------

On Linux CPython, source builds attempt to compile the native FFT backend
when a C compiler and Python development headers are available. At runtime
the extension loads the system double-precision FFTW library
(``libfftw3.so.3``). PyRth uses its SciPy implementation when the extension
or system library is unavailable. Set ``PYRTH_FFTW=0`` before starting
Python to force the portable backend for a comparison.
