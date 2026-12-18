pedigrees: cache of outputs
===========================

A separate package in the same repository (``packages/pedigrees``), which pytenscalc uses to cache
its generated solvers. It imports nothing from pytenscalc, and nothing outside the standard library
(numpy arrays are described only when numpy is already imported). The :doc:`guide
<../pedigrees/guide>` explains when to use it, with examples; this page lists what it offers.

.. py:module:: pedigrees

The cache and its entries
-------------------------

A cache is a folder. Each entry is a subfolder named ``<name>-<hash>``, where ``name`` is given when
the entry is built (the function's name, with the decorator) and ``hash`` is the first 16
hexadecimal digits of the key. The subfolder holds the outputs and the file ``pedigree.json``:

.. code-block:: json
   :class: no-test

   {
     "name": "simulate",
     "key": "3f0c9b6e21d84a7f5c0e9d1a2b3c4d5e",
     "created": "2026-12-11T10:42:07-08:00",
     "parameters": {"n": 10, "method": "newton", "function_source": "9a1b2c3d4e5f6a7b"},
     "info": {}
   }

The parameters are those of the key, as described by :func:`describe`; ``info`` holds what the
build stored besides the key (the dictionary a function decorated with ``load`` returns, or
``commit(info)``). An entry is built in a temporary folder of the cache (whose name starts with
``.``) and renamed when complete, so a cache never holds a partial entry. A lookup compares the
stored parameters with the new ones, so a hash collision makes another entry (``<name>-<hash>-1``)
instead of returning the wrong one. Entries are never removed automatically.

.. autoclass:: Cache

.. autoclass:: Entry

.. autoclass:: Build

.. autofunction:: user_cache_folder

The decorator and the checkpoint
--------------------------------

:func:`cached` turns a function into one that looks up the cache, by default before running it.
The parameters of a call are its arguments, by parameter name and with the defaults filled in. The
result is pickled into the entry (``result.pickle``), unless ``load`` and ``output`` are given: the
function then writes its outputs into a folder, and each call returns what ``load`` reads from it.

With ``checkpoint=True``, the lookup happens instead where the function calls :func:`checkpoint`,
after it has filled in the defaults it computes from its data, so that the key and the pedigree
record the values used. On a hit, :func:`checkpoint` raises :class:`CacheHit`, which stops the
function; the decorator catches it and returns the saved result.

.. autofunction:: cached

.. autofunction:: checkpoint

.. autoclass:: Checkpoint

.. autoclass:: CacheHit

The key
-------

The key of a set of parameters is the blake2b hash of their canonical JSON: :func:`describe` turns
each value into plain JSON data, and :func:`canonical` writes it with sorted keys and exact
numbers, so that equal parameters always give the same key, in any process and on any machine. A
value that cannot be described is refused, rather than described by a ``repr`` that may change
between runs.

.. autofunction:: describe

.. autofunction:: canonical

.. autofunction:: key_of
