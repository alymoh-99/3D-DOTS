"""Adapted, permissively-licensed upstream simulation ports.

Every module here is a NumPy-only reimplementation of the geometry-producing
core of a public GitHub project.  The modules are deliberately *outside*
``src/threeddots`` (and therefore outside the installable wheel): they exist to
stress the viewer with large, complex, animated scenes that a developer can
inspect without installing Blender, CUDA, or a physics engine.

See ``examples/upstream/README.md`` for the attribution table and
``examples/upstream/licenses/`` for the verbatim upstream license texts.
"""

from __future__ import annotations

__all__: list[str] = []
