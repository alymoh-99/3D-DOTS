"""Allow ``python -m threeddots`` to open the demo viewer."""

from .viewer import main

if __name__ == "__main__":
    raise SystemExit(main())
