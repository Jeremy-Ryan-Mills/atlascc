"""`python -m atlascc.perf`: the same commands as `atlascc perf`, without the deploy toolchain."""

from .cli import main

raise SystemExit(main())
