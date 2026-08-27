# Local asset requirements

The public repository contains source code and documentation only. It does not distribute the following directories from the original local package:

| Directory | Contents | Effect of absence |
| --- | --- | --- |
| `reference/` | Game screenshots, recognition/regression fixtures, OCR trained data and associated notices | Reference matching, OCR configuration, and fixture-dependent tests need a permitted local replacement set. |
| `models/` | Small trained classifier and training metadata | The bundled learned detector is not available until compatible local model files are supplied. |

Use your own permitted assets and keep third-party licenses and notices. Directory names and file paths expected by the code are visible in the source and configuration. A default source checkout must not be presented as a fully validated one-click distribution.

These directories are ignored by Git to prevent accidental publication. Local logs, training videos, captures, and learned runtime state are also excluded. No game executable is distributed.
