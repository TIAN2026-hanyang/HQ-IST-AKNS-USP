# Configuration

- `project.json`: saved-input root, new-output root, and existing dataset layout.
  Relative root paths are resolved against the project directory.
- `experiment_config.json`: discrete-spectrum generation settings.

The seven replay experiments read their numerical grids, spectra, times, and
phase parameters from the frozen input snapshots. Plot configuration has been
removed.
