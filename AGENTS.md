# Project preferences

- This is a small exploratory project. Prioritize code that is easy to read,
  edit, and run directly; do not build it like a production library.
- Start with one linear, editable script using ordinary pandas DataFrames.
  Load known files explicitly. Do not add automatic dataset discovery, catalogs,
  custom data containers, generic loaders, or package scaffolding.
- Do not optimize in advance. Add complexity only for a concrete current need,
  and leave normalization and other analysis steps easy for the owner to edit.
- Do not add or maintain automated tests, test infrastructure, or production
  scaffolding. Keep checks to what is needed to avoid incorrect data or crashes.
- Do not introduce command-line argument parsers, `args` namespace inputs,
  `*args`, or `**kwargs`. Use ordinary functions with explicit, named parameters.
- For scripts, put editable settings at the top so they run without flags.
- Keep code straightforward and readable. Prefer clear steps and descriptive
  names over dense expressions, generic options dictionaries, or extra layers.
- Add helpers, modules, options, and abstractions only when they make the current
  work simpler. Keep essential data and memory checks straightforward.
