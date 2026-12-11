# API Compliance Declaration

This framework is a Tier-4 frontend routing and state persistence wrapper over the `ml-switcheroo-compiler` (`v0.0.4`) and `ml-switcheroo-ir` (`v0.0.9`) backend engine, verified against `ml-ecosystem-snapshots` (`v0.0.9`, `orbax_checkpoint_v0.12.12.json` via `ProvenSnapshot[EnvelopeAndHydratedPhase]`).

- **100% Documentation Coverage**: Maintained across files, modules, classes, functions, and arguments.
- **100% Test Coverage**: Maintained across functions, lines, and branches.
- **Haskell-Inspired Strong Typing**: Maintained via `ZeroOrbaxDomainError` closed ADT, `Result` / `Validation[NonEmpty[E], A]` smart constructors, `Codec` / `CheckedIso` / `FrontendDialectContract` / `Monoid` / `ProvenGraph` witnesses, and zero `Any`, `object`, `cast`, or reflection.
- **Minimal Runtime Dependencies**: Maintained (`ml-switcheroo-ir` `v0.0.9`, `ml-switcheroo-compiler` `v0.0.4`, and actively used `zero-{jax,chex,flax,optax}` siblings; `ml-ecosystem-snapshots` `v0.0.9` and `pydantic` are scoped strictly to test/CI verification).
