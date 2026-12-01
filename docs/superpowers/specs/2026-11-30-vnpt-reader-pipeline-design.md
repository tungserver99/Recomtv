# VNPT Reader Pipeline Integration — Design

## Intent

Allow the existing Recomtv Prepare → Retrain → Inference flow to consume either a legacy MyTV batch or a VNPT batch. Detection is automatic; only source adapters change. Canonicalization and downstream recommendation behavior remain unchanged.

## Approach

Add one shared source-format detector for batch validation and Prepare. Keep the legacy readers as-is. For VNPT, adapt the existing `vnpt_reader` iterators into the column names and pandas shapes expected by the current canonical pipeline. Select the latest partition for snapshot tables (tags, content-tags, rules), and combine all partitions for watch history and content catalogs. Translate VNPT VOD back to the already-established internal `clip` family.

## Batch and cache behavior

`make-ready` and `_READY.json` accept either complete source layout and reject mixed, partial, or unknown layouts with a clear error. Store detected format in new manifests; old manifests remain readable as legacy. Include format in VNPT prepared-data identity so caches cannot cross formats while preserving legacy fingerprints.

## Scope

No CLI syntax, recommendation algorithm, model, inference, or converter changes. Add unit coverage for detection, both read paths, partition aggregation/selection, and batch manifest behavior. Do not execute Python, tests, or model commands in this session; the user will run the supplied commands.
