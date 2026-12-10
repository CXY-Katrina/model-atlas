# Reproducible standalone diagrams

The eight standalone Archify diagrams share six identical inline script/style blocks.
Those blocks are stored once in `shared/`; `templates/` contains each diagram's
remaining HTML and block references. Notices, fonts, script order and all page
content are retained.

`manifest.json` records each source checksum and the SHA-256/byte length of every
original delivery. `scripts/restore-hy4-flash-diagrams.mjs` validates the sources,
reassembles the original bytes and writes the ignored HTML files under
`public/models/hy4-flash/diagrams/`. Nothing is fetched at build time.

`npm run dev` and `npm run build` invoke restoration automatically through npm's
`predev`/`prebuild` hooks. Consequently `npm test` and the existing Pages workflow
also restore all diagrams without workflow changes. Vite copies them to `dist/`.
Tests compare every production HTML file against its original delivery checksum.

The native React diagrams do not use these shared blocks; this packaging only
removes duplication in the supplementary standalone HTML sources. To update a
diagram, regenerate its Archify delivery and repack its template/blocks/checksums;
do not edit a restored HTML file as the source of truth.
