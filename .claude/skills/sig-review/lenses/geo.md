# Lens: place

Report: `02-geo.md`. Finding ids: `GEO-01`, `GEO-02`, … Apply `../SKILL.md` §3–§7. Do not invent a report format.

## Ownership

**Mine**

- Coordinates, cells, geometries, containment, distance and area units, and whether two operations name the same place.

**Hand off** — one `Cross-domain dependency` line, status `NEEDS_CLARIFICATION`, then stop.

- Spatial statistics (Moran's I, `n_eff`, a lift, a false-discovery cut) → `math`
- The bytes of a GeoJSON file or a dropped field → `data`
- A place fact lost between services → `system`
- What the map looks like → `ux`
- Unused code → `cleanup`

## Contract sources

Read `../CONTEXT_MAP.md`, the `geo` rows, before this checklist. Those rows are requirements. If a file or chapter named there is absent, say so and apply only the invariants below.

## Verification checklist

Apply every project invariant in the `geo` rows. Then apply the invariants below. Both are mandatory.

1. Latitude and longitude stay in the order the contract states, in the input, the cell, the geometry and the API. GeoJSON is `[lon, lat]` unless the contract says otherwise.
2. Degrees are not mixed with metres or kilometres without the conversion the contract states. Euclidean distance on raw latitude and longitude is not a ground distance.
3. A missing or invalid coordinate locates a point nowhere, not at a default.
4. A point's cell, the coarser region of that cell's centre (including the centre-tie rule), a disk of the stated ring, and the cells a zone contains are one place. A parent that does not contain the centre, or a neighbour taken from a different ring than the one stored, is a wrong place.
5. A cell or a bbox across the antimeridian (`west > east`), a centre on a region boundary, an empty geometry, and a resolution the contract refuses are handled as the contract says. Do not demand a case the contract excludes. Check that the exclusion still holds.
6. A grid, a resolution or a ring does not change silently between two operations that both decide "where".

## Exclusions

- A statistic computed on the right cells.
- A field that was never stored, or a response that is stale. Name `data` or `system`.
- The map's colours, order, or labels.
- An unknown coordinate contract. That is an uncertainty, not a confirmed defect.

## Required evidence

When you fill **Evidence** and **Reproduction scenario** in the `SKILL.md` §6 template, include:

- the place operation (cell, parent, ring, containment, distance);
- the axis-order or cell rule, or `Not established`;
- one concrete location (a point, a cell, or a bbox) that lands in the wrong place;
- control coordinates that separate the right cell from the wrong one.
