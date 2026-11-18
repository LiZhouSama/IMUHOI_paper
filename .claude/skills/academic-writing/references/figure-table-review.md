# Figures, tables, and the compiled page

A visual should help readers perceive a comparison or a mechanism used in the argument. Scope the work to the request: editing a sentence does not require redesigning every figure.

## Choose the representation

Use a table for exact values and lookup, a plot for trends, trade-offs, and error over time, a diagram for information flow, and qualitative frames for a concrete behavior or failure. Give each artifact one principal message. A TPAMI method paper usually has an early teaser or overview figure and one pipeline figure that the Method walks through.

## Match the visual to the comparison

Keep axes, units, baseline identities, protocols, and aggregation visible. Use the same scale when direct comparison is intended. Distinguish numbers reported in other papers from matched runs. Define a diagnostic that measures a different object than the task metric instead of making their columns look interchangeable.

Arrange table rows by the comparison readers should make. Use stable precision, clear method blocks, and unambiguous best-value marks. Preserve results during prose polishing. In diagrams, label operations with verbs, distinguish inputs from state, and give arrows one consistent meaning.

Annotate every panel of a multi-panel figure the same way, including panels where the method only ties. Selective labels look cherry-picked; let the text choose which numbers to discuss.

## Give captions and paragraphs different jobs

In the IEEE layout, table captions sit above the table and figure captions below the figure. The caption identifies what is measured or shown, its scope, and the essential encodings, and it may state the finding the visual shows. Nearby prose explains the pattern and its implication. Neither recites every value.

Keep the dataset, protocol, and units in a caption where they matter for reading the visual. A curve computed on a subset must not look like a full-test result. Avoid repeating every implementation exception in every caption.

## Inspect the rendered page

Read labels at final print size, in a single column or across the full text width as placed. Repair collisions, cropping, mismatched units, excessive caption density, and floats that drift away from their discussion. Preserve the existing style unless a redesign is requested. Edit the plotting source and keep generated assets synchronized with their data.

When the author asks for layout polish, avoid one- or two-word paragraph endings in the main text, judged against the actual column width; exclude equations, table cells, diagram labels, and the bibliography. Fix endings with meaningful rewriting, never with padding, hard line breaks, global spacing changes, or smaller fonts.

## Verify what changed

Compile when possible, and check undefined references and overflow. View the affected pages and the neighbors that moving floats change. Confirm that captions, numbers, equations, and cited panels remain consistent with the data. A clean log does not establish a readable layout. A local cosmetic change does not require new experiments or a full audit.
