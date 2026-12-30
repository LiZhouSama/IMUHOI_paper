Quality check of rendered overlays.

Each sub-folder is one video take. Its images sheet_00.jpg, sheet_01.jpg, ... are contact sheets with up to 12 tiles (4 per row).
Each tile is one video frame; the frame name (e.g. f00330) is printed in its top left corner. ORANGE dots are a rendered 3D model of
a floor mop: a straight wooden pole (~1.07 m) with a dark grey stringy cloth head, drawn at an estimated pose on top of the real photo. The real cloth head deforms and hangs down while the model head is rigid: judge the pole direction and position and where the cloth is attached to the pole, not the cloth outline.

Rate EVERY tile: how well does the orange model match the REAL object in the photo?
- "good"   : the model lies on the real object, same direction, offset smaller than about 5 cm
- "fair"   : same direction but visibly offset (about 5 to 15 cm, also when it is shifted along its own axis), or slightly rotated
- "bad"    : wrong place or wrong direction, or the real object is clearly somewhere else
- "unclear": the real object is not visible enough to judge
A person is about 1.75 m tall, a hand is about 18 cm long; use this to judge distances. Look for the real object next to the orange dots.

Open exactly one sheet per message (one Read call, wait for it, note the ratings under the printed frame names, then open the next).
Write one JSON file ratings.json in this folder: {"<take>": {"f00000": {"rating": "good", "note": "<= 8 words, may be empty"}, ...}, ...}.
frames.json lists the frames that must be present per take. Then run: python3 check.py
