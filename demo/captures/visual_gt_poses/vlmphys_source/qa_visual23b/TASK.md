Quality check of rendered overlays.

Each sub-folder is one video take. Its image sheet_00.jpg is a contact sheet with 8 tiles (4 per row).
Each tile is one video frame; the frame name (e.g. f00330) is printed in its top left corner. The ORANGE LINE is the outline of a 3D model of
the object, drawn at an estimated pose on top of the real photo. The line is drawn completely, also where the model lies behind the person.

Objects (longest / second / third side in metres, real size):
- box      black cardboard box, 0.23 x 0.21 x 0.15
- badmin   badminton racket, 0.68 long, green string bed
- bag      flat grey briefcase, 0.49 x 0.41 x 0.07
- chair    blue office chair without wheels, 0.81 high, 0.55 wide
- monitor  black computer monitor with stand, 0.42 x 0.41

Other objects stand in the room (grey bag on an orange chair, black box on a table, cardboard box, other chairs). The REAL object is the one that
the person handles during the take; look at all 8 tiles of a take to identify it.

Rate EVERY tile: how well does the orange outline match the REAL object in the photo?
- "good"   : the outline lies on the real object, same orientation, offset smaller than about 5 cm
- "fair"   : visibly offset by about 5 to 15 cm, or clearly rotated or too large / too small, but mostly on the object
- "bad"    : offset larger than about 15 cm, or wrong orientation, or the real object is clearly somewhere else
- "unclear": the real object is hidden or not visible enough to judge
Also estimate "offset_cm": the distance in the image between the centre of the outline and the centre of the real object, in centimetres. Use the known
size of the object as the ruler (example: outline of the monitor shifted by half its width = 21 cm). Use null when the rating is "unclear".

Open exactly one sheet per message (one Read call, wait for it, note the ratings under the printed frame names, then open the next).
Write one JSON file ratings.json in this folder: {"<take>": {"f00000": {"rating": "good", "offset_cm": 3, "note": "<= 8 words, may be empty"}, ...}, ...}.
frames.json lists the frames that must be present per take. Then run: python3 check.py
