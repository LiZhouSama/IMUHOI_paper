# Frame labelling task: badmin_007

Context: frames of a motion-capture video, labelled for 3D ground truth. Each image in images/ is a 1000 x 1000 px crop of a
static third-person camera, one frame per second, in time order (f00000.jpg, f00030.jpg, ...). A faint white grid every 100 px
with yellow border labels gives pixel coordinates (x right, y down, origin top-left). Two small circles mark projected
motion-capture palms: blue "L" = the subject's LEFT palm, red "R" = the subject's RIGHT palm (they may be off by 20-40 px; use
them only to tell which hand is which).

OBJECT: a badminton racket (67.5 cm long): oval string head with a yellow-green rim, thin dark shaft, white/grey grip handle; a small grey sensor box sits on top of the head rim. HEAD = the oval string head of the racket (its centre). BUTT = end cap of the grip handle (the end opposite the head).

For EVERY image produce one entry with these fields:
- "state": "held_right" | "held_left" | "held_both" | "resting" | "not_visible"   (held if any hand grasps the object)
- "rest_place": if resting: "floor" | "chair" | "sofa" | "table" | "leaning_on_wall" | short phrase; else null
- "head_xy": [x, y] pixel position of the HEAD centre (estimate it if partly occluded but inferable), else null
- "butt_xy": [x, y] pixel position of the BUTT end, else null
- "head_on_floor": true/false
- "grip": "near_butt" | "middle" | "near_head" | null
- "conf": 0-1

Read coordinates carefully off the grid. Do not guess a point that cannot be inferred: use null.
Every image has its own file name printed in the black strip below the picture ("FILE f00330.jpg"). The picture itself is the upper 1000 x 1000 px, so the
pixel coordinates are not affected by the strip. Always use the PRINTED name as the key of the entry.
Open exactly ONE image per message (one Read call, wait for the image, note its label, then open the next). Never open several images in
parallel: parallel results can come back in a different order and the labels would end up on the wrong frames.
Look at every image yourself. Do not label by interpolation or by a script.

Write ONE JSON object that maps file name to entry to labels.json in this folder, e.g.
{"f00000.jpg": {"state": "held_right", "rest_place": null, "head_xy": [412, 655], "butt_xy": [530, 402], "head_on_floor": true, "grip": "near_butt", "conf": 0.9}, ...}
Then run:  python3 check.py   (it only checks the format and completeness) and fix what it reports.
