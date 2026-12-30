# Intro teaser (Figma page `Fig.intro`)
**Current version: v9 (frame 408:2, section at the end).** v1-v7 use the original object IMU of bag_003, whose clock rate and heading were wrong
(`demo/captures/visual_gt_poses/tb100_heading_latency.md`), and v8 uses predictions from before the last correction. Do not reuse their numbers. On the
page (12-26) remain v1, v4, v6 and three mock-ups by another assistant that share the v6 photo and numbers: A 395:2, A2 397:2 and B 392:2.

Real capture bag_003 (20261222_234444_277464f4). IMU-HOI = unified 5-dataset baseline, IMU-HOI++ = demo unified model; same inputs, online W=60, D=10.
- `run_imuhoi_on_captures.py`: IMU-HOI on all 33 captures -> `outputs/intro_fig_20261223/imuhoi/`
- `screen.py`, `pick_bag003.py`, `search_c.py`: frame selection; `transitions.py`: video strips used to read the reference hand labels
- `render_intro.py final`, `curves.py`: panels, annotation coordinates (`final/meta.json`), contact curves
Frames (30 fps): (b) 510, (c) 1599, (d) 1416 with drift measured from 1300. Video labels: R 103-347, L 347-600, R 600-897, L 897-1272, rest 1272-1509, L 1509-1636.
There is no object-position ground truth: "gap" = estimated palm to estimated bag surface; "drift" = displacement while the bag rests.

## v2 (frame 342:2, laid out after the user's reference images)
`render_v2.py` writes `outputs/intro_fig_20261223/v2/` (key poses, close-ups, `strips.svg`, `traj.svg`, `meta.json`).
(a)-(d) use bag_003 as above; key poses are IMU-HOI++ estimates coloured by the hand read from the video. Switches count changes of the
four-state label (none / left / right / both, threshold 0.5): video 7, IMU-HOI 401, IMU-HOI++ 18 (v1's 508 counted each hand separately).
(e) HODome `subject09_pan`, trajectories of `bev_traj_20261122`, mean 3D object error 31.2 / 13.9 cm (`traj_hodome.py` lists all sequences).

## v3 (frame 344:2): v2 layout with the real video back
`render_v3.py` writes `outputs/intro_fig_20261223/v3/`. (a) shows video frames 80, 200, 480, 740, 1085, 1360 with the border coloured by the hand
read from the video; (b)-(d) are video / IMU-HOI / IMU-HOI++ at the same instant (510, 1599, 1416) and camera azimuth. (e) unchanged.

## v4 (frame 345:2, 504 x 249 = 252 x 125 pt): compact version
The user rejected v3 as ugly and too large ("reference this TYPE, do not take everything"). v4 keeps two video / IMU-HOI / IMU-HOI++ triplets and thin
contact strips; the input sketch, key-frame row, rest drift, trajectory, dashed circles and checkerboard were dropped.
`render_v4.py` writes `outputs/intro_fig_20261223/v4/` (`meta.json` holds gaps and contact probabilities).
- (a) frame 1156: video left hand; IMU-HOI right (p = 1.00, bag 5 cm from the right palm); IMU-HOI++ left (p = 1.00).
- (b) frame 1530: 3D distance from the lifting (left) palm to the bag surface 69 cm (IMU-HOI) and 6 cm (IMU-HOI++). IMU-HOI also predicts the right
  hand here (p = 1.00), so do not caption it as "correct contact but detached".
- (c) four-state switches 7 / 401 / 18; the first row is read from the video.
Frame choice: the bag orientation comes from its own IMU and is shared by both methods; around frames 1548-1600 its yaw deviates by tens of degrees
from the video (same in the quad demo), so v1-v3's frame 1599 was replaced. Helpers: `pick_gap_frame.py`, `scan_right_hand_gap.py`, `scan_floating.py`,
`zoom_gap_frame.py`.

## v5 (frame 352:2, 504 x 311 = 252 x 155.5 pt): estimates overlaid on the real video
Asked for after v4: the premium look of the reference images, the sensor input, and both predictions drawn directly on the third-person photo.
Layers are grouped as Input / (a) / (b) / (c); only the overlay photo and the input cut-out are bitmaps. Outputs: `outputs/intro_fig_20261223/v5/`.
1. `cutout.py <frame>`: person + bag masks (SAM on CPU, then limited to the projected Xsens body; frame 1706 is traced by hand in `render_v5.py`).
2. `register_frames.py 572 1156 1706`: one translation per method and frame that fits the method's OWN body to the person in the photo; its bag moves
   with it. Same rule for both methods. Camera calibration = frozen copy of the visual-GT session's `camera_calib.json`.
3. `render_v5.py [pano|input|strips|geometry]`: `pano.png`, `input.png`, `strips.svg`, annotation coordinates `geo_*.json`.
4. `rest_onset.py`: rest onset from the bag's own IMU (below 3 deg/s from frame 1665 = 55.50 s).
Numbers on the figure:
- 19.1 s (frame 572): palm to bag surface 20.7 cm (IMU-HOI) and 4.5 cm (IMU-HOI++). Both predict the left hand. The right hand touches the handle too
  (hand-over at about 20 s), so this moment says nothing about which hand is active.
- 38.5 s (frame 1156): the left hand carries the bag; IMU-HOI right (p = 1.00), IMU-HOI++ left (p = 1.00).
- 56.9 s (frame 1706): displacement since the bag went still at 55.50 s, 67.6 cm and 0.0 cm. The start is fixed by the bag IMU: from the video-read
  release (frame 1636) IMU-HOI would score 82 cm.
- (b) switches 7 / 401 / 18 as in v2; (c) HODome `subject09_pan`, 31.2 / 13.9 cm.
The caption has to say: three moments of one static-camera video composited into one view, room desaturated, estimates aligned to the person in the
image, only the IMU-HOI++ body drawn, HODome for (c). The capture has no object ground truth, so do not write "object error" for (a).
Draft caption (compiled with the pasted introduction in the scratch build; fits page 1, right column):
IMU-HOI and IMU-HOI++ on a 57 s real capture, driven by the same seven IMUs. (a) Both estimates aligned to the person and overlaid on the video at three
moments, composited into one view. IMU-HOI leaves the bag 21 cm from the grasping hand, assigns it to the wrong hand, and lets it drift by 68 cm after it
has come to rest. (b) Active hand over time (shade), with the top row read from the video. (c) Top view of the object path on a 60 s HODome sequence, with the
mean 3D position errors.
Selection helpers: `pick_overlay_frames.py`, `survey_positions.py`, `cand_input.py`, `shot.py`, `maskview.py`, `test_overlay.py`.

## v6 (frame 361:2): v5 with hidden faces, a frontal input frame turned slightly to the right, and one palette
`render_v6.py [pano|input|strips]` reuses `render_v5.py` and writes `outputs/intro_fig_20261223/v6/`; every number and label of v5 is unchanged.
- One palette: hue means method in (a)-(c) (gold IMU-HOI, blue IMU-HOI++, neutral grey for the video and GT references). In (b) shade means hand:
  mid = left, light = right, darkest = both (`R.STRIP_RGB`). The v5 strips used teal / purple for the hands, which clashed with the method colours.
  The IMU rings follow it on request: body IMUs blue `#2b84f0`, object IMU gold `#f0a30a`.
- The blue body has a matte material (`R.MAT_BODY`: roughness 1, weak rim light) because the v5 one looked glossy; the bags keep the v5 material.
- Input frame 200 -> 538 (17.9 s): frontal, turned about 18 degrees to the right, the direction of the actions in (a), with the waist unobstructed.
  Both forearm and both lower-leg trackers are visible. Candidates come from `find_right_facing.py` and `survey_stance.py`. Frame 560 (more to the
  right) was dropped because the hand hides the waist. Never mirrored (that would swap the hands and the sensors); body proportions are never edited.
- The pelvis tracker is worn on the back of the belt, so no frontal frame shows it. Its ring sits at the projection of the tracker, pixel (752, 577),
  which `pelvis_tracker.py` computes from seven back-view frames (median reprojection error 2.0 px).
- Ring centres in canvas units inside the image rect 361:6: head (31.3, 9.3) and object (69.3, 98.3) were placed by the user by hand, keep them;
  right / left forearm (4.8, 78.9) / (60.2, 67.5), pelvis (30.1, 66.5), right / left lower leg (25.5, 119.2) / (50.1, 114.1).
- The face is covered by a complete solid circle that is a Figma element (`face circle`, 363:2), not part of the bitmap. The pixels under it are blurred,
  so the exported PDF does not carry the face. The faces under the blue mesh in (a) (frames 572, 1706) are blurred on the source pixels as well.
- Clear faces remain in the older Figma frames v1 and v4 (the user deleted v2, v3 and v5).

## v7 (frame 372:2, right of v6): the same figure in purple / green
`render_v7.py [pano|strips]` imports `render_v6.py`, changes colours only and writes `outputs/intro_fig_20261223/v7/`. Green IMU-HOI++ (body, bag, path,
strips) and body IMUs, purple IMU-HOI and object IMU, lavender-grey room and references, red kept for errors. The Figma frame is a clone of v6 with every
colour mapped one to one; the input cut-out is shared.

## v8 (frame 377:2, right of v6): v6 with the corrected object IMU for both methods
`INTRO_DATA=corrected` makes `render_intro.py` and `overlay_lib.py` read `outputs/intro_fig_20261223/v8/`; without it the older versions are reproduced
unchanged. `v8/exports/` is a frozen copy of the bag_003 input and IMU-HOI++ prediction used for v8. `demo/captures_corrected/` has moved on since
(2026-12-25, afternoon: body accelerations moved to the training points, both methods run again), so v8 does not show the current predictions. Order of the steps:
1. `prepare_v8.py <IMU-HOI prediction>`: IMU-HOI prediction in the key layout of the scripts; the one used for v8 is `v8/imuhoi_bag_003.pt`.
2. `cutout.py 451 527` (person and bag masks, stored in `v5/`), then `INTRO_DATA=corrected register_frames.py 451 527 1706`.
3. `render_v8.py [pano|input|strips|geometry]`: mask touch-ups, face blur and faded shadow borders are in this file.

What changed for IMU-HOI with the corrected input: hand switches 401 -> 296, share of frames with the hand state of the video 53% -> 71%. IMU-HOI++:
18 -> 20 switches, 93% -> 94%. The three moments were therefore chosen again:
- 17.6 s (frame 527): the left hand carries the bag and the right hand is free. IMU-HOI names the left hand (p = 1.00) but its bag surface is 45.4 cm
  from its left palm; IMU-HOI++ 10.1 cm.
- 15.0 s (frame 451): the left hand carries the bag; IMU-HOI names the right one (p = 1.00), IMU-HOI++ the left one (p = 1.00).
- 56.9 s (frame 1706, same frame and same rule as before): displacement since the bag IMU fell below 3 deg/s at 55.17 s (frame 1655), 40.7 cm and
  0.0 cm. The value depends on the threshold: 53 cm for 5 deg/s, 64 cm for 10 deg/s.
How typical the moments are, over all frames in which one hand carries the bag: distance from the carrying palm above 15 cm in 42% (IMU-HOI) and 5%
(IMU-HOI++) of the frames, wrong hand named in 15% and 0%. While the bag lies on the chair (43-50 s) IMU-HOI moves it by up to 174 cm, IMU-HOI++ by 0.
The first two moments are only 2.6 s apart, so their time labels under the strips touch; left to right the panel is not in time order.
With the current predictions (after the body conversion of 2026-12-25) two of the three moments no longer show what the figure says: at 15.0 s IMU-HOI names the left
hand correctly (its bag is 25 cm from the left palm), at 17.6 s it names the wrong hand (bag 8.5 cm from the left palm); at 56.9 s it has moved by 34 cm instead of 41 cm.
IMU-HOI++ is unchanged in all three. Hand switches 265 and 17. A redrawn figure needs new moments for the first two claims.
The input cut-out (frame 538) and (c) do not depend on the object IMU of this capture and are unchanged.
Draft caption: IMU-HOI and IMU-HOI++ on a 57 s real capture, driven by the same seven IMUs. (a) Both estimates aligned to the person and overlaid on the
video at three moments, composited into one view. IMU-HOI leaves the bag 45 cm from the hand that it names, assigns it to the wrong hand, and lets it
drift by 41 cm after it has come to rest. (b) Active hand over time (shade), with the top row read from the video. (c) Top view of the object path on a
60 s HODome sequence, with the mean 3D position errors.
The heading of the object IMU was calibrated offline from the whole recording; the paper has to say so. A recovered object ground truth now exists for this
capture (10-25 cm accuracy, `demo/captures/visual_gt_poses/`), the figure does not use it.

## v9 (frame 408:2, 504 x 439 = 252 x 219.5 pt): v6 plus a row of grasping modes, everything from the current `demo/captures_corrected`
Request of 12-26: "turn v6 into the style of A2, but A2 does not look good, optimise it". The row has to show grasping modes, not object variety.
A2 used four bordered cards with an overlay on the full room, so the people were tiny and the grasp was hidden. v9 puts a cut-out of the real person next to the
IMU-HOI++ reconstruction, without cards, on a common ground and in one metric scale; pale copies of the object are its estimates at earlier frames.
Files, all in this folder; outputs in `outputs/intro_fig_20261223/v9/`:
1. `cap_lib.py`: loader for any capture (`Take`), with estimates of both methods, camera and videos. `cutout_any.py take:frame ...`: SAM masks on CPU.
2. `touch.py`: hand-made touch-ups of the masks; `lineup_lib.py`: mattes, one-translation registration to the person, mesh layers.
3. `render_v9.py [register|lineup|photo|strips|geometry]`: all images, `strips.json`, annotation geometry and `numbers.json`. `lineup sweep` redraws one pair.
4. `compose_v9.py [out.png] [scale]`: the layout. Writes a preview (headless Chrome), `figma.json` (element list), `paths.svg` and `strips.svg`.
Line-up (a), take:frame, hands named by IMU-HOI++, distance of these palms to the object surface, ghost frames:
- Carry bag_006:1149, L, 3 cm, ghosts 1131 / 1113. Swing badmin_005:828, R, 6 cm, ghosts 810 / 804 / 799.
- Overhead lift chair_002:726, L+R, 4 / 15 cm, ghosts 690 / 682 / 674 / 666. Sweep mob_004:1059, L+R, 21 / 12 cm, ghosts 1023 / 1020.
  The sweep hands look close to the handle in this view but are not on it; mob_001:336 was worse (30 / 17 cm).
Comparison (b), bag_003, moments chosen again on the current predictions (left to right the panel is not in time order):
- 16.9 s (frame 508): both methods name the carrying left hand; the IMU-HOI bag is 28 cm from that palm, ours 2 cm.
- 14.9 s (frame 446): the left hand carries; IMU-HOI names the right one (its bag is 56 cm from the left palm), ours the left one (0.2 cm).
- 56.9 s (frame 1706): displacement since the bag IMU came to rest at frame 1655: 34 cm (peak 58) and 0.0 cm. This is drift, not object error: against the
  recovered ground truth the resting position of IMU-HOI++ is itself 60-90 cm off relative to the root, so never call it an object error.
(d) switches 7 / 265 / 17, agreement with the hand read from the video 74.7% and 93.0%. (c) HODome `subject09_pan`, 31.2 / 13.9 cm, recomputed.
Faces: a solid circle as a Figma element on every real person, blurred pixels underneath; heads in (b) are blurred under the mesh.
Checked in a scratch copy of the paper: page 1, right column, still 19 pages. Not exported to `latex/Figures` yet. Draft caption:
IMU-HOI++ captures human-object interaction with seven IMUs. (a) Real captures of four grasping modes, each next to our reconstruction. L and R mark the hands
estimated to hold the object, and pale copies show the estimated object at earlier frames. (b) Three moments of one recording composited into a single view, with
both estimates aligned to the person and overlaid. IMU-HOI leaves the bag away from the carrying hand, assigns it to the wrong hand, or lets it drift after release.
(c) Object path over 60 s of HODome, seen from above, with mean 3D position errors. (d) Active hand during the recording in (b), with the reference read from the video.
The paper also has to say that the heading and mounting offset of the object IMU were calibrated offline from each whole recording.

Exported 2026-12-27 (Figma PDF, 504 x 439 pt, text is embedded as Type 3 like `pipeline.pdf`): `outputs/intro_fig_20261223/v9/export/figma_v9.pdf`, copied to
`latex_sjtu/IMU_HOI_1227/Figures/teaser.pdf`. Inserted in `sec/1_intro.tex` after the second paragraph with `\suppressfloats[t]` and `[t]`: page 1, top of the right
column, with or without an abstract. Panel references: b,d (hand assignment, fragmentation) and b,c (gap, drift). The caption there replaces the draft above.
Citation of Fig. 1 in 67 accepted TPAMI papers (`tpami_fig1_survey/cite.py`, one automatic miss corrected by hand): 64 cite it in the body text.
