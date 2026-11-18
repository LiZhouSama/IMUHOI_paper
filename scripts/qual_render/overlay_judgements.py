"""Visually selected overlay rows and one-line observations (all 25 rows read)."""
PICKS={'omomo':1,'behave':1,'imhd':2,'pahoi':1,'hodome':3}
JUDGEMENTS={
'omomo':[
'Selected: small box stays between ours/GT hands; IMUHOI box visibly drops below the hands, especially late; DIP is also detached while TIP/TransPose/GlobalPose remain recognizable.',
'Large box remains fairly close to hands for both ours and IMUHOI; ours resembles GT more, but the visual advantage is weaker than rank 1; baselines are plausible with offset boxes.',
'Clothesstand manipulation and shadows are readable, but the thin pole makes hand contact hard to judge; ours versus IMUHOI advantage is not compelling at row scale.',
'Monitor is lower for IMUHOI and nearer the hands for ours; moderate advantage, with monitor/body occlusion; DIP visibly displaces the monitor to the side.',
'Smalltable motion gives more pose diversity; ours resembles GT but contact is partly hidden by tabletop/legs, while IMUHOI is only moderately displaced; DIP/TransPose show clear dropping.'],
'behave':[
'Selected: box rises from chest to overhead in ours/GT, while IMUHOI remains detached sideways; this is the clearest dynamic bimanual story; TIP box floats overhead and DIP/TransPose below hands.',
'Strong alternative: ours/GT grasp table edges while IMUHOI table is near shoulder level; the action is static and table silhouettes repeat; DIP and GlobalPose have major displacements.',
'IMUHOI ball floats by the head versus ours/GT seated on the ball; striking error but this is sitting/support, not the requested clear two-hand grasp, so not selected.',
'Ours/GT hold the large box while IMUHOI box is detached sideways; clear advantage but large translucent box occludes fingers; other baselines mostly remain near upper-body height.',
'IMUHOI chair sits too high against torso versus ours/GT low grip; visually strong, but captured chair mesh is speckled/complex and TIP drifts overhead, so poorer panel clarity.'],
'imhd':[
'Bat remains attached in ours/GT and floats above IMUHOI hands; clear dynamic alternative, but thin bat and very distant TransPose object make baseline interpretation less immediate.',
'Selected: suitcase is visibly held by both hands in ours/GT; IMUHOI suitcase is high/sideways rather than below the grip; robust silhouette makes contact contrast clearest, although TIP/GlobalPose float far below bodies.',
'Ours/GT hold the bat at waist level while IMUHOI bat is lower; visible advantage, but the thin object and extreme baseline separation reduce legibility at publication scale.',
'Pan is close to hands for ours and IMUHOI; ours follows GT more closely, but advantage over IMUHOI is modest here; DIP pan floats above the person.',
'Bat aligns better with ours/GT hands than IMUHOI; moderate difference, but neighboring static bats overlap and make exact association harder; TIP has large upward drift.'],
'pahoi':[
'Selected, with caveat: bent bodies and bucket are recognizable; ours/GT hands meet the bucket rim, whereas IMUHOI rim sits lower under the hands; difference is modest, not a dramatic floating-object example.',
'Milkbox is near waist in ours/IMUHOI/GT; small vertical difference is visible only on close inspection, so no compelling advantage at row scale; DIP is laterally detached.',
'Storage box and hands overlap in most methods; ours/GT alignment is plausible but advantage over IMUHOI is weak, despite the numerical gap.',
'Bucket is carried near the waist in ours and IMUHOI; the visual difference is small and partly occluded by hands, so not a persuasive superiority panel; baselines are mostly sensible.',
'Water dispenser obscures much of the torso and hands; ours/GT pose looks consistent but IMUHOI advantage is hard to see, and large object masks the contact detail.'],
'hodome':[
'Keyboard stays across ours/GT hands while IMUHOI floats at shoulder level; strong alternative, though thin edge-on keyboard is less readable than table.',
'Flowers follow elevated hand in ours/GT while IMUHOI vase is down by waist; clear but branches occlude the grip and several baseline objects are far below bodies.',
'Selected: ours/GT hands meet round table edges while IMUHOI table is detached laterally/too high; large table gives unambiguous silhouette; TIP/TransPose have extreme but faithfully retained drift.',
'Box placement is better for ours/GT and too high for IMUHOI; clear advantage but front box obscures grip and torso, making rank 3 easier to read.',
'Kneeling pan sequence shows ours/GT pan nearer hands and IMUHOI lower; advantage present but less decisive than table/keyboard; pose overlaps and small pan reduce clarity.']}
