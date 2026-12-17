# L40 v449 MuJoCo regression

217 cells. AnyMotion strict and full 104/104.
Native diagnostic flags (missed entry, error or unexpected PASSIVE): SPIN, STUNT4, STUNT5, STUNT6, STUNT8, shake

|Profile ms|Plane tracking mean|Lab crest without tilt stop (normal/fast)|Uniform crest cm without tilt stop|16 cm descent clear|Tilt stops|
|---|---|---|---|---|---|
|A 1.25|0.605|True/True|12,14,16,18|True|angle, turn_neg, angle_neg, turn, grade10, grade15|
|B 1.25|0.556|True/True|12,14,16,18,20|False|angle, turn_neg, angle_neg, down, turn, grade10, grade15|
|B 2.5|0.555|True/True|12,14,16,18,20|False|angle, turn_neg, angle_neg, down, turn, grade10, grade15|
|B 5|0.558|True/True|12,14,16,18,20|False|angle, turn_neg, angle_neg, down, turn, grade10, grade15|
|C 1.25|0.532|False/False|-|False|angle, turn_neg, side_neg, angle_neg, block6, grade10|
|C 2.5|0.533|False/False|-|False|stairs, angle, turn_neg, side_neg, angle_neg, up14, grade10|
|C 5|0.527|False/False|-|True|angle, angle_neg, up20, grade10|
