reinitialize
set retain_order, 1
python
import os
from pymol import cmd
if os.path.isfile("pocket.pdb"):
    cmd.load("pocket.pdb", "pocket")
if os.path.isfile("reference.sdf"):
    cmd.load("reference.sdf", "reference")
python end
load before.sdf, before
load after.sdf, after
hide everything
bg_color white
show cartoon, ?pocket
color gray80, ?pocket
set cartoon_transparency, 0.4
show sticks, before or after
color salmon, before
color teal, after
set stick_radius, 0.16
show lines, byres (?pocket within 3.5 of after)
python
if "reference" in cmd.get_names("objects"):
    cmd.disable("reference")
python end
set label_color, black
set dash_width, 3
distance d_old, before and index 18, before and index 14
distance d_new, after and index 18, after and index 14
color salmon, d_old
color teal, d_new
disable d_new
orient before or after
zoom before or after, 4
set ray_opaque_background, on
