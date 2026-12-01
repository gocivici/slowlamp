from gpiozero import RotaryEncoder, Button
from signal import pause

outer = RotaryEncoder(5, 6, max_steps=0)   # max_steps=0 → unbounded count
inner = RotaryEncoder(23, 24, max_steps=0)

outer.when_rotated_clockwise = lambda: print("outer CW", outer.steps)
outer.when_rotated_counter_clockwise = lambda: print("outer CCW", outer.steps)
inner.when_rotated = lambda: print("inner", inner.steps)

# optional push switch
# btn = Button(24)
# btn.when_pressed = lambda: print("pressed")

pause()