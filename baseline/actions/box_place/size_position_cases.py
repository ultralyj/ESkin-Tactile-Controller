"""v1.2 experiment design. Metres, world-frame offsets from (0, -2), zero yaw."""

# Width, depth, mass, friction, robot starting pose and acceptance gates are fixed.
# Rows are (initial x offset, initial y offset, physical box height).
DEVELOPMENT = [
    (0., 0., .70), (.30, .25, .70), (-.30, -.30, .70),
    (0., 0., .60), (0., 0., .80),
    (.30, -.30, .60), (-.30, .25, .80),
]
HELD_OUT = [
    (-.24, .18, .70), (.22, -.20, .70),
    (0., 0., .63), (0., 0., .77),
    (.24, .20, .63), (-.27, -.18, .77),
    (-.18, .22, .60), (.26, -.24, .80),
]
