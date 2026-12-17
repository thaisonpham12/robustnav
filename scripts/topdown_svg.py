"""Shared code for top-down SVG pictures of a map, written by hand (no plotting library)."""

from robustnav.envs.maps import ROOM_HALF

SCALE = 60  # pixels per metre
MARGIN = 20  # pixels
ROBOT_RADIUS = 0.18  # m
SIZE = 2 * ROOM_HALF * SCALE + 2 * MARGIN  # pixels; the picture is square plus a caption
OBSTACLE_FILL = "#d0743c"


def px(x, y):
    """World (x, y) in m to SVG pixels. SVG y grows downward, so flip it."""
    return MARGIN + (x + ROOM_HALF) * SCALE, MARGIN + (ROOM_HALF - y) * SCALE


def room_and_obstacles(nav_map):
    """Opening SVG tag, white background, room walls and obstacles."""
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{SIZE}" height="{SIZE + 40}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<rect x="{MARGIN}" y="{MARGIN}" width="{SIZE - 2 * MARGIN}" '
        f'height="{SIZE - 2 * MARGIN}" fill="none" stroke="black" stroke-width="3"/>',
    ]
    for ob in nav_map.obstacles:
        cx, cy = px(ob.x, ob.y)
        r = ob.size * SCALE
        if ob.kind == "circle":
            parts.append(f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="{OBSTACLE_FILL}"/>')
        else:
            parts.append(
                f'<rect x="{cx - r}" y="{cy - r}" width="{2 * r}" height="{2 * r}" '
                f'fill="{OBSTACLE_FILL}"/>'
            )
    return parts


def caption(text):
    """One line of text below the room."""
    return (
        f'<text x="{MARGIN}" y="{SIZE + 25}" font-family="sans-serif" font-size="14">{text}</text>'
    )


def write(path, parts):
    """Close the SVG and write it with LF line endings."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join([*parts, "</svg>"]) + "\n", encoding="utf-8", newline="\n")
