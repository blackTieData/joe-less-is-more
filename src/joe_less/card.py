"""A card on the screen with the song that is playing during a commercial break.

`Card` starts this same file as a program of its own, with the system's Python: that one
has GTK, and drawing never holds up the sound. It takes one line of JSON per change.

The card stays out of the corners of the screen, where `screen` looks for the channel's logo.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

PYTHON = "/usr/bin/python3"
FADE_MS = 800
# In lines of a screen with 1080 of them:
CORNER = 440  # columns to leave free on both sides, see screen.CORNER
WIDEST, NARROWEST = 1000, 440
BOTTOM = 70
PAD = 26


class Card:
    """Shows the song and the next one, or nothing. Never waits, never fails."""

    def __init__(self, command: list[str] | None = None):
        env = {
            **os.environ,
            "DISPLAY": os.environ.get("DISPLAY", ":0"),  # when started over ssh
            "XAUTHORITY": os.environ.get("XAUTHORITY", os.path.expanduser("~/.Xauthority")),
            "NO_AT_BRIDGE": "1",
        }
        self._to = None
        try:
            program = subprocess.Popen(
                command or [PYTHON, "-I", os.path.abspath(__file__)],
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                env=env,
                start_new_session=True,
            )
        except OSError as e:
            print(f"no song card on the screen: {e}", file=sys.stderr)
            return
        self._to = program.stdin
        os.set_blocking(self._to.fileno(), False)

    def __call__(self, song) -> None:
        if self._to is None:
            return
        shown = None
        if song is not None and song.title:
            then = song.next
            shown = {"now": [song.title, song.artist], "next": [then.title, then.artist] if then else None}
        try:
            os.write(self._to.fileno(), (json.dumps(shown) + "\n").encode())
        except BlockingIOError:
            pass
        except OSError:  # it has ended, and said why
            self._to = None


# The rest runs in the program of its own.


def _text(cr, text: str, size: float, bold: bool, width: float):
    from gi.repository import Pango, PangoCairo

    layout = PangoCairo.create_layout(cr)
    font = Pango.FontDescription("Sans")
    font.set_absolute_size(size * Pango.SCALE)
    font.set_weight(Pango.Weight.BOLD if bold else Pango.Weight.NORMAL)
    layout.set_font_description(font)
    layout.set_text(text, -1)
    layout.set_single_paragraph_mode(True)
    layout.set_ellipsize(Pango.EllipsizeMode.END)
    if layout.get_pixel_size()[0] > width:
        layout.set_width(int(width * Pango.SCALE))
    return layout


def _rows(cr, shown: dict, unit: float, widest: float):
    """What to write: (text, color, space above)."""
    room = widest - 2 * PAD * unit
    title, artist = shown["now"]
    rows = [(_text(cr, "\u266a  NOW PLAYING", 17 * unit, True, room), (0.45, 0.80, 1.0), 0)]
    rows.append((_text(cr, title, 38 * unit, True, room), (1, 1, 1), 6 * unit))
    if artist:
        rows.append((_text(cr, artist, 27 * unit, False, room), (0.86, 0.88, 0.91), 2 * unit))
    if shown["next"]:
        title, artist = shown["next"]
        then = f"Up next:  {title}" + (f" \u2013 {artist}" if artist else "")
        rows.append((_text(cr, then, 20 * unit, False, room), (0.66, 0.70, 0.75), 16 * unit))
    return rows


def size(cr, shown: dict, unit: float, widest: float) -> tuple[int, int]:
    rows = _rows(cr, shown, unit, widest)
    width = max(layout.get_pixel_size()[0] for layout, _, _ in rows) + 2 * PAD * unit
    height = sum(layout.get_pixel_size()[1] + above for layout, _, above in rows) + 1.6 * PAD * unit
    return int(min(max(width, NARROWEST * unit), widest)), int(height)


def draw(cr, shown: dict, unit: float, widest: float, visible: float = 1.0) -> None:
    from math import pi

    from gi.repository import PangoCairo

    width, height = size(cr, shown, unit, widest)
    cr.push_group()
    r = 16 * unit
    cr.new_path()
    cr.arc(width - r, r, r, -pi / 2, 0)
    cr.arc(width - r, height - r, r, 0, pi / 2)
    cr.arc(r, height - r, r, pi / 2, pi)
    cr.arc(r, r, r, pi, 3 * pi / 2)
    cr.close_path()
    cr.set_source_rgba(0.06, 0.07, 0.09, 0.88)
    cr.fill()
    y = 0.8 * PAD * unit
    for layout, color, above in _rows(cr, shown, unit, widest):
        y += above
        cr.move_to(PAD * unit, y)
        cr.set_source_rgb(*color)
        PangoCairo.show_layout(cr, layout)
        y += layout.get_pixel_size()[1]
    cr.pop_group_to_source()
    cr.paint_with_alpha(visible)


def place(screen_width: float, screen_height: float) -> tuple[float, float]:
    """Size of one line of a 1080-line screen, and the widest the card can be."""
    unit = screen_height / 1080
    return unit, min(WIDEST * unit, screen_width - 2 * CORNER * unit)


def _main() -> int:
    try:
        import cairo
        import gi

        for part, version in (("Gdk", "3.0"), ("Gtk", "3.0"), ("PangoCairo", "1.0")):
            gi.require_version(part, version)
        gi.require_foreign("cairo")
        from gi.repository import Gdk, GLib, Gtk
    except (ImportError, ValueError) as e:
        print(f"no song card on the screen: {e} (sudo apt install python3-gi-cairo gir1.2-gtk-3.0)", file=sys.stderr)
        return 1
    if not Gtk.init_check([])[0]:
        print("no song card on the screen: cannot open the display", file=sys.stderr)
        return 1

    window = Gtk.Window(type=Gtk.WindowType.POPUP)  # above everything, full screen or not
    window.set_app_paintable(True)
    window.set_accept_focus(False)
    window.set_title("Joe Less")
    see_through = window.get_screen().is_composited() and window.get_screen().get_rgba_visual()
    if see_through:
        window.set_visual(see_through)
    state = {"shown": None, "wanted": None, "visible": 0.0, "clock": None}
    measure = cairo.Context(cairo.ImageSurface(cairo.FORMAT_ARGB32, 1, 1))

    def area():
        display = Gdk.Display.get_default()
        return (display.get_primary_monitor() or display.get_monitor(0)).get_geometry()

    def paint(_, cr):
        cr.set_operator(cairo.OPERATOR_SOURCE)
        cr.set_source_rgba(0, 0, 0, 0 if see_through else 1)
        cr.paint()
        cr.set_operator(cairo.OPERATOR_OVER)
        if state["shown"]:
            at = area()
            draw(cr, state["shown"], *place(at.width, at.height), state["visible"] if see_through else 1.0)
        return True

    def take():
        """Show what is wanted, now that nothing else is visible (or right away, for the next song)."""
        state["shown"] = state["wanted"]
        if not state["shown"]:
            window.hide()
            return
        at = area()
        unit, widest = place(at.width, at.height)
        width, height = size(measure, state["shown"], unit, widest)
        window.resize(width, height)
        window.move(at.x + (at.width - width) // 2, at.y + int(at.height - BOTTOM * unit) - height)
        window.show()
        window.input_shape_combine_region(cairo.Region())  # clicks go to what is below
        window.queue_draw()

    def tick():
        step = 33 / FADE_MS
        if state["wanted"]:
            state["visible"] = min(state["visible"] + step, 1.0)
        else:
            state["visible"] = max(state["visible"] - step, 0.0)
        window.queue_draw()
        if state["wanted"] and state["visible"] < 1 or not state["wanted"] and state["visible"] > 0:
            return True
        if not state["wanted"]:
            take()
        state["clock"] = None
        return False

    def change(shown):
        state["wanted"] = shown
        if shown:
            take()
        if state["clock"] is None:
            state["clock"] = GLib.timeout_add(33, tick)

    left = [b""]

    def told(fd, condition):
        data = os.read(fd, 65536) if condition & GLib.IOCondition.IN else b""
        if not data:
            Gtk.main_quit()
            return False
        *lines, left[0] = (left[0] + data).split(b"\n")
        if lines:
            change(json.loads(lines[-1]))
        return True

    window.connect("draw", paint)
    GLib.unix_fd_add_full(GLib.PRIORITY_DEFAULT, 0, GLib.IOCondition.IN | GLib.IOCondition.HUP, told)
    Gtk.main()
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
