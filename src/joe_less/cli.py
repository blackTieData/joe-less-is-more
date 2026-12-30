"""Command line entry point."""

from __future__ import annotations

import argparse
import shutil
import signal
import subprocess
import sys

from . import model


class Switch:
    """On/off state, flipped by SIGUSR1 (e.g. `pkill -USR1 -x joe-less`)."""

    def __init__(self, on: bool):
        self.on = on
        if hasattr(signal, "SIGUSR1"):
            signal.signal(signal.SIGUSR1, self._flip)

    def _flip(self, *_):
        self.on = not self.on
        print(f"commentary removal {'on' if self.on else 'off'}", file=sys.stderr)

    def __call__(self) -> bool:
        return self.on


class Button:
    """Pressed by a signal (e.g. `pkill -USR2 -x joe-less`); each press is reported once."""

    def __init__(self, name: str):
        self.pressed = False
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), self._press)

    def _press(self, *_):
        self.pressed = True

    def __call__(self) -> bool:
        was, self.pressed = self.pressed, False
        return was


def _ads(args) -> dict | None:
    # Also without --ads, where the signals would otherwise end the program.
    corrected, skip = Button("SIGUSR2"), Button("SIGRTMIN")
    if args.ads is None:
        return None
    options = {"source": args.ads, "volume_db": args.ads_volume, "corrected": corrected, "log": args.ads_log}
    options |= {"shuffle": args.shuffle, "skip": skip}
    if getattr(args, "card", False) and args.ads != "mute" and "://" not in args.ads:
        from .card import Card

        options["card"] = Card()
    if getattr(args, "screen", False):
        from . import screen

        options["screen"] = screen.Screen(sorted(screen.LOGOS.glob("*.npz"))).game
    return options


def _name(text: str) -> str:
    if not text or text.startswith(".") or "/" in text:
        raise argparse.ArgumentTypeError("use a plain name")
    return text


def _learn_logo(args) -> int:
    from itertools import islice

    from . import screen

    print(f"looking at the screen for {screen.LEARN_S} s; the game has to be on, full screen", file=sys.stderr)
    try:
        known = screen.learn(islice(screen.Grabber().pictures(), int(screen.LEARN_S / screen.CHECK_S)))
    except (ValueError, OSError) as e:
        raise SystemExit(f"nothing learned: {e}") from None
    screen.save(args.channel, known)
    print(f"learned the logo of {args.channel}, at line {known['top']}, column {known['left']}", file=sys.stderr)
    return 0


def _engine_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--off", action="store_true", help="start with removal switched off (SIGUSR1 toggles)")
    p.add_argument("--front", action="store_true", help="surround sources: also clean the front left/right pair")
    p.add_argument("--dual", action="store_true", help="stereo: clean left and right separately (off-center commentary)")
    p.add_argument("--threads", type=int, default=1, help="CPU threads per model instance (default 1)")
    p.add_argument(
        "--ads",
        metavar="mute|SOURCE",
        help='during commercial breaks: "mute", or what to play instead: a song, a folder, a .m3u playlist '
        "or a stream URL (SIGUSR2 corrects a mistake, SIGRTMIN skips a song)",
    )
    p.add_argument("--shuffle", action="store_true", help="play the songs of --ads in random order")
    p.add_argument("--ads-log", metavar="FILE", help="add the detector's measurements (numbers, no sound) to FILE")
    p.add_argument(
        "--ads-volume", type=float, default=0.0, metavar="DB", help="louder (+) or quieter (-) than the game (default 0)"
    )


def _player() -> list[str]:
    if shutil.which("mpv"):
        return ["mpv", "--really-quiet", "--fs", "--cache=no", "-"]
    if shutil.which("ffplay"):
        return ["ffplay", "-loglevel", "error", "-fs", "-autoexit", "-"]
    raise SystemExit("--play needs mpv or ffplay installed")


def _stream(args) -> int:
    from . import media

    if not args.play and args.output is None:
        raise SystemExit("give -o OUTPUT or --play")
    options = dict(kv.split("=", 1) for kv in args.input_option)
    ads = _ads(args)
    player = subprocess.Popen(_player(), stdin=subprocess.PIPE) if args.play else None
    try:
        summary = media.run(
            args.input,
            player.stdin if player else args.output,
            input_format=args.input_format,
            input_options=options,
            output_format=args.format,
            audio_codec=args.audio_codec,
            audio_index=args.audio_stream,
            is_enabled=Switch(not args.off),
            ads=ads,
            front=args.front,
            dual=args.dual,
            threads=args.threads,
        )
    except BrokenPipeError:
        return 0  # the player was closed
    finally:
        if player:
            try:
                player.stdin.close()
            except OSError:
                pass
            player.wait()
    speed = summary.media_seconds / max(summary.wall_seconds, 1e-9)
    print(
        f"{summary.media_seconds:.1f} s of audio, {summary.channels} ch, buses {summary.buses}, "
        f"{speed:.1f}x real time",
        file=sys.stderr,
    )
    return 0


def _live(args) -> int:
    from . import live

    def device(value):
        return int(value) if value is not None and value.isdigit() else value

    try:
        buffer = float(args.buffer)
    except ValueError:
        buffer = args.buffer
    live.run(
        device(args.input),
        device(args.output),
        channels=args.channels,
        channel_names=args.layout.split(",") if args.layout else None,
        buffer=buffer,
        is_enabled=Switch(not args.off),
        ads=_ads(args),
        front=args.front,
        dual=args.dual,
        threads=args.threads,
    )
    return 0


def _desktop(args) -> int:
    from . import desktop

    if args.list:
        print("\n".join(desktop.outputs()))
        return 0
    signal.signal(signal.SIGTERM, signal.default_int_handler)  # a plain `kill` also restores the sound setup
    desktop.run(
        args.output,
        latency_ms=args.latency,
        is_enabled=Switch(not args.off),
        ads=_ads(args),
        dual=args.dual,
        threads=args.threads,
    )
    return 0


def _find_ads(args) -> int:
    from . import ads

    def clock(seconds):
        return f"{int(seconds) // 3600}:{int(seconds) // 60 % 60:02}:{int(seconds) % 60:02}"

    breaks = ads.find(args.input, args.audio_stream)
    for start, end in breaks:
        print(f"{clock(start)} - {clock(end)}  ({end - start:.0f} s)")
    print(f"{len(breaks)} commercial breaks, {sum(b - a for a, b in breaks) / 60:.1f} minutes", file=sys.stderr)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="joe-less", description="Remove sports commentary, keep the crowd.")
    sub = parser.add_subparsers(dest="command", required=True)

    s = sub.add_parser("stream", help="file, network stream or pipe: video passes through, audio is cleaned")
    s.add_argument("input", help='path, URL, or "-" for stdin')
    s.add_argument("-o", "--output", help='path, URL, or "-" for stdout')
    s.add_argument("--play", action="store_true", help="play the result full screen (mpv or ffplay)")
    s.add_argument("--format", help="output container (default: from the file name; matroska for pipes)")
    s.add_argument("--input-format", help="force the input format")
    s.add_argument("--input-option", action="append", default=[], metavar="KEY=VALUE", help="FFmpeg input option")
    s.add_argument("--audio-codec", default="aac", help="output audio codec (default aac; e.g. ac3, flac, pcm_s16le)")
    s.add_argument("--audio-stream", type=int, default=0, help="which audio stream to use (default 0)")
    _engine_args(s)
    s.set_defaults(func=_stream)

    l = sub.add_parser("live", help="sound card in, sound card out (TV audio loop); off = low-delay passthrough")
    l.add_argument("--input", help="capture device name or number (see `devices`)")
    l.add_argument("--output", help="playback device name or number")
    l.add_argument("--channels", type=int, default=2)
    l.add_argument("--layout", help="channel order, e.g. FL,FR,FC,LFE,BL,BR (default: WAV order for the count)")
    l.add_argument("--buffer", default="high", help='sound card buffering: "low", "high" or seconds (default high)')
    _engine_args(l)
    l.set_defaults(func=_live)

    k = sub.add_parser("desktop", help="clean everything this computer plays (browser, apps); off = low-delay passthrough")
    k.add_argument("--output", help="real sound output to send to (default: the current one; see --list)")
    k.add_argument("--list", action="store_true", help="list sound outputs and exit")
    k.add_argument("--latency", type=int, default=30, metavar="MS", help="buffering on each side (default 30)")
    k.add_argument(
        "--no-screen",
        dest="screen",
        action="store_false",
        help="with --ads: go by the sound only, do not look for (or learn) the channel's logo on the screen",
    )
    k.add_argument(
        "--no-card", dest="card", action="store_false", help="with songs for --ads: do not show their names on the screen"
    )
    k.add_argument("--ads-screen", action="store_true", help=argparse.SUPPRESS)  # now always so
    _engine_args(k)
    k.set_defaults(func=_desktop)

    g = sub.add_parser("learn-logo", help="learn a channel's logo from the screen right now (`desktop --ads` does it by itself)")
    g.add_argument("channel", type=_name, help="a name for it, e.g. espn")
    g.set_defaults(func=_learn_logo)

    b = sub.add_parser("find-ads", help="list the commercial breaks in a recording, to check how well they are noticed")
    b.add_argument("input", help="path or URL")
    b.add_argument("--audio-stream", type=int, default=0, help="which audio stream to use (default 0)")
    b.set_defaults(func=_find_ads)

    d = sub.add_parser("devices", help="list sound cards")
    d.set_defaults(func=lambda a: print(__import__("joe_less.live", fromlist=["x"]).list_devices()) or 0)

    f = sub.add_parser("fetch-model", help="download and prepare the speech model (also happens on first run)")
    f.set_defaults(func=lambda a: print(model.install()) or 0)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
