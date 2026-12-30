# Joe Less-Is-More

Tired of the talking heads filling your ears with nonsense? This repo strips sports commentary from a live audio/video feed and leaves everything else
(crowd, stadium, on-field sound) in place. Video is passed through untouched and
the cleaned audio is rejoined in sync. Commercial breaks can be muted or replaced with
other sound.

## How it works

A small speech model (DeepFilterNet3, 48 kHz, runs on CPU) listens to the part of
the mix where broadcast commentary lives and estimates the announcer's voice.
That estimate is subtracted from the original. While the announcer is talking, the
gaps this leaves in the crowd are filled with matching noise and sudden bursts are
softened, so the background stays even. When nobody is talking, that smoothing does
nothing.

| Source audio | What is searched for commentary | What is never touched |
|---|---|---|
| Surround (5.1, 7.1) | center channel | left/right, surrounds, LFE |
| Stereo | the middle (L+R) | the stereo difference (L-R) |
| Mono | the channel | - |

The engine adds 40 ms of audio delay. Where the box also carries the video, the
audio keeps its original timestamps, so picture and sound stay aligned.

## Install

```sh
pip install -e ".[live]"        # drop [live] if you only use streams and files
sudo apt install libportaudio2  # only for `live`
joe-less fetch-model            # optional: otherwise fetched on first run (8 MB)
```

## Ways to hook it up

**0. The box's own sound output** (anything it plays, copy-protected or not: browser,
apps). Plug it into the TV over HDMI and run `joe-less desktop`. See test 1 below.

**1. The box plays the stream** (game available as a stream URL or file). The
simplest setup: plug the box into the TV over HDMI.

```sh
joe-less stream https://example.com/game.m3u8 --play     # needs mpv or ffplay
joe-less stream game.mkv -o game-no-commentary.mkv
```

**2. TV audio loop** (works with every source, including apps on the TV, cable
boxes and streaming sticks). The TV shows the picture; its optical or analog
audio output goes into the box, and the box feeds the speakers or soundbar.

```sh
joe-less devices
joe-less live --input "USB Audio" --output "USB Audio"
```

The sound should arrive roughly 60-90 ms after the picture (an estimate, not yet
measured on a sound card). With the announcer gone
there are no lips to watch, so this is hard to notice. Set the TV's audio output
to PCM stereo.

**3. HDMI capture card** (sources without copy protection: PCs, consoles with
HDCP switched off). Copy-protected sources will not capture; use hookup 2.

```sh
ffmpeg -f v4l2 -input_format mjpeg -i /dev/video0 -f alsa -i hw:1 \
       -c:v copy -c:a pcm_s16le -f nut - | joe-less stream - --play
```

## Commercial breaks

Add `--ads` to `stream`, `live` or `desktop`:

```sh
joe-less desktop --ads mute                            # silence
joe-less desktop --ads ~/Music/Commercials --shuffle   # the songs in a folder
joe-less desktop --ads ~/Music/mix.mp3                 # a file; repeats
joe-less live --input "USB" --output "USB" --ads https://example.com/radio.mp3
```

The other sound plays at the game's volume; `--ads-volume -6` makes it 6 dB quieter. It
rests between breaks and carries on where it stopped. A stream needs a direct address,
not a web page. If it fails, the break is silent.

**Songs.** `--ads` takes a folder (with the folders in it) or an `.m3u` playlist, and plays it
in order, or with `--shuffle` in random order, each song once per round. Songs added to the
folder join in the next round. All songs play equally loud. `pkill -RTMIN -x joe-less` skips one.

With `desktop` on Linux (X11), a card low on the screen shows the song and the next one while
the music plays. The names come from the songs' tags, or else from the file names (`Artist -
Title.mp3`). It needs `sudo apt install python3-gi-cairo gir1.2-gtk-3.0`, which most desktops
have already; `--no-card` turns it off. The card stays out of the corners, where the channel's
logo is.

**How a break is noticed.** The crowd is always there during a game, under the announcer
and the arena's music. Commercials do not have it. The program learns how this game's
crowd sounds and calls a break when it has been missing for 1.5 to 8 seconds.

- With `live` and `desktop`, the first few seconds of a break are heard, and the game's
  sound returns about 4 seconds late.
- With `stream`, picture and sound are held back 5 seconds, so most breaks are replaced
  from start to end.
- It needs 10 seconds of game before it can notice a break, so start it during play.
- Anything without a crowd counts as a break: a studio halftime show, for instance. A
  commercial with stadium noise can bring the sound back early. Quiet sports (golf,
  tennis, empty arenas) will not work well.
- By the sound alone, no break lasts longer than 6 minutes, or 25 if the crowd is clearly gone
  (halftime); after that the sound always comes back.
- Once a break has seemed to be over when it was not, the crowd has to be back for 8 s, not 2.
- With `--ads-log`, a restart within 10 minutes remembers what this game's crowd sounds like.

With `desktop` on Linux (X11), the screen is a much better guide than the sound, so it is used
too. Channels lay a faint logo over a corner of their own broadcast, but not over commercials.

- Nothing to set up: if no logo it knows is on the screen, it learns this channel's in the
  background, from about 90 seconds of game on full screen. Until then it goes by the sound.
- It looks once a second and changes its mind after two looks. The next time it knows the channel.
- After a change to a channel it does not know, the sound can stay off for about 5 minutes until
  it has learned the new logo. The correction button below brings it back at once.
- Some channels have no logo, or one on a solid background, which is not taken for one. Then it
  learns the game's score display and, in hockey, the ice. Seeing either means that the game is
  on, so the sound is back sooner and is not muted by mistake. Not seeing them means nothing, as
  replays and close-ups have neither: a break still starts by the sound.
- The score display counts only after it was gone during a break, as a ticker with other games'
  scores stays. Ice counts once it has been common while the game was on.
- Learned logos are in `~/.config/joe-less/logos`. If a wrong one was learned, delete its file.
- `--no-screen` turns this off; `joe-less learn-logo NAME` learns a logo right now.

**When it is wrong**, press the correction button: `pkill -USR2 -x joe-less`. It
switches between break and game at once and keeps it that way until the sound clearly
changes.

**Check it on a recording first.** This lists the breaks it notices, much faster than
real time:

```sh
joe-less find-ads game.mkv
```

If a break is missed, run with `--ads-log ~/ads.log` and note the time. The file gets the
detector's measurements, as numbers; no sound is recorded.

## Controls

- On/off while running: `pkill -USR1 -x joe-less` (wire this to a button).
  `--off` starts switched off.
- What off means: with `stream`, untouched sound at the same delay, so sync never
  shifts. With `live`, a low-delay passthrough: samples are copied unchanged and
  arrive 30 ms sooner than when cleaning. `desktop` works like `live`. Both delays are printed at start-up;
  what remains is mostly sound card buffering, which `--buffer low` reduces.
- `--front`: surround sources whose announcer also bleeds into front left/right.
- `--dual`: stereo sources whose announcer is not panned to the middle.

- `--ads`, and the correction button for it: see [Commercial breaks](#commercial-breaks).

## Hardware

Any small Linux PC with HDMI out. No graphics card is needed.

| | Minimum (estimated) | Recommended |
|---|---|---|
| Processor | 64-bit, 4 cores, Intel N100 class | Ryzen 5 or Core i5 from 2020 on, or better |
| Memory | 4 GB; 2 GB without a browser (`live`) | 8 GB |
| Free disk space | 1 GB | 1 GB, and room for your songs |
| System | Linux with PipeWire or PulseAudio, Python 3.10 | the same, with an X11 session |

- **X11** is needed for `desktop` to look at the screen and to show song names. Without it,
  commercial breaks go by the sound alone.
- **Tested on** one machine so far: a mini PC with a Ryzen 7 5800U, 16 GB and a 4K screen, running
  Linux Mint 22.3. There `desktop --ads` takes about a third of one core and 360 MB of memory, plus
  what the browser needs. Looking at the screen takes 1.4% of a core of that, and 7.5% while it
  learns a channel.
- **The minimum is an estimate** from that machine; nothing slower has been tried. The sound is
  cleaned as it plays, so what counts is the speed of a single core, not how many there are.
- **Raspberry Pi 5**: not tried yet. Older ones are probably too slow.
- **Mac and Windows**: `desktop` does not work there. **Google TV, Fire TV, Roku**: cannot run this;
  use hookup 2.

For hookup 2 add a USB audio interface with the inputs and outputs your TV and speakers use
(optical or analog).

## Hardware tests

Run these in order; each one needs more equipment than the last. All of them can be
run over SSH. Write results down as you go (date, device, pass/fail, notes).

| # | Test | Extra equipment | Result |
|---|---|---|---|
| 1 | Clean whatever the mini PC plays | none | not run |
| 2 | Optical in and out, sound card alone | USB sound card with optical in/out | not run |
| 3 | Live audio loop from the TV | same as 2 | not run |
| 4 | Repeat on a Raspberry Pi 5 | Pi 5, power supply, cooler, SD card | not run |

### Test 1: whatever the mini PC plays

The program becomes the mini PC's sound output. A browser or app decrypts and plays the
game as usual; its sound is cleaned on the way to HDMI. Protected and unprotected
sources both work, because only finished sound is processed and video is not touched.

Connect the mini PC's HDMI to a spare TV input, log in to its desktop, and check that
an ordinary video has sound. Then run this as the same user, at the mini PC or over SSH:

```sh
sudo apt install pulseaudio-utils
joe-less desktop --list    # the real outputs
joe-less desktop           # clean what goes to the current output; Ctrl-C to stop
```

Play a game in the browser. From another terminal, switch cleaning off and on:

```sh
pkill -USR1 -x joe-less
```

| Step | Pass |
|---|---|
| 1a. Unprotected video (YouTube game) | announcer gone or faint, crowd natural |
| 1b. Game from a subscription service | same as 1a |
| 1c. Switch off and on | no click; announcer returns, then goes |
| 1d. Full game | no dropouts, lag not distracting |
| 1e. Stop with Ctrl-C | sound returns to normal |

- Dropouts: try `--latency 60`. Too much lag: try `--latency 15`.
- Wrong output: pass a name from `--list` with `--output`.
- Turning the TV off can make the HDMI output disappear; the program then stops.
- Stereo only. Some services limit picture quality on Linux or do not support it; use
  test 3 for those.

**Speed.** `joe-less stream game.mkv -o cleaned.mkv` on any recording ends with a
line such as `6.5x real time`. Pass: 2x or better.

### Test 2: sound card alone

Set the TV's optical output to PCM stereo. Connect TV optical out to the card's input,
and the card's optical out to the soundbar's optical in. Find the card number with
`arecord -l` and select the optical input (often "IEC958 In") in `alsamixer`, capture view.

```sh
arecord -D hw:1,0 -f S16_LE -r 48000 -c 2 -d 20 test.wav   # replace 1,0
aplay -D hw:1,0 test.wav
```

Pass: the recording plays back cleanly through the soundbar.

### Test 3: live loop

```sh
joe-less devices
joe-less live --input "USB" --output "USB"   # names from the list
```

Pass, over a full game: no regular clicks, no overrun message on exit, and a lag that is
not distracting. Regular clicks suggest the card is not following the TV's audio clock.
Switch with the command in test 1; off is the low-delay passthrough. Note both delays
printed at start-up, then try `--buffer low`.

### Test 4: Raspberry Pi 5

On 64-bit Raspberry Pi OS Lite, repeat the speed check in test 1 and then test 3. Afterwards run
`vcgencmd get_throttled`. Pass: 2x real time or better, and `throttled=0x0`.

## What has been verified

Automated tests (`pytest`) cover:

- the frame-by-frame model matches the original whole-file model
- commentary reduced by more than 20 dB and crowd level kept within 4 dB on test mixes
- video packets copied bit-for-bit; cleaned audio within 1 ms of its original position
  (MP4, Matroska and transport-stream outputs)
- `desktop` tried on real PipeWire and PulseAudio servers with a virtual output in
  place of HDMI: added delay about 90 ms cleaning, 60 ms passthrough (PipeWire); not yet
  run with a browser or a real HDMI output
- pipe in / pipe out, the `--play` hand-off and the on/off switch
- `live` passthrough returns the input samples unchanged and without the engine's
  delay, and switching does not click (simulated; not yet run on a sound card)

Commercial breaks were tried on mock broadcasts mixed from recorded crowds, synthetic
announcers and advertising jingles. On a set kept apart from choosing the settings (40
minutes, 16 breaks) every break was noticed, and:

| | commercials still heard | game wrongly replaced |
|---|---|---|
| `live`, `desktop` | 16% | 14% (mostly the late return) |
| `stream` | 12% | 9% |

The mock breaks are only about 90 seconds apart, which makes the late return look worse than
it is with real ones.

On a real bowl game on ESPN, played in a browser on the mini PC, the sound alone was not good
enough: it muted late and let noisy commercials back in. With the logo on the screen, the first full break
(2 min 45 s) was muted from its first seconds to its end, and nothing was muted during play. In 140
pictures of that broadcast the logo scored 0.59 or more during the game and 0.18 or less in
commercials; the check takes about 0.2% of a processor core. One game on one channel is not much of a test.

Not yet tried on real equipment: playback on a TV (`--play`), the `live` sound
card loop, and the capture-card recipe. The test mixes use a studio voice over
synthetic crowd noise, so real broadcasts still need a listening test.

## Credits

Speech model: [DeepFilterNet3](https://github.com/Rikorose/DeepFilterNet)
(MIT / Apache-2.0), downloaded from its v0.5.6 tag and checksum-verified.
