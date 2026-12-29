# dtp-dance

Apps for dance videos.

| Folder | What it is |
|---|---|
| `apps/flat-color` | Turns a dance video into flat colors, black shapes and thin lines. A browser app and a command |
| `packages/video-core` | Shared code: reading video, finding cuts, finding and following dancers |

Everything runs on your computer. There are no API keys or per-video costs.

## Set up

```sh
brew install ffmpeg uv
uv sync
```

## flat-color in your browser

```sh
uv run flat-color-web
```

This opens a page where you drop in a video, pick the part to use, find the dancers, and change
colors, black areas, lines and shadows while you watch. Exports go to `~/Movies/dtp-dance`.
Press Ctrl+C in the terminal to quit.

To open a video straight away, and reuse dancers the command found for the same part of it:

```sh
uv run flat-color-web ~/Movies/dance.mov
```

It only answers to this computer. Videos you drop in are copied to `~/.cache/dtp-dance`.

## flat-color as a command

Try the quick model first, on a few seconds of video:

```sh
uv run flat-color dance.mp4 --start 10 --duration 5 --fast
```

Then use SAM 3, which gives cleaner cutouts and tells dancers apart:

```sh
uv run flat-color dance.mp4 --start 10 --duration 5
```

The first run of each downloads its model (about 15 MB for `--fast`, 1 GB for SAM 3).

You get two files next to the video:

- `dance-flat.mp4`: the result, with the original sound.
- `dance-flat-dancers.jpg`: everyone it found, numbered. Green people are in the video.

Finding people is the slow part, so its results are saved. Running the same clip again with
different colors, or adding shadows, only redraws it. If you stop a run, the same command picks up where it left off.

### Options

| Option | What it does |
|---|---|
| `--keep 1,3` | Keep only these dancers, by their number in the picture. A person gets a new number after each camera cut |
| `--palette ff3fb0:7030a8,3070f0:92d4f6` | Background and dancer colors. Each shot takes the next pair |
| `--black 70` | Paint anything darker than this black (0-255). Chosen per shot if left out |
| `--shadows` | Draw the real shadows on the floor, in black |
| `--fake-shadows` | Invent a shadow from each dancer's shape. For clips where the real one is faint, or the camera moves |
| `--lines 1.5` | Line thickness. `0` turns lines off |
| `--every 3` | Run SAM 3 on every 3rd frame and fill in the rest. Quicker, but fast moves get rougher. Default 2 |
| `--resolution 672` | Smaller picture for SAM 3. Quicker and rougher. Default 1008 |
| `--fps 24` | Highest frame rate of the result. Default 30 |

Saved results are in `~/.cache/dtp-dance` and are safe to delete.

### Known limits

- `--fast` treats people who touch as one dancer, and sometimes includes things they hold.
- Two dancers who cross can swap numbers.
- `--shadows` needs a camera that stays roughly in place, such as a tripod or a steady hand. It works
  best on a plain floor. On grass, rugs or bedding the shapes can get rough.

## Tests

```sh
uv run pytest
```

## Licenses

The models are downloaded when first used and are not part of this repo. The browser app's typeface,
[Archivo](https://github.com/Omnibus-Type/Archivo), is included under the SIL Open Font License.

- SAM 3: Meta's [SAM License](https://github.com/facebookresearch/sam3/blob/main/LICENSE)
- `--fast`: [Robust Video Matting](https://github.com/PeterL1n/RobustVideoMatting), GPL-3.0
