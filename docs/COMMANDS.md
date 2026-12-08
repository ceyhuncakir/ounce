# Commands, dashboard keys and drawing styles

Everything the `ounce` command can do. `ounce COMMAND --help` has every flag.

## Commands

| Command | What it does |
| --- | --- |
| `ounce ls` | List runs, newest first. `-p PROJECT`, `-s STATUS`, `-t TAG` filter; `--sort METRIC` makes a leaderboard; `-m` and `-c` choose metric and config columns; `--group-by KEYS` and `--across KEYS` give a row per group; `--json` for scripts. |
| `ounce show [RUN]` | One run in full: metadata, progress, config, a digest and sparkline of every metric, artifacts, recent events and output. |
| `ounce plot [RUNS...] -m PATTERN` | Line charts, one line per run. `--smooth 0.9`, `--log`, `-x time` (or a metric, or a config key), `--from`/`--to`, `--group-by`/`--across`, `-p`/`-t` for every run of a project or tag, `--system` for CPU, memory and GPU load, `--style` for how they are drawn. |
| `ounce compare [RUNS...]` | Config differences and results side by side. |
| `ounce history [RUN]` | The logged values. `-f` follows a live run; `--csv` exports one row per step; `--json` prints one object per record. |
| `ounce events [RUN]` | The run's events. `-f` follows, `--level warn` filters. |
| `ounce logs [RUN]` | What the program printed. `-f` follows, `--stderr` or `--stdout` picks one stream, `-t` adds the time. |
| `ounce stop RUN...` | Ask running runs to stop at their next `should_stop()`. `--wait` waits for it. |
| `ounce reproduce [RUN]` | The commands that bring back the code, packages and command line of a run. |
| `ounce weights [RUN]` | Weight and gradient statistics per tensor. `--history` shows every snapshot. |
| `ounce artifacts [RUN]`, `ounce get NAME[:VERSION]` | List artifact versions; copy one out, verifying its hash. |
| `ounce ui` | The live dashboard. |
| `ounce sync HOST:PATH` | Copy, or bring up to date, a store from another machine. `--watch` keeps at it. |
| `ounce share [RUNS...]` | Let another machine read runs, live, through an encrypted connection. It prints the `--remote peer:TICKET` to use there. `--with code,output,command` and `--artifacts` share more; `--allow-stop` lets the other side stop runs. |
| `ounce export [RUNS...]`, `ounce import [ARCHIVE]` | Write runs that have ended into a tar archive (`-o FILE`, or standard output); bring the runs of an archive, or of `--remote`, into the store. `-r RUN` picks some, `--as ID` settles a clash of ids. |
| `ounce tag`, `note`, `rename`, `rm`, `gc`, `path`, `completions` | Housekeeping. |

A RUN is `latest`, `@N` (the N-th newest), an id, a name, or a unique prefix of either. Commands that take one run default to the latest. Metric patterns are exact names, words (`loss` finds `train/loss` and `val/loss`) or globs (`val/*`).

Output is coloured at a terminal and plain when piped. `ounce history --csv | ...` and `ounce ls --json | jq ...` work as you would expect.

Every command also takes `--dir` (which store), `--remote` (a store on another machine: `host:path` over ssh, or `peer:TICKET` for one that `ounce share` hands out), `--color` and `--style`.

[Sharing runs](SHARING.md) has the whole of `share`, `export` and `import`: what is shared and what is held back, who can read, and how it is encrypted.

## Dashboard keys

`ounce ui` opens the dashboard. `?` shows this list there too.

| Key | Action |
| --- | --- |
| `↑` `↓` `j` `k` | Move in the focused pane |
| `←` `→` `h` `l` | Switch between the run list and the view |
| `space` | Pin a run. Pinned runs share the charts, each in its own colour |
| `A` `c` | Pin every listed run, up to 24; unpin every run |
| `tab`, `1`–`7` | Charts, Overview, Events, Output, System, Weights, Artifacts |
| `enter` | Zoom the selected chart |
| `←` `→`, with shift for bigger steps | In a zoomed chart: move a cursor along it. The legend shows each run's value there |
| `+` `-` `0` | In a zoomed chart: show half as much of the horizontal axis around the cursor, twice as much, all of it |
| `s` `y` `x` | Smoothing, log scale, time axis |
| `X` | Draw the charts against something else: a metric, or a config key for one point per listed run |
| `d` | Next drawing style: blocks, line, braille, ascii |
| `a` | Add a chart of your own, of one of ten kinds: see below |
| `e` `D` `u` | Change the selected chart of your own; remove it; put it back |
| `<` `>` | Move the selected chart of your own |
| `/` | Filter the focused pane (runs by name, tag or state; metrics by name) |
| `?` `q` | Help, quit |

![A zoomed chart with the cursor at step 415: the legend reads each run's value there](img/cursor.png)

Zoomed into one chart, the arrows move a cursor along it and the legend reads off each run's value under it; `+` and `-` show less or more of the axis around the cursor.

A zoomed chart says what its axes are of: under the numbers of the horizontal one, and down the side of the vertical one, a character to a row. In the grid a chart's name is right above it, and what it is drawn against (`step`, `time`) stands before the numbers, like the heading of a row. The charts without two axes say it where they have their scale: boxes, violins and histograms between its two ends, a heatmap in the corner and after its last column.

The dashboard re-reads only what was appended since its last look, so it can stay open next to a training run. A cursor resting on the newest run follows new runs as they start.

### Charts of your own

The dashboard draws one chart for every metric. `a` opens a form for the charts it cannot guess, with the chart drawn beside the form as you fill it in:

| Kind | Shows | For |
| --- | --- | --- |
| `lines` | Any number of metrics on one chart, against the step, the time or another metric | `train/loss` and `val/loss` together |
| `bands` | The runs on the charts taken together: their mean, with the range they span behind it. One band for each value of a setting, if you name one | Several seeds as one curve |
| `bars` | One bar for each listed run: the last, lowest, highest or mean value of a metric | Which run did best |
| `boxes` | How that value spreads over the listed runs, for each value of a setting: from the lowest to the highest, with a box around the middle half and a mark at the median | Whether one optimizer is better, or one seed was lucky |
| `violins` | The same spread as a shape: thick where the runs lie close together, thin where they are few | Runs that fall into two camps, which a box hides |
| `points` | A metric against a setting, one point per run; or against another metric | Loss against learning rate |
| `heatmap` | That value by two settings: a cell for each pair of their values, holding the mean of the runs that have it | A sweep over learning rate and batch size at a glance |
| `histogram` | How often a metric took each of its values, for each run on the charts, on one scale | The shape of a noisy metric |
| `density` | The same as a smooth curve, the runs one above the other | Comparing those shapes between runs |
| `cumulative` | For every value, the share of the listed runs that are at or below it. One curve for each value of a setting, if you name one | How many runs got under a loss of 0.1 |

`bars`, `boxes`, `violins`, `heatmap` and `cumulative` are of every run in the list, so the filter (`/`) decides what they are of. `lines`, `bands`, `histogram` and `density` are of the runs on the charts: the pinned ones and the one under the cursor. `A` pins every listed run at once.

Shapes are drawn finer than a character. A cell can be filled to any eighth of its height, so a violin six rows tall has twenty-four steps of thickness each way. The `ascii` style fills whole characters, with a lighter one at the edge of the shape.

In the form, `tab` moves between its lines, the arrow keys choose, `space` marks a metric, typing narrows a list, `enter` keeps the chart and `esc` leaves.

Your charts come first in the Charts view. With one run on the charts, each metric of a `lines` chart has its own colour; with several, every run keeps its colour and the metrics are told apart by a mark on the curve. Zooming and the cursor work on them as on any chart, and `y` on one changes its own scale.

They are kept in the store, in `charts.json`, so they are there the next time, for whoever opens that store.

## Drawing styles

Charts can be drawn four ways. `--style` on any command chooses one, `OUNCE_STYLE` sets your default, and `d` in the dashboard steps through them.

![The same three runs in each drawing style](img/styles.png)

| Style | Drawn with | Good to know |
| --- | --- | --- |
| `blocks` | Small solid blocks, three levels to a row | The default. Bold, and shows the band that noisy data covers. The characters date from 2020: if you see boxes or question marks instead, your terminal's font lacks them. |
| `line` | One stroke of box-drawing characters | Crisp in every terminal. Moves a whole row at a time, so a smooth curve becomes steps. |
| `braille` | Braille dots, four levels to a row | The finest detail and the lightest line. |
| `ascii` | Nothing outside ASCII | For log files, e-mail and terminals that cannot show the rest. The whole of ounce follows: tables, marks and the dashboard's frames too. |

ounce picks `ascii` by itself when the locale is not UTF-8 or on the Linux console, and `braille` in macOS's Terminal, whose fonts may lack the blocks.

Vertical axes are labelled with round numbers that sit exactly on their rows, the same number of rows apart. Where a column of a `line` or `ascii` chart stands for many points, the stroke runs through their mean and a dotted whisker reaches out to any that lie far from it. Without colour (when piped, or with `--color never`), each run gets a marker on its line and in the legend instead.
