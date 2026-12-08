# Sharing runs

Three ways to get runs from one machine to another, for three situations.

| You have | Use | The other side sees |
| --- | --- | --- |
| ssh access to the machine with the runs | `ounce --remote host:path ...` | Everything, live. Nothing is installed or started over there. |
| No way to log in, in either direction | `ounce share` there, `ounce --remote peer:TICKET ...` here | What was shared, live, for as long as the share is up. |
| A file you can send | `ounce export` there, `ounce import` here | The runs that had ended, for good. |

The first is described with [the commands](COMMANDS.md). This page is about the other two.

## Sharing live: `ounce share`

On the machine that has the runs:

```console
$ ounce share baseline sgd
sharing baseline, sgd, from /home/me/work/mnist/.ounce
not shared: what the program printed, the code changes and the package list, the command line (--with adds them)

on the other machine:

  ounce --remote peer:endpointaaeaq... ui

whoever has that line can read these runs, until this is ended with Ctrl-C
14:03:55  connected (1 reading now)
```

On the other machine, that line opens the dashboard on the shared runs, and it follows them as they go. Every reading command takes `--remote peer:TICKET` the same way: `ls`, `show`, `plot`, `compare`, `history`, `logs -f`, `weights`, `artifacts`. `OUNCE_REMOTE=peer:TICKET` saves typing it.

With no runs named, every run in the store is shared, including the ones that start while the share is up.

Both machines need [dumbpipe](https://github.com/n0-computer/dumbpipe), which carries the connection: `cargo install dumbpipe`. ounce is tested with dumbpipe 0.40. Starting a share needs Linux or macOS.

### What is shared

A share gives out the metrics, the settings, the events, the weight statistics, the system load and the list of artifacts of the runs it names. The rest stays behind unless you add it:

| Flag | Adds |
| --- | --- |
| `--with output` | What the program printed (`ounce logs`). |
| `--with code` | The uncommitted changes and the list of installed packages (`ounce reproduce`). |
| `--with command` | The command line the program was started with. |
| `--with all` | All three. |
| `--artifacts` | The contents of artifacts, so that `ounce get` works on the other side. |
| `--allow-stop` | Lets the other side run `ounce stop`. |

They are held back by default because they are where secrets end up: a token printed in a traceback, an API key passed as an argument, code that is not public. The host name and the working directory of a run are part of its metadata and are always shared.

The other side cannot change anything. A copy of shared runs refuses `tag`, `note`, `rename` and `rm`, as a copy made over ssh does.

### Who can read

Whoever has the ticket, for as long as the share runs. Treat the line that `ounce share` prints as a password:

- A share makes a new ticket every time it starts, and the ticket stops working when the share ends.
- Each reader is announced on the sharing side as it connects and as it leaves.
- The ticket is passed to `dumbpipe` as an argument. On a machine that other people can log into, they can see it in the list of running programs while a command runs.
- Only the beginning of a ticket is kept on disk, with the copy, to tell copies apart.

### How it is encrypted

The connection is made by dumbpipe, which is built on [iroh](https://github.com/n0-computer/iroh). The two machines are connected directly where their networks allow it. Where they do not, the traffic goes through a relay run by iroh's makers.

Either way it is encrypted from one machine to the other. A relay forwards packets it cannot read. It does see the addresses of the two machines and that they talk to each other.

ounce itself opens no network connection. The socket that dumbpipe hands its connections to is in a directory only your user can enter, so nobody on the sharing machine gets at the runs without the ticket.

### A pipe of your own

`ounce share --stdio` speaks on standard input and output instead of starting dumbpipe. `OUNCE_PIPE` names a program to run in dumbpipe's place: the reading side calls it as `PROGRAM connect TICKET` and talks to whatever it connects. Together they carry a share over anything, for instance ssh to a machine that has ounce but no rsync:

```sh
#!/bin/sh
# over-ssh: the "ticket" is HOST:DIRECTORY
exec ssh "${2%%:*}" ounce --dir "${2#*:}/.ounce" share --stdio --with all
```

```console
$ OUNCE_PIPE=./over-ssh ounce --remote peer:gpu-box:work/mnist ls
```

Then the pipe is what has to keep others out.

## Sending a file: `ounce export` and `ounce import`

```console
$ ounce export baseline sgd -o runs.tar
2 runs exported to runs.tar, 417 KB
not in it: what the program printed, the code changes and the package list, the command line (--with adds them)

$ ounce import runs.tar
imported sgd (uhur9404), at step 1,499
imported baseline (ztkjdkjy), at step 1,499
into /home/you/work/mnist/.ounce
```

An imported run is a run like any other: it can be tagged, compared with your own, deleted.

- **What goes in.** The same as for a share, with the same `--with` and `--artifacts`. To move your own runs to another machine with nothing left out: `ounce export --with all --artifacts`.
- **Runs that have ended.** A run that is still going is left out, by `export` and by `import`: an archive of it would show a run that crashed. Follow it with `ounce share` instead, and import it when it is done.
- **From a share, or over ssh.** `ounce --remote peer:TICKET import` and `ounce --remote host:path import` bring runs from the copy into the store you are in. `-r RUN` picks some, `--artifacts` brings the contents of their artifacts.
- **The same run twice.** A run that is already there is left as it is. If its artifacts came without their contents the first time, a second import adds them.
- **Two runs, one id.** When a different run already has the id, nothing is imported, and `--as ID` imports the run under another one.
- **Through a pipe.** Without `-o`, `export` writes to standard output, and `import -` reads standard input: `ssh box 'cd proj && ounce export' | ounce import -`.

### The archive

A tar file laid out as [a store is](FORMAT.md):

```
runs/<run id>/metrics.jsonl
runs/<run id>/...
runs/<run id>/meta.json
objects/<first two hex digits>/<sha256>
```

Any tar program lists and unpacks it, and a tar of a store's own `runs` and `objects` directories is an archive that `ounce import` takes. It is not compressed; `gzip` on the way out and `gunzip -c runs.tar.gz | ounce import -` on the way in do that.

`import` does not trust an archive. It takes the files a store has, under the names a store gives them, and passes over everything else: other names, links, anything that points outside. A run comes in whole or not at all, and the contents of artifacts are checked against their hashes first.

## The conversation behind a share

For anyone who wants to carry it over something else, or to read a capture. It is version 1.

One side asks and the other answers. Each request and each reply is one JSON object on a line. A reply with `len` is followed by that many bytes of a file.

| Request | Reply |
| --- | --- |
| `{"hello":1}` | `{"hello":1}`, with `"may_stop":true` and `"objects":true` when the share allows those. The number is the version each side speaks. |
| `{"list":true}` | `{"runs":[{"id":..,"created":..,"files":[{"name":..,"len":..,"mtime":..,"sum":..}]}]}`. `sum` is a mark of the contents, given for `meta.json` and `summary.json`. |
| `{"get":"RUN/FILE"}` | `{"len":N,"mtime":T}` and the file. |
| `{"get":"RUN/FILE","from":N,"tail":K,"check":"..."}` | For a `.jsonl` file: `{"from":N,"len":M}` and the bytes after `N`, up to the end of the last complete line. |
| `{"object":"SHA256","run":"RUN"}` | `{"len":N}` and the contents of that artifact file, if the run names it. |
| `{"stop":"RUN","reason":"..."}` | `{"ok":true}` |

A request that is not granted is answered with `{"error":"..."}`, and one for something that is not there (any more) with `{"gone":true}`.

Three rules do the work:

- **The asking side says where its copy ends.** `from` is the length of its copy of a file, and `check` is a mark of the last `tail` bytes of it. If that is not what the original has there, the copy is of something else (a run deleted and started again under the same id), and the reply begins again with `"from":0`.
- **Nothing is remembered between requests.** A connection that drops costs nothing: the next one asks from wherever the copy ends.
- **Only names of the format.** The answering side reads no file it was not started to share, and the asking side writes no file under a name it was told. Run ids are checked on both sides, and file names are those of a run's files in [the format](FORMAT.md), `stop.json` excepted.

The asking side reads `summary.json` and `meta.json` before a run's data and writes them after it, so that a digest never speaks of lines that have not arrived and a run does not appear before it is whole.

## Limits

- **The share has to stay up.** It is a command in a terminal, not a service. When it ends, readers keep their copy as it was at the last sync.
- **Status is as of the last sync.** A run that was going when the connection dropped shows as running, with the time of the last sync beside it, not as crashed.
- **Clocks.** Whether a run counts as running is judged from its heartbeat and the reading machine's clock. Two machines whose clocks are more than half a minute apart will disagree about it.
- **Relays.** Reaching a machine on another network depends on servers that ounce does not run. On one network, or with ssh, nothing outside is involved.
