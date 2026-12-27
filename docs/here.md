# hexed here

Starts the model and Pi-Bolt in the folder of a project. Everything ends when Pi ends.

```
cd ~/projects/my-project
hexed here
```

The very first start only puts `hexed` on your PATH (a link in `~/.local/bin`, no root needed) and stops before loading anything.
What follows `--` goes to Pi, for example `hexed here -- --continue`.

## Needed

- Pi-Bolt for linux-arm64, unpacked to `~/.pi-bolt/pi-bolt-linux-arm64`. Tried with Pi-Bolt 1.4.0.
- `bubblewrap` for the sandbox, `tmux` for the sidebar. Without tmux Pi starts alone.
- Useful for Pi: `ripgrep` and `fd-find`.

Your own Pi in `~/.pi` is neither read nor changed. The Pi of hexed has settings of its own: `configs/pi/settings.json` and
`keybindings.json` in the folder of hexed (`~/.local/share/hexed/pi` if hexed is not deployed as a folder). You can edit them. In the
sandbox Pi works with a copy, made anew at every start, so neither the model nor its commands can change them; only the theme and three
display choices made in Pi are kept. The model's entry (`models.json`) is made from hexed's own settings: set the context with
`"ctx-size"` in `configs/config.json`. Chats lie in `~/.local/share/hexed/pi/sessions`. Every project has its own chats, home folder and
`/tmp` in the sandbox and sees nothing of the others.

## The window

Pi is on the left, a sidebar with two tabs on the right. The mouse works, too: click a tab, drag the border.

| Key | Does |
|---|---|
| Alt+M | shows the monitor |
| Alt+L | makes the log at the bottom of the monitor larger, and small again; a click on its title does the same, the wheel scrolls |
| Alt+T | goes to the terminal, and back to Pi |
| Alt+S | hides and shows the sidebar |
| Ctrl+D | ends Pi, and with it the server (with nothing typed) |

The log opens by itself when an engine has stopped or an answer failed. For every stop it notes the time, the position in the
conversation, the checksum of the engine library and what the NPU itself reported. It holds numbers only, no text of your chats,
so it can go into a bug report as it is: `~/.local/state/hexed/hexed.log`.

The monitor shows each value in a box of its own. The large number is the average of the last five seconds. Below it stand the least and
the largest value of the current request (or the last one) and the average of the session. For reading and writing that average comes from
the server and covers all requests since it started; for the others it covers the time since the monitor opened. The context shows its exact
number of tokens. The graph, like the least and the largest value, shows the single seconds as they were: one column for each, the newest on
the right, so a wider window shows more of the past.

While hexed reads or writes, the last line of the log shows the speed, renewed every second. It is only on the screen. In the log file, one
line for each request holds how fast the prompt was read and the answer written, as the engine measured it. The server's replies hold the
same numbers under `timings`, with the names llama.cpp uses.

The boxes stand in two columns beside Pi and in up to four in `hexed monitor`; the graphs grow with the window. NPU load, context and memory
are drawn against 100 %, speeds and watts against the largest value to be seen. NPU load is the share of time the NPU works for hexed.
Its watts need a right that Linux keeps for root: `extras/npu-power.sh` explains and sets it. Without it a box says so until you click it
away, for good.

In a window with fewer than 110 columns the sidebar starts hidden. `--no-sidebar` starts Pi alone; Alt+S then shows a small panel.

## The sandbox

Pi runs the commands the model asks for without asking you first. So Pi, all its commands and the Terminal tab run in a sandbox:

| | In the sandbox |
|---|---|
| The folder you start it in | can be read and changed, except `.git/hooks` and `.git/config` |
| Your other files, your home folder | not there |
| Your environment variables | not there, because keys are often kept in them |
| Other programs, the NPU | not there |
| Websites | those on the list; see below |
| Your home network | never |

`hexed here` refuses to start in your home folder, because that would open everything.
`--no-sandbox` switches the sandbox off: then the model's commands can do whatever you can.

**What a sandbox cannot do.** The model can change the project, and what it writes there may run later outside the sandbox:
look at its changes before you build, run or commit them. It uses the same kernel as the rest of the system. And whatever it can
read, it can send to a website it can reach.

### Websites

`--network-access` for one start, or `"network-access"` under `"harness"` in the config file:

| Value | Pi reaches |
|---|---|
| `listed` (default) | the websites under `"sites"` and everything below them |
| `open` | every public website |
| `off` | nothing |

Only http and https on their usual ports. The filter sees which website is opened, not what is sent to it. All websites are noted
in the log once per run.

### Lending things of yours

Nothing is lent unless you say so, with `--sandbox-access` for one start or `"access"` in the config file. Several go together:
`--sandbox-access git,ssh`.

| Value | Lends |
|---|---|
| `shell` | your shell settings, to read |
| `git` | your Git name and settings, to read |
| `ssh` | your SSH keys through the SSH agent: they can be used, not copied. Works for the listed websites |
| `github` | your login of the program `gh`. It goes in as a token that the model could read and send away |
| `all` | all of these |

Shell settings often hold keys as well; look into them before lending them. More files and folders: `"read"` and `"write"`.

Programs with a window do not start in the sandbox: it has no connection to your screen. Headless ones do, for example Firefox for a
picture of a page; the picture lands in the project folder. The model itself cannot look at pictures.
