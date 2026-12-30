# hexed here

Starts the model and Pi (plain Pi or Pi-Bolt) in the folder of a project. Everything ends when Pi ends.

```
cd ~/projects/my-project
hexed here
```

The very first start only puts `hexed` on your PATH (a link in `~/.local/bin`, no root needed) and stops before loading anything.
What follows `--` goes to Pi, for example `hexed here -- --continue`.

## Needed

- One of the two:
  - **Pi-Bolt** for linux-arm64, unpacked to `~/.pi-bolt/pi-bolt-linux-arm64`. Tried with 1.4.0.
  - **Plain Pi** (`@earendil-works/pi-coding-agent`), tried with 1.12.0; the older name `@mariozechner/pi-coding-agent` is recognized, not tried. It needs
    Node.js and is found on the PATH (`npm install -g`) or where Pi's own installer puts it.
- `bubblewrap` for the sandbox, `tmux` for the sidebar. Without tmux Pi starts alone, and hexed says so. Where nothing can be added to `/usr`,
  a copy of the program tmux at `lib/tmux` in hexed's own folder does as well: it comes before the installed one, if it runs on this system.
- Useful for Pi: `ripgrep` and `fd-find`.

## Which Pi is started

With both installed, hexed starts the one you started last, inside or outside of hexed. A start outside of hexed is known from the file's
access time, which Linux may renew only about once a day, so a recent switch can be missed. `--tui pi`, `--tui pi-bolt` or `--tui last`
chooses; `"tui"` does the same in the config file, and it is remembered like other options. A script named `pi` that starts Pi-Bolt is not taken
for plain Pi. With neither installed, `hexed here` says so and ends with code 6.

hexed itself never changes your own Pi in `~/.pi`, and does not use its chats and keys; it only reads which extensions you have there
([below](#your-own-pis-extensions)). Both Pis run in the same sandbox, and each has settings and chats of its own under hexed:
`configs/pi` for Pi-Bolt and `configs/pi-plain` for plain Pi in the folder of hexed (`~/.local/share/hexed/pi` and `.../pi-plain` if hexed
is not deployed as a folder), with `settings.json` and `keybindings.json`. You can edit them. In the
sandbox Pi works with a copy, made anew at every start, so neither the model nor its commands can change them; only the theme and three
display choices made in Pi are kept. The model's entry (`models.json`) is made from hexed's own settings: set the context with
`-c`, or `"ctx-size"` in the model's file in `configs/models` ([config.md](config.md#a-file-for-every-model)). Pi-Bolt's chats lie in `~/.local/share/hexed/pi/sessions`, plain Pi's in `.../pi-plain/sessions`. Every project has its own chats, home folder and
`/tmp` in the sandbox and sees nothing of the others.

## The window

Pi is on the left, a sidebar with two tabs on the right. The mouse works, too: click a tab, drag the border.

| Key | Does |
|---|---|
| Alt+M | shows the monitor |
| Alt+L | makes the log at the bottom of the monitor larger, and small again; a click on its title does the same, the wheel scrolls |
| Alt+T | goes to the terminal, and back to Pi |
| Alt+S | hides and shows the sidebar |
| Ctrl+D | ends Pi (with nothing typed) and asks what next |

After Ctrl+D the model stays loaded and a small menu asks: a new session, one of your earlier sessions, which extensions to load
([below](#your-own-pis-extensions)), or close the server. The arrow keys and Enter choose, or the letters `n`, `s`, `e` and `q`. Ctrl+C
closes the server, too. `hexed here -- -p "..."` answers and ends without asking.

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

The sidebar needs 40 columns. Where that is more than half of the window, so below 80 columns, it stays away, and Alt+S shows the most
important figures in a few lines above Pi's input instead. Make the window wider and the sidebar comes back. `--no-sidebar` starts Pi alone; Alt+S then shows a small panel.

## Your own Pi's extensions

If you use Pi or Pi-Bolt by itself, `hexed here` loads the same extensions: the packages in `~/.pi/agent/settings.json` and the files in
`~/.pi/agent/extensions`, except those you have switched off there. It looks at every start, so what you install or remove there changes here,
too. hexed changes nothing in your own Pi's folder. For extensions only in hexed, use hexed's own `settings.json` for Pi (its folder is named above).

- In the sandbox the extensions' files can only be read. Your keys, chats and other settings of that folder stay outside. So an extension
  that needs its own key, a program from your home folder, your desktop or a website that is not listed will not work there.
- With `--no-sandbox` they can do all that you can, as in your own Pi, and that includes reading and changing its folder.
- Every tool an extension brings makes each new conversation's prompt longer, which costs reading time and context.

`hexed extensions` shows them in a list to choose from, and so does "Extensions ..." in the menu after Ctrl+D: Space switches one on or off,
Enter saves, Esc leaves everything as it was. Your own Pi keeps all of them. In the menu the choice counts from the next session on. New
extensions are loaded until you switch them off. The choice is kept in `extensions.json`, in the folder `configs` of hexed
(`~/.local/state/hexed` if hexed is not deployed as a folder). To load none at all, put `"harness": { "extensions": false }` in the config.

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
`--no-sandbox` switches the sandbox off: then the model's commands can do whatever you can. If less than 4 GB of memory are free once the
model is loaded, and `/tmp` lies in memory, Pi and its commands get `TMPDIR=/var/tmp`, so that what they download does not take the rest. A
`TMPDIR` of your own stays as it is.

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
