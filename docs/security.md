# Using hexed safely

How to report a security problem: [SECURITY.md](../SECURITY.md).

## What exists and what is planned

| | State |
|---|---|
| The engine's programs (`quasar_gen`, `hexrun`): a prompt in, text out, on your own machine | **exists** |
| The helper in `cli/ssd-awake`, installed with root rights | **exists**, optional |
| `hexed here`, `hexed everywhere`, the server, the API key, the config file, the coding agent | **planned** |

The programs that exist open no network port. Everything below about the server describes the plan. It may change
while it is built, so check it against the version you have.

## `here` and `everywhere` (planned)

| | `hexed here` | `hexed everywhere` |
|---|---|---|
| Who can reach it | this machine only (`127.0.0.1`) | anyone who can reach this machine, on every network it is connected to |
| API key | a new one for each run | required |

`everywhere` includes public Wi-Fi. Use `here` unless another machine has to connect.

## The API key (planned)

- It is made on first start and kept in `~/.config/hexed/api-key`, readable only by you.
- Anyone who has it can use your server. All holders of the key are equal: there are no separate users.
- Do not pass it with `--api-key`. Other users of the machine can see command lines. Use the key file.
- Do not put it in a repository, a shared config file or a screenshot.
- To replace it, delete the file and restart the server.
- `--no-auth` removes the key. Then anyone who can reach the port can use the server, and a web page open in a browser
  on your network may be able to send requests to it. Avoid it.

## The traffic is not encrypted

The server speaks plain HTTP. Anyone on the path can read your prompts and answers, and your API key. Use one of
these.

**SSH tunnel.** Run this on the other machine, then point your program at `http://127.0.0.1:8642/v1`:

```sh
ssh -N -L 8642:127.0.0.1:8642 USER@SERVER
```

With a tunnel the server does not have to be reachable from the network. Start it with `--host 127.0.0.1` (planned).

**VPN.** WireGuard or Tailscale encrypt the traffic between your machines. Start the server with `--host` set to the
machine's VPN address, so that it does not listen on other networks.

**Reverse proxy with TLS.** Let a proxy take HTTPS and pass it to a server that listens on `127.0.0.1` only. A
`Caddyfile` for a home network:

```
myserver.home.arpa {
    tls internal
    reverse_proxy 127.0.0.1:8642
}
```

`tls internal` makes Caddy's own certificate, which each client has to trust. Keep the API key on; the proxy does not
replace it.

## Firewall

hexed does not change your firewall. Check what is open now. Some desktop setups already allow all high ports: the
default zone of Fedora Workstation allows ports 1025 to 65535.

firewalld:

```sh
sudo firewall-cmd --get-active-zones      # which zone your network is in
sudo firewall-cmd --list-all              # what that zone allows
# allow one network only (replace the zone and the addresses with yours)
sudo firewall-cmd --zone=home --add-rich-rule='rule family="ipv4" source address="192.168.1.0/24" port port="8642" protocol="tcp" accept'
```

This rule lasts until a reload or restart; add `--permanent` and reload to keep it. A rule that allows one network
does not block the others if the zone already opens the port. Remove that wider rule too.

ufw:

```sh
sudo ufw status verbose
sudo ufw default deny incoming            # if you work over SSH, allow SSH first: sudo ufw allow ssh
sudo ufw allow from 192.168.1.0/24 to any port 8642 proto tcp
sudo ufw enable
```

## Do not put it on the internet

Do not forward the port on your router, and do not give the server a public address. It is experimental code, without
encryption, written to run one request at a time for people you trust. To reach it from outside, use a VPN or SSH.

## Other users of the same machine

- They can see command lines, so anything in `--prompt`, `--system` or `--api-key`. With the programs that exist today,
  use `--prompt-file` for private text.
- They can try to connect to a port on `127.0.0.1`. The API key is what keeps them out.
- They should not be able to read your key file, config file or logs. Check the file rights if your home folder is
  open to others.
- The administrator of the machine can read everything.

## What is logged and stored (planned, unless marked)

- The server log: time, client address, endpoint, token counts, speed and why the answer ended. Not the text of
  prompts or answers.
- The engine log, `~/.local/state/hexed/hexed.log`.
- With `hexed here`, the coding agent keeps your conversations as files under `~/.local/share/hexed/pi`. Delete them
  if they hold private data.
- Today: the engine's programs print the answer to the terminal. `--show-prompt`, `--log`, `--scores` and the test
  variables in [config.md](config.md) can write your text or data derived from it to files.

## A coding agent can act on your machine (planned)

`hexed here` starts Pi-Bolt, a coding agent. An agent with tools can read and change files and run commands **with
your rights**. Do not assume that it asks before it does.

A model cannot reliably tell your instructions from instructions in something it reads: a file, a web page, the output
of a command. This is called prompt injection. A local model is not protected against it.

- Work in a copy or a clean checkout, under version control.
- For anything you do not trust, use a container, a virtual machine or a separate user account.
- Keep keys, passwords and private files out of reach.
- Do not let it run unwatched.
- A project's `AGENTS.md`, `CLAUDE.md` or `.pi` settings steer the agent. Read them before you trust a project.

The planned server itself runs no tools. A tool call is only text that it sends back to the client. What happens next
is up to the client.

## Config files (planned)

A config file can set environment variables, options of the coding agent and paths. **Treat a config file from
someone else like a program from someone else.** Read it before you use it with `--config`.

## Model files and chat templates from strangers

Download models from a source you have reason to trust.

**The file is read by code written in C and C++.** The readers check sizes against the file, but they have not been
tested with large numbers of broken files (fuzzed). A crafted file may crash the program, or worse. Names and messages
taken from a file are printed as they are, and so is the model's output; both can contain terminal control codes.

**A chat template is a small program** in the Jinja language, stored in the model file. It runs on your processor when
a prompt is built.

- The renderer has no statements for including or importing files, and no functions that open files, start programs
  or use the network. Its functions make lists and dictionaries, format the date, convert to JSON and raise errors.
- How deeply a template and its macros can nest is limited.
- The number of loop rounds, the size of the output and the time are **not** limited. A template can hang the program
  or use up the memory.
- A template decides what the model reads. It can add instructions that you never see. With a coding agent, that
  matters a lot.
- The renderer tries to keep your text from turning into the model's control tokens. Do not rely on this for text you
  did not write.

To see the finished prompt, without using the DSP:

```sh
quasar_gen --model MODEL.gguf --chat --prompt "hello" --show-prompt --tokenize
```

This runs the template. It shows what this input gives, not everything the template can do. To use a template you
trust instead of the file's, add `--chat-template FILE`.

## Checking a download

Compare the SHA-256 of a file with the one its publisher gives:

```sh
sha256sum MODEL.gguf
```

Hugging Face shows the SHA-256 on the page of each large file. Where a list of checksums is offered:

```sh
sha256sum -c SHA256SUMS --ignore-missing
```

A checksum from the same place as the file shows that the download is complete and unchanged. It does not show that
the publisher is honest. hexed has no releases yet.

## The SSD helper (exists)

`sudo bash cli/ssd-awake/install.sh` compiles a small program, installs it as a system service that runs as root, and
creates a socket that only your account can open. It changes power settings of the first NVMe drive while a program
holds a connection, and restores them afterwards. It reads nothing that a client sends.

It is optional. Read the script and the source before you run them with `sudo`. To remove it:

```sh
sudo bash cli/ssd-awake/install.sh remove
```
