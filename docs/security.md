# Using hexed safely

How to report a security problem: [SECURITY.md](../SECURITY.md).

hexed is new and nobody outside the project has reviewed it. This page says what it does to protect you, and what it does not.

## `here` and `everywhere`

| | `hexed here` | `hexed everywhere` |
|---|---|---|
| Who can reach it | this machine only (`127.0.0.1`) | anyone who can reach this machine, on every network it is connected to |
| API key | a new one for each run | required |

`everywhere` includes public Wi-Fi. Use `here` unless another machine has to connect.

## The API key

- It is made on first start and kept in `~/.config/hexed/api-key`, readable only by you.
- Anyone who has it can use your server. All holders of the key are equal: there are no separate users.
- Do not pass it with `--api-key`. Other users of the machine can see command lines. Use the key file.
- Do not put it in a repository, a shared config file or a screenshot.
- To replace it, delete the file and restart the server.
- `--no-auth` removes the key. Then anyone who can reach the port can use the server. Avoid it.
- Requests that a browser sends from a web page are refused, with or without a key.

## The traffic is not encrypted

The server speaks plain HTTP. Anyone on the path can read your prompts and answers, and your API key. Use one of
these.

**SSH tunnel.** Run this on the other machine, then point your program at `http://127.0.0.1:8642/v1`:

```sh
ssh -N -L 8642:127.0.0.1:8642 USER@SERVER
```

With a tunnel the server does not have to be reachable from the network. Start it with `--host 127.0.0.1`.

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

- They can see command lines, so anything in `--api-key` or, with the test programs, in `--prompt` and `--system`.
- They can try to connect to a port on `127.0.0.1`. The API key is what keeps them out.
- They should not be able to read your key file, config file or logs. Check the file rights if your home folder is
  open to others.
- The administrator of the machine can read everything.

## What is logged and stored

- The log of server and engine, `~/.local/state/hexed/hexed.log`: times, token counts, speeds and faults, not the text of prompts or
  answers. The websites that the agent opens stand in it, too.
- With `hexed here`, the coding agent keeps your conversations as files under `~/.local/share/hexed/pi/sessions` (plain Pi: `.../pi-plain/sessions`). Delete them
  if they hold private data.
- The test program `quasar_gen` prints the answer to the terminal. `--show-prompt`, `--log`, `--scores` and the test
  variables in [internals.md](internals.md) can write your text or data derived from it to files.

## A coding agent can act on your machine

`hexed here` starts Pi or Pi-Bolt, a coding agent. It runs the commands the model asks for **without asking you first**, so hexed puts it
into a sandbox: it sees the folder you start it in, its own settings and the websites on a list, not the rest of your files, your
environment variables or your home network. What the sandbox can and cannot do: [here.md](here.md#the-sandbox).

A model cannot reliably tell your instructions from instructions in something it reads: a file, a web page, the output of a
command. This is called prompt injection. A local model is not protected against it.

- **Look at its changes before you build, run or commit them.** What it writes may run later, outside the sandbox.
- Whatever it can read, it can send to a website it can reach. Keep keys and private files out of the project folder.
- Work under version control.
- `--no-sandbox` gives the model's commands all your rights. `--sandbox-access` lends it single things of yours; `github` goes in as a
  token that the model could send away.

The server itself runs no tools. A tool call is only text that it sends back to the client. What happens next is up to the client.

## Config files

A config file can set paths, websites and what the sandbox lends to the coding agent. **Treat a config file from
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
- Do not count on limits for the time and memory a template takes: it may hang the program.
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
the publisher is honest. hexed has [pre-releases](https://github.com/Keiszer/hexed/releases/) with a checksum beside each package; they are not signed.

## The SSD helper

It is not in the release packages; from a copy of this repository, `sudo bash cli/ssd-awake/install.sh` compiles a small program, installs it as a system service that runs as root, and
creates a socket that only your account can open. It changes power settings of the first NVMe drive while a program
holds a connection, and restores them afterwards. It reads nothing that a client sends.

It is optional. Read the script and the source before you run them with `sudo`. To remove it:

```sh
sudo bash cli/ssd-awake/install.sh remove
```
