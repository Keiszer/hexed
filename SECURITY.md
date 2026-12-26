# Security policy

hexed is experimental, and one person works on it in spare time.

**Today** it has no server and opens no network port. What is here: the engine's programs, which you run yourself, and
an optional helper in `cli/ssd-awake` that is installed with root rights. The server (`hexed here`,
`hexed everywhere`) is planned. How to run it safely: [docs/security.md](docs/security.md).

## Supported versions

Only the newest version: the latest release, or the `main` branch while there is no release. Older versions get no
fixes.

## How to report a problem

Please report privately. Do not open a public issue with the details.

1. Open the **Security** tab of this repository (GitHub may call it **Security and quality**).
2. Click **Report a vulnerability**.
3. Fill in the form. You need a GitHub account. Only you and the maintainers can see the report.

If there is no such button, open an issue that only asks for a private way to report a security problem. Leave out
what the problem is.

## What to include

- The version or commit.
- Your hardware and Linux distribution.
- What an attacker needs: network access, an account on the same machine, a file you have to open, a web page you have
  to visit.
- What the attacker gets.
- The steps to reproduce it. A small example is best. Do not send whole models; say where the file came from, or send
  the smallest file that shows the problem.
- Whether it is already public somewhere.

Remove API keys, private prompts and personal paths from logs before you send them.

## What to expect

- There are no promised response or fix times, and there is no bug bounty.
- You get an answer when the report has been read.
- If the problem is confirmed, the fix goes into the newest version. A published advisory describes it and credits
  you, if you want that.
- Please give time for a fix before you publish. If you have a date in mind, say so in the report.

## What counts

Please report, for example:

- A way to use the server without the API key, or to learn the key.
- A way for a web page, or another user of the same machine, to reach a server or its data.
- Input from a client that crashes the server, hangs it for good, reads or writes files, or runs code.
- Text in a message or tool result that the model receives as a control token.
- A model file, table file or chat template that runs code or writes files.
- A problem in the helper that runs with root rights.
- A problem in how hexed downloads or checks other software.

## What does not count

- What someone can do who has your API key, or who reaches a server you started with `--no-auth`.
- Traffic being unencrypted. This is known; see [docs/security.md](docs/security.md).
- What a model writes, or a coding agent doing what a text told it to do. If hexed itself makes this possible in a
  way the guide does not describe, that does count.
- Running a config file or program from someone you do not trust. Treat a config file like a program.
- A damaged file of your own that only stops hexed with an error. An ordinary issue is fine.
- Problems in software hexed does not contain: Pi-Bolt, the Hexagon SDK, FastRPC, the Linux kernel, firmware. Report
  them to their authors. If a version that hexed installs or requires is affected, please tell us too.
