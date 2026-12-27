// Sample texts for brew_drafter.cpp, written for this purpose: different kinds of text, so that the drafter's values spread as they do in use. --samples takes your own.
#pragma once
#include <string>
#include <vector>
namespace hexed {
inline std::vector<std::string> built_in_samples() { return {
R"~(User: Why do bridges have gaps in the road surface? I noticed them on the way to work and they make a thumping sound.

Assistant: Those gaps are expansion joints. Steel and concrete grow a little when they get warm and shrink when they cool down. On a short slab nobody would notice, but a bridge deck several hundred metres long can change its length by twenty centimetres or more between a frosty night and a hot afternoon. If the deck were one solid piece held firmly at both ends, that movement would have nowhere to go, and the material would crack or push against its supports.

So engineers divide the deck into sections and leave a small space between them. The joint usually has interlocking steel fingers or a rubber seal, so that tyres roll across smoothly and water does not run down onto the bearings. The thump you hear is the wheel dropping very slightly at the edge of the gap. On well maintained joints it is quiet; a loud bang often means that a plate is loose or that the asphalt beside it has worn away.

There are three things you can look for next time:

1. Whether the gap is wider in winter than in summer. It should be.
2. Whether the bridge rests on rollers or thick rubber pads at one end. These let the deck slide.
3. Whether newer, shorter bridges nearby have no joints at all. They are often built in one piece with their supports, which bend a little instead.

User: Do railway tracks have the same problem?

Assistant: Yes, and the old solution was the same: short rails with a gap, which gave trains their familiar rhythm. Modern lines are welded into rails of several kilometres. They are laid at a middle temperature and clamped so firmly to heavy sleepers that they cannot move, so the steel is under tension in winter and under pressure in summer.)~",
R"~(import argparse
import csv
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Account:
    name: str
    entries: list[tuple[str, float]] = field(default_factory=list)

    @property
    def balance(self) -> float:
        return round(sum(amount for _, amount in self.entries), 2)


def read_entries(path: Path) -> dict[str, Account]:
    """Reads a CSV file with the columns date, account and amount."""
    accounts: dict[str, Account] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for number, row in enumerate(csv.DictReader(handle), start=2):
            try:
                amount = float(row["amount"].replace(",", "."))
            except (KeyError, ValueError) as error:
                raise SystemExit(f"{path}:{number}: no usable amount ({error})")
            account = accounts.setdefault(row["account"], Account(row["account"]))
            account.entries.append((row["date"], amount))
    return accounts


def monthly_totals(accounts: dict[str, Account]) -> dict[str, float]:
    totals: dict[str, float] = defaultdict(float)
    for account in accounts.values():
        for date, amount in account.entries:
            totals[date[:7]] += amount
    return dict(sorted(totals.items()))


def main() -> int:
    parser = argparse.ArgumentParser(description="Shows the balance of every account.")
    parser.add_argument("file", type=Path)
    parser.add_argument("--by-month", action="store_true", help="show totals for each month as well")
    options = parser.parse_args()
    accounts = read_entries(options.file)
    for account in sorted(accounts.values(), key=lambda a: a.balance, reverse=True):
        print(f"{account.name:<24} {account.balance:>12.2f}")
    if options.by_month:
        for month, total in monthly_totals(accounts).items():
            print(f"{month:<24} {total:>12.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
)~",
R"~(The lighthouse had been dark for eleven years when Marta was given the key. It was heavier than she expected, and it left a brown stain across her palm that would not wash off until evening.

"You will want to oil the lock before you try it," said the harbour master. "And the third step from the top is not to be trusted."

"Which third step? There must be a hundred and fifty of them."

"A hundred and sixty-two," he said. "You will know it when you reach it."

She went out at low tide, when the causeway lay bare and smelled of salt and rope. Gulls lifted from the rocks one after another, complained, and settled again behind her. The door gave way on the second push. Inside, the air was cold and perfectly still, as though it had been waiting politely for somebody to come and use it.

She counted as she climbed. At forty she stopped to look through a window no wider than her hand. At ninety her legs began to argue. At a hundred and fifty-nine she put her foot down carefully, heard a low crack, and stepped over the next one with a word her grandmother would not have liked.

The lamp stood under a grey sheet. When she pulled it away, a thousand small prisms caught the last of the afternoon and threw it around the room, across the walls, over her sleeves, out through the glass and onto the water, where a fishing boat turned its bow slightly, as if someone had called its name.)~",
R"~(Frage: Ich möchte im Herbst einen Apfelbaum pflanzen. Worauf muss ich achten?

Antwort: Der Herbst ist dafür die beste Zeit, denn der Boden ist noch warm und der Baum kann bis zum Frühjahr neue Wurzeln bilden. Wählen Sie einen sonnigen Platz, an dem sich kein Wasser staut, und halten Sie zu Gebäuden und anderen Bäumen genügend Abstand. Bei einem kleinen Baum reichen etwa drei Meter, bei einem Hochstamm sollten es acht bis zehn sein.

So gehen Sie vor:

- Stellen Sie den Baum einige Stunden in einen Eimer mit Wasser, bevor Sie ihn setzen.
- Graben Sie ein Loch, das doppelt so breit ist wie die Wurzeln, und lockern Sie die Erde am Grund.
- Schlagen Sie den Pfahl ein, bevor der Baum hineinkommt, damit Sie keine Wurzeln verletzen.
- Setzen Sie den Baum so tief, dass die Veredelungsstelle eine Handbreit über der Erde bleibt.
- Füllen Sie die Erde ein, treten Sie sie vorsichtig fest und gießen Sie kräftig, auch wenn es regnet.

Die meisten Sorten brauchen einen zweiten Apfelbaum in der Nähe, der zur gleichen Zeit blüht. Steht im Garten des Nachbarn einer, genügt das oft schon. Im ersten Sommer sollten Sie bei Trockenheit einmal in der Woche gründlich gießen und das Gras rund um den Stamm kurz halten.)~",
R"~({"tool": "search_files", "arguments": {"pattern": "retry_limit", "path": "src"}}
{"result": [{"file": "src/client.rs", "line": 48, "text": "const RETRY_LIMIT: u32 = 3;"}, {"file": "src/client.rs", "line": 131, "text": "if attempt >= RETRY_LIMIT {"}, {"file": "src/config.rs", "line": 22, "text": "pub retry_limit: Option<u32>,"}]}

The setting is read from the configuration, but the client never uses it: line 131 compares with the constant. I will pass the configured value to the client and keep the constant as the default.

{"tool": "edit_file", "arguments": {"file": "src/client.rs", "old": "if attempt >= RETRY_LIMIT {", "new": "if attempt >= self.config.retry_limit.unwrap_or(RETRY_LIMIT) {"}}
{"result": "ok"}
{"tool": "run", "arguments": {"command": "cargo test --quiet client"}}
{"result": {"exit_code": 0, "stdout": "running 9 tests\n.........\ntest result: ok. 9 passed; 0 failed; 0 ignored; finished in 0.41s\n"}}

All nine tests pass. None of them covers the new behaviour, so I am adding one that sets the limit to 1 and expects exactly one attempt.)~",
R"~(Problem: A tank can be filled by one pipe in 6 hours and by another in 4 hours. A drain empties the full tank in 12 hours. All three are open. How long does it take to fill the empty tank?

Let me work with the share of the tank that changes in one hour. The first pipe adds 1/6, the second adds 1/4, and the drain takes away 1/12. Over a common denominator of 12 that is 2/12 + 3/12 - 1/12 = 4/12 = 1/3 of the tank in an hour. So the tank is full after 3 hours.

Check: in 3 hours the first pipe brings 3/6 = 1/2 of a tank, the second 3/4, together 5/4. The drain removes 3/12 = 1/4. What stays is 5/4 - 1/4 = 1, exactly one full tank. The answer is right.

What changes if the drain is opened only after the first hour? In that hour the pipes add 2/12 + 3/12 = 5/12. The remaining 7/12 are filled at 4/12 an hour, which takes 7/4 hours. Altogether 2.75 hours, or 2 hours and 45 minutes.)~",
R"~(# Backup script

This folder contains a small script that copies your documents to an external disk every night.

## Requirements

| Item | Version | Notes |
|------|---------|-------|
| bash | 4.4 or newer | arrays are used |
| rsync | 3.1 or newer | for `--info=progress2` |
| disk | any | needs a label, see below |

## Setup

1. Give the disk a label: `sudo e2label /dev/sdb1 backup`
2. Copy `backup.sh` to `~/bin` and make it executable: `chmod +x ~/bin/backup.sh`
3. Run it once by hand and read what it prints.

```bash
#!/bin/bash
set -euo pipefail
target=/run/media/$USER/backup
mountpoint -q "$target" || { echo "the disk is not mounted" >&2; exit 1; }
rsync -a --delete --info=progress2 ~/Documents/ "$target/documents/"
date +%F > "$target/last-run"
```

If the disk is missing, the script stops with an error and changes nothing. Files you delete in your documents are also deleted in the copy, so this does not replace an archive.)~",
}; }
} // namespace hexed
