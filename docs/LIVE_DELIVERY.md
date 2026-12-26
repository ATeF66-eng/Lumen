# Live delivery

How the camera worker on Linux gets finished observations and their evidence to Lumen when the line breaks. This is about
`lumen.live_worker --api-url`. The camera of the Windows computer writes to its own database and needs none of it.

## What was already there

- Each recording segment has a journal on the worker's disk. Observations are written there completely before anything is sent.
- For each segment: start, observations, end, one after another. The next step waits for a yes to the one before.
- Only a yes from the server removes anything. After a restart, delivery goes on where it stopped.
- The server knows observations by number and content. Asking again after a lost answer stores nothing twice.
- A recording that was cut off ends as failed.

## What was added

| Before | Now |
|---|---|
| Segments left in random order | The oldest first |
| One refused observation held up its segment for ever | It is set aside. The rest goes on, and the run ends as failed with "some observations could not be delivered". |
| Wrong key, wrong address, and a broken line were tried for each segment without end | One request asks for all, and the reason is shown |
| A new server address got recordings made for the old one | They stay and are not sent. They go out if the old address comes back. |
| No limit in size | 10 GB, and 1 GB of the disk stays free. New observations are then not kept, and counted. Queued ones keep their place. The camera goes on. |
| No limit in time | 7 days for finished recordings, then deleted and counted |
| Many workers asked at the same moment | Waits of 1 to 60 seconds, each up to 25% shorter or longer |

`--queue-gb` and `--queue-days` change the limits. No raw video is queued, only the evidence the pipeline already made.

## What Live Monitoring says

| Reason | What to do |
|---|---|
| The server cannot be reached | Check the network and the address |
| The server refuses the worker's API key | Create a new key, enter it, and restart the worker. Recordings that were already started belong to the old key and are set aside. |
| Live ingestion is off at the server, or the address is wrong | Check `LUMEN_LIVE_INGESTION_ENABLED` and `--api-url` |
| The server address changed | Go back to the old one, or let the older recordings expire |
| The queue is full, or almost no free disk space | Repair the connection, or make room |

It also shows how many observations were **set aside**, **expired**, or **not queued**. These numbers last over restarts. No key
or address is in the queue, only a fingerprint of the address.

## Looking at what was set aside

It is in `spool/<camera>/run-*/.delivery/`: `rejected-*.json` for single observations, or a file `refused` for a whole segment,
until it expires. The reason is in the worker's log. Delete `refused` to try a segment again.

## Limits

- A run whose segment expires after its start was sent stays "running" at the server.
- If the server deletes an observation and its receipt in the moment in which the answer is lost, it can come again.
- Observations that were not finished when the worker lost power are gone. Only finished ones are written.

## Going back

Use the earlier `live_delivery.py`. It reads the same folders and ignores the new small files, except `rejected-*`, which it
leaves there.
