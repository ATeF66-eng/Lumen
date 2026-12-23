# Worker identity

Lumen gives every registered worker a permanent ID and recognizes them by a printed tag, so a safety
event can be followed up with the right person. It never uses faces or clothing. The reasons are in
[D-052](../DECISIONS.md#d-052---registered-workers-are-identified-by-printed-tags).

## Set up

1. Tell workers what is stored and why. See [Privacy](PRIVACY.md).
2. As an administrator, open **Workers** and add each person. Lumen assigns the ID and tag.
3. Select **Print tag (PDF)** and print both pages at 100% on matte paper. Keep the white border.
4. Fix one tag flat on the chest and one on the back.

Uploads and live monitoring with **Final config** then show `W-001` for a certain worker. Anyone else
is `Person 1`, `Person 2`, and so on: a temporary number for this video, in order of appearance. A
person who leaves and returns without a tag gets a new number, because nothing proves who they are. A live camera loads new workers when its next
recording interval starts, or after a restart.

## Camera requirements

The black square should be at least 24 pixels wide in the video. A 17 cm tag on a standing adult is
about a tenth of their height, so people should be about 240 pixels tall. Use 1080p or better, good
light, and a short exposure. Blur is the main reason a tag cannot be read.

## When a worker is unknown

Three matching readings confirm a worker. The ID then stays while the track certainly follows one
person, even when the tag is turned away. It is withheld until the tag is read again after:

- a close overlap with another person;
- more than half a second out of view, or a sudden jump;
- a reading of a different tag;
- the same worker appearing on two people.

An alert also stays unnamed when it could concern somebody else:

- a phone is within reach of another person's hand, or in front of someone whose hands are hidden;
- for a helmet or vest, another person overlapped the worker for at least half of the event.

An event is named only when one worker was certain from its start to its end. Reviewers can correct
the worker on **Events & Review**; the reason is audited and the automatic result is kept.

## Lost tags and leavers

- **Replace lost tag** retires the old code for good. At most 250 codes can ever be issued.
- **Deactivate** stops recognition and keeps past events.
- **Erase identity** removes the name, employee number, and event links. It cannot be undone.

## Limits

- A tag shows which tag was seen, not who wore it. Supervisors should check tags at shift start.
- Two people can be confused if the tracker switches between them without a visible overlap or gap.
- Tests so far use simulated tags. Before site use, record 3 to 5 people crossing, hiding, swapping
  places, and covering tags. Require zero wrong IDs in at least 300 checks. Count unknown separately.
- The separate RTSP worker does not read the register yet, so its events stay unnamed.
