# Repeated alerts

The first alert of a group goes to Telegram at once. A group is one camera or uploaded video, one kind of event, and one zone or
workstation. What repeats within the chosen time (10 minutes if not changed) is held back. Videos use the time in the video, so
a fast analysis changes nothing. The review keeps every single event as before.

## Summaries

Off by default. **Alerts → Send a summary of the repeats** adds one message when the waiting time of a group is over:

```
📋 Summary: Possible missing PPE
Camera: Line 1
Zone: press
Missing: helmet
More events, held back: 4
Between: 2026-12-26 08:01:10 – 2026-12-26 08:07:42
Repeats within 10 minutes are sent as one summary.
```

Without it, repeats are only counted in the next alert of the group, so if none comes, nobody hears of them. With it, missing
helmets and missing vests are also separate groups, so one does not hide the other.

## What was wrong before, also without summaries

- If a message could not be sent, the number of repeats it should have told was lost. Now the next message tells it.
- A waiting alert went to the chat that was connected when it began to wait. Now the chat, the language, and the chosen kinds of
  the moment of sending count.

## When something ends or fails

| | |
|---|---|
| Live detection stops | Waiting messages and open summaries get 5 seconds. What is left is logged as "Detection stopped before it was sent." |
| An uploaded video ends | Open summaries are sent in the background while Lumen runs |
| Lumen is closed hard, or the power fails | Alerts and numbers that were still waiting are gone. The events are in the review. |
| Telegram cannot be reached | Tried again for up to 10 minutes. After that the repeats go back to their group and are told with its next alert. |
| The chat refuses a message, for example because the bot was blocked | Not tried again. The page says why, and that the repeats are told with the next alert of the group. |
| The chat was changed, or took another message | A summary that was given up gets one more try, at most five in all. Its age counts from the first one. |
| Telegram took the message, but its answer got lost | A summary is not sent again, so nothing is told twice, and this is noted. An alert is sent again. |
| More than 100 messages wait | New alerts are logged as not sent. Summaries wait for room. |

An alert whose answer got lost can arrive twice. Alerts have no priorities, so there is no escalation to keep or change.
Notices about scheduled reports have their own list of chats and are never mixed with alerts.

## Going back

Turn the switch off. Repeats are then counted in the next alert again.
