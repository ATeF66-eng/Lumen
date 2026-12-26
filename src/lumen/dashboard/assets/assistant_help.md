## live
Live Monitoring shows the USB camera with person, pose, phone, helmet and vest detection. Only an
Admin can start it, and Viewers cannot see it. To use the camera of your own phone or computer, open Try
Lumen instead. For the shared USB camera: Pick the camera, press Start, and Stop to save the recording. Events appear in
Events & Review. If the picture is slow, close other programs that use the graphics card. Live
detection cannot start while a model is training.

## visitors
Try Lumen runs detection on the camera of your own phone or computer. Press Start my camera and allow it in
the browser. Nothing is recorded, and no alerts are sent. One person at a time gets up to 10 minutes; others
get a number and wait. An Admin creates an account with the role guest for outside visitors in Settings &
Access. Guests see only Try Lumen. Make one account per person. The Visitor detection section there shows how
many people use it or wait, and can pause it, end a turn, or change the length and quality. Training and the
site camera come first: visitors then wait. Phones need the https address.

## alerts
The Alerts page connects a Telegram chat, so a message arrives a moment after live detection, or
the analysis of a video on Upload & Run, sees a possible event. An Admin sets it up once: create a bot with BotFather in Telegram, put its token in the
.env file, restart Lumen, write to the bot, and connect the chat on the Alerts page. There you choose
the event types, the language, and how long to wait before repeating the same alert. Messages have no
pictures or names. Alerts from a video show its
file name and the time in the video. Network cameras do not send alerts.

## upload
Upload & Run analyzes a recorded video. Choose the file, keep the settings from final_config, pick
zones if you have them, and run. The page then shows the annotated video and any events. It needs the
Engineer or Admin role.

## review
Events & Review lists every candidate event with its clip and pictures. An event is only a candidate
until a person reviews it. Confirm it when the evidence supports it, Dismiss it when it is wrong, or
choose Uncertain. Dismiss asks what was wrong, for example "It was a tablet". That reason decides how
the pictures are labelled for training. Uncertain events are never used for training.

## training
Train Models improves the phone, helmet and vest, or person model with your reviews. Each model needs
at least 30 pictures from 4 recordings; 100 or more is better. Up to three pictures are kept per event.
Press Train and wait; live detection stays off meanwhile. Lumen then compares the new model with the
current one on recordings kept aside and on older test images. A new model is offered only when it
makes fewer mistakes and is no worse elsewhere. You decide whether to use it, and can go back later.
It needs the Engineer or Admin role.

## zones
Draw Zones lets you draw areas on a video frame and save them for one camera. A restricted zone raises
an event when a person stands in it. Zones belong to the camera and picture size they were drawn on.
It needs the Engineer or Admin role.

## workers
On the Workers page an Admin registers a worker, who gets a permanent ID such as W-001 and a printed
tag for the chest and back. Lumen names a person only after reading the tag several times. Everybody
else is Person 1, Person 2 and so on, numbered again in every recording. There is no face recognition.
Print the PDF at 100% on matte paper. Erase identity removes the name and links for good.

## events
Event types: possible phone use, possible missing PPE (helmet or vest), zone entry, restricted zone
entry, unexpected absence, and inactivity. Missing PPE needs a clearly visible bare head or a missing
vest. Tablets can still be mistaken for phones. Absence needs a workstation with expected hours and a
recording with a trusted clock.

## reports
Analytics & Reports shows how many events were confirmed or dismissed for each type, a timeline, and
processing speed. The review table can be downloaded. Prepare training images there saves labelled
pictures without training.

## privacy
Video, pictures, and names stay on this computer. Lumen does not score or rank workers. Old events and
their pictures are removed with the command: lumen purge --older-than-days N. The assistant sends your
question and the event details it looks up to the configured AI service, but no pictures or names.

## accounts
Admins manage users and roles in Settings & Access. Guest can only use Try Lumen, Viewer can look, Reviewer and Operator can review,
Engineer can also run videos, draw zones and train models, and Admin can do everything.

## problems
"Extra inputs are not permitted" or a missing new page means an old dashboard is still running: close
its window and use Start Lumen again. "Database unavailable" means Lumen was started from another
folder. If a model file is missing, check that the models folder is complete.

## appearance
The round sun or moon button at the top right switches between light and dark. The browser remembers the
choice. The menu with three dots next to it can also follow the computer's setting. To stop the
animations, turn off animation effects in the Windows accessibility settings.
