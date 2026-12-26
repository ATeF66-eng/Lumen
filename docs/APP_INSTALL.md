# Install Lumen like an app

A phone or computer can install the dashboard. It then has an icon and a window of its own. It is still the same website: the
computer with Lumen has to run, and everybody signs in as always.

- **Android, Windows, Mac, Linux with Chrome or Edge**: open Lumen and choose **Install Lumen** in the sidebar. The button only
  appears when the browser offers it.
- **iPhone and iPad**: open Lumen in Safari, tap Share, then **Add to Home Screen**. The sidebar says the same there.

Installing needs `https`, for example the tunnel, or `localhost`. It does not let Lumen use a camera in the background: when the
app is closed or hidden, the visitor's camera stops as before.

## Without a connection

- Opening Lumen shows a neutral page: "No connection to Lumen". It never shows an older dashboard.
- If the connection breaks while a page is open, a bar at the top says since when the page has not changed. **Reconnect** loads
  it again. Without a break reported by the device, the bar comes after two missed answers, so after 15 to 45 seconds.

## What is kept on the device

The service worker answers only one kind of request: opening a page of Lumen without a connection, or while the tunnel says that
Lumen is off. It keeps two public files, the neutral page and one icon, under a name that changes with every version. Pages,
sign-in, data, pictures, video, reports, and Streamlit's connection never pass through it and are never kept by it.

## Switching it off

```
LUMEN_APP_INSTALL=false
```

Restart Lumen. The next visit of each browser removes the worker and its files. An installed icon has to be removed by its owner.

It is part of `lumen dashboard`. A plain `streamlit run app.py` and the public demo do not have it.

## To check on a real phone

Automatic tests cannot do this: installing on Android and iPhone, the icon and splash screen, opening from the icon, signing in and
out there, airplane mode while a page is open and before opening, and the visitor's camera after hiding the app.
