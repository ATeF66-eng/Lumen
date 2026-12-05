# Lumen Landing Page

This directory contains the static Lumen landing page.

## Deployment configuration

Before deploying the landing page, edit [config.js](config.js):

- `dashboardUrl`: the final HTTPS URL of the deployed Lumen dashboard. Leave it
  empty until the dashboard has a stable hosting URL; the dashboard CTA stays
  hidden while unset. HTTP URLs, localhost URLs, and temporary tunnel URLs are
  rejected by the page.
- `demoVideoUrl`: the final YouTube video URL. Leave it empty until the video
  is approved; the video CTA stays hidden while unset.

The landing page reads these values at runtime, so environment-specific links
do not need to be embedded in `index.html`.

Do not commit temporary Cloudflare Quick Tunnel URLs, localhost addresses,
credentials, or private video links. A YouTube Unlisted URL can be viewed by
anyone who obtains it, so only use it for content approved for that audience.
