# Setup page media

Four files, played by `../InstallVideo.tsx`:

| File | What it is |
| --- | --- |
| `openbrowser-install-light.webm`, `openbrowser-install-dark.webm` | 20 second silent loop, 1224 by 1440, 24 frames per second, VP9, one per theme |
| `openbrowser-install-light-poster.webp`, `openbrowser-install-dark-poster.webp` | The still picture shown while the video loads and when it cannot play (the install line copied and the page waiting for OpenBrowser) |

The video shows a Mac desktop with the setup page open in Chrome and follows the three install steps the page itself asks for: click Copy, open Terminal with Command and Space, paste with Command and V and press Return. Terminal then prints the report the installer really prints, and the page moves on to the agents step by itself. The agents step ends on the install page again, so the loop has no jump. The page plays it on Mac only, and Windows and Linux see the steps in one column. It has no step for reloading the extension, because the install never needs one.

Every frame is drawn from the extension's own built stylesheet, its bundled Geist font, its markup and its wording, so the picture cannot drift from the page. The Mac parts (menu bar, Chrome window, Spotlight, Terminal, key caps) are drawn to look like macOS. The name, the extension id and the folders in the Terminal report are invented. The video holds no screenshot, no account name and no file path from a real computer.

The extension id in the video is not a real id. The line on the page carries the extension's own id, so always copy the line from the page.

The files are encoded with a forced keyframe at the first and last frame, so the last frame decodes to exactly the same picture as the first. Keep each file under 1,600,000 bytes. When the words on the install or agent steps change, the video must change with them: rebuild the picture from the new wording, encode it the same way and check that the first and last decoded frames are identical.
