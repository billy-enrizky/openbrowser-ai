# Setup page media

Four files, played by `../InstallVideo.tsx`:

| File | What it is |
| --- | --- |
| `openbrowser-install-light.webm`, `openbrowser-install-dark.webm` | 20 second silent loop, 1224 by 1440, 24 frames per second, VP9, one per theme |
| `openbrowser-install-light-poster.webp`, `openbrowser-install-dark-poster.webp` | The still picture shown while the video loads and when it cannot play (frame 372, the install card waiting for OpenBrowser) |

The video shows the three install steps the page itself asks for: open Terminal, paste the install line, wait for the page to continue. The page plays it on Mac only, and Windows and Linux see the steps in one column. It has no step for reloading the extension, because the install never needs one.

The line in the video is the short form. The line on the page also carries the extension's own id, so always copy the line from the page.

The picture inside the video is redrawn from the extension's own colours and wording. It holds no screenshot, no account name and no file path.

The files were made with HyperFrames from an HTML composition and encoded with a forced first and last keyframe, so the last frame decodes to the same picture as the first and the loop has no jump. The composition itself is not in this repository. When the words on the install or agent steps change, the closing card of the video must change with them: build a new HyperFrames project from the wording above, render it, encode it the same way, and keep the size under 1,600,000 bytes per file.
