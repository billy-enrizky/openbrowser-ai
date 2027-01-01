import { useCallback, useEffect, useRef, useState } from "react";
import { Pause, Play } from "lucide-react";
import lightVideo from "./media/openbrowser-install-light.webm";
import lightPoster from "./media/openbrowser-install-light-poster.webp";
import darkVideo from "./media/openbrowser-install-dark.webm";
import darkPoster from "./media/openbrowser-install-dark-poster.webp";

/** The pictures are part of the package. Nothing is loaded from the internet. */
const VIDEO = {
  light: { video: lightVideo, poster: lightPoster },
  dark: { video: darkVideo, poster: darkPoster },
} as const;

function currentTheme(): "light" | "dark" {
  if (typeof document === "undefined") return "light";
  const set = document.documentElement.dataset.theme;
  if (set === "dark" || set === "light") return set;
  return typeof window !== "undefined" && window.matchMedia?.("(prefers-color-scheme: dark)").matches ? "dark" : "light";
}

/** The panel is hidden below this width, so nothing is downloaded there. Keep it equal to the rule in setup.css. */
const PANEL_QUERY = "(min-width: 901px)";

function panelVisible(): boolean {
  return typeof window === "undefined" || !window.matchMedia || window.matchMedia(PANEL_QUERY).matches;
}

/** The person's own setting for less movement: the video then starts paused on its first picture. */
function prefersReducedMotion(): boolean {
  return typeof window !== "undefined" && window.matchMedia?.("(prefers-reduced-motion: reduce)").matches === true;
}

/**
 * A short looping video of the install: open Terminal, paste the line, wait. The words next to it say the same
 * thing, so the video is help for people who like to see it first, and the still picture describes it.
 */
export function InstallVideo() {
  const [theme, setTheme] = useState(currentTheme);
  const [visible, setVisible] = useState(panelVisible);
  const [playing, setPlaying] = useState(() => !prefersReducedMotion());
  const [failed, setFailed] = useState(false);
  const [loading, setLoading] = useState(true);
  const ref = useRef<HTMLVideoElement>(null);

  // The top bar can change the theme while this page is open.
  useEffect(() => {
    const root = document.documentElement;
    const watcher = new MutationObserver(() => {
      const next = currentTheme();
      setTheme((before) => {
        if (before !== next) setLoading(true);
        return next;
      });
    });
    watcher.observe(root, { attributes: true, attributeFilter: ["data-theme"] });
    return () => watcher.disconnect();
  }, []);

  // A narrow window hides the panel. The video is then never mounted, so a phone downloads nothing.
  useEffect(() => {
    if (!window.matchMedia) return;
    const query = window.matchMedia(PANEL_QUERY);
    const update = () => setVisible(query.matches);
    update();
    query.addEventListener?.("change", update);
    return () => query.removeEventListener?.("change", update);
  }, []);

  // The button says what the video really does: the browser may refuse the automatic start.
  const toggle = useCallback(() => {
    const video = ref.current;
    if (!video) return;
    if (video.paused) void video.play().catch(() => undefined);
    else video.pause();
  }, []);

  if (!visible) return null;

  const source = VIDEO[theme];
  return (
    <aside className="setup-stage" data-testid="setup-video-panel" aria-label="How to install OpenBrowser">
      {failed ? (
        <img className="setup-stage-media" src={source.poster} alt="Open Terminal, paste the install line, and wait. OpenBrowser continues by itself." />
      ) : (
        <video
          key={theme}
          ref={ref}
          className="setup-stage-media"
          data-testid="setup-video"
          poster={source.poster}
          src={source.video}
          autoPlay={playing}
          loop
          muted
          playsInline
          preload="auto"
          aria-hidden="true"
          onPlay={() => setPlaying(true)}
          onPause={() => setPlaying(false)}
          onLoadedData={() => setLoading(false)}
          onCanPlay={() => setLoading(false)}
          onError={() => setFailed(true)}
        />
      )}
      {loading && !failed ? <span className="setup-stage-loading spinner" role="status" aria-label="Loading the video" /> : null}
      <span className="setup-stage-label">How to install</span>
      {failed ? null : (
        <button
          type="button"
          className="setup-stage-pause"
          data-testid="setup-video-toggle"
          aria-label={playing ? "Pause the video" : "Play the video"}
          onClick={toggle}
        >
          {playing ? <Pause size={18} strokeWidth={2} aria-hidden="true" /> : <Play size={18} strokeWidth={2} aria-hidden="true" />}
        </button>
      )}
    </aside>
  );
}
