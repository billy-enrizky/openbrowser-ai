import { useCallback, useEffect, useRef, useState } from "react";
import { Pause, Play } from "lucide-react";
import lightVideo from "./media/openbrowser-agents-light.webm";
import lightPoster from "./media/openbrowser-agents-light-poster.webp";
import darkVideo from "./media/openbrowser-agents-dark.webm";
import darkPoster from "./media/openbrowser-agents-dark-poster.webp";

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

/** The person's own setting for less movement: the video then starts paused on its first picture. */
function prefersReducedMotion(): boolean {
  return typeof window !== "undefined" && window.matchMedia?.("(prefers-reduced-motion: reduce)").matches === true;
}

/**
 * A short looping example of three agents at work in one window. It is an example, and the label says so.
 * The video is decoration for the sighted: the words next to it say the same thing.
 */
export function ExampleVideo() {
  const [theme, setTheme] = useState(currentTheme);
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

  const toggle = useCallback(() => {
    const video = ref.current;
    if (!video) return;
    if (video.paused) {
      void video.play().catch(() => setPlaying(false));
      setPlaying(true);
    } else {
      video.pause();
      setPlaying(false);
    }
  }, []);

  const source = VIDEO[theme];
  return (
    <aside className="setup-stage" data-testid="setup-video-panel" aria-label="Example of agents at work">
      {failed ? (
        <img className="setup-stage-media" src={source.poster} alt="Three agents working in one OpenBrowser window" />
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
          onLoadedData={() => setLoading(false)}
          onCanPlay={() => setLoading(false)}
          onError={() => setFailed(true)}
        />
      )}
      {loading && !failed ? <span className="setup-stage-loading spinner" role="status" aria-label="Loading the example" /> : null}
      <span className="setup-stage-label">Example</span>
      {failed ? null : (
        <button
          type="button"
          className="setup-stage-pause"
          data-testid="setup-video-toggle"
          aria-label={playing ? "Pause the example" : "Play the example"}
          onClick={toggle}
        >
          {playing ? <Pause size={18} strokeWidth={2} aria-hidden="true" /> : <Play size={18} strokeWidth={2} aria-hidden="true" />}
        </button>
      )}
    </aside>
  );
}
