import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { sanitizeDownloadName, saveBlob } from "./download";

describe("download", () => {
  beforeEach(() => {
    vi.useFakeTimers();
  });

  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  it("sanitizes traversal, separators, unsafe characters, controls, and length", () => {
    expect(sanitizeDownloadName("../../folder/report.txt")).toBe("report.txt");
    expect(sanitizeDownloadName("C:\\temp\\my:file?.txt")).toBe("myfile.txt");
    expect(sanitizeDownloadName("line\nbreak.txt")).toBe("linebreak.txt");
    expect(sanitizeDownloadName("...")).toBe("download.bin");
    expect(sanitizeDownloadName("a".repeat(300))).toHaveLength(160);
  });

  it("clicks a sanitized download and revokes the object URL", () => {
    const createObjectURL = vi.fn(() => "blob:safe");
    const revokeObjectURL = vi.fn();
    Object.defineProperty(URL, "createObjectURL", { value: createObjectURL, configurable: true });
    Object.defineProperty(URL, "revokeObjectURL", { value: revokeObjectURL, configurable: true });
    const click = vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(() => undefined);
    const blob = new Blob(["receipt"], { type: "application/json" });

    saveBlob("../../evil?.json", blob);

    expect(createObjectURL).toHaveBeenCalledWith(blob);
    expect(click).toHaveBeenCalledTimes(1);
    const anchor = click.mock.instances[0] as HTMLAnchorElement;
    expect(anchor.download).toBe("evil.json");
    expect(anchor.rel).toBe("noopener");
    expect(anchor.isConnected).toBe(false);
    vi.runAllTimers();
    expect(revokeObjectURL).toHaveBeenCalledWith("blob:safe");
  });
});
