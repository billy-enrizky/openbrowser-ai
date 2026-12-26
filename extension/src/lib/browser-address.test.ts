import { describe, expect, it } from "vitest";
import {
  isValidSearchTemplate,
  looksLikeAddress,
  resolveBrowserAddress,
  searchTemplateFromPreference,
  searchUrlFor,
} from "./browser-address";

describe("browser address resolution", () => {
  it("maps stored search engine labels and ids onto T3 Code templates", () => {
    expect(searchTemplateFromPreference("DuckDuckGo")).toBe("https://duckduckgo.com/?q=%s");
    expect(searchTemplateFromPreference("google")).toBe("https://www.google.com/search?q=%s");
    expect(searchTemplateFromPreference("  Bing  ")).toBe("https://www.bing.com/search?q=%s");
    expect(searchTemplateFromPreference("Brave")).toBe("https://search.brave.com/search?q=%s");
    expect(searchTemplateFromPreference("kagi")).toBe("https://kagi.com/search?q=%s");
    expect(searchTemplateFromPreference("Ecosia")).toBe("https://www.ecosia.org/search?q=%s");
    expect(searchTemplateFromPreference("Runtime Search")).toBe("https://duckduckgo.com/?q=%s");
    expect(searchTemplateFromPreference(undefined)).toBe("https://duckduckgo.com/?q=%s");
  });

  it("accepts a valid custom %s template and rejects unsafe ones", () => {
    expect(searchTemplateFromPreference("http://127.0.0.1:4100/search?q=%s")).toBe("http://127.0.0.1:4100/search?q=%s");
    expect(isValidSearchTemplate("https://example.com/search?q=%s")).toBe(true);
    expect(isValidSearchTemplate("https://example.com/search")).toBe(false);
    expect(isValidSearchTemplate("https://%s.example.com/search")).toBe(false);
    expect(isValidSearchTemplate("javascript:alert(%s)")).toBe(false);
    expect(isValidSearchTemplate("ftp://example.com/?q=%s")).toBe(false);
    expect(searchTemplateFromPreference("https://%s.example.com/search")).toBe("https://duckduckgo.com/?q=%s");
  });

  it("encodes the query when building a search URL", () => {
    expect(searchUrlFor("open browser", "Google")).toBe("https://www.google.com/search?q=open%20browser");
    expect(searchUrlFor("a&b=c", "DuckDuckGo")).toBe("https://duckduckgo.com/?q=a%26b%3Dc");
    expect(searchUrlFor("tax rules", "http://127.0.0.1:4100/search?q=%s")).toBe("http://127.0.0.1:4100/search?q=tax%20rules");
  });

  it("separates addresses from search queries", () => {
    expect(looksLikeAddress("https://example.com/docs")).toBe(true);
    expect(looksLikeAddress("example.com")).toBe(true);
    expect(looksLikeAddress("docs.python.org/3/library")).toBe(true);
    expect(looksLikeAddress("localhost:3000/app")).toBe(true);
    expect(looksLikeAddress("127.0.0.1:8080/health")).toBe(true);
    expect(looksLikeAddress("[::1]:4100")).toBe(true);
    expect(looksLikeAddress("open browser extension")).toBe(false);
    expect(looksLikeAddress("what is 16:9 ratio")).toBe(false);
    expect(looksLikeAddress("")).toBe(false);
  });

  it("routes URLs to open_url and queries to open_search", () => {
    expect(resolveBrowserAddress("   ", "DuckDuckGo")).toBeNull();
    expect(resolveBrowserAddress("https://example.com/a?b=1", "DuckDuckGo")).toEqual({
      intent: "open_url",
      url: "https://example.com/a?b=1",
    });
    expect(resolveBrowserAddress("example.com/path", "DuckDuckGo")).toEqual({
      intent: "open_url",
      url: "https://example.com/path",
    });
    expect(resolveBrowserAddress("tauri v2 release notes", "Bing")).toEqual({
      intent: "open_search",
      url: "https://www.bing.com/search?q=tauri%20v2%20release%20notes",
    });
  });
});
